"""
scripts/retarget.py end to end on synthetic data sources and a randomly initialised DMP checkpoint saved in the
trainer's format: one pair, every pair ('all'), a whole clip, and its refusals.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F
import yaml

from motion_retargeting.data.representations.motion import MotionCollection, MotionData
from motion_retargeting.data.representations.skeleton import SkeletonTopology
from motion_retargeting.methods.dmp.config import DMPConfig, DMPModelConfig, DomainSpec
from motion_retargeting.methods.dmp.data import build_dmp_splits
from motion_retargeting.methods.dmp.kinematics import skeleton_height
from motion_retargeting.methods.dmp.method import DMPMethod

ROOT = Path(__file__).resolve().parents[1]
DMP_CONFIG = ROOT / "configs" / "methods" / "dmp.yaml"

# The skeletons of the data sources in configs/methods/dmp.yaml.
PARENTS = {
    "amass": [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19],
    "cmu": [-1, 0, 1, 2, 3, 0, 5, 6, 7, 0, 9, 10, 11, 12, 13, 14, 11, 16, 17, 18, 11, 20, 21, 22],
    "bandai": [-1, 0, 1, 2, 3, 0, 5, 6, 7, 0, 9, 10, 11, 10, 13, 14, 15, 10, 17, 18, 19],
    "lafan1": [-1, 0, 1, 2, 3, 0, 5, 6, 7, 0, 9, 10, 11, 12, 11, 14, 15, 16, 11, 18, 19, 20],
}
KEYS = {
    "positions", "position_parents", "rotations", "rotation_parents", "root_position", "root_rotation", "channels",
    "offsets", "fps", "role", "data_source", "bank_id", "source_data_source", "source_bank_id", "source_bank_index",
    "target_data_source", "target_bank_id", "target_bank_index", "checkpoint_physical_units",
}


class Source:
    """ A stand-in adapter: every data source has three clips of its topology on two skeleton banks. """

    def __init__(self, name):
        parents = PARENTS[name]
        generator = torch.Generator().manual_seed(len(parents))
        motions = []
        for scale, frames in ((1.0, 70), (1.0, 50), (1.5, 61)):
            offsets = scale * 0.1 * torch.ones(len(parents), 3)
            offsets[0] = 0.0
            motions.append(MotionData(
                offsets=offsets,
                joint_rotations=F.normalize(torch.randn(frames, len(parents), 4, generator=generator), dim=-1),
                fps=30.0,
                root_position=torch.randn(frames, 3, generator=generator),
            ))
        self.collection = MotionCollection(topology=SkeletonTopology(parents=torch.tensor(parents)), motions=motions)

    def load(self):
        return self.collection


def make_setup(tmp_path, monkeypatch, sources=None):
    spec = importlib.util.spec_from_file_location("retarget_script", ROOT / "scripts" / "retarget.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    monkeypatch.setattr("motion_retargeting.methods.dmp.data.build_adapter", Source)
    monkeypatch.setattr(script, "build_adapter", Source)

    cfg = yaml.safe_load(DMP_CONFIG.read_text())
    cfg["device"] = "cpu"
    cfg["dataset"]["params"].update(sequence_length=16, stride=8, holdout_percent=20)
    if sources is not None:
        cfg["dataset"]["sources"] = sources
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump(cfg))

    torch.manual_seed(0)
    train, _ = build_dmp_splits(cfg["dataset"])
    method = DMPMethod(DMPModelConfig.from_dict(cfg["method"]["model"]), DomainSpec.from_dataset(train),
                       cfg=DMPConfig(**cfg["method"]["params"]))
    checkpoint = tmp_path / "final.pt"
    torch.save({"epoch": 0, "global_step": 0, "method": method.state_dict()}, checkpoint)
    return script, config, checkpoint


@pytest.fixture
def setup(tmp_path, monkeypatch):
    """ (the script's module, its config path, a checkpoint path), every adapter a synthetic `Source`. """
    return make_setup(tmp_path, monkeypatch)


def run(setup, output_dir, *args):
    script, config, checkpoint = setup
    script.main(["--config", str(config), "--checkpoint", str(checkpoint), "--output-dir", str(output_dir), *args])


def check(path: Path, role: str, data_source: str, source: str, target: str) -> int:
    """ Asserts the .npz's keys, shapes and identifiers; returns its frames. """
    arrays = np.load(path)  # Plain arrays: no pickle.
    assert set(arrays.files) == KEYS
    num_frames, num_joints = arrays["rotations"].shape[:2]
    assert num_joints == len(PARENTS[data_source])
    assert arrays["positions"].shape == (num_frames, num_joints, 3)
    assert arrays["position_parents"].tolist() == arrays["rotation_parents"].tolist() == PARENTS[data_source]
    assert arrays["root_position"].shape == (num_frames, 3) and arrays["root_rotation"].shape == (num_frames, 4)
    assert arrays["channels"].shape == (num_frames, 4 * num_joints + 4)
    assert arrays["offsets"].shape == (num_joints, 3)
    assert np.allclose(np.linalg.norm(arrays["rotations"], axis=-1), 1.0, atol=1e-5)
    # FK places the root at the global position row.
    assert np.allclose(arrays["positions"][:, 0], arrays["root_position"], atol=1e-5)
    assert (str(arrays["role"]), str(arrays["data_source"])) == (role, data_source)
    assert (str(arrays["source_data_source"]), str(arrays["target_data_source"])) == (source, target)
    assert str(arrays["checkpoint_physical_units"]) == "metres" and float(arrays["fps"]) == 30.0
    return num_frames


def test_one_pair_writes_the_original_then_the_retargeted_motion(setup, tmp_path):
    run(setup, tmp_path / "out", "--source", "amass", "--target", "bandai", "--target-bank", "1", "--no-visualize")

    pair = tmp_path / "out" / "amass_to_bandai"
    assert sorted(path.name for path in pair.iterdir()) == ["00_original_amass.npz", "01_retargeted_bandai.npz"]
    assert check(pair / "00_original_amass.npz", "original", "amass", "amass", "bandai") == 16
    assert check(pair / "01_retargeted_bandai.npz", "retargeted", "bandai", "amass", "bandai") == 16
    assert int(np.load(pair / "01_retargeted_bandai.npz")["target_bank_index"]) == 1


def test_all_retargets_every_ordered_pair_of_different_sources_and_never_overwrites(setup, tmp_path):
    run(setup, tmp_path / "out", "--split", "train", "--index", "1", "--no-visualize")

    sources = list(PARENTS)
    pairs = sorted(path.name for path in (tmp_path / "out").iterdir())
    assert pairs == sorted(f"{s}_to_{t}" for s in sources for t in sources if s != t)
    for source in sources:
        for target in sources:
            if source != target:
                folder = tmp_path / "out" / f"{source}_to_{target}"
                check(folder / f"00_original_{source}.npz", "original", source, source, target)
                check(folder / f"01_retargeted_{target}.npz", "retargeted", target, source, target)

    with pytest.raises(FileExistsError):
        run(setup, tmp_path / "out", "--source", "cmu", "--target", "lafan1")


def test_a_whole_clip_is_trimmed_to_a_multiple_of_four_frames(setup, tmp_path):
    run(setup, tmp_path / "out", "--source", "lafan1", "--target", "cmu", "--clip", "--index", "2")

    folder = tmp_path / "out" / "lafan1_to_cmu"
    assert (folder / "02_side_by_side.gif").stat().st_size > 0
    assert check(folder / "00_original_lafan1.npz", "original", "lafan1", "lafan1", "cmu") == 60
    assert check(folder / "01_retargeted_cmu.npz", "retargeted", "cmu", "lafan1", "cmu") == 60


def test_every_pair_saves_a_side_by_side_gif_and_never_overwrites_it(setup, tmp_path, monkeypatch):
    script = setup[0]
    drawn = []

    def fake_visualize(positions, parent_indices, fps, save_path):
        drawn.append((positions.shape, len(parent_indices), fps))
        Path(save_path).write_bytes(b"GIF")

    monkeypatch.setattr(script, "visualize_motion", fake_visualize)
    run(setup, tmp_path / "out", "--source", "amass")

    for target in ("cmu", "bandai", "lafan1"):
        folder = tmp_path / "out" / f"amass_to_{target}"
        assert sorted(path.name for path in folder.iterdir()) == [
            "00_original_amass.npz", f"01_retargeted_{target}.npz", "02_side_by_side.gif",
        ]
    # Both skeletons in one figure: the source's joints, then the target's.
    joints = [len(PARENTS["amass"]) + len(PARENTS[target]) for target in ("cmu", "bandai", "lafan1")]
    assert sorted(count for _, count, _ in drawn) == sorted(joints)
    assert all(shape == (16, count, 3) and fps == 30.0 for shape, count, fps in drawn)

    (tmp_path / "again" / "amass_to_cmu").mkdir(parents=True)
    (tmp_path / "again" / "amass_to_cmu" / "02_side_by_side.gif").write_bytes(b"old")
    with pytest.raises(FileExistsError):
        run(setup, tmp_path / "again", "--source", "amass", "--target", "cmu")
    assert not (tmp_path / "again" / "amass_to_cmu" / "00_original_amass.npz").exists()


def test_a_source_and_target_outside_the_checkpoint_use_only_its_trained_statistics(tmp_path, monkeypatch):
    """ A checkpoint of amass and cmu retargets a bandai clip onto cmu, and a cmu clip onto bandai. """
    setup = make_setup(tmp_path, monkeypatch, sources=["amass", "cmu"])
    script = setup[0]
    # Every statistic fitted from here on: only the config's training data, never bandai's.
    fitted = []
    fit = script.build_dmp_splits.__globals__["fit_statistics"]
    monkeypatch.setitem(
        script.build_dmp_splits.__globals__, "fit_statistics",
        lambda motion, *rest: fitted.append(motion.shape[2]) or fit(motion, *rest),
    )
    banks = []
    export = script.export
    monkeypatch.setattr(script, "export", lambda motion, bank: banks.append(bank) or export(motion, bank))

    run(setup, tmp_path / "out", "--source", "bandai", "--clip-index", "2", "--target", "cmu")
    run(setup, tmp_path / "out", "--source", "cmu", "--clip-index", "0", "--target", "bandai", "--target-bank", "1")

    assert fitted and len(PARENTS["bandai"]) + 1 not in fitted
    for source, target in (("bandai", "cmu"), ("cmu", "bandai")):
        folder = tmp_path / "out" / f"{source}_to_{target}"
        assert (folder / "02_side_by_side.gif").stat().st_size > 0
        check(folder / f"00_original_{source}.npz", "original", source, source, target)
        check(folder / f"01_retargeted_{target}.npz", "retargeted", target, source, target)
    assert int(np.load(tmp_path / "out" / "bandai_to_cmu" / "00_original_bandai.npz")["bank_id"]) == -1

    # Bandai's statistics: the checkpoint's. Its edge rows pool every trained bank's edge rows; its global rows are
    # the checkpoint's shared ones, the position's in skeleton heights times bandai's own height.
    train, _ = build_dmp_splits(yaml.safe_load(setup[1].read_text())["dataset"])
    spec = DomainSpec.from_dataset(train)
    means = torch.cat([s.mean[:, :-2].reshape(-1, 4) for s in spec.skeletons])
    stds = torch.cat([s.std[:, :-2].reshape(-1, 4) for s in spec.skeletons])
    edge_mean = means.mean(0)
    edge_std = ((stds ** 2 + means ** 2).mean(0) - edge_mean ** 2).clamp_min(0).sqrt()
    first = spec.skeletons[0]
    first_height = skeleton_height(first.offsets[:1], first.parents.tolist())[0]

    bandai = [bank for bank in banks if bank.source == "bandai"]
    assert len(bandai) == 2 and all(bank.bank_id == -1 for bank in bandai)
    for bank in bandai:
        height = skeleton_height(bank.offsets[None], bank.parents.tolist())[0]
        assert torch.allclose(bank.mean[:-2], edge_mean.expand_as(bank.mean[:-2]))
        assert torch.allclose(bank.std[:-2], edge_std.expand_as(bank.std[:-2]), atol=1e-5)
        assert torch.equal(bank.mean[-2], first.mean[0, -2]) and torch.equal(bank.std[-2], first.std[0, -2])
        assert torch.allclose(bank.mean[-1], first.mean[0, -1] / first_height * height)
        assert torch.allclose(bank.std[-1, :3], first.std[0, -1, :3] / first_height * height)
        assert bank.std[-1, 3] == 1.0
    # The target bank is the second distinct bandai skeleton (scale 1.5); cmu's clip 0 is a trained bank.
    assert torch.equal(bandai[1].offsets, Source("bandai").collection.motions[2].offsets)
    cmu = [bank for bank in banks if bank.source == "cmu"]
    assert all(bank.bank_id >= 0 for bank in cmu)


def test_clips_are_listed_and_selected_by_name(setup, tmp_path, monkeypatch, capsys):
    script = setup[0]
    monkeypatch.setattr(script, "clip_names", lambda name, adapter, collection: ["a/walk.bvh", "b/run.bvh", "c/jump.bvh"])
    monkeypatch.setattr(Source, "raw_dir", tmp_path / "raw", raising=False)

    script.main(["--list-clips", "bandai"])
    assert "b/run.bvh" in capsys.readouterr().out

    run(setup, tmp_path / "out", "--source", "bandai", "--target", "cmu", "--clip-name", "jump", "--no-visualize")
    assert check(tmp_path / "out" / "bandai_to_cmu" / "00_original_bandai.npz", "original", "bandai", "bandai", "cmu") == 60
    with pytest.raises(ValueError, match="named 'swim'"):
        run(setup, tmp_path / "again", "--source", "bandai", "--target", "cmu", "--clip-name", "swim")


def test_refuses_a_checkpoint_of_other_statistics_and_bad_indices(setup, tmp_path):
    script, config, checkpoint = setup
    cfg = yaml.safe_load(config.read_text())
    cfg["dataset"]["params"]["stride"] = 7
    other = tmp_path / "other.yaml"
    other.write_text(yaml.safe_dump(cfg))

    with pytest.raises(ValueError, match="statistics differ"):
        run((script, other, checkpoint), tmp_path / "out", "--source", "amass", "--target", "cmu")
    with pytest.raises(IndexError):
        run(setup, tmp_path / "out", "--source", "amass", "--target", "cmu", "--target-bank", "2")
    with pytest.raises(ValueError):
        run(setup, tmp_path / "out", "--source", "amass", "--target", "horse")
    assert not (tmp_path / "out").exists()
