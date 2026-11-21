"""
DMP's data view and method on synthetic skeletons: its rows and kinematics, the one motion domain of every data
source, the shared model, the objective, checkpoints and registration.
"""

from __future__ import annotations

import bisect
import math

import runpy
from dataclasses import replace
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
import yaml
from torch import nn

from motion_retargeting.data.representations.motion import MotionCollection, MotionData
from motion_retargeting.data.representations.skeleton import SkeletonTopology
from motion_retargeting.kinematics import ForwardKinematics
from motion_retargeting.methods.dmp.config import DMPConfig, DMPModelConfig, DomainSpec, SkeletonSpec
from motion_retargeting.methods.dmp.data import (
    BalancedDMPDataset,
    DMPDataConfig,
    DMPDataset,
    SkeletonBatchSampler,
    build_dmp_splits,
    build_from_collections,
    fit_statistics,
    resample_indices,
    split_holdout,
    to_rows,
)
from motion_retargeting.kinematics.quaternions import quat_apply
from motion_retargeting.methods.dmp.kinematics import skeleton_height, world_positions
from motion_retargeting.methods.dmp.method import DMPMethod
from motion_retargeting.methods.dmp.model import DMPModel
from motion_retargeting.training.trainer import Trainer, TrainerConfig

ROOT = Path(__file__).resolve().parents[1]
TRAIN_SCRIPT = ROOT / "scripts" / "train.py"
DMP_CONFIG = ROOT / "configs" / "methods" / "dmp.yaml"

# The skeletons of the data sources in configs/methods/dmp.yaml: AMASS, CMU, BANDAI and LAFAN1.
AMASS_PARENTS = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19]
CMU_PARENTS = [-1, 0, 1, 2, 3, 0, 5, 6, 7, 0, 9, 10, 11, 12, 13, 14, 11, 16, 17, 18, 11, 20, 21, 22]
BANDAI_PARENTS = [-1, 0, 1, 2, 3, 0, 5, 6, 7, 0, 9, 10, 11, 10, 13, 14, 15, 10, 17, 18, 19]
LAFAN1_PARENTS = [-1, 0, 1, 2, 3, 0, 5, 6, 7, 0, 9, 10, 11, 12, 11, 14, 15, 16, 11, 18, 19, 20]

NETWORKS = ("offset_encoder", "motion_encoder", "decoder", "discriminator")
GENERATOR_TERMS = tuple(
    f"generator/{term}"
    for term in ("reconstruction", "position", "root_position", "latent_consistency", "end_effector", "adversarial")
)
# Every logged key is "<group>/<name>", the group one of these.
METRIC_GROUPS = ("generator", "discriminator", "total", "val")

BATCH_SIZE = 6
WINDOW = 32
NUM_BANKS = 2


def clip(num_joints: int, scale: float = 1.0, seed: int = 0, frames: int = 130) -> MotionData:
    generator = torch.Generator().manual_seed(seed)
    rotations = F.normalize(torch.randn(frames, num_joints, 4, generator=generator), dim=-1)
    offsets = scale * 0.1 * torch.ones(num_joints, 3)
    offsets[0] = 0.0
    root = torch.randn(frames, 3, generator=generator)
    return MotionData(offsets=offsets, joint_rotations=rotations, fps=30.0, root_position=root)


def collection_for(parents, scales=(1.0, 1.0, 1.5), frames: int = 130) -> MotionCollection:
    return MotionCollection(
        topology=SkeletonTopology(parents=torch.tensor(parents)),
        motions=[clip(len(parents), scale, seed, frames) for seed, scale in enumerate(scales)],
    )


def make_skeleton(parents) -> SkeletonSpec:
    num_joints = len(parents)
    offsets = 0.1 * torch.randn(NUM_BANKS, num_joints, 3)
    offsets[:, 0] = 0.0
    mean = torch.zeros(NUM_BANKS, num_joints + 1, 4)
    mean[:, :-1, 0] = 1.0
    std = 0.05 + 0.1 * torch.rand(NUM_BANKS, num_joints + 1, 4)
    return SkeletonSpec(parents=torch.tensor(parents), offsets=offsets, mean=mean, std=std)


def make_spec(*parents) -> DomainSpec:
    """ One motion domain of the given topologies, AMASS's and CMU's by default, each with its own banks. """
    return DomainSpec(skeletons=tuple(make_skeleton(skeleton) for skeleton in (parents or (AMASS_PARENTS, CMU_PARENTS))))


def make_batch(spec: DomainSpec, skeleton: int = 0, window: int = WINDOW, batch_size: int = BATCH_SIZE):
    """ The batch format of `DMPDataset` once collated: windows of one topology, bank ids numbered in the domain. """
    first_bank = sum(other.num_banks for other in spec.skeletons[:skeleton])
    return {
        "motion": torch.randn(batch_size, window, spec.skeletons[skeleton].num_joints + 1, 4),
        "bank_id": first_bank + torch.randint(spec.skeletons[skeleton].num_banks, (batch_size,)),
    }


def make_method(spec=None, **cfg) -> DMPMethod:
    return DMPMethod(DMPModelConfig(), spec if spec is not None else make_spec(), device="cpu", cfg=DMPConfig(**cfg))


def generator_terms(metrics):
    """ The generator's terms among a train step's metrics: all but the discriminator's and the totals. """
    return {name: value for name, value in metrics.items() if name.startswith("generator/")}


class Source:
    """ A stand-in adapter: `name` loads one of the synthetic collections below. """
    COLLECTIONS = {
        "amass": lambda: collection_for(AMASS_PARENTS),
        "cmu": lambda: collection_for(CMU_PARENTS),
        "bandai": lambda: collection_for(BANDAI_PARENTS),
        "lafan1": lambda: collection_for(LAFAN1_PARENTS),
        # Another source of AMASS's topology, on two skeletons of its own.
        "amass_tall": lambda: collection_for(AMASS_PARENTS, scales=(2.0, 2.5)),
    }

    def __init__(self, name):
        self.collection = self.COLLECTIONS[name]()

    def load(self):
        return self.collection


def unaugmented(dataset: DMPDataset, index: int) -> torch.Tensor:
    """ The window `index` of a fixed-window `DMPDataset`, as its topology's dataset normalizes it. """
    skeleton = bisect.bisect_right(dataset.window_starts, index) - 1
    return dataset.skeletons[skeleton][index - dataset.window_starts[skeleton]]["motion"]


class TestData:
    def test_rows_are_the_edges_then_the_global_rotation_then_the_global_position(self):
        motion = clip(len(CMU_PARENTS))
        rows = to_rows(motion.joint_rotations, motion.root_position)

        assert rows.shape == (130, len(CMU_PARENTS) + 1, 4)
        # Edge e carries the rotation of the joint it ends at, joint e + 1.
        assert torch.equal(rows[:, :-2], motion.joint_rotations[:, 1:])
        assert torch.equal(rows[:, -2], motion.joint_rotations[:, 0])
        assert torch.equal(rows[:, -1, :3], motion.root_position)
        assert torch.equal(rows[:, -1, 3], torch.zeros(130))

    def test_resampling_takes_the_nearest_frame_of_each_target_timestamp(self):
        assert resample_indices(9, fps=120.0, target_fps=30.0).tolist() == [0, 4, 8]
        assert resample_indices(8, fps=60.0, target_fps=30.0).tolist() == [0, 2, 4, 6]
        assert resample_indices(10, fps=100.0, target_fps=30.0).tolist() == [0, 3, 7]

    @pytest.mark.parametrize("parents", [AMASS_PARENTS, CMU_PARENTS])
    def test_windows_banks_and_statistics(self, parents):
        dataset = build_from_collections([collection_for(parents)], DMPDataConfig())
        num_rows = len(parents) + 1

        # 130 frames give 3 windows of 64 at stride 32; the two clips with equal offsets share a bank.
        assert dataset.motion.shape == (9, 64, num_rows, 4)
        assert dataset.bank_ids.tolist() == [0] * 6 + [1] * 3
        assert dataset.offsets.shape == (2, len(parents), 3)
        assert dataset.mean.shape == dataset.std.shape == (2, num_rows, 4)
        assert torch.equal(dataset.parents, torch.tensor(parents))

        # Every channel of a bank is normalized with that bank's own statistics.
        for bank in range(2):
            windows = torch.stack([dataset[index]["motion"] for index in range(9) if dataset[index]["bank_id"] == bank])
            assert torch.allclose(windows.mean(dim=(0, 1)), torch.zeros(num_rows, 4), atol=1e-4)
            assert torch.allclose(windows.std(dim=(0, 1))[:, :3], torch.ones(num_rows, 3), atol=1e-4)
        # The global position's fourth channel is constant, so it is left unscaled.
        assert torch.equal(dataset.std[:, -1, 3], torch.ones(2)) and torch.equal(dataset.mean[:, -1, 3], torch.zeros(2))

    def test_holdout_takes_each_banks_last_windows(self):
        dataset = build_from_collections([collection_for(CMU_PARENTS)], DMPDataConfig())
        train, holdout = split_holdout(dataset, holdout_percent=34)

        assert train.bank_ids.tolist() == [0] * 3 + [1] and holdout.bank_ids.tolist() == [0] * 3 + [1] * 2
        assert train.offsets is dataset.offsets

    def test_statistics_are_fit_on_the_training_windows_alone(self):
        dataset = build_from_collections([collection_for(CMU_PARENTS)], DMPDataConfig())
        train, holdout = split_holdout(dataset, holdout_percent=34)
        mean, std = fit_statistics(train.motion, train.bank_ids, dataset.num_banks)
        assert torch.equal(train.mean, mean) and torch.equal(train.std, std)
        assert holdout.mean is train.mean and holdout.std is train.std

        # Changing a held-out window changes nothing.
        dataset.motion[-1] += 100.0
        changed_train, _ = split_holdout(dataset, holdout_percent=34)
        assert torch.equal(changed_train.mean, train.mean) and torch.equal(changed_train.std, train.std)

    def test_a_single_window_bank_trains_on_its_window(self):
        dataset = build_from_collections([collection_for(CMU_PARENTS)], DMPDataConfig())
        dataset = dataset.subset(torch.tensor([0, 1, 2, 3, 4, 5, 6]))
        train, holdout = split_holdout(dataset, holdout_percent=5)
        assert torch.equal(train.motion[train.bank_ids == 1], dataset.motion[6:])
        assert (holdout.bank_ids != 1).all()
        assert torch.isfinite(train.mean).all() and torch.isfinite(train.std).all()

    def test_a_bank_without_windows_is_rejected(self):
        dataset = build_from_collections([collection_for(CMU_PARENTS)], DMPDataConfig())
        with pytest.raises(ValueError, match="Skeleton bank 2 has 0 window"):
            fit_statistics(dataset.motion, dataset.bank_ids, dataset.num_banks + 1)

    def test_a_skeleton_dataset_must_share_one_topology(self):
        with pytest.raises(ValueError, match="one skeleton topology"):
            build_from_collections([collection_for(AMASS_PARENTS), collection_for(CMU_PARENTS)], DMPDataConfig())

    def test_specs_take_the_banks_of_their_datasets(self):
        amass = build_from_collections([collection_for(AMASS_PARENTS)], DMPDataConfig())
        cmu = build_from_collections([collection_for(CMU_PARENTS, scales=(1.0, 1.5, 2.0))], DMPDataConfig())
        spec = DomainSpec.from_dataset(DMPDataset([amass, cmu]))

        first, second = spec.skeletons
        assert (first.num_joints, first.num_banks, second.num_joints, second.num_banks) == (22, 2, 24, 3)
        assert first.offsets is amass.offsets and first.mean is amass.mean and first.std is amass.std
        assert (spec.num_banks, spec.max_joints) == (5, 24)

        # Bank ids number AMASS's banks, then CMU's.
        skeletons, banks = spec.locate(torch.arange(5))
        assert skeletons.tolist() == [0, 0, 1, 1, 1] and banks.tolist() == [0, 1, 0, 1, 2]

    def test_one_block_of_several_sources_builds_one_dataset_spanning_all_their_banks(self, monkeypatch):
        monkeypatch.setattr("motion_retargeting.methods.dmp.data.build_adapter", Source)
        dataset_cfg = {"sources": ["amass", "cmu", "amass_tall"], "params": {"holdout_percent": 34}}
        train, holdout = build_dmp_splits(dataset_cfg)

        # One dataset each, of every source's windows: AMASS's topology (amass and amass_tall), then CMU's.
        assert type(train) is DMPDataset and type(holdout) is DMPDataset
        assert [skeleton.parents.tolist() for skeleton in train.skeletons] == [AMASS_PARENTS, CMU_PARENTS]
        assert len(train) + len(holdout) == 9 + 9 + 6
        # Bank ids span every source's banks: amass's two and amass_tall's two, then cmu's two.
        assert train.num_banks == holdout.num_banks == 6
        assert sorted({train[index]["bank_id"].item() for index in range(len(train))}) == list(range(6))
        for index in range(len(train)):
            item = train[index]
            num_joints = len(AMASS_PARENTS) if item["bank_id"] < 4 else len(CMU_PARENTS)
            assert item["motion"].shape == (64, num_joints + 1, 4)

        spec = DomainSpec.from_dataset(train)
        assert spec.num_banks == 6
        tall = torch.stack([motion.offsets for motion in Source("amass_tall").load().motions])
        assert torch.equal(spec.skeletons[0].offsets[2:], tall)
        # The holdout is normalized with the training windows' statistics.
        assert all(h.mean is t.mean and h.std is t.std for t, h in zip(train.skeletons, holdout.skeletons))

    def test_the_root_rows_share_one_set_of_statistics_across_every_bank(self, monkeypatch):
        monkeypatch.setattr("motion_retargeting.methods.dmp.data.build_adapter", Source)
        train, holdout = build_dmp_splits({"sources": ["amass", "cmu", "amass_tall"], "params": {"holdout_percent": 34}})

        # Every bank of every topology: the same global rotation statistics, and the same global position
        # statistics in skeleton heights.
        rotation_mean, rotation_std, position_mean, position_std = [], [], [], []
        for skeleton in train.skeletons:
            height = skeleton_height(skeleton.offsets, skeleton.parents.tolist())[:, None]
            rotation_mean.append(skeleton.mean[:, -2])
            rotation_std.append(skeleton.std[:, -2])
            position_mean.append(skeleton.mean[:, -1] / height)
            position_std.append(skeleton.std[:, -1, :3] / height)
            assert torch.equal(skeleton.std[:, -1, 3], torch.ones(skeleton.num_banks))
        for rows in (rotation_mean, rotation_std, position_mean, position_std):
            rows = torch.cat(rows)
            assert torch.allclose(rows, rows[:1].expand_as(rows), atol=1e-6)

        # They are fit on every training window and frame of the domain; the edge rows stay per bank.
        windows = [s.motion for s in train.skeletons]
        rotations = torch.cat([w[:, :, -2].reshape(-1, 4) for w in windows])
        assert torch.allclose(rotation_mean[0][0], rotations.mean(0), atol=1e-6)
        assert torch.allclose(rotation_std[0][0], rotations.std(0), atol=1e-6)
        for skeleton in train.skeletons:
            mean, std = fit_statistics(skeleton.motion, skeleton.bank_ids, skeleton.num_banks)
            assert torch.equal(skeleton.mean[:, :-2], mean[:, :-2]) and torch.equal(skeleton.std[:, :-2], std[:, :-2])
        assert all(h.mean is t.mean and h.std is t.std for t, h in zip(train.skeletons, holdout.skeletons))

    def test_a_retargets_denormalized_root_is_the_reconstructions(self, monkeypatch):
        """ The decoder's root rows are the same for every target bank, so are the denormalized ones. """
        monkeypatch.setattr("motion_retargeting.methods.dmp.data.build_adapter", Source)
        train, _ = build_dmp_splits({"sources": ["amass", "cmu", "amass_tall"], "params": {"holdout_percent": 34}})
        spec = DomainSpec.from_dataset(train)
        roots = torch.randn(64, 2, 4)  # One decoder output of the two root rows.

        def denormalize(bank_id):
            (skeleton,), (bank,) = spec.locate(torch.tensor([bank_id]))
            skeleton = spec.skeletons[int(skeleton)]
            height = skeleton_height(skeleton.offsets[bank:bank + 1], skeleton.parents.tolist())[0]
            rows = roots * skeleton.std[bank, -2:] + skeleton.mean[bank, -2:]
            return rows[:, 0], rows[:, 1, :3] / height

        rotation, position = denormalize(0)  # The reconstruction, on its own bank.
        for target in range(1, spec.num_banks):  # Its retargets, other banks of both topologies.
            other_rotation, other_position = denormalize(target)
            assert torch.allclose(other_rotation, rotation, atol=1e-6)
            assert torch.allclose(other_position, position, atol=1e-5)

    def test_a_retarget_keeps_the_heading_of_banks_with_different_root_statistics(self, monkeypatch):
        """
        The diagnosis's counterfactual on synthetic data: two banks whose subjects face and stand differently.
        Decoding a window's root rows onto the other bank keeps its heading and its position over height; with the
        per-bank statistics the root rows had before, it took the other bank's heading.
        """
        def bank_clips(scale, heading, place, seed):
            generator = torch.Generator().manual_seed(seed)
            clips = []
            for _ in range(2):
                yaw = heading + 0.3 * torch.randn(130, generator=generator)
                rotations = F.normalize(torch.randn(130, len(AMASS_PARENTS), 4, generator=generator), dim=-1)
                rotations[:, 0] = torch.stack([torch.cos(yaw / 2), 0 * yaw, torch.sin(yaw / 2), 0 * yaw], dim=-1)
                offsets = scale * 0.1 * torch.ones(len(AMASS_PARENTS), 3)
                offsets[0] = 0.0
                root = torch.tensor(place) + 0.2 * torch.randn(130, 3, generator=generator)
                clips.append(MotionData(offsets=offsets, joint_rotations=rotations, fps=30.0, root_position=root))
            return clips

        collection = MotionCollection(
            topology=SkeletonTopology(parents=torch.tensor(AMASS_PARENTS)),
            motions=bank_clips(1.0, 0.0, [2.0, 0.9, 0.0], seed=0) + bank_clips(1.2, math.pi / 2, [-1.0, 1.1, 3.0], seed=1),
        )
        monkeypatch.setitem(Source.COLLECTIONS, "facing", lambda: collection)
        monkeypatch.setattr("motion_retargeting.methods.dmp.data.build_adapter", Source)
        train, _ = build_dmp_splits({"sources": ["facing"], "params": {"holdout_percent": 0}})
        skeleton = train.skeletons[0]
        heights = skeleton_height(skeleton.offsets, skeleton.parents.tolist())

        def heading(rotation):
            forward = quat_apply(F.normalize(rotation, dim=-1), torch.tensor([1.0, 0.0, 0.0]).expand(*rotation.shape[:-1], 3))
            return torch.atan2(-forward[..., 2], forward[..., 0])

        def angle(a, b):
            return torch.remainder(a - b + math.pi, 2 * math.pi) - math.pi

        window = skeleton.motion[skeleton.bank_ids == 0][0]  # Bank 0's subject, facing +X.
        normalized = (window - skeleton.mean[0]) / skeleton.std[0]
        retargeted = normalized * skeleton.std[1] + skeleton.mean[1]  # The same root rows, onto bank 1.
        assert angle(heading(retargeted[:, -2]), heading(window[:, -2])).abs().max() < 1e-4
        assert torch.allclose(retargeted[:, -1, :3] / heights[1], window[:, -1, :3] / heights[0], atol=1e-5)

        # With per-bank statistics on the root rows, the retarget faces like bank 1's subject instead.
        mean, std = fit_statistics(skeleton.motion, skeleton.bank_ids, skeleton.num_banks)
        before = ((window - mean[0]) / std[0]) * std[1] + mean[1]
        assert angle(heading(before[:, -2]), heading(window[:, -2])).abs().mean() > math.pi / 4

    def test_every_batch_is_of_one_topology_and_every_window_in_one_batch(self, monkeypatch):
        monkeypatch.setattr("motion_retargeting.methods.dmp.data.build_adapter", Source)
        train, _ = build_dmp_splits({"sources": ["amass", "cmu"], "params": {"holdout_percent": 0}})

        for shuffle in (True, False):
            sampler = SkeletonBatchSampler(train, batch_size=4, shuffle=shuffle)
            batches = list(sampler)
            assert len(batches) == len(sampler) == 3 + 3
            assert sorted(index for batch in batches for index in batch) == list(range(len(train)))
            for batch in batches:
                assert len({train[index]["motion"].shape for index in batch}) == 1

    BALANCED = {
        # 3 clips of 8 windows over 2 banks: 18 training windows at a 25 % holdout.
        "big": lambda: collection_for(AMASS_PARENTS, frames=300),
        # 1 clip each, 6 training windows; "other" shares big's topology.
        "small": lambda: collection_for(CMU_PARENTS, scales=(1.0,), frames=300),
        "other": lambda: collection_for(AMASS_PARENTS, scales=(2.0,), frames=300),
    }

    def balanced_splits(self, monkeypatch, balance, reverse_probability=0.0):
        class Balanced:
            def __init__(self, name):
                self.collection = TestData.BALANCED[name]()

            def load(self):
                return self.collection

        monkeypatch.setattr("motion_retargeting.methods.dmp.data.build_adapter", Balanced)
        # Unreversed by default: these tests read exact windows.
        params = {"holdout_percent": 25, "balance_sources": balance, "reverse_probability": reverse_probability}
        return build_dmp_splits({"sources": ["big", "small", "other"], "params": params})

    def test_balanced_sources_each_draw_as_many_windows_as_the_largest(self, monkeypatch):
        torch.manual_seed(0)
        train, _ = self.balanced_splits(monkeypatch, balance=True)

        assert type(train) is BalancedDMPDataset
        assert train.training_windows == {"big": 18, "small": 6, "other": 6}
        assert train.samples_per_source == 18 and len(train) == 3 * 18
        for epoch in range(2):
            SkeletonBatchSampler(train, batch_size=4).__iter__()  # Every epoch draws afresh.
            drawn = [
                skeleton.clips.sources[clips].tolist() for skeleton, (clips, _) in zip(train.skeletons, train.drawn)
            ]
            assert sorted(sum(drawn, [])) == [0] * 18 + [1] * 18 + [2] * 18

    def test_balanced_windows_start_at_random_frames_of_the_training_frames_only(self, monkeypatch):
        torch.manual_seed(0)
        train, holdout = self.balanced_splits(monkeypatch, balance=True)
        starts = []

        for skeleton, (clips, frames), held in zip(train.skeletons, train.drawn, holdout.skeletons):
            info = skeleton.clips
            for clip, start in zip(clips.tolist(), frames.tolist()):
                # Within the clip's frames before its first held-out window, which no window reaches.
                assert 0 <= start and start + 64 <= info.ends[clip]
                held_starts = held.clips.window_starts[held.clips.window_clips == clip]
                assert all(start + 64 <= first for first in held_starts.tolist())
                starts.append(start)

        # A clip's training frames end where its first held-out window starts: big's second clip after 4 of its
        # bank's 16 windows, the single-clip banks after 6 of their 8; big's first clip trains whole.
        assert [skeleton.clips.ends.tolist() for skeleton in train.skeletons] == [[300, 128, 192, 192], [192]]

        # Not the stride grid: the starts fall anywhere.
        assert any(start % 32 for start in starts)

        # A drawn window is its clip's rows there, normalized with the bank's fixed-window statistics.
        skeleton, (clips, frames) = train.skeletons[0], train.drawn[0]
        bank = skeleton.clips.banks[clips[0]]
        rows = skeleton.clips.rows[clips[0]][frames[0]:frames[0] + 64]
        assert torch.equal(train[0]["motion"], (rows - skeleton.mean[bank]) / skeleton.std[bank])
        assert train[0]["bank_id"] == bank

    def test_balanced_draws_follow_the_seed_and_change_every_epoch(self, monkeypatch):
        draws = []
        for _ in range(2):
            torch.manual_seed(3)
            train, _ = self.balanced_splits(monkeypatch, balance=True)
            first = [frames.clone() for _, frames in train.drawn]
            list(SkeletonBatchSampler(train, batch_size=4))
            draws.append((first, [frames.clone() for _, frames in train.drawn]))

        (first, second), (again, again_second) = draws
        assert all(torch.equal(a, b) for a, b in zip(first, again))
        assert all(torch.equal(a, b) for a, b in zip(second, again_second))
        assert not all(torch.equal(a, b) for a, b in zip(first, second))

    def test_balancing_leaves_the_holdout_and_statistics_and_its_absence_changes_nothing(self, monkeypatch):
        torch.manual_seed(0)
        on_train, on_holdout = self.balanced_splits(monkeypatch, balance=True)
        off_train, off_holdout = self.balanced_splits(monkeypatch, balance=False)

        assert type(off_train) is DMPDataset and type(off_holdout) is DMPDataset and type(on_holdout) is DMPDataset
        for on, off in zip(on_holdout.skeletons + on_train.skeletons, off_holdout.skeletons + off_train.skeletons):
            for name in ("motion", "bank_ids", "offsets", "mean", "std"):
                assert torch.equal(getattr(on, name), getattr(off, name)), name
        assert [len(dataset) for dataset in (on_holdout, off_holdout)] == [len(off_holdout)] * 2

        # Without the flag: the fixed training windows, every one once per epoch, and no rows kept.
        assert len(off_train) == 18 + 6 + 6 and len(SkeletonBatchSampler(off_train, batch_size=4)) == 6 + 2
        assert all(skeleton.clips.rows is None for skeleton in off_train.skeletons)
        assert torch.equal(off_train[0]["motion"], off_train.skeletons[0][0]["motion"])

    @pytest.mark.parametrize("balance", [False, True])
    def test_about_half_of_the_training_fetches_are_reversed_and_validation_never(self, monkeypatch, balance):
        torch.manual_seed(0)
        train, holdout = self.balanced_splits(monkeypatch, balance, reverse_probability=0.5)
        reference, _ = self.balanced_splits(monkeypatch, balance)
        assert train.reverse_probability == 0.5 and holdout.reverse_probability == 0.0
        if balance:  # The same drawn windows, unreversed.
            reference.drawn = train.drawn

        reversed_count, fetches = 0, 2000
        for draw in range(fetches):
            index = draw % len(train)
            motion, plain = train[index]["motion"], reference[index]["motion"]
            if torch.equal(motion, plain.flip(0)) and not torch.equal(motion, plain):
                reversed_count += 1
            else:
                assert torch.equal(motion, plain)
        assert 0.45 < reversed_count / fetches < 0.55

        # Validation windows are never reversed, and the statistics do not change.
        for index in range(len(holdout)):
            assert torch.equal(holdout[index]["motion"], unaugmented(holdout, index))
        for ours, theirs in zip(train.skeletons, reference.skeletons):
            assert torch.equal(ours.mean, theirs.mean) and torch.equal(ours.std, theirs.std)

    def test_probability_zero_is_as_before(self, monkeypatch):
        torch.manual_seed(0)
        train, _ = self.balanced_splits(monkeypatch, False, reverse_probability=0.0)
        state = torch.get_rng_state()
        for index in range(len(train)):
            assert torch.equal(train[index]["motion"], unaugmented(train, index))
        # No random draw is spent either.
        assert torch.equal(torch.get_rng_state(), state)

    @pytest.mark.parametrize("parents", [AMASS_PARENTS, CMU_PARENTS])
    def test_a_reversed_window_is_the_time_reversed_motion(self, parents):
        """ Its forward kinematics are those of the original window, time-reversed. """
        motion = clip(len(parents), seed=3, frames=16)
        rows = to_rows(motion.joint_rotations, motion.root_position)[None]
        offsets = motion.offsets[None]
        forward = world_positions(rows, offsets, torch.tensor(parents))
        backward = world_positions(rows.flip(1), offsets, torch.tensor(parents))
        assert torch.equal(backward, forward.flip(1))

    @pytest.mark.parametrize("parents", [AMASS_PARENTS, CMU_PARENTS])
    def test_world_positions_are_the_joint_forward_kinematics_of_the_rows(self, parents):
        motions = [clip(len(parents), scale, seed, frames=8) for seed, scale in enumerate((1.0, 1.5))]
        rows = torch.stack([to_rows(motion.joint_rotations, motion.root_position) for motion in motions])
        offsets = torch.stack([motion.offsets for motion in motions])

        positions = world_positions(rows, offsets, torch.tensor(parents))
        assert positions.shape == (2, 8, len(parents), 3)

        for index, motion in enumerate(motions):
            joint_fk = ForwardKinematics(torch.tensor(parents), motion.offsets.expand(8, -1, -1))
            expected, _ = joint_fk(motion.joint_rotations, motion.root_position)
            assert torch.allclose(positions[index], expected, atol=1e-6)


class TestConfig:
    def test_yaml_matches_the_defaults(self):
        cfg = yaml.safe_load(DMP_CONFIG.read_text())
        params = cfg["method"]["params"]

        assert cfg["method"]["name"] == "dmp"
        assert DMPModelConfig.from_dict(cfg["method"]["model"]) == DMPModelConfig()
        assert DMPConfig(**{**params, "betas": tuple(params["betas"])}) == DMPConfig()

    def test_the_dataset_is_one_block_of_every_source(self):
        dataset = yaml.safe_load(DMP_CONFIG.read_text())["dataset"]

        assert set(dataset) == {"sources", "params"}
        assert dataset["sources"] == ["amass", "cmu", "bandai", "lafan1"]
        assert DMPDataConfig(**dataset["params"]) == DMPDataConfig()

    def test_offset_channels_are_the_offset_encoders_channels_at_each_blocks_stage(self):
        cfg = DMPModelConfig()
        raw, pooled = cfg.offset_encoder.block1.in_channels, cfg.offset_encoder.block1.out_channels

        assert (cfg.motion_encoder.block1.offset_channels, cfg.motion_encoder.block2.offset_channels) == (raw, pooled)
        assert (cfg.motion_decoder.block1.offset_channels, cfg.motion_decoder.block2.offset_channels) == (pooled, raw)
        # The decoder ends on the 4 channels of a row.
        assert cfg.motion_decoder.block2.out_channels == cfg.motion_encoder.block1.in_channels == 4


class TestModel:
    def test_every_skeleton_shares_one_of_each_network(self):
        model = make_method().model

        assert type(model) is DMPModel
        assert tuple(name for name, _ in model.named_children()) == NETWORKS
        assert not any(isinstance(module, (nn.ModuleDict, nn.ModuleList)) for module in model.modules())

    def test_the_networks_do_not_grow_with_the_skeletons(self):
        one = make_method(make_spec(AMASS_PARENTS)).model
        two = make_method().model

        shapes = lambda model: [parameter.shape for parameter in model.generator_parameters()]
        assert shapes(one) == shapes(two)
        # Only the discriminator's input is as wide as the largest skeleton, and nothing is per skeleton.
        assert (one.discriminator.max_joints, two.discriminator.max_joints) == (22, 24)
        # The only embeddings are the aggregations' role embeddings, one row per role.
        assert all(module.num_embeddings == 3 for module in two.modules() if isinstance(module, nn.Embedding))

    @pytest.mark.parametrize("skeleton", [0, 1])
    def test_every_sample_is_retargeted_onto_a_bank_of_the_domain(self, skeleton):
        torch.manual_seed(0)
        method = make_method()
        spec = method.domain_spec
        state = method.forward_state(make_batch(spec, skeleton, batch_size=64))

        assert state.source.skeleton == skeleton
        assert state.source.latent.shape == (64, 64, 8, WINDOW // 4)
        # The routes split the batch by target topology, and their target banks are all of the domain's.
        assert sorted(torch.cat([route.samples for route in state.routes]).tolist()) == list(range(64))
        assert {(route.skeleton, bank) for route in state.routes for bank in route.target_ids.tolist()} == {
            (0, 0), (0, 1), (1, 0), (1, 1),
        }
        for route in state.routes:
            assert route.fake.shape == (len(route.samples), WINDOW, spec.skeletons[route.skeleton].num_joints + 1, 4)
            assert route.fake_latent.shape == state.source.latent[route.samples].shape

    def test_a_retarget_is_posed_on_its_target_bank(self):
        torch.manual_seed(0)
        method = make_method()
        state = method.forward_state(make_batch(method.domain_spec, batch_size=16))

        for route in state.routes:
            # Bone lengths of the fake are the offsets of the bank drawn for each sample.
            spec = method.domain_spec.skeletons[route.skeleton]
            positions = route.fake_positions
            lengths = torch.linalg.vector_norm(positions[:, :, 1:] - positions[:, :, spec.parents[1:]], dim=-1)
            expected = torch.linalg.vector_norm(spec.offsets[route.target_ids][:, 1:], dim=-1)

            assert torch.allclose(lengths, expected[:, None].expand_as(lengths), atol=1e-5)

    def test_skeletons_on_different_primitive_graphs_are_rejected(self):
        # A tail leaving the root: a seventh chain.
        tailed = AMASS_PARENTS + [0, 22]

        with pytest.raises(ValueError, match="same primitive graph"):
            make_method(make_spec(tailed, CMU_PARENTS))

    def test_a_batch_of_several_topologies_is_rejected(self):
        method = make_method()
        batch = make_batch(method.domain_spec)
        batch["bank_id"][0] = 3  # One of CMU's banks, among AMASS's

        with pytest.raises(ValueError, match="one skeleton topology"):
            method.forward_state(batch)


class TestTraining:
    @pytest.mark.parametrize("skeleton", [0, 1])
    def test_train_step_updates_every_network(self, skeleton):
        torch.manual_seed(0)
        method = make_method()
        method.train()

        before = {name: parameter.clone() for name, parameter in method.model.named_parameters()}
        metrics = method.train_step(make_batch(method.domain_spec, skeleton))

        assert set(metrics) == {*GENERATOR_TERMS, "discriminator/loss", "total/generator", "total/discriminator"}
        assert all(isinstance(value, float) and value == value for value in metrics.values())

        changed = {name for name, parameter in method.model.named_parameters() if not torch.equal(parameter, before[name])}
        for network in NETWORKS:
            assert any(name.startswith(f"{network}.") for name in changed)
        assert all(parameter.requires_grad for parameter in method.model.parameters())

    def test_one_discriminator_judges_every_retarget(self):
        torch.manual_seed(0)
        method = make_method()
        state = method.forward_state(make_batch(method.domain_spec, batch_size=16))
        discriminator = method.model.discriminator
        assert len(state.routes) == 2

        judged = []
        discriminator.register_forward_pre_hook(lambda module, args: judged.append((len(args), args[0].shape[2])))

        generator = method.compute_generator_losses(state)
        # One call per route, in route order, on the positions alone.
        assert judged == [(1, 22), (1, 24)]

        fakes = [discriminator(route.fake_positions) for route in state.routes]
        scores = torch.cat(fakes)
        assert scores.shape == (16, WINDOW - 14)
        assert torch.isclose(generator["generator/adversarial"], F.mse_loss(scores, torch.ones_like(scores)))

        # The batch's real motion against every retarget of it.
        real = discriminator(state.source.positions)
        expected = 0.5 * (F.mse_loss(real, torch.ones_like(real)) + F.mse_loss(scores, torch.zeros_like(scores)))
        assert torch.isclose(method.compute_discriminator_losses(state)["discriminator/loss"], expected)

    def test_the_discriminator_reads_its_fakes_through_the_replay_buffer(self):
        torch.manual_seed(0)
        method = make_method()
        assert method.replay_buffer.pool_size == DMPConfig().replay_buffer_size == 50
        state = method.forward_state(make_batch(method.domain_spec, batch_size=16))
        discriminator = method.model.discriminator
        adversarial = method.compute_generator_losses(state)["generator/adversarial"]

        queried = []
        replayed = torch.randn(16, WINDOW, discriminator.max_joints, 3)
        method.replay_buffer.query = lambda fakes: queried.append(fakes) or replayed

        loss = method.compute_discriminator_losses(state)["discriminator/loss"]

        # Every retarget, detached and padded to the discriminator's width, in route order.
        fakes, = queried
        assert not fakes.requires_grad and fakes.shape == (16, WINDOW, discriminator.max_joints, 3)
        expected = torch.cat([
            F.pad(route.fake_positions, (0, 0, 0, discriminator.max_joints - route.fake_positions.shape[2]))
            for route in state.routes
        ])
        assert torch.equal(fakes, expected)

        # The loss is on what the buffer returned.
        real, fake = discriminator(state.source.positions), discriminator(replayed)
        assert torch.isclose(loss, 0.5 * (F.mse_loss(real, torch.ones_like(real)) + F.mse_loss(fake, torch.zeros_like(fake))))
        # The generator's adversarial term still reads the current fakes.
        assert torch.equal(method.compute_generator_losses(state)["generator/adversarial"], adversarial)

    def test_the_replay_buffer_pools_fakes_of_every_skeleton(self):
        torch.manual_seed(0)
        method = make_method()
        for skeleton in (0, 1, 0):
            method.train_step(make_batch(method.domain_spec, skeleton))

        buffer = method.replay_buffer
        assert buffer.num_items == len(buffer.items) == 3 * BATCH_SIZE
        assert all(item.shape == (1, WINDOW, len(CMU_PARENTS), 3) for item in buffer.items)

    def test_a_replay_buffer_of_size_zero_passes_the_fakes_through(self):
        torch.manual_seed(0)
        method = make_method(replay_buffer_size=0)
        state = method.forward_state(make_batch(method.domain_spec, batch_size=16))
        discriminator = method.model.discriminator

        fakes = torch.randn(4, WINDOW, discriminator.max_joints, 3)
        assert method.replay_buffer.query(fakes) is fakes

        real, fake = discriminator(state.source.positions), method.route_scores(state)
        expected = 0.5 * (F.mse_loss(real, torch.ones_like(real)) + F.mse_loss(fake, torch.zeros_like(fake)))
        assert torch.isclose(method.compute_discriminator_losses(state)["discriminator/loss"], expected)

        method.train_step(make_batch(method.domain_spec))
        assert method.replay_buffer.items == []

    def test_generator_terms(self):
        torch.manual_seed(0)
        method = make_method(reconstruction_lambda=2.0, position_lambda=3.0, latent_consistency_lambda=5.0)
        state = method.forward_state(make_batch(method.domain_spec, batch_size=16))
        losses = method.compute_generator_losses(state)

        source = state.source
        assert torch.isclose(losses["generator/reconstruction"], 2.0 * F.mse_loss(source.reconstruction, source.motion))
        assert torch.isclose(losses["generator/position"], 3.0 * F.mse_loss(source.reconstruction_positions, source.positions))
        # Every sample's retarget against its own latent.
        fake = torch.cat([route.fake_latent for route in state.routes])
        own = torch.cat([source.latent[route.samples] for route in state.routes])
        assert torch.isclose(losses["generator/latent_consistency"], 5.0 * F.l1_loss(fake, own))

    def test_positions_are_the_plain_world_positions(self):
        torch.manual_seed(0)
        method = make_method()
        state = method.forward_state(make_batch(method.domain_spec, batch_size=16))

        source = state.source
        assert torch.equal(source.positions, method.world_positions(0, source.motion, source.bank_ids))
        assert torch.equal(source.reconstruction_positions, method.world_positions(0, source.reconstruction, source.bank_ids))
        for route in state.routes:
            assert torch.equal(route.fake_positions, method.world_positions(route.skeleton, route.fake, route.target_ids))

    def test_end_effector_term(self):
        torch.manual_seed(0)
        method = make_method(end_effector_lambda=7.0)
        batch = make_batch(method.domain_spec, batch_size=16)
        state = method.forward_state(batch)
        losses = method.compute_generator_losses(state)

        # The leaves in chain order: on both skeletons the feet, the head and the hands.
        ends = [[10, 11, 15, 20, 21], [4, 8, 15, 19, 23]]
        assert method.end_effectors == ends

        def velocity(skeleton, motion, bank_ids):
            """ World end-effector displacement per frame, over the longest bone path from the root to one. """
            spec = method.domain_spec.skeletons[skeleton]
            lengths = torch.linalg.vector_norm(spec.offsets[bank_ids], dim=-1)
            paths = []
            for joint in ends[skeleton]:
                path = []
                while joint != 0:
                    path.append(joint)
                    joint = spec.parents[joint].item()
                paths.append(lengths[:, path].sum(dim=1))
            height = torch.stack(paths).amax(dim=0)

            world = method.world_positions(skeleton, motion, bank_ids)[:, :, ends[skeleton]]
            return (world[:, 1:] - world[:, :-1]) / height[:, None, None, None]

        source = state.source
        own = velocity(0, source.motion, source.bank_ids)
        expected = 7.0 * F.mse_loss(
            torch.cat([velocity(route.skeleton, route.fake, route.target_ids) for route in state.routes]),
            torch.cat([own[route.samples] for route in state.routes]),
        )
        assert expected > 0
        assert torch.isclose(losses["generator/end_effector"], expected, rtol=1e-4)

        # Identical motions: every retarget its source's own motion on its source's own bank.
        same = make_method(make_spec(AMASS_PARENTS), end_effector_lambda=7.0)
        state = same.forward_state(make_batch(same.domain_spec))
        for route in state.routes:
            route.target_ids, route.fake_positions = state.source.bank_ids[route.samples], state.source.positions[route.samples]
        assert same.compute_generator_losses(state)["generator/end_effector"] == 0

        # The term is in the objective the generator steps on.
        metrics = method.train_step(batch)
        terms = generator_terms(metrics)
        assert "generator/end_effector" in terms
        assert metrics["total/generator"] == pytest.approx(sum(terms.values()), rel=1e-4)

    def test_root_position_term(self):
        torch.manual_seed(0)
        method = make_method(root_position_lambda=3.0)
        batch = make_batch(method.domain_spec, skeleton=1)
        state = method.forward_state(batch)
        source, spec = state.source, method.domain_spec.skeletons[1]

        def root(motion):
            """ The global position row, denormalized, over the skeleton height of each sample's bank. """
            mean, std = spec.mean[source.bank_ids][:, None, -1, :3], spec.std[source.bank_ids][:, None, -1, :3]
            return (motion[:, :, -1, :3] * std + mean) / method.heights[1][source.bank_ids][:, None, None]

        expected = 3.0 * F.mse_loss(root(source.reconstruction), root(source.motion))
        assert expected > 0
        assert torch.isclose(method.compute_generator_losses(state)["generator/root_position"], expected, rtol=1e-4)

        # The reconstruction equal to the input.
        source.reconstruction, source.reconstruction_positions = source.motion, source.positions
        assert method.compute_generator_losses(state)["generator/root_position"] == 0

        # The term is in the objective the generator steps on.
        metrics = method.train_step(batch)
        terms = generator_terms(metrics)
        assert "generator/root_position" in terms
        assert metrics["total/generator"] == pytest.approx(sum(terms.values()), rel=1e-4)

    def test_a_non_finite_update_is_skipped_with_a_warning(self):
        torch.manual_seed(0)
        method = make_method()
        method.train_step(make_batch(method.domain_spec))  # Leaves its gradients behind.

        batch = make_batch(method.domain_spec)
        batch["motion"][0, 0, 0, 0] = float("nan")

        before = {name: parameter.clone() for name, parameter in method.model.named_parameters()}
        with pytest.warns(UserWarning, match="Non-finite loss terms") as caught:
            method.train_step(batch)

        # One warning per skipped update, naming its terms.
        generator, discriminator = [str(w.message) for w in caught if "Non-finite loss terms" in str(w.message)]
        assert "total/generator step skipped" in generator and "'generator/reconstruction'" in generator
        assert "total/discriminator step skipped" in discriminator and "'discriminator/loss'" in discriminator

        for name, parameter in method.model.named_parameters():
            assert torch.equal(parameter, before[name])
            assert parameter.grad is None or not parameter.grad.any()

        # Training continues with the next batch.
        metrics = method.train_step(make_batch(method.domain_spec))
        assert all(value == value for value in metrics.values())
        changed = {name for name, parameter in method.model.named_parameters() if not torch.equal(parameter, before[name])}
        for network in NETWORKS:
            assert any(name.startswith(f"{network}.") for name in changed)

    @pytest.mark.parametrize("parents", [(AMASS_PARENTS,), (AMASS_PARENTS, CMU_PARENTS)], ids=["one", "two"])
    def test_any_number_of_topologies_trains_on_the_same_model(self, parents):
        torch.manual_seed(0)
        method = make_method(make_spec(*parents))

        for skeleton in range(len(parents)):
            metrics = method.train_step(make_batch(method.domain_spec, skeleton))
            assert set(generator_terms(metrics)) == set(GENERATOR_TERMS)

    def test_every_logged_key_is_under_one_group(self, tmp_path):
        torch.manual_seed(0)
        method = make_method()
        batches = [make_batch(method.domain_spec, skeleton) for skeleton in (0, 1)]
        trainer = Trainer(
            method, batches, batches, TrainerConfig(log_dir=str(tmp_path), use_tensorboard=False, verbose=False, device="cpu"),
        )

        trainer.train_epoch()
        validation = trainer.validate_epoch()
        trainer.logger.write(validation, trainer.global_step)

        keys = set(trainer.logger.history)
        assert keys == {*GENERATOR_TERMS, "discriminator/loss", "total/generator", "total/discriminator", *validation}
        for key in keys:
            group, name = key.split("/")  # Exactly one "/"
            assert group in METRIC_GROUPS and name, key
        assert {key.split("/")[0] for key in validation} == {"val"}

    def test_validation_step_leaves_parameters_alone(self):
        torch.manual_seed(0)
        method = make_method()
        method.eval()

        before = {name: parameter.clone() for name, parameter in method.model.named_parameters()}
        metrics = method.validation_step(make_batch(method.domain_spec, skeleton=1))

        assert set(metrics) == {
            "val/reconstruction_mse", "val/reconstruction_position_m", "val/latent_l1", "val/realism",
        }
        assert all(isinstance(value, float) for value in metrics.values())
        for name, parameter in method.model.named_parameters():
            assert torch.equal(parameter, before[name])

    def test_visualize_writes_one_animation_per_pair_of_different_sources(self, tmp_path, monkeypatch):
        torch.manual_seed(0)
        # amass and tall share AMASS's topology, one bank each; cmu has CMU's two.
        spec = replace(make_spec(), sources=("amass", "cmu", "tall"), bank_sources=torch.tensor([0, 2, 1, 1]))
        method = make_method(spec)
        method.eval()

        drawn = {}
        monkeypatch.setattr(
            "motion_retargeting.methods.dmp.method.visualize_motion",
            lambda positions, parent_indices, fps, save_path: drawn.update({save_path.name: (positions, parent_indices)}),
        )
        samples = [
            {"motion": torch.randn(1, 16, 23, 4), "bank_id": torch.tensor([0]), "source": torch.tensor([0])},
            {"motion": torch.randn(1, 16, 25, 4), "bank_id": torch.tensor([3]), "source": torch.tensor([1])},
            {"motion": torch.randn(1, 16, 23, 4), "bank_id": torch.tensor([1]), "source": torch.tensor([2])},
        ]
        method.visualize(samples, tmp_path)

        assert sorted(drawn) == sorted(
            f"{source}_to_{destination}.gif" for source in spec.sources for destination in spec.sources if source != destination
        )
        joints = {"amass": AMASS_PARENTS, "tall": AMASS_PARENTS, "cmu": CMU_PARENTS}
        for name, (positions, parents) in drawn.items():
            source, destination = name[:-len(".gif")].split("_to_")
            # The source's skeleton on the left, the destination's on the right, half a metre beyond it along X.
            left, right = len(joints[source]), len(joints[destination])
            assert parents[:left] == joints[source] and len(parents) == positions.shape[1] == left + right
            assert parents[left:] == [parent + left if parent >= 0 else -1 for parent in joints[destination]]
            assert positions[:, left:, 0].min() >= positions[:, :left, 0].max() + 0.5 - 1e-4

        # Onto a bank of the destination source: tall's only bank, AMASS's bank 1.
        positions, _ = drawn["cmu_to_tall.gif"]
        right = positions[:, 24:]
        parents = torch.tensor(AMASS_PARENTS[1:])
        lengths = torch.linalg.vector_norm(right[:, 1:] - right[:, parents], dim=-1)
        expected = torch.linalg.vector_norm(spec.skeletons[0].offsets[1, 1:], dim=-1)
        assert torch.allclose(lengths, expected.expand_as(lengths), atol=1e-4)

        # A source without a sample has no routes from it; one to it is still drawn.
        drawn.clear()
        method.visualize(samples[1:], tmp_path)
        assert sorted(drawn) == ["cmu_to_amass.gif", "cmu_to_tall.gif", "tall_to_amass.gif", "tall_to_cmu.gif"]


class TestCheckpoints:
    def test_state_round_trips(self):
        torch.manual_seed(0)
        method = make_method()
        method.train_step(make_batch(method.domain_spec))

        torch.manual_seed(1)
        restored = make_method(method.domain_spec)
        restored.load_state_dict(method.state_dict())

        for name, value in method.model.state_dict().items():
            assert torch.equal(value, restored.model.state_dict()[name])

    def test_a_checkpoint_of_another_setup_is_refused(self):
        method = make_method()
        state = method.state_dict()
        amass, cmu = method.domain_spec.skeletons

        # The same topologies in another order would renumber the banks.
        with pytest.raises(ValueError, match="DMP setup: its skeleton topologies differ"):
            make_method(DomainSpec(skeletons=(cmu, amass))).load_state_dict(state)

        other_banks = SkeletonSpec(parents=amass.parents, offsets=amass.offsets + 0.01, mean=amass.mean, std=amass.std)
        with pytest.raises(ValueError, match="DMP setup: its skeleton banks differ"):
            make_method(DomainSpec(skeletons=(other_banks, cmu))).load_state_dict(state)

        other_stats = SkeletonSpec(parents=cmu.parents, offsets=cmu.offsets, mean=cmu.mean, std=cmu.std * 2.0)
        with pytest.raises(ValueError, match="DMP setup: its normalization statistics differ"):
            make_method(DomainSpec(skeletons=(amass, other_stats))).load_state_dict(state)

    def test_a_checkpoint_of_the_per_group_domains_is_refused(self):
        method = make_method()
        state = method.state_dict()

        # What DMP saved while each dataset group was a domain of its own.
        old = {**state, "metadata": {"method": "dmp", "domains": [["first", AMASS_PARENTS], ["second", CMU_PARENTS]]}}
        with pytest.raises(ValueError, match="DMP setup: it was saved with separate dataset groups"):
            method.load_state_dict(old)

        with pytest.raises(ValueError, match="DMP setup: it is not a DMP checkpoint"):
            method.load_state_dict({"model": method.model.state_dict()})

    def test_a_checkpoint_of_the_neighbor_averaging_architecture_is_refused(self):
        method = make_method()
        state = method.state_dict()

        # What DMP saved before MLP message passing: the same metadata, with no architecture.
        metadata = {name: value for name, value in state["metadata"].items() if name != "architecture"}
        with pytest.raises(ValueError, match="DMP setup: it was saved with an earlier network architecture"):
            method.load_state_dict({**state, "metadata": metadata})


class TestRegistration:
    def run_train_script(self, tmp_path, monkeypatch, edit=lambda cfg: None):
        """ The train script on `DMP_CONFIG`, as edited, run up to its training loop: the Trainer it built. """
        cfg = yaml.safe_load(DMP_CONFIG.read_text())
        cfg["device"] = "cpu"
        cfg["trainer"].update(batch_size=2, log_dir=str(tmp_path / "logs"), use_tensorboard=False, verbose=False)
        edit(cfg)
        config = tmp_path / "config.yaml"
        config.write_text(yaml.safe_dump(cfg))

        built = []
        monkeypatch.setattr(Trainer, "train", lambda self: built.append(self))
        monkeypatch.setattr("motion_retargeting.methods.dmp.data.build_adapter", Source)
        monkeypatch.setattr(sys, "argv", ["train.py", "--config", str(config)])
        runpy.run_path(str(TRAIN_SCRIPT), run_name="__main__")

        trainer, = built
        return trainer

    def test_train_script_builds_the_method_from_its_config(self, tmp_path, monkeypatch):
        trainer = self.run_train_script(tmp_path, monkeypatch)
        method = trainer.method

        assert type(method) is DMPMethod and type(method.model) is DMPModel
        assert method.model_cfg == DMPModelConfig()
        assert isinstance(method.cfg, DMPConfig) and method.cfg.position_lambda == 100.0
        # One domain of every source's banks, all four skeletons on one primitive graph.
        assert [skeleton.parents.tolist() for skeleton in method.domain_spec.skeletons] == [
            AMASS_PARENTS, CMU_PARENTS, BANDAI_PARENTS, LAFAN1_PARENTS,
        ]
        assert method.domain_spec.num_banks == 8
        assert method.model.discriminator.max_joints == len(CMU_PARENTS)

        # Its loaders batch one topology at a time, and a batch trains.
        for loader in (trainer.train_loader, trainer.val_loader):
            for batch in loader:
                skeletons, _ = method.domain_spec.locate(batch["bank_id"])
                assert (skeletons == skeletons[0]).all()
                assert batch["motion"].shape[2] == method.domain_spec.skeletons[skeletons[0]].num_joints + 1
        metrics = method.train_step(next(iter(trainer.train_loader)))
        assert all(value == value for value in metrics.values())

    def test_validation_visualizes_every_pair_of_different_sources(self, tmp_path, monkeypatch):
        params = {"sequence_length": 16, "stride": 8}
        trainer = self.run_train_script(tmp_path, monkeypatch, edit=lambda cfg: cfg["dataset"]["params"].update(params))
        sources = ["amass", "cmu", "bandai", "lafan1"]
        assert trainer.method.domain_spec.sources == tuple(sources)

        # The validation data hands the method one sample of every source.
        samples = trainer.val_loader.dataset.first_samples()
        assert [int(sample["source"]) for sample in samples] == [0, 1, 2, 3]

        trainer.visualize(tmp_path / "epoch_1")
        assert sorted(path.name for path in (tmp_path / "epoch_1").iterdir()) == sorted(
            f"{source}_to_{destination}.gif" for source in sources for destination in sources if source != destination
        )

    def test_dmp_is_the_default_method(self, tmp_path, monkeypatch):
        trainer = self.run_train_script(tmp_path, monkeypatch, edit=lambda cfg: cfg["method"].pop("name"))
        assert type(trainer.method) is DMPMethod

        with pytest.raises(ValueError, match="DMP is the only method"):
            self.run_train_script(tmp_path, monkeypatch, edit=lambda cfg: cfg["method"].update(name="other"))
