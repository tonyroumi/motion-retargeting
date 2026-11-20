"""
Retarget motion between the data sources of a trained DMP checkpoint, for one or every ordered pair of them.

DMP has one motion domain made of every data source of the config; a source's skeletons are its skeleton banks.
For each (source, target) pair a motion of the source is encoded on its own bank and decoded onto bank
--target-bank of the target source. The source motion is saved first and the retargeted motion second, in a
folder of their own that must not already hold either file:

    <output-dir>/<source>_to_<target>/00_original_<source>.npz
    <output-dir>/<source>_to_<target>/01_retargeted_<target>.npz
    <output-dir>/<source>_to_<target>/02_side_by_side.gif

The GIF (skipped with --no-visualize) is drawn like DMP's training visualizations (`DMPMethod.visualize`): the
source motion on the left and the retargeted motion on the right, in world positions, the right one shifted along
X to start half a metre beyond the left one, at the motion's frame rate (30 when the config sets none).

Each .npz (plain arrays, loadable with `numpy.load` without pickle) holds:
    positions          [T, J, 3]     world joint positions from DMP's FK, in metres. The root is placed at its
                                     world position from the motion's global position row, so absolute root
                                     height and position are represented (no End Sites are added)
    position_parents   [J]           parent of each `positions` joint
    rotations          [T, J, 4]     local joint quaternions (w, x, y, z), normalized; joint 0 is the root, whose
                                     rotation is the global rotation
    rotation_parents   [J]
    root_position      [T, 3]        the root's world position per frame, metres (the global position row)
    root_rotation      [T, 4]        the root's global rotation per frame, (w, x, y, z), as decoded
    channels           [T, 4J + 4]   the denormalized network rows the above are read from, flattened: row e is
                                     edge e (joint e + 1's rotation), then the global rotation, then the global
                                     position with a zero fourth channel
    offsets            [J, 3]        the skeleton bank's offsets used by FK, metres
    fps, role ("original" / "retargeted"),
    data_source, bank_id             this motion's data source and its bank, numbered across the whole domain as
                                     the checkpoint numbers them; source_bank_index / target_bank_index number a
                                     bank among its own data source's banks
    source_data_source, source_bank_id, source_bank_index,
    target_data_source, target_bank_id, target_bank_index,
    checkpoint_physical_units        the units of the checkpoint's offsets and positions ("metres")

The source is one window of a dataset split (default: the first holdout window of the source data source), or
with --clip one whole adapter clip of it, run in a single pass without window stitching: DMP's temporal layers
are convolutions, whose receptive field is wider than a training window, so a clip's frames see real neighbors
where a window's see reflect padding, and the two differ. A clip is resampled to the config's `target_fps` and
trimmed to a multiple of the frames DMP's time-halving encoder stages need (4 for the default config).

--config must window the data exactly as the checkpoint's training run did (same sources, sequence length,
stride, frame rate): the script refuses a checkpoint whose banks or statistics differ.

    python scripts/retarget.py --config configs/methods/dmp.yaml --checkpoint <run>/checkpoints/final.pt \
        --output-dir outputs/retarget --source amass --target bandai
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import yaml

from motion_retargeting.data.adapters.factory import build_adapter
from motion_retargeting.data.visualization.visualize import visualize_motion
from motion_retargeting.kinematics.quaternions import quat_normalize
from motion_retargeting.methods.dmp.config import DMPConfig, DMPModelConfig, DomainSpec
from motion_retargeting.methods.dmp.data import DMPDataConfig, DMPDataset, build_dmp_splits, resample_indices, to_rows
from motion_retargeting.methods.dmp.graph import skeleton_graph
from motion_retargeting.methods.dmp.method import DMPMethod

# DMP's offsets and FK positions are in metres (`config.SkeletonSpec`).
PHYSICAL_UNITS = "metres"


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Retarget motion with a trained DMP checkpoint.")
    parser.add_argument("--config", required=True, help="The training YAML the checkpoint was trained with")
    parser.add_argument("--checkpoint", required=True, help="A checkpoint saved by the trainer (.pt)")
    parser.add_argument("--output-dir", required=True, help="Created if missing; existing outputs are never overwritten")
    parser.add_argument("--source", default="all", help="Source data source (e.g. amass), or 'all'")
    parser.add_argument("--target", default="all", help="Target data source (e.g. bandai), or 'all'. With 'all' on "
                        "either side, every ordered pair of different data sources is retargeted")
    parser.add_argument("--split", choices=("holdout", "train"), default="holdout", help="Split to take the window from")
    parser.add_argument("--index", type=int, default=0,
                        help="Window index among the source's windows in the split (with --clip: its clip index)")
    parser.add_argument("--clip", action="store_true", help="Retarget a whole adapter clip instead of one window")
    parser.add_argument("--target-bank", type=int, default=0, help="Skeleton bank of the target data source, among its own banks")
    parser.add_argument("--no-visualize", action="store_true", help="Skip the side-by-side GIF of every pair")
    parser.add_argument("--device", default="cpu")
    return parser.parse_args(argv)


def directions(sources: List[str], source: str, target: str) -> List[Tuple[str, str]]:
    """ The (source, target) pairs to retarget: every ordered pair of different sources wherever 'all' is given. """
    for name, value in (("--source", source), ("--target", target)):
        if value != "all" and value not in sources:
            raise ValueError(f"{name} must be one of {sources} or 'all', got {value!r}")
    if source != "all" and target != "all":
        return [(source, target)]
    return [
        (s, t) for s in (sources if source == "all" else [source]) for t in (sources if target == "all" else [target])
        if s != t
    ]


def load_method(cfg: Dict[str, Any], checkpoint: str, spec: DomainSpec, device: torch.device) -> DMPMethod:
    """
    The method with the checkpoint's weights. Its `load_state_dict` refuses a checkpoint whose skeleton topologies,
    banks or statistics differ from `spec`, the config's data: windows are normalized with the data's statistics,
    so they must be the checkpoint's.
    """
    method_cfg = cfg.get("method") or {}
    method = DMPMethod(
        model_cfg=DMPModelConfig.from_dict(method_cfg.get("model") or {}),
        domain_spec=spec,
        device=device,
        cfg=DMPConfig(**(method_cfg.get("params") or {})),
    )
    method.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True)["method"])
    method.eval()
    return method


def source_banks(spec: DomainSpec, source: int) -> torch.Tensor:
    """ The bank ids (numbered across the domain) whose data source is `source`, in order. """
    return (spec.bank_sources.cpu() == source).nonzero().flatten()


def window_motion(dataset: DMPDataset, source: int, index: int) -> Tuple[torch.Tensor, int]:
    """ The source's `index`-th window of the split, normalized [W, J + 1, 4], and its bank id. """
    indices, offset = [], 0
    for skeleton, size in zip(dataset.skeletons, dataset.sizes()):
        window_sources = skeleton.clips.sources[skeleton.clips.window_clips]
        indices.append(offset + (window_sources == source).nonzero().flatten())
        offset += size
    indices = torch.cat(indices)
    if not 0 <= index < indices.shape[0]:
        raise IndexError(f"Window index {index} is outside the source's {indices.shape[0]} windows in the split")
    item = dataset[int(indices[index])]
    return item["motion"], int(item["bank_id"])


def clip_motion(
    method: DMPMethod, source_name: str, index: int, config: DMPDataConfig
) -> Tuple[torch.Tensor, int, float]:
    """ A whole adapter clip of `source_name` as normalized rows [T, J + 1, 4], its bank id and frame rate. """
    collection = build_adapter(source_name).load()
    if not 0 <= index < len(collection.motions):
        raise IndexError(f"Clip index {index} is outside {source_name}'s {len(collection.motions)} clips")
    clip = collection.motions[index]

    rows, fps = to_rows(clip.joint_rotations, clip.root_position), clip.fps
    if config.target_fps is not None and fps != config.target_fps:
        rows, fps = rows[resample_indices(rows.shape[0], fps, config.target_fps)], config.target_fps
    # Every encoder block divides the frames by its time scale, and the decoder multiplies them back.
    encoder = method.model_cfg.motion_encoder
    multiple = encoder.block1.time_scale * encoder.block2.time_scale
    rows = rows[:rows.shape[0] // multiple * multiple]
    if rows.shape[0] < 16:
        raise ValueError(f"Clip {index} has too few frames ({rows.shape[0]}) to retarget")

    # Its bank is the bank of its topology with exactly its offsets.
    spec, bank_start = method.domain_spec, 0
    for skeleton in spec.skeletons:
        if torch.equal(skeleton.parents, collection.topology.parents):
            offsets = skeleton.offsets.cpu()
            banks = [k for k in range(skeleton.num_banks) if torch.equal(offsets[k], clip.offsets)]
            if banks:
                bank = banks[0]
                rows = rows.to(skeleton.mean)
                return (rows - skeleton.mean[bank]) / skeleton.std[bank], bank_start + bank, fps
        bank_start += skeleton.num_banks
    raise ValueError(f"Clip {index}'s skeleton is none of the checkpoint's banks (too short for training windows?)")


@torch.no_grad()
def retarget(method: DMPMethod, motion: torch.Tensor, bank_id: int, target_bank_id: int) -> torch.Tensor:
    """ Normalized [1, T, J_source + 1, 4] on bank `bank_id` -> normalized [1, T, J_target + 1, 4] on `target_bank_id`. """
    model, spec, device = method.model, method.domain_spec, method.device
    (skeleton,), (bank,) = spec.locate(torch.tensor([bank_id], device=device))
    (target,), (target_bank,) = spec.locate(torch.tensor([target_bank_id], device=device))
    source_spec, target_spec = spec.skeletons[int(skeleton)], spec.skeletons[int(target)]
    stages = skeleton_graph(source_spec.parents.tolist(), device).stages
    target_stages = skeleton_graph(target_spec.parents.tolist(), device).stages

    latent = model.encode(motion, stages, model.encode_offsets(source_spec.offsets[bank:bank + 1], stages))
    target_features = model.encode_offsets(target_spec.offsets[target_bank:target_bank + 1], target_stages)
    return model.decode(latent, target_stages, target_features)


@torch.no_grad()
def export(method: DMPMethod, motion: torch.Tensor, bank_id: int) -> Dict[str, np.ndarray]:
    """ Arrays of one normalized motion [1, T, J + 1, 4] on bank `bank_id` (numbered across the domain). """
    spec = method.domain_spec
    (skeleton,), bank_ids = spec.locate(torch.tensor([bank_id], device=method.device))
    skeleton_spec = spec.skeletons[int(skeleton)]

    rows = (motion * skeleton_spec.std[bank_ids][:, None] + skeleton_spec.mean[bank_ids][:, None])[0]
    num_frames = rows.shape[0]
    # Joint order: the root's rotation is the global rotation, and joint e + 1's is on edge e.
    rotations = quat_normalize(torch.cat([rows[:, -2:-1], rows[:, :-2]], dim=1))
    arrays = {
        "positions": method.world_positions(int(skeleton), motion, bank_ids)[0],
        "position_parents": skeleton_spec.parents,
        "rotations": rotations,
        "rotation_parents": skeleton_spec.parents,
        "root_position": rows[:, -1, :3],
        "root_rotation": rows[:, -2],
        "channels": rows.reshape(num_frames, -1),
        "offsets": skeleton_spec.offsets[bank_ids[0]],
    }
    return {key: value.cpu().numpy() for key, value in arrays.items()}


def save_side_by_side(path: Path, original: Dict[str, Any], retargeted: Dict[str, Any], fps: float) -> None:
    """ The original (left) next to the retargeted motion (right), laid out as `DMPMethod.visualize` does. """
    left, right = torch.from_numpy(original["positions"]), torch.from_numpy(retargeted["positions"])
    # Half a metre beyond the source, along X.
    shift = (left[..., 0].max() - right[..., 0].min() + 0.5).item()
    right = right + right.new_tensor([shift, 0.0, 0.0])

    parents = original["position_parents"].tolist() + [
        parent + left.shape[1] if parent >= 0 else -1 for parent in retargeted["position_parents"].tolist()
    ]
    visualize_motion(torch.cat([left, right], dim=1), parent_indices=parents, fps=fps, save_path=path)


def save(path: Path, arrays: Dict[str, Any]) -> None:
    with open(path, "xb") as file:  # Never overwrite.
        np.savez(file, **arrays)
    print(f"Saved {path}")


def main(argv=None) -> None:
    args = parse_args(argv)
    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)
    if (cfg.get("method") or {}).get("name", "dmp") != "dmp":
        raise ValueError("This script retargets with DMP checkpoints only")

    sources = list(cfg["dataset"]["sources"])
    pairs = directions(sources, args.source, args.target)
    if not pairs:
        raise ValueError(f"No pair of different data sources to retarget among {sources}")

    output_dir = Path(args.output_dir)
    paths = {
        (source, target): (
            output_dir / f"{source}_to_{target}" / f"00_original_{source}.npz",
            output_dir / f"{source}_to_{target}" / f"01_retargeted_{target}.npz",
            *([] if args.no_visualize else [output_dir / f"{source}_to_{target}" / "02_side_by_side.gif"]),
        )
        for source, target in pairs
    }
    existing = [str(path) for pair in paths.values() for path in pair if path.exists()]
    if existing:
        raise FileExistsError(f"Refusing to overwrite existing outputs: {existing}")

    device = torch.device(args.device)
    config = DMPDataConfig(**(cfg["dataset"].get("params") or {}))
    train_dataset, holdout_dataset = build_dmp_splits(cfg["dataset"])
    spec = DomainSpec.from_dataset(train_dataset)
    if spec.bank_sources is None:
        raise ValueError("The data has no per-bank data sources to retarget between")
    method = load_method(cfg, args.checkpoint, spec, device)
    # The fixed windows of the split (a balanced training split draws random ones).
    dataset = holdout_dataset if args.split == "holdout" else DMPDataset(train_dataset.skeletons, sources)

    # Every pair is computed before anything is written, so a bad index writes nothing.
    outputs = []
    for source, target in pairs:
        target_banks = source_banks(spec, sources.index(target))
        if not 0 <= args.target_bank < target_banks.shape[0]:
            raise IndexError(f"--target-bank {args.target_bank} is outside {target}'s {target_banks.shape[0]} banks")
        target_bank_id = int(target_banks[args.target_bank])

        if args.clip:
            motion, bank_id, fps = clip_motion(method, source, args.index, config)
        else:
            motion, bank_id = window_motion(dataset, sources.index(source), args.index)
            fps = config.target_fps
        motion = motion[None].to(device)
        fake = retarget(method, motion, bank_id, target_bank_id)

        # A bank shared by two sources (identical offsets) belongs to the one whose clip came first.
        bank_index = source_banks(spec, int(spec.bank_sources[bank_id])).tolist().index(bank_id)
        common = {
            "fps": math.nan if fps is None else fps, "checkpoint_physical_units": PHYSICAL_UNITS,
            "source_data_source": source, "source_bank_id": bank_id, "source_bank_index": bank_index,
            "target_data_source": target, "target_bank_id": target_bank_id, "target_bank_index": args.target_bank,
        }
        original_path, retargeted_path, *gif_path = paths[(source, target)]
        original = {**export(method, motion, bank_id), **common,
                    "role": "original", "data_source": source, "bank_id": bank_id}
        retargeted = {**export(method, fake, target_bank_id), **common,
                      "role": "retargeted", "data_source": target, "bank_id": target_bank_id}
        outputs.append((original_path, original, retargeted_path, retargeted, gif_path, 30.0 if fps is None else fps))

    for original_path, original, retargeted_path, retargeted, gif_path, fps in outputs:
        original_path.parent.mkdir(parents=True, exist_ok=True)
        save(original_path, original)
        save(retargeted_path, retargeted)
        if gif_path:
            if gif_path[0].exists():  # Never overwrite.
                raise FileExistsError(f"Refusing to overwrite existing output: {gif_path[0]}")
            save_side_by_side(gif_path[0], original, retargeted, fps)


if __name__ == "__main__":
    main()
