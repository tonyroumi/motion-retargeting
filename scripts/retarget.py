"""
Retarget motion with a trained DMP checkpoint between data sources, for one or every ordered pair of them.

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
With --style presentation it is instead 02_presentation.mp4 (or .gif with --format gif), for a web page: a
--size frame (1920x1080 by default) holding only a light grey ground grid under a fixed camera and the two
skeletons walking in place side by side, labelled 'original' and 'retargeted'. The MP4 is H.264 (yuv420p,
faststart) and needs ffmpeg on PATH or `pip install imageio-ffmpeg`.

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
                                     the checkpoint numbers them, or -1 for a bank the checkpoint was not trained
                                     on; source_bank_index / target_bank_index number a bank among its own data
                                     source's banks (for an untrained source: its clips' distinct offsets, in
                                     clip order)
    source_data_source, source_bank_id, source_bank_index,
    target_data_source, target_bank_id, target_bank_index,
    checkpoint_physical_units        the units of the checkpoint's offsets and positions ("metres")

The source is one window of a dataset split (default: the first holdout window of the source data source), or one
whole adapter clip of it (--clip with --index, --clip-index or --clip-name), run in a single pass without window
stitching: DMP's temporal layers are convolutions, whose receptive field is wider than a training window, so a
clip's frames see real neighbors where a window's see reflect padding, and the two differ. A clip is resampled to
the config's `target_fps` and trimmed to a multiple of the frames DMP's time-halving encoder stages need (4 for the
default config). --list-clips <source> prints the clips of any source.

Any data source an adapter supports can be the source or the target, also one the checkpoint was not trained on
(e.g. bandai with a checkpoint of amass and cmu): its motion always comes from a whole clip. DMP's networks are
skeleton-agnostic, but its normalization is per skeleton bank, so a skeleton must pool onto the checkpoint's
primitive graph, and statistics are never computed from the retargeted data: only the checkpoint's own trained
statistics are used.
  - A trained bank (same topology and offsets) uses its own statistics.
  - Every bank's two global rows use the checkpoint's shared statistics (see `dmp.data`): the global rotation's
    as they are, and the global position's, which are in skeleton heights, times the bank's own skeleton height.
  - The edge rows of an untrained bank of a trained topology use that topology's trained statistics, pooled over
    its banks row by row.
  - An untrained topology has a different number of edge rows, so they all use the edge rows of every trained
    bank of every topology, pooled together.
A pooled mean is the mean of the banks' means, and a pooled std the std of that equal-weight mixture of banks; a
std below the training pipeline's minimum is left unscaled, as in training. A notice names every source or target
outside the checkpoint's training data.

--config must window the data exactly as the checkpoint's training run did (same sources, sequence length,
stride, frame rate): the script refuses a checkpoint whose banks or statistics differ.

    python scripts/retarget.py --config configs/methods/dmp.yaml --checkpoint <run>/checkpoints/final.pt \
        --output-dir outputs/retarget --source amass --target bandai
    python scripts/retarget.py --list-clips bandai
    python scripts/retarget.py --config <amass+cmu config> --checkpoint <run>/checkpoints/final.pt \
        --output-dir outputs/retarget --source bandai --clip-name walk_normal_001 --target cmu
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional, Tuple

import numpy as np
import torch
import yaml

from motion_retargeting.data.adapters.factory import ADAPTERS, build_adapter
from motion_retargeting.data.representations.motion import MotionCollection
from motion_retargeting.data.visualization.visualize import visualize_motion, visualize_presentation
from motion_retargeting.kinematics.quaternions import quat_normalize
from motion_retargeting.methods.dmp.config import DMPConfig, DMPModelConfig, DomainSpec
from motion_retargeting.methods.dmp.data import (
    MIN_STD, DMPDataConfig, DMPDataset, build_dmp_splits, resample_indices, to_rows,
)
from motion_retargeting.methods.dmp.graph import skeleton_graph
from motion_retargeting.methods.dmp.kinematics import skeleton_height, world_positions
from motion_retargeting.methods.dmp.method import DMPMethod

# DMP's offsets and FK positions are in metres (`config.SkeletonSpec`).
PHYSICAL_UNITS = "metres"
# The raw clip files of the adapters that do not list their own (`_files`), in the order they extract them.
RAW_PATTERNS = {"amass": "*.npz", "cmu": "*.amc", "bandai": "*.bvh"}


class Bank(NamedTuple):
    """ One skeleton: its topology, offsets and the normalization statistics its motion rows use. """
    source: str
    parents: torch.Tensor  # [J]
    offsets: torch.Tensor  # [J, 3]
    mean: torch.Tensor     # [J + 1, 4]
    std: torch.Tensor      # [J + 1, 4]
    bank_id: int           # among the checkpoint's banks, or -1 for one it was not trained on
    bank_index: int        # among its data source's banks


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Retarget motion with a trained DMP checkpoint.")
    parser.add_argument("--config", help="The training YAML the checkpoint was trained with")
    parser.add_argument("--checkpoint", help="A checkpoint saved by the trainer (.pt)")
    parser.add_argument("--output-dir", help="Created if missing; existing outputs are never overwritten")
    parser.add_argument("--source", default="all", help="Source data source (e.g. amass, any adapter's), or 'all' "
                        "(the config's)")
    parser.add_argument("--target", default="all", help="Target data source (e.g. bandai, any adapter's), or 'all'. "
                        "With 'all' on either side, every ordered pair of different data sources is retargeted")
    parser.add_argument("--split", choices=("holdout", "train"), default="holdout", help="Split to take the window from")
    parser.add_argument("--index", type=int, default=0,
                        help="Window index among the source's windows in the split (with --clip: its clip index)")
    parser.add_argument("--clip", action="store_true", help="Retarget a whole adapter clip instead of one window")
    parser.add_argument("--clip-index", type=int, help="Retarget this whole adapter clip of the source")
    parser.add_argument("--clip-name", help="Retarget the whole adapter clip of this file name, stem or path")
    parser.add_argument("--list-clips", metavar="SOURCE", help="Print the clips of a data source and exit")
    parser.add_argument("--target-bank", type=int, default=0, help="Skeleton bank of the target data source, among its own banks")
    parser.add_argument("--no-visualize", action="store_true", help="Skip the side-by-side GIF of every pair")
    parser.add_argument("--style", choices=("default", "presentation"), default="default",
                        help="'presentation': a 16:9 clip with only a grey ground grid and an 'original' / "
                        "'retargeted' label beneath each subject, instead of the default plot GIF")
    parser.add_argument("--size", default="1920x1080", help="Presentation frame size in pixels, WIDTHxHEIGHT")
    parser.add_argument("--format", choices=("mp4", "gif"), default="mp4",
                        help="Presentation file format (mp4 needs ffmpeg on PATH or the imageio-ffmpeg package)")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)
    if args.list_clips is None:
        missing = [flag for flag in ("config", "checkpoint", "output_dir") if getattr(args, flag) is None]
        if missing:
            parser.error("the following arguments are required: " + ", ".join(f"--{m.replace('_', '-')}" for m in missing))
    return args


def directions(sources: List[str], source: str, target: str) -> List[Tuple[str, str]]:
    """
    The (source, target) pairs to retarget: every ordered pair of different sources wherever 'all' is given.
    'all' stands for the config's sources; a single source may be any adapter's.
    """
    known = sorted(set(sources) | set(ADAPTERS))
    for name, value in (("--source", source), ("--target", target)):
        if value != "all" and value not in known:
            raise ValueError(f"{name} must be one of {known} or 'all', got {value!r}")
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


def trained_bank(spec: DomainSpec, bank_id: int) -> Bank:
    """ Bank `bank_id` of the checkpoint, with its own trained statistics. """
    (skeleton,), (bank,) = spec.locate(torch.tensor([bank_id]))
    skeleton_spec = spec.skeletons[int(skeleton)]
    source = int(spec.bank_sources[bank_id])
    return Bank(
        source=spec.sources[source], parents=skeleton_spec.parents, offsets=skeleton_spec.offsets[bank].cpu(),
        mean=skeleton_spec.mean[bank].cpu(), std=skeleton_spec.std[bank].cpu(), bank_id=bank_id,
        # A bank shared by two sources (identical offsets) belongs to the one whose clip came first.
        bank_index=source_banks(spec, source).tolist().index(bank_id),
    )


def pool(means: torch.Tensor, stds: torch.Tensor, dim: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """ Mean and std of the equal-weight mixture of the given (mean, std) entries along `dim`. """
    mean = means.mean(dim=dim)
    second = (stds ** 2 + means ** 2).mean(dim=dim)
    std = (second - mean ** 2).clamp_min(0.0).sqrt()
    return mean, torch.where(std < MIN_STD, torch.ones_like(std), std)


def pooled_statistics(spec: DomainSpec, parents: torch.Tensor, offsets: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Statistics [J + 1, 4] each for an untrained bank of topology `parents` and `offsets` [J, 3], from the checkpoint's
    trained statistics only. The edge rows: its topology's banks pooled row by row when the checkpoint has the
    topology, otherwise the edge rows of every trained bank pooled together. The two global rows: the checkpoint's
    shared ones, the position's times this bank's skeleton height.
    """
    trained = spec.skeletons[0]
    trained_height = skeleton_height(trained.offsets[:1].cpu(), trained.parents.tolist())[0]
    rotation_mean, rotation_std = trained.mean[0, -2].cpu(), trained.std[0, -2].cpu()
    position_mean = trained.mean[0, -1].cpu() / trained_height
    position_std = trained.std[0, -1].cpu() / trained_height
    # A channel left unscaled (std 1) is left unscaled on every bank.
    unscaled = trained.std[0, -1].cpu() == 1.0

    for skeleton in spec.skeletons:
        if torch.equal(skeleton.parents.cpu(), parents.cpu()):
            edge_mean, edge_std = pool(skeleton.mean[:, :-2].cpu(), skeleton.std[:, :-2].cpu(), dim=0)
            break
    else:
        edge_mean, edge_std = pool(
            torch.cat([skeleton.mean[:, :-2].reshape(-1, 4).cpu() for skeleton in spec.skeletons]),
            torch.cat([skeleton.std[:, :-2].reshape(-1, 4).cpu() for skeleton in spec.skeletons]),
            dim=0,
        )
        edge_mean, edge_std = edge_mean.expand(parents.shape[0] - 1, 4), edge_std.expand(parents.shape[0] - 1, 4)

    height = skeleton_height(offsets[None].cpu(), parents.tolist())[0]
    position_std = torch.where(unscaled, torch.ones_like(position_std), position_std * height)
    mean = torch.cat([edge_mean, rotation_mean[None], (position_mean * height)[None]])
    std = torch.cat([edge_std, rotation_std[None], position_std[None]])
    return mean, std


def check_primitive(spec: DomainSpec, source: str, parents: torch.Tensor) -> None:
    """ Refuses a skeleton that does not pool onto the checkpoint's primitive graph. """
    primitive = skeleton_graph(spec.skeletons[0].parents.tolist()).primitive
    own = skeleton_graph(parents.tolist()).primitive
    if own != primitive:
        raise ValueError(
            f"{source}'s skeleton pools onto the primitive graph {own}, not the checkpoint's {primitive}: "
            f"DMP cannot retarget it"
        )


def untrained_bank(spec: DomainSpec, source: str, collection: MotionCollection, offsets: torch.Tensor) -> Bank:
    """ A bank of `source` the checkpoint was not trained on, with statistics pooled from its trained ones. """
    parents = collection.topology.parents
    check_primitive(spec, source, parents)
    distinct = distinct_offsets(collection)
    index = next(k for k, other in enumerate(distinct) if torch.equal(other, offsets))
    mean, std = pooled_statistics(spec, parents, offsets)
    return Bank(source=source, parents=parents, offsets=offsets, mean=mean, std=std, bank_id=-1, bank_index=index)


def distinct_offsets(collection: MotionCollection) -> List[torch.Tensor]:
    """ The clips' distinct offsets [J, 3], in clip order: an untrained source's banks. """
    distinct: List[torch.Tensor] = []
    for clip in collection.motions:
        if not any(torch.equal(clip.offsets, other) for other in distinct):
            distinct.append(clip.offsets)
    return distinct


def clip_names(name: str, adapter, collection: MotionCollection) -> Optional[List[str]]:
    """
    Every clip's raw file, relative to the adapter's raw directory, in clip order; None when the files cannot be
    matched to the clips (an adapter that skips some files).
    """
    raw_dir = Path(adapter.raw_dir)
    if hasattr(adapter, "_files"):
        files = adapter._files()
    elif name in RAW_PATTERNS:
        files = sorted(path for path in raw_dir.rglob(RAW_PATTERNS[name]) if path.name != "shape.npz")
    else:
        return None
    if len(files) != len(collection.motions):
        return None
    return [str(Path(path).relative_to(raw_dir)) for path in files]


def find_clip(source: str, names: Optional[List[str]], raw_dir: Path, clip_name: str) -> int:
    """
    The index of the clip whose file is `clip_name`: a path (absolute or under the raw directory), its name or stem,
    or else the end of exactly one stem after an underscore.
    """
    if names is None:
        raise ValueError(f"{source}'s clips cannot be matched to file names; select one with --clip-index")
    query = Path(clip_name)
    for index, name in enumerate(names):
        path = Path(name)
        if query in (path, raw_dir / path) or query.resolve() == (raw_dir / path).resolve():
            return index
    matches = [index for index, name in enumerate(names) if clip_name in (Path(name).name, Path(name).stem)]
    if not matches:  # A stem's end, e.g. walk_normal_001 for dataset-1_walk_normal_001.
        matches = [index for index, name in enumerate(names) if Path(name).stem.endswith(f"_{clip_name}")]
    if len(matches) != 1:
        found = ", ".join(names[index] for index in matches[:5])
        raise ValueError(f"{len(matches)} of {source}'s clips are named {clip_name!r} ({found}); give its path")
    return matches[0]


def list_clips(source: str) -> None:
    adapter = build_adapter(source)
    collection = adapter.load()
    names = clip_names(source, adapter, collection)
    print(f"{source}: {len(collection.motions)} clips, {len(distinct_offsets(collection))} skeletons")
    for index, clip in enumerate(collection.motions):
        name = "" if names is None else f"  {names[index]}"
        print(f"{index:6d}  {clip.joint_rotations.shape[0]:6d} frames @ {clip.fps:g} fps{name}")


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
    method: DMPMethod, source_name: str, collection: MotionCollection, index: int, config: DMPDataConfig
) -> Tuple[torch.Tensor, Bank, float]:
    """ A whole adapter clip of `source_name` as normalized rows [T, J + 1, 4], its bank and frame rate. """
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

    # Its bank is the trained bank of its topology with exactly its offsets, if there is one.
    spec, bank_start, bank = method.domain_spec, 0, None
    for skeleton in spec.skeletons:
        if torch.equal(skeleton.parents.cpu(), collection.topology.parents.cpu()):
            offsets = skeleton.offsets.cpu()
            banks = [k for k in range(skeleton.num_banks) if torch.equal(offsets[k], clip.offsets)]
            if banks:
                bank = trained_bank(spec, bank_start + banks[0])
        bank_start += skeleton.num_banks
    if bank is None:
        bank = untrained_bank(spec, source_name, collection, clip.offsets)
        print(f"Notice: {source_name} clip {index} is on a skeleton outside the checkpoint's training data; its "
              f"statistics are pooled from the checkpoint's trained banks")
    return (rows - bank.mean) / bank.std, bank, fps


def target_bank(method: DMPMethod, sources: List[str], name: str, index: int, collection_of) -> Bank:
    """ Bank `index` of the target data source `name`, among its own banks. """
    spec = method.domain_spec
    if name in sources:
        banks = source_banks(spec, sources.index(name))
        if not 0 <= index < banks.shape[0]:
            raise IndexError(f"--target-bank {index} is outside {name}'s {banks.shape[0]} banks")
        return trained_bank(spec, int(banks[index]))

    collection = collection_of(name)
    distinct = distinct_offsets(collection)
    if not 0 <= index < len(distinct):
        raise IndexError(f"--target-bank {index} is outside {name}'s {len(distinct)} banks")
    print(f"Notice: the target {name} is outside the checkpoint's training data; its statistics are pooled from "
          f"the checkpoint's trained banks")
    return untrained_bank(spec, name, collection, distinct[index])


@torch.no_grad()
def retarget(method: DMPMethod, motion: torch.Tensor, source: Bank, target: Bank) -> torch.Tensor:
    """ Normalized [1, T, J_source + 1, 4] on `source` -> normalized [1, T, J_target + 1, 4] on `target`. """
    model, device = method.model, method.device
    stages = skeleton_graph(source.parents.tolist(), device).stages
    target_stages = skeleton_graph(target.parents.tolist(), device).stages

    latent = model.encode(motion, stages, model.encode_offsets(source.offsets[None].to(device), stages))
    target_features = model.encode_offsets(target.offsets[None].to(device), target_stages)
    return model.decode(latent, target_stages, target_features)


@torch.no_grad()
def export(motion: torch.Tensor, bank: Bank) -> Dict[str, np.ndarray]:
    """ Arrays of one normalized motion [1, T, J + 1, 4] on `bank`. """
    rows = (motion * bank.std.to(motion) + bank.mean.to(motion))[0]
    num_frames = rows.shape[0]
    # Joint order: the root's rotation is the global rotation, and joint e + 1's is on edge e.
    rotations = quat_normalize(torch.cat([rows[:, -2:-1], rows[:, :-2]], dim=1))
    arrays = {
        "positions": world_positions(rows[None], bank.offsets[None].to(rows), bank.parents)[0],
        "position_parents": bank.parents,
        "rotations": rotations,
        "rotation_parents": bank.parents,
        "root_position": rows[:, -1, :3],
        "root_rotation": rows[:, -2],
        "channels": rows.reshape(num_frames, -1),
        "offsets": bank.offsets,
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
    if args.list_clips is not None:
        list_clips(args.list_clips)
        return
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
            *([] if args.no_visualize else [output_dir / f"{source}_to_{target}" / (
                "02_side_by_side.gif" if args.style == "default" else f"02_presentation.{args.format}")]),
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

    adapters: Dict[str, Any] = {}
    collections: Dict[str, MotionCollection] = {}

    def collection_of(name: str) -> MotionCollection:
        if name not in collections:
            adapters[name] = build_adapter(name)
            collections[name] = adapters[name].load()
        return collections[name]

    # Every pair is computed before anything is written, so a bad index writes nothing.
    outputs = []
    for source, target in pairs:
        target_bank_ = target_bank(method, sources, target, args.target_bank, collection_of)

        whole_clip = args.clip or args.clip_index is not None or args.clip_name is not None or source not in sources
        if whole_clip:
            if source not in sources:
                print(f"Notice: the source {source} is outside the checkpoint's training data")
            collection = collection_of(source)
            index = args.index if args.clip_index is None else args.clip_index
            if args.clip_name is not None:
                names = clip_names(source, adapters[source], collection)
                index = find_clip(source, names, Path(adapters[source].raw_dir), args.clip_name)
            motion, source_bank, fps = clip_motion(method, source, collection, index, config)
        else:
            motion, bank_id = window_motion(dataset, sources.index(source), args.index)
            source_bank, fps = trained_bank(spec, bank_id), config.target_fps
        motion = motion[None].to(device)
        fake = retarget(method, motion, source_bank, target_bank_)

        common = {
            "fps": math.nan if fps is None else fps, "checkpoint_physical_units": PHYSICAL_UNITS,
            "source_data_source": source, "source_bank_id": source_bank.bank_id,
            "source_bank_index": source_bank.bank_index,
            "target_data_source": target, "target_bank_id": target_bank_.bank_id,
            "target_bank_index": args.target_bank,
        }
        original_path, retargeted_path, *gif_path = paths[(source, target)]
        original = {**export(motion, source_bank), **common,
                    "role": "original", "data_source": source, "bank_id": source_bank.bank_id}
        retargeted = {**export(fake, target_bank_), **common,
                      "role": "retargeted", "data_source": target, "bank_id": target_bank_.bank_id}
        outputs.append((original_path, original, retargeted_path, retargeted, gif_path, 30.0 if fps is None else fps))

    for original_path, original, retargeted_path, retargeted, gif_path, fps in outputs:
        original_path.parent.mkdir(parents=True, exist_ok=True)
        save(original_path, original)
        save(retargeted_path, retargeted)
        if gif_path:
            if gif_path[0].exists():  # Never overwrite.
                raise FileExistsError(f"Refusing to overwrite existing output: {gif_path[0]}")
            if args.style == "default":
                save_side_by_side(gif_path[0], original, retargeted, fps)
            else:
                width, height = (int(n) for n in args.size.lower().split("x"))
                visualize_presentation(
                    [(original["positions"], original["position_parents"]),
                     (retargeted["positions"], retargeted["position_parents"])],
                    ["original", "retargeted"], fps=fps, save_path=gif_path[0], size=(width, height),
                )


if __name__ == "__main__":
    main()
