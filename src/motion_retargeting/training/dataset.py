from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import torch
from torch.utils.data import Dataset

from motion_retargeting.data.adapters.factory import build_adapter
from motion_retargeting.method.skeleton import TAGS, skeleton_features


# Clips of one source whose offsets agree to this many metres are one skeleton: copies of a skeleton differ by
# float noise (~1e-7 m), distinct ones (AMASS's betas, CMU's subjects) by 2 mm or more.
OFFSET_TOLERANCE = 1e-4


@dataclass
class DatasetConfig:
    sequence_length: int = 64
    stride: int = 32
    target_fps: Optional[float] = 30.0
    holdout_percent: float = 5.0   # of every source's windows, held out by whole clips
    reverse_probability: float = 0.5
    seed: int = 0


@dataclass
class Window:
    rotations: torch.Tensor      # [T, J, 4]
    root_position: torch.Tensor  # [T, 3]
    bank_id: int


class MotionDataset(Dataset):
    def __init__(self, windows: List[Window], skeletons: List[Dict[str, torch.Tensor]], reverse_probability: float = 0.0):
        self.windows = windows
        self.skeletons = skeletons
        self.reverse_probability = reverse_probability

        self.bank_ids = torch.tensor([window.bank_id for window in windows], dtype=torch.long)
        self.parents = [skeleton["parents"] for skeleton in skeletons]

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        window = self.windows[idx]
        rotations, root_position = window.rotations, window.root_position

        # Played backwards, a clip is still plausible motion.
        if self.reverse_probability > 0 and torch.rand(()).item() < self.reverse_probability:
            rotations, root_position = rotations.flip(0), root_position.flip(0)

        root_velocity = torch.zeros_like(root_position)
        root_velocity[1:] = root_position[1:] - root_position[:-1]

        return {"rotations": rotations, "root_velocity": root_velocity, **self.skeletons[window.bank_id]}


def resample(sequence: torch.Tensor, fps: float, target_fps: Optional[float]) -> torch.Tensor:
    """ Nearest-frame resampling along the first axis. """
    if target_fps is None or fps == target_fps:
        return sequence
    indices = torch.arange(0, sequence.shape[0], fps / target_fps, dtype=torch.float64).round().long()
    return sequence[indices.clamp(max=sequence.shape[0] - 1)]


def build_splits(dataset_cfg: Dict[str, Any]) -> Tuple[MotionDataset, MotionDataset]:
    """ Loads every source of `dataset_cfg["sources"]` through its adapter and splits it into train and validation. """
    config = DatasetConfig(**(dataset_cfg.get("params") or {}))
    generator = torch.Generator().manual_seed(config.seed)

    skeletons: List[Dict[str, torch.Tensor]] = []
    train: List[Window] = []
    val: List[Window] = []

    for source in dataset_cfg["sources"]:
        adapter = build_adapter(source)
        collection = adapter.load()

        parents = collection.topology.parents.tolist()
        names = collection.topology.joint_names or adapter.joint_names
        end_effectors = {tag: names.index(name) for tag, name in adapter.end_effectors.items()} if names else {}
        missing = [tag for tag in TAGS if tag not in end_effectors]
        if missing:
            print(f"[Data] {source}: no joint tagged {', '.join(missing)}")

        # Windows of every clip, grouped by clip, and the source's skeleton banks as (offsets, bank id).
        clips: List[List[Window]] = []
        banks: List[Tuple[torch.Tensor, int]] = []
        bank_windows: Dict[int, int] = {}
        short = 0
        for clip in collection.motions:
            rotations = resample(clip.joint_rotations, clip.fps, config.target_fps)
            root_position = resample(clip.root_position, clip.fps, config.target_fps)

            bank = next((bank for offsets, bank in banks
                         if (offsets - clip.offsets).abs().max() <= OFFSET_TOLERANCE), None)
            if bank is None:
                bank = len(skeletons)
                banks.append((clip.offsets, bank))
                skeletons.append(skeleton_features(parents, clip.offsets, end_effectors))

            starts = range(0, rotations.shape[0] - config.sequence_length + 1, config.stride)
            windows = [
                Window(rotations[s:s + config.sequence_length], root_position[s:s + config.sequence_length], bank)
                for s in starts
            ]
            bank_windows[bank] = bank_windows.get(bank, 0) + len(windows)
            if windows:
                clips.append(windows)
            else:
                short += 1

        # A clip shorter than a window is dropped; a skeleton is only lost when none of its clips gives a window.
        if short:
            print(f"[Data] {source}: {short:,} clips under {config.sequence_length} frames skipped")
        lost = sum(count == 0 for count in bank_windows.values())
        if lost:
            print(f"[Data] {source}: {lost} of {len(banks)} skeletons have no clip of {config.sequence_length} frames, "
                  f"so no windows")

        # Whole clips to validation, in a seeded random order, until it holds `holdout_percent` of the windows.
        total = sum(len(windows) for windows in clips)
        held_out = 0
        for i in torch.randperm(len(clips), generator=generator).tolist():
            if held_out < total * config.holdout_percent / 100 and len(clips) > 1:
                val.extend(clips[i])
                held_out += len(clips[i])
            else:
                train.extend(clips[i])

        num_banks = len({window.bank_id for windows in clips for window in windows})
        print(f"[Data] {source}: {len(clips):,} clips, {total:,} windows ({held_out:,} validation), {num_banks} skeletons")

    if not train:
        raise ValueError(f"No clip is long enough for a window of {config.sequence_length} frames")

    print(f"[Data] Total: {len(train):,} train, {len(val):,} validation windows, {len(skeletons)} skeletons")

    return (
        MotionDataset(train, skeletons, config.reverse_probability),
        MotionDataset(val, skeletons),
    )
