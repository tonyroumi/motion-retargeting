"""
PAN's edge / root-velocity data view, following the official Mixamo path.

Built directly from the adapters' MotionCollections, before the shared window construction of
`MotionDatasetBuilder` (whose windows cannot express edge rotations). SAN never sees this module.

Known deviations from the original Mixamo assets, on purpose:
  - configs/methods/pan.yaml's sources are AMASS / CMU. Clips are resampled on a timestamp grid (see
    `resample_indices`), rather than Mixamo's literal `::2`.
  - A "skeleton bank" stands in for a Mixamo character: clips share a bank only when their offset
    tensors are exactly equal. That says nothing about the identity of the captured subject.
  - Unlike the official code, which fits statistics before the holdout, each bank's windows are split
    first and its statistics are fit on its training windows alone; the holdout is normalized with them.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

import torch
from torch.utils.data import Dataset

from motion_retargeting.data.adapters.factory import build_adapter
from motion_retargeting.data.representations.motion import MotionCollection
from motion_retargeting.data.utils import (
    compute_linear_velocity,
    compute_yaw_velocity_from_heading,
    extract_heading_yup,
)

# A channel whose std falls below this is left unscaled (std 1), as in the official code.
MIN_STD = 1e-5


@dataclass
class PANDataConfig:
    sequence_length: int = 64
    stride: int = 32
    target_fps: float | None = 30.0
    holdout_percent: int = 5


def resample_indices(num_frames: int, fps: float, target_fps: float) -> torch.Tensor:
    """
    Source frame nearest to each target timestamp k / target_fps, anchored at time zero and
    stopping before the clip's duration. An integer rate ratio r gives exactly 0, r, 2r, ...
    """
    ratio = fps / target_fps
    # The small slack keeps float error from adding a timestamp at exactly the clip's duration.
    num_resampled = math.ceil(num_frames / ratio - 1e-9)
    indices = torch.floor(torch.arange(num_resampled, dtype=torch.float64) * ratio + 0.5).long()
    return indices.clamp(max=num_frames - 1)


def to_edge_channels(joint_rotations: torch.Tensor, root_position: torch.Tensor, parents: torch.Tensor) -> torch.Tensor:
    """
    joint_rotations [T, J, 4] + root_position [T, 3] -> physical channels [T - 1, 4E + 4].

    Edge e = (parent, child), in ascending child index, carries the parent's rotation: a branching
    joint's rotation repeats on each outgoing edge and a leaf's rotation disappears. The root is an
    additional joint, carrying its velocity for the step t -> t + 1 (hence T - 1 frames): the world XYZ
    displacement per frame and the yaw rate about the up (Y) axis, in radians per frame. Heading and
    quaternion signs are kept as they are.
    """
    edge_rotations = joint_rotations[:-1, parents[1:]]  # [T - 1, E, 4]
    linear_velocity = compute_linear_velocity(root_position, dt=1.0)[:-1]  # [T - 1, 3]
    yaw_velocity = compute_yaw_velocity_from_heading(
        extract_heading_yup(joint_rotations[:, 0]),
        fps=1.0,
    )[:-1]  # [T - 1, 1]
    return torch.cat([edge_rotations.flatten(1), linear_velocity, yaw_velocity], dim=-1)


class PANMotionDataset(Dataset):
    """
    Each sample is a window of one skeleton bank:
      - motion:   [W, 4E + 4], z-score normalized per channel with its bank's statistics
      - bank_id:  scalar long, index into `offsets` / `mean` / `std`

    With `augment`, a sample is reversed in time with probability 0.5; its root velocity channels
    are negated with it.
    """

    def __init__(
        self,
        motion: torch.Tensor,
        bank_ids: torch.Tensor,
        offsets: torch.Tensor,
        mean: torch.Tensor,
        std: torch.Tensor,
        parents: torch.Tensor,
        body_joints: Dict[int, List[int]],
        augment: bool = False,
    ):
        self.motion = motion  # [N, W, 4E + 4], un-normalized
        self.bank_ids = bank_ids  # [N]
        self.offsets = offsets  # [K, J, 3], metres
        self.mean = mean  # [K, 4E + 4]
        self.std = std  # [K, 4E + 4]
        self.parents = parents  # [J]
        self.body_joints = body_joints  # manually labeled body parts: {part: [joints]}
        self.augment = augment

    @property
    def num_banks(self) -> int:
        return self.offsets.shape[0]

    def subset(self, indices: torch.Tensor, augment: bool) -> PANMotionDataset:
        """ The windows at `indices`, sharing this dataset's banks and statistics. """
        return PANMotionDataset(
            motion=self.motion[indices],
            bank_ids=self.bank_ids[indices],
            offsets=self.offsets,
            mean=self.mean,
            std=self.std,
            parents=self.parents,
            body_joints=self.body_joints,
            augment=augment,
        )

    def normalize(self, motion: torch.Tensor, bank_id: torch.Tensor) -> torch.Tensor:
        return (motion - self.mean[bank_id]) / self.std[bank_id]

    def __len__(self) -> int:
        return self.motion.shape[0]

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        bank_id = self.bank_ids[idx]
        motion = self.motion[idx]
        if self.augment and torch.rand(1).item() < 0.5:
            motion = motion.flip(0)
            motion = torch.cat([motion[:, :-4], -motion[:, -4:]], dim=-1)
        motion = self.normalize(motion, bank_id)
        return {"motion": motion, "bank_id": bank_id}


def fit_statistics(motion: torch.Tensor, bank_ids: torch.Tensor, num_banks: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """ Per-bank, per-channel mean / sample std over all of the given windows and frames of each bank. """
    mean = torch.zeros(num_banks, motion.shape[-1], dtype=motion.dtype)
    std = torch.ones(num_banks, motion.shape[-1], dtype=motion.dtype)
    for bank in range(num_banks):
        windows = motion[bank_ids == bank]
        if windows.shape[0] * windows.shape[1] < 2:
            raise ValueError(
                f"Skeleton bank {bank} has {windows.shape[0]} window(s) of {motion.shape[1]} frame(s) to fit its "
                f"statistics on; a std needs at least two frames."
            )
        mean[bank] = windows.mean(dim=(0, 1))
        bank_std = windows.var(dim=(0, 1)).sqrt()
        std[bank] = torch.where(bank_std < MIN_STD, torch.ones_like(bank_std), bank_std)
    return mean, std


def build_from_collections(collections: List[MotionCollection], config: PANDataConfig) -> PANMotionDataset:
    """
    Windows, skeleton banks and statistics of one domain; every collection shares one topology. The
    statistics here cover all windows; `split_holdout` replaces them with the training windows' own.
    """
    parents = collections[0].topology.parents
    body_joints = collections[0].topology.body_joints
    for collection in collections[1:]:
        if not torch.equal(collection.topology.parents, parents):
            raise ValueError("All sources in a group must share one skeleton topology")
        if collection.topology.body_joints != body_joints:
            raise ValueError("All sources in a group must share one set of labeled body parts")

    windows: List[torch.Tensor] = []
    bank_ids: List[int] = []
    banks: Dict[bytes, int] = {}
    offsets: List[torch.Tensor] = []

    for collection in collections:
        for clip in collection.motions:
            rotations, root_position = clip.joint_rotations, clip.root_position
            if config.target_fps is not None and clip.fps != config.target_fps:
                indices = resample_indices(rotations.shape[0], clip.fps, config.target_fps)
                rotations, root_position = rotations[indices], root_position[indices]
            if rotations.shape[0] < 2:
                continue  # A velocity needs two frames.

            channels = to_edge_channels(rotations, root_position, parents)
            starts = range(0, channels.shape[0] - config.sequence_length + 1, config.stride)
            if len(starts) == 0:
                continue  # A bank exists only with windows to fit its statistics on.

            # Exact equality, no rounding; adding 0.0 folds -0.0 into +0.0 before comparing bytes.
            key = (clip.offsets + 0.0).numpy().tobytes()
            bank = banks.setdefault(key, len(banks))
            if bank == len(offsets):
                offsets.append(clip.offsets)

            windows.extend(channels[start:start + config.sequence_length] for start in starts)
            bank_ids.extend([bank] * len(starts))

    if not windows:
        raise ValueError(f"No clip is long enough for a window of {config.sequence_length} frames")

    motion = torch.stack(windows)
    bank_id_tensor = torch.tensor(bank_ids, dtype=torch.long)
    mean, std = fit_statistics(motion, bank_id_tensor, len(offsets))

    return PANMotionDataset(
        motion=motion,
        bank_ids=bank_id_tensor,
        offsets=torch.stack(offsets),
        mean=mean,
        std=std,
        parents=parents,
        body_joints=body_joints,
    )


def split_holdout(dataset: PANMotionDataset, holdout_percent: int = 5) -> Tuple[PANMotionDataset, PANMotionDataset]:
    """
    (train, holdout): each bank's first windows, in order, train (at least one); only training samples are augmented.
    Both are normalized with statistics fit on the training windows alone; the holdout never contributes.
    """
    train_indices, holdout_indices = [], []
    for bank in range(dataset.num_banks):
        indices = (dataset.bank_ids == bank).nonzero().flatten()
        # Every bank keeps at least one training window: a single-window bank holds nothing out.
        num_train = max(1, indices.shape[0] * (100 - holdout_percent) // 100)
        train_indices.append(indices[:num_train])
        holdout_indices.append(indices[num_train:])

    train = dataset.subset(torch.cat(train_indices), augment=True)
    holdout = dataset.subset(torch.cat(holdout_indices), augment=False)
    train.mean, train.std = fit_statistics(train.motion, train.bank_ids, dataset.num_banks)
    holdout.mean, holdout.std = train.mean, train.std
    return train, holdout


def build_pan_splits(dataset_cfg: Dict[str, Any]) -> Tuple[Dict[str, PANMotionDataset], Dict[str, PANMotionDataset]]:
    """ {domain: train}, {domain: holdout} from the `dataset` section of the config. """
    train_datasets, holdout_datasets = {}, {}
    for name, group_cfg in dataset_cfg.items():
        config = PANDataConfig(**(group_cfg.get("params") or {}))
        collections = [build_adapter(source).load() for source in group_cfg["sources"]]

        dataset = build_from_collections(collections, config)
        print(f"[PANData] {name}: {len(dataset)} windows, {dataset.num_banks} skeleton banks")

        train_datasets[name], holdout_datasets[name] = split_holdout(dataset, config.holdout_percent)
    return train_datasets, holdout_datasets
