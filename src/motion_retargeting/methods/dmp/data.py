"""
DMP's data view: every clip as the rows the networks run on, built directly from the adapters'
MotionCollections.

Row e is edge e and carries the local rotation of the joint it ends at, joint e + 1. Two global rows follow:
the global rotation, which is the root joint's, and the global position, the root's XYZ with a zero fourth
channel. A skeleton of J joints so has J + 1 rows of 4 channels, whatever J is.

A "skeleton bank" is the set of clips whose offsets are exactly equal. Each bank has its own statistics:
its windows are split into train and holdout first, and the statistics are fit on its training windows alone.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from motion_retargeting.data.adapters.factory import build_adapter
from motion_retargeting.data.representations.motion import MotionCollection

# A channel whose std falls below this is left unscaled (std 1).
MIN_STD = 1e-5


@dataclass
class DMPDataConfig:
    sequence_length: int = 64
    stride: int = 32
    target_fps: Optional[float] = 30.0
    holdout_percent: int = 5


def to_rows(joint_rotations: torch.Tensor, root_position: torch.Tensor) -> torch.Tensor:
    """ joint_rotations [T, J, 4] + root_position [T, 3] -> rows [T, J + 1, 4]: edges, global rotation, global position. """
    global_position = F.pad(root_position, (0, 1)).unsqueeze(1)
    return torch.cat([joint_rotations[:, 1:], joint_rotations[:, :1], global_position], dim=1)


def resample_indices(num_frames: int, fps: float, target_fps: float) -> torch.Tensor:
    """ The source frame nearest to each timestamp of the target rate, from time zero to the clip's end. """
    indices = torch.arange(0, num_frames, fps / target_fps, dtype=torch.float64).round().long()
    return indices.clamp(max=num_frames - 1)


class DMPMotionDataset(Dataset):
    """
    Each sample is a window of one skeleton bank:
      - motion:   [W, J + 1, 4], z-score normalized per channel with its bank's statistics
      - bank_id:  scalar long, index into `offsets` / `mean` / `std`
    """

    def __init__(
        self,
        motion: torch.Tensor,
        bank_ids: torch.Tensor,
        offsets: torch.Tensor,
        mean: torch.Tensor,
        std: torch.Tensor,
        parents: torch.Tensor,
    ):
        self.motion = motion  # [N, W, J + 1, 4], un-normalized
        self.bank_ids = bank_ids  # [N]
        self.offsets = offsets  # [K, J, 3], metres
        self.mean = mean  # [K, J + 1, 4]
        self.std = std  # [K, J + 1, 4]
        self.parents = parents  # [J]

    @property
    def num_banks(self) -> int:
        return self.offsets.shape[0]

    def subset(self, indices: torch.Tensor) -> DMPMotionDataset:
        """ The windows at `indices`, sharing this dataset's banks and statistics. """
        return DMPMotionDataset(
            motion=self.motion[indices],
            bank_ids=self.bank_ids[indices],
            offsets=self.offsets,
            mean=self.mean,
            std=self.std,
            parents=self.parents,
        )

    def __len__(self) -> int:
        return self.motion.shape[0]

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        bank_id = self.bank_ids[idx]
        return {"motion": (self.motion[idx] - self.mean[bank_id]) / self.std[bank_id], "bank_id": bank_id}


def fit_statistics(motion: torch.Tensor, bank_ids: torch.Tensor, num_banks: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """ Per-bank, per-channel mean / std over all of the given windows and frames of each bank: [K, J + 1, 4] each. """
    mean = torch.zeros(num_banks, *motion.shape[2:], dtype=motion.dtype)
    std = torch.ones_like(mean)
    for bank in range(num_banks):
        windows = motion[bank_ids == bank]
        if windows.shape[0] * windows.shape[1] < 2:
            raise ValueError(
                f"Skeleton bank {bank} has {windows.shape[0]} window(s) of {motion.shape[1]} frame(s) to fit its "
                f"statistics on; a std needs at least two frames."
            )
        mean[bank] = windows.mean(dim=(0, 1))
        bank_std = windows.std(dim=(0, 1))
        std[bank] = torch.where(bank_std < MIN_STD, torch.ones_like(bank_std), bank_std)
    return mean, std


def build_from_collections(collections: List[MotionCollection], config: DMPDataConfig) -> DMPMotionDataset:
    """
    Windows, skeleton banks and statistics of one domain; every collection shares one topology. The
    statistics here cover all windows; `split_holdout` replaces them with the training windows' own.
    """
    parents = collections[0].topology.parents
    for collection in collections[1:]:
        if not torch.equal(collection.topology.parents, parents):
            raise ValueError("All sources in a group must share one skeleton topology")

    windows: List[torch.Tensor] = []
    bank_ids: List[int] = []
    banks: Dict[tuple, int] = {}
    offsets: List[torch.Tensor] = []

    for collection in collections:
        for clip in collection.motions:
            rows = to_rows(clip.joint_rotations, clip.root_position)
            if config.target_fps is not None and clip.fps != config.target_fps:
                rows = rows[resample_indices(rows.shape[0], clip.fps, config.target_fps)]

            starts = range(0, rows.shape[0] - config.sequence_length + 1, config.stride)
            if len(starts) == 0:
                continue  # A bank exists only with windows to fit its statistics on.

            bank = banks.setdefault(tuple(clip.offsets.flatten().tolist()), len(banks))
            if bank == len(offsets):
                offsets.append(clip.offsets)

            windows.extend(rows[start:start + config.sequence_length] for start in starts)
            bank_ids.extend([bank] * len(starts))

    if not windows:
        raise ValueError(f"No clip is long enough for a window of {config.sequence_length} frames")

    motion = torch.stack(windows)
    bank_id_tensor = torch.tensor(bank_ids, dtype=torch.long)
    mean, std = fit_statistics(motion, bank_id_tensor, len(offsets))

    return DMPMotionDataset(
        motion=motion,
        bank_ids=bank_id_tensor,
        offsets=torch.stack(offsets),
        mean=mean,
        std=std,
        parents=parents,
    )


def split_holdout(dataset: DMPMotionDataset, holdout_percent: int = 5) -> Tuple[DMPMotionDataset, DMPMotionDataset]:
    """
    (train, holdout): each bank's first windows, in order, train (at least one) and its last ones are held out. Both are
    normalized with statistics fit on the training windows alone; the holdout never contributes.
    """
    train_indices, holdout_indices = [], []
    for bank in range(dataset.num_banks):
        indices = (dataset.bank_ids == bank).nonzero().flatten()
        # Every bank keeps at least one training window: a single-window bank holds nothing out.
        num_train = max(1, indices.shape[0] * (100 - holdout_percent) // 100)
        train_indices.append(indices[:num_train])
        holdout_indices.append(indices[num_train:])

    train, holdout = dataset.subset(torch.cat(train_indices)), dataset.subset(torch.cat(holdout_indices))
    train.mean, train.std = fit_statistics(train.motion, train.bank_ids, dataset.num_banks)
    holdout.mean, holdout.std = train.mean, train.std
    return train, holdout


def build_dmp_splits(dataset_cfg: Dict[str, Any]) -> Tuple[Dict[str, DMPMotionDataset], Dict[str, DMPMotionDataset]]:
    """ {domain: train}, {domain: holdout} from the `dataset` section of the config. """
    train_datasets, holdout_datasets = {}, {}
    for name, group_cfg in dataset_cfg.items():
        config = DMPDataConfig(**(group_cfg.get("params") or {}))
        collections = [build_adapter(source).load() for source in group_cfg["sources"]]

        dataset = build_from_collections(collections, config)
        print(f"[DMPData] {name}: {len(dataset)} windows, {dataset.num_banks} skeleton banks")

        train_datasets[name], holdout_datasets[name] = split_holdout(dataset, config.holdout_percent)
    return train_datasets, holdout_datasets
