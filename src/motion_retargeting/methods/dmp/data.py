"""
DMP's data view: every clip as the rows the networks run on, built directly from the adapters'
MotionCollections.

Row e is edge e and carries the local rotation of the joint it ends at, joint e + 1. Two global rows follow:
the global rotation, which is the root joint's, and the global position, the root's XYZ with a zero fourth
channel. A skeleton of J joints so has J + 1 rows of 4 channels, whatever J is.

A "skeleton bank" is the set of clips whose offsets are exactly equal. Each bank has its own statistics:
its windows are split into train and holdout first, and the statistics are fit on its training windows alone.

All data sources form one motion domain (`DMPDataset`): the banks of every skeleton topology among them. A batch
stacks windows of one topology, since topologies differ in their number of rows (`SkeletonBatchSampler`).
"""

from __future__ import annotations

import bisect
from dataclasses import dataclass
from typing import Any, Dict, Iterator, List, Optional, Tuple

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, Sampler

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
    The windows of one skeleton topology. Each sample is a window of one skeleton bank:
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
    Windows, skeleton banks and statistics of one skeleton topology, which every collection shares. The
    statistics here cover all windows; `split_holdout` replaces them with the training windows' own.
    """
    parents = collections[0].topology.parents
    for collection in collections[1:]:
        if not torch.equal(collection.topology.parents, parents):
            raise ValueError("All collections of a DMPMotionDataset must share one skeleton topology")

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


class DMPDataset(Dataset):
    """
    The one motion domain: the windows of every skeleton topology (`skeletons`, one `DMPMotionDataset` each), with
    the banks of all of them numbered in that order (see `config.DomainSpec`). Each sample is that of its
    topology's dataset, its "bank_id" the bank's number in the domain.
    """

    def __init__(self, skeletons: List[DMPMotionDataset]):
        self.skeletons = skeletons
        # Each topology's first window and first bank, in the numbering of the domain.
        self.window_starts = [0]
        self.bank_starts = [0]
        for skeleton in skeletons[:-1]:
            self.window_starts.append(self.window_starts[-1] + len(skeleton))
            self.bank_starts.append(self.bank_starts[-1] + skeleton.num_banks)

    @property
    def num_banks(self) -> int:
        return sum(skeleton.num_banks for skeleton in self.skeletons)

    def __len__(self) -> int:
        return sum(len(skeleton) for skeleton in self.skeletons)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        skeleton = bisect.bisect_right(self.window_starts, idx) - 1
        item = self.skeletons[skeleton][idx - self.window_starts[skeleton]]
        return {"motion": item["motion"], "bank_id": item["bank_id"] + self.bank_starts[skeleton]}


class SkeletonBatchSampler(Sampler[List[int]]):
    """
    Batches of `DMPDataset` windows, every batch of one skeleton topology. Each window is in one batch per epoch. With
    `shuffle`, every topology's windows are shuffled and the batches of all topologies come in a random order; without
    it, in order.
    """

    def __init__(self, dataset: DMPDataset, batch_size: int, shuffle: bool = True):
        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle

    def __iter__(self) -> Iterator[List[int]]:
        batches = []
        for skeleton, start in zip(self.dataset.skeletons, self.dataset.window_starts):
            order = torch.randperm(len(skeleton)) if self.shuffle else torch.arange(len(skeleton))
            batches.extend((start + order[i:i + self.batch_size]).tolist() for i in range(0, len(skeleton), self.batch_size))
        if self.shuffle:
            batches = [batches[i] for i in torch.randperm(len(batches)).tolist()]
        return iter(batches)

    def __len__(self) -> int:
        return sum(-(-len(skeleton) // self.batch_size) for skeleton in self.dataset.skeletons)


def build_dmp_splits(dataset_cfg: Dict[str, Any]) -> Tuple[DMPDataset, DMPDataset]:
    """
    (train, holdout) from the `dataset` section of the config: `sources`, every data source of the one motion
    domain, and `params` (`DMPDataConfig`). Sources of the same skeleton topology share its dataset, and the
    topologies come in the order of the sources that first have them.
    """
    config = DMPDataConfig(**(dataset_cfg.get("params") or {}))

    topologies: List[Tuple[List[str], List[MotionCollection]]] = []
    for source in dataset_cfg["sources"]:
        collection = build_adapter(source).load()
        for names, collections in topologies:
            if torch.equal(collections[0].topology.parents, collection.topology.parents):
                names.append(source)
                collections.append(collection)
                break
        else:
            topologies.append(([source], [collection]))

    train_datasets, holdout_datasets = [], []
    for names, collections in topologies:
        dataset = build_from_collections(collections, config)
        print(f"[DMPData] {', '.join(names)}: {len(dataset)} windows, {dataset.num_banks} skeleton banks")

        train, holdout = split_holdout(dataset, config.holdout_percent)
        train_datasets.append(train)
        holdout_datasets.append(holdout)
    return DMPDataset(train_datasets), DMPDataset(holdout_datasets)
