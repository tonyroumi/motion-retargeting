from __future__ import annotations

from typing import Dict, Iterator, List

import torch
from torch.utils.data import Sampler

from motion_retargeting.training.dataset import MotionDataset


class SkeletonBatchSampler(Sampler[List[int]]):
    """ Batches of `MotionDataset` windows, every batch of one source topology. """

    def __init__(self, dataset: MotionDataset, batch_size: int, shuffle: bool = True):
        self.batch_size = batch_size
        self.shuffle = shuffle

        bank_topology = [tuple(p.tolist()) for p in dataset.parents]
        groups: Dict[tuple, List[int]] = {}
        for idx, bank_id in enumerate(dataset.bank_ids.tolist()):
            groups.setdefault(bank_topology[bank_id], []).append(idx)
        self.groups = [torch.tensor(group, dtype=torch.long) for group in groups.values()]

    def __iter__(self) -> Iterator[List[int]]:
        batches = []
        for group in self.groups:
            order = group[torch.randperm(len(group))] if self.shuffle else group
            batches.extend(order[i:i + self.batch_size].tolist() for i in range(0, len(group), self.batch_size))
        if self.shuffle:
            batches = [batches[i] for i in torch.randperm(len(batches)).tolist()]
        return iter(batches)

    def __len__(self) -> int:
        return sum(-(-len(group) // self.batch_size) for group in self.groups)
