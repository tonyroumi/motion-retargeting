"""
DMP's data view: every clip as the rows the networks run on, built directly from the adapters'
MotionCollections.

Row e is edge e and carries the local rotation of the joint it ends at, joint e + 1. Two global rows follow:
the global rotation, which is the root joint's, and the global position, the root's XYZ with a zero fourth
channel. A skeleton of J joints so has J + 1 rows of 4 channels, whatever J is.

A "skeleton bank" is the set of clips whose offsets are exactly equal. Each bank has its own statistics for the
edge rows: its windows are split into train and holdout first, and the statistics are fit on its training windows
alone. The two global rows share one set of statistics across every bank of the domain (`share_root_statistics`),
fit on all training windows, with the global position measured in skeleton heights: a bank's position-row mean and
std are the shared ones times its own height. So normalizing divides the root position by the source bank's height,
and denormalizing onto another bank multiplies it by the target's, while the root rotation means the same on every
bank.

All data sources form one motion domain (`DMPDataset`): the banks of every skeleton topology among them. A batch
stacks windows of one topology, since topologies differ in their number of rows (`SkeletonBatchSampler`).

With `balance_sources`, the training windows are drawn afresh every epoch instead (`BalancedDMPDataset`): as many
from every source as the source with the most training windows has, at random start frames of its training frames.

With `reverse_probability`, every training window is played backwards (all of its rows' frames in reverse order)
with that probability each time it is fetched; the holdout never is, and the statistics are those of the fixed,
unreversed training windows.
"""

from __future__ import annotations

import bisect
from dataclasses import dataclass, replace
from typing import Any, Dict, Iterator, List, Optional, Tuple

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, Sampler

from motion_retargeting.data.adapters.factory import build_adapter
from motion_retargeting.data.representations.motion import MotionCollection

from .kinematics import skeleton_height

# A channel whose std falls below this is left unscaled (std 1).
MIN_STD = 1e-5


@dataclass
class DMPDataConfig:
    sequence_length: int = 64
    stride: int = 32
    target_fps: Optional[float] = 30.0
    holdout_percent: int = 5
    # Every source supplies as many training windows per epoch as the largest, drawn at random starts
    # (see `BalancedDMPDataset`); the holdout and the statistics stay as they are.
    balance_sources: bool = False
    # The probability that a training window is reversed in time each time it is fetched; 0 never reverses.
    reverse_probability: float = 0.5


def to_rows(joint_rotations: torch.Tensor, root_position: torch.Tensor) -> torch.Tensor:
    """ joint_rotations [T, J, 4] + root_position [T, 3] -> rows [T, J + 1, 4]: edges, global rotation, global position. """
    global_position = F.pad(root_position, (0, 1)).unsqueeze(1)
    return torch.cat([joint_rotations[:, 1:], joint_rotations[:, :1], global_position], dim=1)


def resample_indices(num_frames: int, fps: float, target_fps: float) -> torch.Tensor:
    """ The source frame nearest to each timestamp of the target rate, from time zero to the clip's end. """
    indices = torch.arange(0, num_frames, fps / target_fps, dtype=torch.float64).round().long()
    return indices.clamp(max=num_frames - 1)


@dataclass
class Clips:
    """ The clips a dataset's windows come from, and each window's clip and start frame. """
    banks: torch.Tensor          # [C], each clip's skeleton bank
    sources: torch.Tensor        # [C], each clip's data source, an index into the config's sources
    lengths: torch.Tensor        # [C], frames, at the target rate
    ends: torch.Tensor           # [C], the frames a training window may use: those before the clip's first held-out window
    window_clips: torch.Tensor   # [N], each window's clip
    window_starts: torch.Tensor  # [N], each window's start frame in its clip
    rows: Optional[List[torch.Tensor]] = None  # [F, J + 1, 4] per clip, un-normalized; kept only to draw windows from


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
        clips: Optional[Clips] = None,
    ):
        self.motion = motion  # [N, W, J + 1, 4], un-normalized
        self.bank_ids = bank_ids  # [N]
        self.offsets = offsets  # [K, J, 3], metres
        self.mean = mean  # [K, J + 1, 4]
        self.std = std  # [K, J + 1, 4]
        self.parents = parents  # [J]
        self.clips = clips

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
            clips=None if self.clips is None else replace(
                self.clips, window_clips=self.clips.window_clips[indices], window_starts=self.clips.window_starts[indices]
            ),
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


def build_from_collections(
    collections: List[MotionCollection],
    config: DMPDataConfig,
    sources: Optional[List[int]] = None,
) -> DMPMotionDataset:
    """
    Windows, skeleton banks and statistics of one skeleton topology, which every collection shares. The
    statistics here cover all windows; `split_holdout` replaces them with the training windows' own.
    `sources` are the collections' indices among the config's sources (by default their order here). The
    clips' rows are kept only with `config.balance_sources`.
    """
    parents = collections[0].topology.parents
    for collection in collections[1:]:
        if not torch.equal(collection.topology.parents, parents):
            raise ValueError("All collections of a DMPMotionDataset must share one skeleton topology")

    windows: List[torch.Tensor] = []
    bank_ids: List[int] = []
    banks: Dict[tuple, int] = {}
    offsets: List[torch.Tensor] = []
    clip_banks, clip_sources, clip_lengths, clip_rows = [], [], [], []
    window_clips: List[int] = []
    window_starts: List[int] = []

    for source, collection in zip(sources if sources is not None else range(len(collections)), collections):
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

            window_clips.extend([len(clip_lengths)] * len(starts))
            window_starts.extend(starts)
            clip_banks.append(bank)
            clip_sources.append(source)
            clip_lengths.append(rows.shape[0])
            if config.balance_sources:
                clip_rows.append(rows)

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
        clips=Clips(
            banks=torch.tensor(clip_banks, dtype=torch.long),
            sources=torch.tensor(clip_sources, dtype=torch.long),
            lengths=torch.tensor(clip_lengths, dtype=torch.long),
            ends=torch.tensor(clip_lengths, dtype=torch.long),
            window_clips=torch.tensor(window_clips, dtype=torch.long),
            window_starts=torch.tensor(window_starts, dtype=torch.long),
            rows=clip_rows if config.balance_sources else None,
        ),
    )


def split_holdout(dataset: DMPMotionDataset, holdout_percent: int = 5) -> Tuple[DMPMotionDataset, DMPMotionDataset]:
    """
    (train, holdout): each bank's first windows, in order, train (at least one) and its last ones are held out. Both are
    normalized with statistics fit on the training windows alone; the holdout never contributes. The training split's
    `clips.ends` stop each clip at its first held-out window.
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

    if train.clips is not None:
        held = holdout.clips
        ends = train.clips.lengths.scatter_reduce(0, held.window_clips, held.window_starts, "amin")
        train.clips = replace(train.clips, ends=ends)
    return train, holdout


def share_root_statistics(datasets: List[DMPMotionDataset]) -> None:
    """
    Replaces, in place, the statistics of the two global rows of every bank of `datasets` (every topology's training
    split) with one mean / std fit on all their windows and frames: the global rotation as it is, and the global
    position over its bank's skeleton height. A bank's position-row mean and std are the shared ones times its
    height; a channel whose shared std falls below `MIN_STD` is left unscaled (std 1), as in `fit_statistics`.
    """
    heights = [skeleton_height(dataset.offsets, dataset.parents.tolist()) for dataset in datasets]  # [K] each
    rotation = torch.cat([dataset.motion[:, :, -2].reshape(-1, 4) for dataset in datasets])
    position = torch.cat([
        (dataset.motion[:, :, -1] / height[dataset.bank_ids][:, None, None]).reshape(-1, 4)
        for dataset, height in zip(datasets, heights)
    ])

    rotation_std, position_std = rotation.std(dim=0), position.std(dim=0)
    rotation_std = torch.where(rotation_std < MIN_STD, torch.ones_like(rotation_std), rotation_std)
    position_unscaled = position_std < MIN_STD
    for dataset, height in zip(datasets, heights):
        dataset.mean[:, -2] = rotation.mean(dim=0)
        dataset.std[:, -2] = rotation_std
        dataset.mean[:, -1] = position.mean(dim=0) * height[:, None]
        dataset.std[:, -1] = torch.where(position_unscaled, torch.ones_like(position_std), position_std * height[:, None])


class DMPDataset(Dataset):
    """
    The one motion domain: the windows of every skeleton topology (`skeletons`, one `DMPMotionDataset` each), with
    the banks of all of them numbered in that order (see `config.DomainSpec`). Each sample is that of its
    topology's dataset, its "bank_id" the bank's number in the domain.
    """

    def __init__(
        self,
        skeletons: List[DMPMotionDataset],
        source_names: Optional[List[str]] = None,
        reverse_probability: float = 0.0,
    ):
        self.skeletons = skeletons
        # Set on the training split only (see `DMPDataConfig.reverse_probability`).
        self.reverse_probability = reverse_probability
        # The config's data sources, which `Clips.sources` index.
        self.source_names = source_names
        # Each topology's first bank, in the numbering of the domain.
        self.bank_starts = [0]
        for skeleton in skeletons[:-1]:
            self.bank_starts.append(self.bank_starts[-1] + skeleton.num_banks)

    def sizes(self) -> List[int]:
        """ The number of windows of each topology. """
        return [len(skeleton) for skeleton in self.skeletons]

    @property
    def window_starts(self) -> List[int]:
        """ Each topology's first window, in the numbering of the domain. """
        starts = [0]
        for size in self.sizes()[:-1]:
            starts.append(starts[-1] + size)
        return starts

    def resample(self) -> None:
        """ Draw this epoch's windows (`SkeletonBatchSampler` calls it per epoch). Fixed windows need none. """

    def first_samples(self) -> List[Dict[str, torch.Tensor]]:
        """
        The first window of every data source that has one, in the order of the sources, each as a batch of one with
        its "source", the index into `source_names`.
        """
        samples, offset = {}, 0
        for skeleton, size in zip(self.skeletons, self.sizes()):
            if skeleton.clips is not None:
                window_sources = skeleton.clips.sources[skeleton.clips.window_clips]
                for source in window_sources.unique().tolist():
                    if source not in samples:
                        index = offset + int((window_sources == source).nonzero()[0])
                        samples[source] = {key: value[None] for key, value in self[index].items()}
                        samples[source]["source"] = torch.tensor([source])
            offset += size
        return [samples[source] for source in sorted(samples)]

    @property
    def num_banks(self) -> int:
        return sum(skeleton.num_banks for skeleton in self.skeletons)

    def __len__(self) -> int:
        return sum(self.sizes())

    def augment(self, motion: torch.Tensor) -> torch.Tensor:
        """ [W, J + 1, 4] -> the window reversed in time with probability `reverse_probability`, drawn from torch's global random state. """
        if self.reverse_probability > 0 and torch.rand(()) < self.reverse_probability:
            return motion.flip(0)
        return motion

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        starts = self.window_starts
        skeleton = bisect.bisect_right(starts, idx) - 1
        item = self.skeletons[skeleton][idx - starts[skeleton]]
        return {"motion": self.augment(item["motion"]), "bank_id": item["bank_id"] + self.bank_starts[skeleton]}


class BalancedDMPDataset(DMPDataset):
    """
    The training windows with every data source balanced. Every epoch (`resample`) each source draws
    `samples_per_source` windows, as many as the source with the most fixed training windows has, the largest
    included. A window starts at a uniformly random frame of a clip's training frames, those before its first
    held-out window (`Clips.ends`), and a clip is drawn in proportion to its number of such starts, so every start
    of a source is equally likely. The draws use torch's global random state.

    The fixed training windows of `skeletons` keep their statistics, which normalize the drawn windows; nothing is
    drawn from the holdout.
    """

    def __init__(
        self,
        skeletons: List[DMPMotionDataset],
        window: int,
        source_names: Optional[List[str]] = None,
        reverse_probability: float = 0.0,
    ):
        super().__init__(skeletons, source_names, reverse_probability)
        self.window = window

        counts: Dict[int, int] = {}
        usable: Dict[int, int] = {}
        for skeleton in skeletons:
            clips = skeleton.clips
            for source in clips.sources.unique().tolist():
                counts[source] = counts.get(source, 0) + int((clips.sources[clips.window_clips] == source).sum())
                usable[source] = usable.get(source, 0) + int(self.num_starts(clips)[clips.sources == source].sum())
        name = lambda source: source_names[source] if source_names else str(source)
        for source, starts in usable.items():
            if starts == 0:
                raise ValueError(f"Source {name(source)} has no training frames for a window of {window} frames")

        self.training_windows = {name(source): count for source, count in sorted(counts.items())}
        self.samples_per_source = max(counts.values())
        # This epoch's windows of each topology: (clip, start frame), [n] each.
        self.drawn: List[Tuple[torch.Tensor, torch.Tensor]] = []
        self.resample()

    def num_starts(self, clips: Clips) -> torch.Tensor:
        """ [C], the number of start frames of a window within each clip's training frames. """
        return (clips.ends - self.window + 1).clamp(min=0)

    def resample(self) -> None:
        self.drawn = []
        for skeleton in self.skeletons:
            clips = skeleton.clips
            num_starts = self.num_starts(clips)
            drawn_clips, drawn_starts = [], []
            for source in clips.sources.unique().tolist():
                weights = torch.where(clips.sources == source, num_starts, 0).double()
                clip = torch.multinomial(weights, self.samples_per_source, replacement=True)
                start = (torch.rand(self.samples_per_source, dtype=torch.float64) * num_starts[clip]).long()
                drawn_clips.append(clip)
                drawn_starts.append(torch.minimum(start, num_starts[clip] - 1))
            self.drawn.append((torch.cat(drawn_clips), torch.cat(drawn_starts)))

    def sizes(self) -> List[int]:
        return [clips.shape[0] for clips, _ in self.drawn]

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        starts = self.window_starts
        index = bisect.bisect_right(starts, idx) - 1
        skeleton, (clips, frames) = self.skeletons[index], self.drawn[index]
        clip, start = int(clips[idx - starts[index]]), int(frames[idx - starts[index]])

        bank = skeleton.clips.banks[clip]
        motion = skeleton.clips.rows[clip][start:start + self.window]
        motion = (motion - skeleton.mean[bank]) / skeleton.std[bank]
        return {"motion": self.augment(motion), "bank_id": bank + self.bank_starts[index]}


class SkeletonBatchSampler(Sampler[List[int]]):
    """
    Batches of `DMPDataset` windows, every batch of one skeleton topology. Each window is in one batch per epoch. With
    `shuffle`, every topology's windows are shuffled and the batches of all topologies come in a random order; without
    it, in order. Every epoch starts by having the dataset draw its windows (`DMPDataset.resample`).
    """

    def __init__(self, dataset: DMPDataset, batch_size: int, shuffle: bool = True):
        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle

    def __iter__(self) -> Iterator[List[int]]:
        self.dataset.resample()
        batches = []
        for size, start in zip(self.dataset.sizes(), self.dataset.window_starts):
            order = torch.randperm(size) if self.shuffle else torch.arange(size)
            batches.extend((start + order[i:i + self.batch_size]).tolist() for i in range(0, size, self.batch_size))
        if self.shuffle:
            batches = [batches[i] for i in torch.randperm(len(batches)).tolist()]
        return iter(batches)

    def __len__(self) -> int:
        return sum(-(-size // self.batch_size) for size in self.dataset.sizes())


def build_dmp_splits(dataset_cfg: Dict[str, Any]) -> Tuple[DMPDataset, DMPDataset]:
    """
    (train, holdout) from the `dataset` section of the config: `sources`, every data source of the one motion
    domain, and `params` (`DMPDataConfig`). Sources of the same skeleton topology share its dataset, and the
    topologies come in the order of the sources that first have them. With `balance_sources` the training split is a
    `BalancedDMPDataset`; the holdout is the same either way. Only the training split reverses windows
    (`reverse_probability`).
    """
    config = DMPDataConfig(**(dataset_cfg.get("params") or {}))

    sources = list(dataset_cfg["sources"])
    topologies: List[Tuple[List[str], List[MotionCollection]]] = []
    for source in sources:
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
        dataset = build_from_collections(collections, config, [sources.index(name) for name in names])
        print(f"[DMPData] {', '.join(names)}: {len(dataset)} windows, {dataset.num_banks} skeleton banks")

        train, holdout = split_holdout(dataset, config.holdout_percent)
        train_datasets.append(train)
        holdout_datasets.append(holdout)
    # The holdout shares the training split's statistics, so it gets the shared root rows too.
    share_root_statistics(train_datasets)

    if not config.balance_sources:
        return DMPDataset(train_datasets, sources, config.reverse_probability), DMPDataset(holdout_datasets, sources)

    train = BalancedDMPDataset(train_datasets, config.sequence_length, sources, config.reverse_probability)
    for name, count in train.training_windows.items():
        print(f"[DMPData] balance_sources: {name}: {count} training windows -> {train.samples_per_source} random windows per epoch")
    return train, DMPDataset(holdout_datasets, sources)
