"""
DMP configuration.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Dict, Optional, Tuple

import torch

from .networks import BlockConfig, PatchDiscriminatorConfig

if TYPE_CHECKING:
    from .data import DMPDataset, DMPMotionDataset


@dataclass(frozen=True)
class SkeletonSpec:
    """ One skeleton topology and its skeleton banks. """
    parents: torch.Tensor  # [J], root first with parent -1
    offsets: torch.Tensor  # [K, J, 3], metres
    mean: torch.Tensor     # [K, J + 1, 4]
    std: torch.Tensor      # [K, J + 1, 4]

    @property
    def num_joints(self) -> int:
        return self.parents.shape[0]

    @property
    def num_banks(self) -> int:
        return self.offsets.shape[0]

    def to(self, device: torch.device) -> SkeletonSpec:
        """ The banks on `device`. The topology stays on the CPU, where the graph is computed from it. """
        return replace(self, offsets=self.offsets.to(device), mean=self.mean.to(device), std=self.std.to(device))

    @classmethod
    def from_dataset(cls, dataset: DMPMotionDataset) -> SkeletonSpec:
        return cls(parents=dataset.parents, offsets=dataset.offsets, mean=dataset.mean, std=dataset.std)


@dataclass(frozen=True)
class DomainSpec:
    """
    The one motion domain: every skeleton topology of the data sources, with its skeleton banks. A bank id numbers
    the banks of all topologies, topology after topology: those of `skeletons[0]` first, then those of
    `skeletons[1]`, and so on.
    """
    skeletons: Tuple[SkeletonSpec, ...]
    # The data sources, and each bank's source as an index into them, [K] (for visualizing per source).
    sources: Tuple[str, ...] = ()
    bank_sources: Optional[torch.Tensor] = None

    @property
    def num_banks(self) -> int:
        return sum(skeleton.num_banks for skeleton in self.skeletons)

    @property
    def max_joints(self) -> int:
        return max(skeleton.num_joints for skeleton in self.skeletons)

    def locate(self, bank_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """ Bank ids [B] -> (the topology of each, its bank id within that topology's banks), [B] each. """
        sizes = torch.tensor([skeleton.num_banks for skeleton in self.skeletons], device=bank_ids.device)
        starts = torch.cumsum(sizes, dim=0) - sizes
        skeletons = torch.bucketize(bank_ids, starts, right=True) - 1
        return skeletons, bank_ids - starts[skeletons]

    def to(self, device: torch.device) -> DomainSpec:
        return replace(self, skeletons=tuple(skeleton.to(device) for skeleton in self.skeletons))

    @classmethod
    def from_dataset(cls, dataset: DMPDataset) -> DomainSpec:
        skeletons = tuple(SkeletonSpec.from_dataset(skeleton) for skeleton in dataset.skeletons)
        if dataset.source_names is None or any(skeleton.clips is None for skeleton in dataset.skeletons):
            return cls(skeletons=skeletons)

        # A bank's source is its first clip's.
        bank_sources = [
            int(skeleton.clips.sources[(skeleton.clips.banks == bank).nonzero()[0]])
            for skeleton in dataset.skeletons
            for bank in range(skeleton.num_banks)
        ]
        return cls(skeletons=skeletons, sources=tuple(dataset.source_names), bank_sources=torch.tensor(bank_sources))


@dataclass
class DMPConfig:
    # Adam betas of both optimizers
    betas: Tuple[float, float] = (0.9, 0.999)

    # Loss weights
    reconstruction_lambda: float = 1.0
    position_lambda: float = 100.0
    # On the root's position over the skeleton height
    root_position_lambda: float = 250.0
    latent_consistency_lambda: float = 1.0
    # On per-frame end-effector displacements over the skeleton height, which are small
    end_effector_lambda: float = 2000.0
    adversarial_lambda: float = 1.0

    # Past fakes the discriminator update mixes in (0: none)
    replay_buffer_size: int = 50


@dataclass
class BlocksConfig:
    """ A network's two blocks. """
    block1: BlockConfig
    block2: BlockConfig

    @classmethod
    def from_dict(cls, cfg: Dict[str, Any]) -> BlocksConfig:
        return cls(block1=BlockConfig(**cfg["block1"]), block2=BlockConfig(**cfg["block2"]))


def default_offset_encoder() -> BlocksConfig:
    """ Static: each edge's XYZ offset in, one frame. """
    return BlocksConfig(
        block1=BlockConfig(in_channels=3, out_channels=16),
        block2=BlockConfig(in_channels=16, out_channels=32),
    )


def default_motion_encoder() -> BlocksConfig:
    """ Convolutional over time, each block halving the frames. Block i is injected the offsets of stage i. """
    return BlocksConfig(
        block1=BlockConfig(in_channels=4, out_channels=32, offset_channels=3, kernel_size=15, time_scale=2),
        block2=BlockConfig(in_channels=32, out_channels=64, offset_channels=16, kernel_size=15, time_scale=2),
    )


def default_motion_decoder() -> BlocksConfig:
    """
    The motion encoder mirrored: each block doubles the frames and is injected the offsets of its stage. The last
    block's messages are 32 wide rather than its 4 output channels.
    """
    return BlocksConfig(
        block1=BlockConfig(in_channels=64, out_channels=32, offset_channels=16, kernel_size=15, time_scale=2),
        block2=BlockConfig(
            in_channels=32, out_channels=4, offset_channels=3, kernel_size=15, time_scale=2, hidden_channels=32
        ),
    )


@dataclass
class DMPModelConfig:
    offset_encoder: BlocksConfig = field(default_factory=default_offset_encoder)
    motion_encoder: BlocksConfig = field(default_factory=default_motion_encoder)
    motion_decoder: BlocksConfig = field(default_factory=default_motion_decoder)
    motion_discriminator: PatchDiscriminatorConfig = field(default_factory=PatchDiscriminatorConfig)

    @classmethod
    def from_dict(cls, cfg: Dict[str, Any]) -> DMPModelConfig:
        """ Build from the `method.model` section of the YAML config; missing sections keep their defaults. """
        sections = {
            "offset_encoder": BlocksConfig.from_dict,
            "motion_encoder": BlocksConfig.from_dict,
            "motion_decoder": BlocksConfig.from_dict,
            "motion_discriminator": lambda section: PatchDiscriminatorConfig(**section),
        }
        return cls(**{name: build(cfg[name]) for name, build in sections.items() if name in cfg})
