"""
DMP configuration. The domain spec and the method parameters are SAN's (`DomainSpec`, `SANConfig`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict

from motion_retargeting.modules.discriminators import MotionDiscriminatorConfig

from .networks import MessagePassingConfig


@dataclass
class MessagePassingBlocksConfig:
    """ The message passing of a network's two blocks. """
    block1: MessagePassingConfig
    block2: MessagePassingConfig

    @classmethod
    def from_dict(cls, cfg: Dict[str, Any]) -> MessagePassingBlocksConfig:
        return cls(
            block1=MessagePassingConfig(**cfg["block1"]),
            block2=MessagePassingConfig(**cfg["block2"]),
        )


def default_motion_encoder() -> MessagePassingBlocksConfig:
    """ Convolutional message passing with SAN's temporal kernel, stride and channels. """
    return MessagePassingBlocksConfig(
        block1=MessagePassingConfig(
            in_channels_per_joint=4,
            out_channels_per_joint=8,
            offset_in_channels_per_joint=3,
            kernel_size=15,
            stride=2,
        ),
        block2=MessagePassingConfig(
            in_channels_per_joint=8,
            out_channels_per_joint=16,
            offset_in_channels_per_joint=6,
            kernel_size=15,
            stride=2,
        ),
    )


def default_offset_encoder() -> MessagePassingBlocksConfig:
    """ Static message passing over a [B, rows * 3, 1] input. """
    return MessagePassingBlocksConfig(
        block1=MessagePassingConfig(in_channels_per_joint=3, out_channels_per_joint=6),
        block2=MessagePassingConfig(in_channels_per_joint=6, out_channels_per_joint=12),
    )


def default_motion_decoder() -> MessagePassingBlocksConfig:
    return MessagePassingBlocksConfig(
        block1=MessagePassingConfig(
            in_channels_per_joint=16,
            out_channels_per_joint=8,
            offset_in_channels_per_joint=6,
            kernel_size=15,
        ),
        block2=MessagePassingConfig(
            in_channels_per_joint=8,
            out_channels_per_joint=4,
            offset_in_channels_per_joint=3,
            kernel_size=15,
        ),
    )


@dataclass
class DMPModelConfig:
    motion_encoder: MessagePassingBlocksConfig = field(default_factory=default_motion_encoder)
    offset_encoder: MessagePassingBlocksConfig = field(default_factory=default_offset_encoder)
    motion_decoder: MessagePassingBlocksConfig = field(default_factory=default_motion_decoder)
    motion_discriminator: MotionDiscriminatorConfig = field(default_factory=MotionDiscriminatorConfig)

    @classmethod
    def from_dict(cls, cfg: Dict[str, Any]) -> DMPModelConfig:
        """ Build from the `method.model` section of the YAML config; missing sections keep their defaults. """
        sections = {
            "motion_encoder": MessagePassingBlocksConfig.from_dict,
            "offset_encoder": MessagePassingBlocksConfig.from_dict,
            "motion_decoder": MessagePassingBlocksConfig.from_dict,
            "motion_discriminator": lambda section: MotionDiscriminatorConfig(**section),
        }
        return cls(**{name: build(cfg[name]) for name, build in sections.items() if name in cfg})
