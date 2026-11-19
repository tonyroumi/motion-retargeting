"""
DMP's networks: an encoder, a decoder and a discriminator built without a skeleton. The graph they run
on is an argument of `forward` (a `Stage` of `graph.skeleton_graph`), so one instance of each serves every
skeleton.

Features are [B, C, R, T]: C channels for each of a graph's R rows over T frames, with T = 1 for static
offsets.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import List, Optional

import torch
import torch.nn.functional as F
from torch import nn

from .graph import NEIGHBOR_SETS, Stage


@dataclass
class BlockConfig:
    in_channels: int
    out_channels: int
    offset_channels: int = 0  # Channels of the encoded offsets injected into the block (0: none)
    kernel_size: int = 1      # 1: static; larger (odd): convolutional over time
    time_scale: int = 1       # Encoder blocks downsample time by it, decoder blocks upsample by it


@dataclass
class PatchDiscriminatorConfig:
    hidden_dim: int = 256
    kernel_size: int = 15


class NeighborAggregation(nn.Module):
    """
    Combines the features of each row's neighbor sets into one vector for that row: every set is averaged,
    whatever its size, and the averages are concatenated. One convolution over time, shared by all rows,
    then maps that vector to the row's output.

    The neighbor sets are an argument of `forward` and nothing about a graph is kept here. The weights are
    sized by channels alone, so the rows and their neighbors may differ from one call to the next.
    """

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 1, stride: int = 1):
        super().__init__()

        self.conv = nn.Conv2d(
            len(NEIGHBOR_SETS) * in_channels,
            out_channels,
            kernel_size=(1, kernel_size),
            stride=(1, stride),
            padding=(0, kernel_size // 2),
            padding_mode="reflect",
        )

    def forward(self, x: torch.Tensor, neighbors: torch.Tensor) -> torch.Tensor:
        """
        x:         [B, C, R, T]
        neighbors: [S, R, R], entry [s, r] holding the averaging weights of set s of row r
        """
        combined = torch.einsum("srn,bcnt->bscrt", neighbors, x)
        return self.conv(combined.flatten(1, 2))


class GroupPool(nn.Module):
    """ Averages the rows of each pooling group into one row. The groups are an argument of `forward`. """

    def forward(self, x: torch.Tensor, groups: torch.Tensor) -> torch.Tensor:
        """ x: [B, C, R, T], groups: [R_pooled, R] -> [B, C, R_pooled, T] """
        return torch.einsum("pr,bcrt->bcpt", groups, x)


class GroupUnpool(nn.Module):
    """ Copies each row back onto the rows of its pooling group. The groups are an argument of `forward`. """

    def forward(self, x: torch.Tensor, groups: torch.Tensor) -> torch.Tensor:
        """ x: [B, C, R_pooled, T], groups: [R_pooled, R] -> [B, C, R, T] """
        return torch.einsum("pr,bcpt->bcrt", (groups > 0).to(x.dtype), x)


def inject(x: torch.Tensor, offset: Optional[torch.Tensor]) -> torch.Tensor:
    """ Appends each row's static offset features, [B, C_offset, R, 1], to its features on every frame. """
    if offset is None:
        return x
    return torch.cat([x, offset.expand(-1, -1, -1, x.shape[-1])], dim=1)


class EncoderBlock(nn.Module):
    """ NeighborAggregation -> GroupPool -> LeakyReLU, on the stage passed to `forward`. """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        offset_channels: int = 0,
        kernel_size: int = 1,
        time_scale: int = 1,
    ):
        super().__init__()

        self.aggregation = NeighborAggregation(in_channels + offset_channels, out_channels, kernel_size, stride=time_scale)
        self.pool = GroupPool()
        self.activation = nn.LeakyReLU(negative_slope=0.2)

    def forward(self, x: torch.Tensor, stage: Stage, offset: Optional[torch.Tensor] = None) -> torch.Tensor:
        y = self.aggregation(inject(x, offset), stage.neighbors)
        return self.activation(self.pool(y, stage.groups))


class Encoder(nn.Module):
    """
    Two blocks, one per pooling operation, taking a skeleton's features from its own edges to its primitive
    graph. Static (kernel 1) it encodes the offsets, and convolutional over time it encodes the motion.
    """

    def __init__(self, block1: BlockConfig, block2: BlockConfig):
        super().__init__()

        self.block1 = EncoderBlock(**asdict(block1))
        self.block2 = EncoderBlock(**asdict(block2))

    def forward(
        self,
        x: torch.Tensor,
        stages: List[Stage],
        offsets: Optional[List[torch.Tensor]] = None,
    ) -> List[torch.Tensor]:
        """
        x:       [B, C, R, T] on the skeleton's own graph
        stages:  the skeleton's two stages
        offsets: the encoded offsets of that skeleton at every stage, injected into the block of each stage
        returns: the features at every stage, the input and then each block's output
        """
        y1 = self.block1(x, stages[0], offsets[0] if offsets else None)
        y2 = self.block2(y1, stages[1], offsets[1] if offsets else None)

        return [x, y1, y2]


class DecoderBlock(nn.Module):
    """ Upsample -> GroupUnpool -> NeighborAggregation -> Optional[LeakyReLU], on the stage passed to `forward`. """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        offset_channels: int = 0,
        kernel_size: int = 1,
        time_scale: int = 1,
        activation: bool = True,
    ):
        super().__init__()

        self.upsample = nn.Upsample(scale_factor=(1, time_scale), mode="bilinear", align_corners=False)
        self.unpool = GroupUnpool()
        self.aggregation = NeighborAggregation(in_channels + offset_channels, out_channels, kernel_size)
        self.activation = nn.LeakyReLU(negative_slope=0.2) if activation else nn.Identity()

    def forward(self, x: torch.Tensor, stage: Stage, offset: Optional[torch.Tensor] = None) -> torch.Tensor:
        y = self.unpool(self.upsample(x), stage.groups)
        return self.activation(self.aggregation(inject(y, offset), stage.neighbors))


class Decoder(nn.Module):
    """
    Two blocks, undoing the two pooling operations of the stages passed to `forward`, last first. Those are
    the target skeleton's, so each reverse aggregation runs on as many rows as the target's encoded offsets
    have at that stage and the output has the target's edges, whichever skeleton the latent came from.
    The final block has no activation.
    """

    def __init__(self, block1: BlockConfig, block2: BlockConfig):
        super().__init__()

        self.block1 = DecoderBlock(**asdict(block1))
        self.block2 = DecoderBlock(**asdict(block2), activation=False)

    def forward(
        self,
        x: torch.Tensor,
        stages: List[Stage],
        offsets: Optional[List[torch.Tensor]] = None,
    ) -> torch.Tensor:
        """
        x:       [B, C, R_primitive, T_ds] on the primitive graph
        stages:  the target skeleton's two stages
        offsets: the encoded offsets of the target skeleton at every stage
        """
        y = self.block1(x, stages[1], offsets[1] if offsets else None)
        return self.block2(y, stages[0], offsets[0] if offsets else None)


class PatchDiscriminator(nn.Module):
    """
    One positional patch discriminator for every motion domain. It reads joint positions over a temporal
    patch together with the domain they are judged as: that domain's embedding shifts the patch features,
    so the same patch can be real for one domain and fake for another. Returns one sigmoid score per patch.

    Skeletons of fewer than `max_joints` joints are zero-padded to the input width.
    """

    def __init__(self, num_domains: int, max_joints: int, hidden_dim: int = 256, kernel_size: int = 15):
        super().__init__()

        self.max_joints = max_joints

        self.conv1 = nn.Conv1d(max_joints * 3, hidden_dim, kernel_size=kernel_size)
        self.domain = nn.Embedding(num_domains, hidden_dim)
        self.conv2 = nn.Conv1d(hidden_dim, hidden_dim // 2, kernel_size=1)
        self.conv3 = nn.Conv1d(hidden_dim // 2, 1, kernel_size=1)
        self.activation = nn.LeakyReLU(negative_slope=0.2)

    def forward(self, positions: torch.Tensor, domain: torch.Tensor) -> torch.Tensor:
        """
        positions: [B, T, J, 3]
        domain:    [B], long, the motion domain each sample is judged as
        returns:   [B, T - kernel_size + 1]
        """
        x = F.pad(positions, (0, 0, 0, self.max_joints - positions.shape[2]))
        x = x.flatten(2).transpose(1, 2)  # [B, max_joints * 3, T]

        x = self.activation(self.conv1(x) + self.domain(domain).unsqueeze(-1))
        x = self.activation(self.conv2(x))
        return torch.sigmoid(self.conv3(x)).squeeze(1)
