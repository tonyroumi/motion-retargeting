"""
DMP's encoder and decoder: SAN's two-block layout, with dynamic message passing in place of the
skeletal convolution.

A skeletal convolution aggregates the edges within a fixed graph distance. Here the aggregated rows are
decided by the pooling operation of the same block (`graph.pooling_neighbors`), so the neighbor sets and
the layer widths both follow the graph at that stage.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import List, Optional

import torch
import torch.nn.functional as F
from torch import nn

from motion_retargeting.modules.skeletal import SkeletalPooling, SkeletalUnpool

from .graph import pooled_edge_list, pooling_neighbors, primitive_graph


@dataclass
class MessagePassingConfig:
    in_channels_per_joint: int
    out_channels_per_joint: int
    offset_in_channels_per_joint: int = 0  # 0: no static offset branch
    kernel_size: int = 1  # 1: static message passing; larger (odd): convolutional over time
    stride: int = 1


class MessagePassing(nn.Module):
    """
    Each row of the output aggregates the rows in `neighbors` of the input, every (row, neighbor) pair
    through its own weights over `kernel_size` frames. The layer is as wide as the graph it is built for.
    """

    def __init__(
        self,
        neighbors: List[List[int]],
        in_channels_per_joint: int,
        out_channels_per_joint: int,
        offset_in_channels_per_joint: int = 0,
        kernel_size: int = 1,
        stride: int = 1,
    ):
        super().__init__()

        num_rows = len(neighbors)

        self.neighbors = neighbors
        self.in_channels_per_joint = in_channels_per_joint
        self.out_channels_per_joint = out_channels_per_joint
        self.stride = stride
        self.padding = kernel_size // 2

        self.weight = nn.Parameter(
            torch.zeros(num_rows * out_channels_per_joint, num_rows * in_channels_per_joint, kernel_size)
        )
        self.bias = nn.Parameter(torch.zeros(num_rows * out_channels_per_joint))
        self.register_buffer("mask", torch.zeros_like(self.weight), persistent=False)

        # Static offset features of the same rows, aggregated over the same neighbors.
        self.offset_message_passing = (
            MessagePassing(neighbors, offset_in_channels_per_joint, out_channels_per_joint)
            if offset_in_channels_per_joint else None
        )

        self.init_weights()

    @torch.no_grad()
    def init_weights(self) -> None:
        """ Open each row's neighbor channels in the mask, and draw its weights and bias from that fan-in. """
        channels = self.out_channels_per_joint
        kernel_size = self.weight.shape[-1]

        for row, sources in enumerate(self.neighbors):
            out = slice(row * channels, (row + 1) * channels)
            columns = [
                source * self.in_channels_per_joint + i
                for source in sources
                for i in range(self.in_channels_per_joint)
            ]
            bound = 1 / math.sqrt(len(columns) * kernel_size)

            self.mask[out, columns] = 1
            self.weight[out, columns] = torch.empty(channels, len(columns), kernel_size).uniform_(-bound, bound)
            self.bias[out] = torch.empty(channels).uniform_(-bound, bound)

    def forward(self, x: torch.Tensor, offset: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        x:      [B, rows * in_channels, T]
        offset: [B, rows * offset_in_channels, 1], static features added to every frame of the output
        """
        if self.padding:
            x = F.pad(x, pad=(self.padding, self.padding), mode="reflect")
        output = F.conv1d(x, self.weight * self.mask, self.bias, stride=self.stride)

        if offset is not None:
            output = output + self.offset_message_passing(offset) / 100

        return output


class MessagePassingEncBlock(nn.Module):
    """
    MessagePassing -> SkeletalPooling -> LeakyReLU. Each row aggregates the rows it is about to be pooled
    with, and the global rows.
    """

    def __init__(
        self,
        edge_list: List[List[int]],
        message_passing: MessagePassingConfig,
        last_pool: bool = False,
    ):
        super().__init__()

        self.pool = SkeletalPooling(edge_list, message_passing.out_channels_per_joint, last_pool=last_pool)
        self.pooled_edges = self.pool.pooled_info.pooled_edges

        self.message_passing = MessagePassing(
            pooling_neighbors(edge_list, self.pooled_edges),
            **asdict(message_passing),
        )
        self.activation = nn.LeakyReLU(negative_slope=0.2)

        # The graph this block pools onto.
        self.pooled_edge_list = pooled_edge_list(edge_list, self.pooled_edges)

    def forward(self, x: torch.Tensor, offset: Optional[torch.Tensor] = None) -> torch.Tensor:
        return self.activation(self.pool(self.message_passing(x, offset=offset)))


class MessagePassingEncoder(nn.Module):
    """
    Exactly two pooling operations: the first merges each chain's edges in pairs, the second merges what is
    left of every chain. Whatever the joint counts along its chains, the skeleton is then on its primitive
    graph, one edge per chain between the root, the branching joints and the leaves.
    """

    def __init__(
        self,
        edge_list: List[List[int]],
        block1: MessagePassingConfig,
        block2: MessagePassingConfig,
        return_all: bool = False,
    ):
        super().__init__()

        self.return_all = return_all

        self.block1 = MessagePassingEncBlock(edge_list, block1)
        self.block2 = MessagePassingEncBlock(self.block1.pooled_edge_list, block2, last_pool=True)

        self.primitive_graph = primitive_graph(self.block2.pooled_edge_list)

    def forward(
        self,
        x: torch.Tensor,
        offset: Optional[List[torch.Tensor]] = None,
    ) -> torch.Tensor | List[torch.Tensor]:
        """
        x:      [B, rows * channels, T]
        offset: static features of each block, as returned by a `return_all` encoder
        """
        y1 = self.block1(x, offset=offset[0] if offset else None)
        y2 = self.block2(y1, offset=offset[1] if offset else None)

        return [x, y1, y2] if self.return_all else y2


class MessagePassingDecBlock(nn.Module):
    """ Upsample -> SkeletalUnpool -> MessagePassing -> Optional[LeakyReLU], undoing one encoder block. """

    def __init__(
        self,
        encoder_block: MessagePassingEncBlock,
        message_passing: MessagePassingConfig,
        activation: bool = True,
    ):
        super().__init__()

        self.upsample = nn.Upsample(scale_factor=2, mode="linear", align_corners=False)
        self.unpool = SkeletalUnpool(encoder_block.pooled_edges, message_passing.in_channels_per_joint)
        self.message_passing = MessagePassing(encoder_block.message_passing.neighbors, **asdict(message_passing))
        self.activation = nn.LeakyReLU(negative_slope=0.2) if activation else nn.Identity()

    def forward(self, x: torch.Tensor, offset: Optional[torch.Tensor] = None) -> torch.Tensor:
        y = self.unpool(self.upsample(x))
        return self.activation(self.message_passing(y, offset=offset))


class MessagePassingDecoder(nn.Module):
    """
    Each block's reverse message passing runs on the graph an encoder block pooled from, so its width and
    neighbors are those of the encoded offsets at that stage and the output has the skeleton's own edge
    count. The final block has no activation.
    """

    def __init__(
        self,
        encoder: MessagePassingEncoder,
        block1: MessagePassingConfig,
        block2: MessagePassingConfig,
    ):
        super().__init__()

        self.block1 = MessagePassingDecBlock(encoder.block2, block1)
        self.block2 = MessagePassingDecBlock(encoder.block1, block2, activation=False)

    def forward(self, x: torch.Tensor, offset: Optional[List[torch.Tensor]] = None) -> torch.Tensor:
        """
        x:      [B, pooled rows * channels, T_ds]
        offset: static features per block, as returned by a `return_all` encoder
        """
        y = self.block1(x, offset=offset[1] if offset else None)
        return self.block2(y, offset=offset[0] if offset else None)
