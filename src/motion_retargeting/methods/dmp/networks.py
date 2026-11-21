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

from .graph import NUM_ROLES, Stage, row_roles

# Hidden width of the pooling scorer, `GroupPool`.
SCORER_CHANNELS = 16


@dataclass
class BlockConfig:
    in_channels: int
    out_channels: int
    offset_channels: int = 0  # Channels of the encoded offsets injected into the block (0: none)
    kernel_size: int = 1      # 1: static; larger (odd): convolutional over time
    time_scale: int = 1       # Encoder blocks downsample time by it, decoder blocks upsample by it
    hidden_channels: Optional[int] = None  # Width of the message MLP and of its messages (None: out_channels)
    role_channels: int = 8    # Width of the learned role embedding (bone, root rotation, root position)


@dataclass
class PatchDiscriminatorConfig:
    hidden_dim: int = 256
    kernel_size: int = 15


class MessageAggregation(nn.Module):
    """
    Message passing over a graph's rows, then one convolution over time. Per frame, every row i receives a
    message from each of its neighbors j (itself excluded),

        m_ij = MLP([h_i, role_i, h_j, o_j, role_j])

    with o_j row j's offset features (none in the offset encoder; zero on the root position) and role_i, role_j
    the learned embeddings of the receiver's and the sender's roles (`graph.row_roles`: joint or root
    position). Its own features are projected by a linear self term and added to the mean message, so its new
    features are

        h_i' = W_self [h_i, o_i, role_i] + mean_j m_ij

    (the self term alone for a row without neighbors; o_i is zero on the root position), which the convolution
    over time then reads. The MLP (two layers, LeakyReLU between), W_self, the role embedding and the
    convolution are this block's own, shared by all rows.

    The MLP's first layer is applied as one linear map of [h_i, role_i] plus one of [h_j, o_j, role_j], each
    computed per row before the pairs are gathered, and its second layer, being linear, after the mean: the
    same function as on the concatenated pairs, without the pairs' inputs or messages ever held at full width.

    The neighbors are an argument of `forward` and the roles follow from the row count, so nothing about a
    graph is kept here. The weights are sized by channels alone, so the rows and their neighbors may differ
    from one call to the next.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        offset_channels: int = 0,
        hidden_channels: Optional[int] = None,
        kernel_size: int = 1,
        stride: int = 1,
        role_channels: int = 8,
    ):
        super().__init__()

        hidden_channels = hidden_channels or out_channels
        self.roles = nn.Embedding(NUM_ROLES, role_channels)
        # The MLP's first layer, on [h_i, role_i, h_j, o_j, role_j]: the receiver's part (with the bias), then
        # the sender's.
        self.receiver = nn.Conv2d(in_channels + role_channels, hidden_channels, kernel_size=1)
        self.sender = nn.Conv2d(
            in_channels + offset_channels + role_channels, hidden_channels, kernel_size=1, bias=False
        )
        self.activation = nn.LeakyReLU(negative_slope=0.2)
        self.message = nn.Conv2d(hidden_channels, hidden_channels, kernel_size=1)
        # W_self, on [h_i, o_i, role_i]: the same per-row input as the sender's map.
        self.self_term = nn.Conv2d(in_channels + offset_channels + role_channels, hidden_channels, kernel_size=1)
        self.conv = nn.Conv2d(
            hidden_channels,
            out_channels,
            kernel_size=(1, kernel_size),
            stride=(1, stride),
            padding=(0, kernel_size // 2),
            padding_mode="reflect",
        )

    def forward(self, x: torch.Tensor, neighbors: torch.Tensor, offset: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        x:         [B, C, R, T]
        neighbors: [R, R], row i averaging its neighbors, itself excluded (`graph.neighbor_weights`)
        offset:    [B, C_offset, R, 1], every row's static offset features, or None
        """
        batch, _, rows, frames = x.shape
        role = self.roles(row_roles(rows, x.device)).T[None, :, :, None].expand(batch, -1, -1, frames)  # [B, E, R, T]
        own = torch.cat([inject(x, offset), role], dim=1)  # [h_i, o_i, role_i] of every row

        receivers, senders = neighbors.nonzero(as_tuple=True)  # [P] each, one entry per message
        hidden = self.receiver(torch.cat([x, role], dim=1))[:, :, receivers] + self.sender(own)[:, :, senders]
        weighted = self.activation(hidden) * neighbors[receivers, senders][:, None]
        mean = weighted.new_zeros(batch, weighted.shape[1], rows, frames).index_add(2, receivers, weighted)
        # A row without neighbors has no mean message (its zero sum would otherwise pick up the second layer's bias).
        has_neighbors = (neighbors.sum(dim=1) > 0).to(x.dtype)[:, None]  # [R, 1]
        return self.conv(self.self_term(own) + self.message(mean) * has_neighbors)


class GroupPool(nn.Module):
    """
    Merges the rows of each pooling group into one row by a learned weighted average. A small scorer, shared
    by all rows, reads each row's features with its offset features, [h_i, o_i], on every frame; its scores,
    averaged over the window, are softmaxed within each group (one weight per row and window).

    The scorer's last layer starts at zero, so an untrained pool is the plain mean of every group. A global
    row is a group of its own and is passed through. The groups are an argument of `forward`.
    """

    def __init__(self, channels: int, offset_channels: int = 0):
        super().__init__()

        self.scorer = nn.Sequential(
            nn.Conv2d(channels + offset_channels, SCORER_CHANNELS, kernel_size=1),
            nn.LeakyReLU(negative_slope=0.2),
            nn.Conv2d(SCORER_CHANNELS, 1, kernel_size=1),
        )
        nn.init.zeros_(self.scorer[-1].weight)
        nn.init.zeros_(self.scorer[-1].bias)

    def forward(self, x: torch.Tensor, groups: torch.Tensor, offset: Optional[torch.Tensor] = None) -> torch.Tensor:
        """ x: [B, C, R, T], groups: [R_pooled, R], offset: [B, C_offset, R, 1] or None -> [B, C, R_pooled, T] """
        scores = self.scorer(inject(x, offset)).mean(dim=-1).squeeze(1)  # [B, R]
        logits = scores[:, None].masked_fill(groups == 0, float("-inf"))  # [B, R_pooled, R]
        return torch.einsum("bpr,bcrt->bcpt", logits.softmax(dim=-1), x)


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
    """
    MessageAggregation -> GroupPool -> LeakyReLU, on the stage passed to `forward`. The stage's offset
    features enter both the messages and the pooling scores.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        offset_channels: int = 0,
        kernel_size: int = 1,
        time_scale: int = 1,
        hidden_channels: Optional[int] = None,
        role_channels: int = 8,
    ):
        super().__init__()

        self.aggregation = MessageAggregation(
            in_channels, out_channels, offset_channels, hidden_channels, kernel_size, time_scale, role_channels
        )
        self.pool = GroupPool(out_channels, offset_channels)
        self.activation = nn.LeakyReLU(negative_slope=0.2)

    def forward(self, x: torch.Tensor, stage: Stage, offset: Optional[torch.Tensor] = None) -> torch.Tensor:
        y = self.aggregation(x, stage.neighbors, offset)
        return self.activation(self.pool(y, stage.groups, offset))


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
    """
    Upsample -> GroupUnpool -> MessageAggregation -> Optional[LeakyReLU], on the stage passed to `forward`.
    The stage's offset features (the target skeleton's) enter the messages.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        offset_channels: int = 0,
        kernel_size: int = 1,
        time_scale: int = 1,
        hidden_channels: Optional[int] = None,
        role_channels: int = 8,
        activation: bool = True,
    ):
        super().__init__()

        self.upsample = nn.Upsample(scale_factor=(1, time_scale), mode="bilinear", align_corners=False)
        self.unpool = GroupUnpool()
        self.aggregation = MessageAggregation(
            in_channels, out_channels, offset_channels, hidden_channels, kernel_size, role_channels=role_channels
        )
        self.activation = nn.LeakyReLU(negative_slope=0.2) if activation else nn.Identity()

    def forward(self, x: torch.Tensor, stage: Stage, offset: Optional[torch.Tensor] = None) -> torch.Tensor:
        y = self.unpool(self.upsample(x), stage.groups)
        return self.activation(self.aggregation(y, stage.neighbors, offset))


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
    One positional patch discriminator for every skeleton: it reads joint positions over a temporal patch and
    returns one sigmoid score per patch.

    Skeletons of fewer than `max_joints` joints are zero-padded to the input width.
    """

    def __init__(self, max_joints: int, hidden_dim: int = 256, kernel_size: int = 15):
        super().__init__()

        self.max_joints = max_joints

        self.conv1 = nn.Conv1d(max_joints * 3, hidden_dim, kernel_size=kernel_size)
        self.conv2 = nn.Conv1d(hidden_dim, hidden_dim // 2, kernel_size=1)
        self.conv3 = nn.Conv1d(hidden_dim // 2, 1, kernel_size=1)
        self.activation = nn.LeakyReLU(negative_slope=0.2)

    def forward(self, positions: torch.Tensor) -> torch.Tensor:
        """
        positions: [B, T, J, 3]
        returns:   [B, T - kernel_size + 1]
        """
        x = F.pad(positions, (0, 0, 0, self.max_joints - positions.shape[2]))
        x = x.flatten(2).transpose(1, 2)  # [B, max_joints * 3, T]

        x = self.activation(self.conv1(x))
        x = self.activation(self.conv2(x))
        return torch.sigmoid(self.conv3(x)).squeeze(1)
