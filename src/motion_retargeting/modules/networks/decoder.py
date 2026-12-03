from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import torch
from torch import nn

from motion_retargeting.modules.layers.message_passing import MessagePassingBlock
from motion_retargeting.modules.layers.mlp import MLP
from motion_retargeting.modules.layers.pooling import AttentionPool


class TargetInjection(nn.Module):
    """
    Tells each transported feature which body and joint it now belongs to (FiLM):

        b        = mean_j body(c_j)                whole-body build (proportions)
        γ_j, β_j = film( c_j + b )
        h_j      = (1 + γ_j) ⊙ y_j + β_j

    The multiplicative γ lets the body scale or gate motion channels ("long legs: more swing"), which a plain
    addition cannot. film starts at zero, so training starts from h = y and learns how much the body should
    change things.
    """

    def __init__(self, channels: int):
        super().__init__()

        self.body = MLP(channels, channels, hidden_layers=[channels], activation="silu")
        self.film = nn.Linear(channels, 2 * channels)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)

    def forward(self, y: torch.Tensor, struct: torch.Tensor) -> torch.Tensor:
        """
        y:       [B, T, N, C], the transported features
        struct:  [B, N, C], the target's embedded structure
        returns: [B, T, N, C]
        """
        body = self.body(struct).mean(dim=1, keepdim=True)  # [B, 1, C]
        gamma, beta = self.film(struct + body).chunk(2, dim=-1)  # [B, N, C] each
        return (1 + gamma[:, None]) * y + beta[:, None]


class Decoder(nn.Module):
    """
    Transported features -> world rotations and root velocity on the target graph passed to `forward`.

    The target body enters three ways: per joint (TargetInjection), per bone (edge features inside every block)
    and as a whole (the body embedding inside the injection).

    The rotation head predicts WORLD rotations in 6D (the first two columns of the matrix), as an offset from the
    identity, so an untrained decoder sits near the rest pose. Converting them to local rotations is exact and
    left to the caller: one target joint standing in for a chain of source joints (or the reverse) then composes
    correctly, since a world orientation means the same thing however many joints lie between it and the root.

    The root velocity is read from an attention pool over the rows, in skeleton heights per frame; the caller
    scales it by the target's height.
    """

    def __init__(
        self,
        channels: int,
        edge_channels: int,
        num_blocks: int = 2,
        # Hidden layer widths of the blocks' MLPs (default: [channels]).
        hidden_channels: Optional[Sequence[int]] = None,
        kernel_size: int = 5,
    ):
        super().__init__()

        self.inject = TargetInjection(channels)
        self.blocks = nn.ModuleList(
            [MessagePassingBlock(channels, channels, edge_channels, hidden_channels, kernel_size) for _ in range(num_blocks)]
        )
        self.rotation_head = MLP(channels, 6, hidden_layers=[channels], activation="silu")
        self.root_pool = AttentionPool(channels)
        self.root_head = MLP(channels, 3, hidden_layers=[channels], activation="silu")
        self.register_buffer("identity_6d", torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0, 0.0]), persistent=False)

    def forward(
        self,
        y: torch.Tensor,
        struct: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, List[torch.Tensor]]:
        """
        y:          [B, T, N, C], features transported onto the target's rows
        struct:     [B, N, C], the target's embedded structure
        edge_index: [B, 2, E], the target's edges
        edge_attr:  [B, E, D], the target's embedded edge features
        returns:    world rotations in 6D, [B, T, N, 6], root velocity over height, [B, T, 3], and every block's
                    edge weights, [B, T, E]
        """
        h = self.inject(y, struct)

        alphas = []
        for block in self.blocks:
            h, alpha = block(h, edge_index, edge_attr)
            alphas.append(alpha)

        rotation = self.rotation_head(h) + self.identity_6d

        pooled, _ = self.root_pool(h)
        root_velocity = self.root_head(pooled.squeeze(2))

        return rotation, root_velocity, alphas
