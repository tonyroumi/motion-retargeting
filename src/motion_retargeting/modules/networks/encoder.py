from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import torch
from torch import nn

from motion_retargeting.modules.layers.message_passing import MessagePassingBlock
from motion_retargeting.modules.layers.pooling import AttentionPool


class Encoder(nn.Module):
    """
    Source motion features -> per-row latent z and a global token, on the graph passed to `forward`.

    Each row's input is its motion features (6D local rotation, plus root velocity over height on the root),
    projected and added to a projection of its embedded structure, so the encoder knows which joint is which and
    can learn to strip the body out of the description. Then `num_blocks` blocks of message passing on the
    source graph, and an attention pool over the rows for the global token (root trajectory, gait phase: what a
    few hops cannot reach).
    """

    def __init__(
        self,
        in_channels: int,
        channels: int,
        edge_channels: int,
        num_blocks: int = 2,
        # Hidden layer widths of the blocks' MLPs (default: [channels]).
        hidden_channels: Optional[Sequence[int]] = None,
        kernel_size: int = 5,
    ):
        super().__init__()

        self.in_proj = nn.Linear(in_channels, channels)
        self.struct_proj = nn.Linear(channels, channels)
        self.blocks = nn.ModuleList(
            [MessagePassingBlock(channels, channels, edge_channels, hidden_channels, kernel_size) for _ in range(num_blocks)]
        )
        self.global_pool = AttentionPool(channels)

    def forward(
        self,
        x: torch.Tensor,
        struct: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, List[torch.Tensor]]:
        """
        x:          [B, T, N, C_in], the source's motion features
        struct:     [B, N, C], the source's embedded structure
        edge_index: [B, 2, E], the source's edges
        edge_attr:  [B, E, D], the source's embedded edge features
        returns:    z, [B, T, N, C], the global token, [B, T, 1, C], and every block's edge weights, [B, T, E]
        """
        h = self.in_proj(x) + self.struct_proj(struct)[:, None]

        alphas = []
        for block in self.blocks:
            h, alpha = block(h, edge_index, edge_attr)
            alphas.append(alpha)

        global_token, _ = self.global_pool(h)
        return h, global_token, alphas
