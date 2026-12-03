from typing import Optional, Sequence, Tuple

import torch
import torch.nn as nn

from .mlp import MLP
from .temporal import TemporalMix


class MessagePassingBlock(nn.Module):
    """
    One block of attention-weighted message passing on a skeleton graph, then one mix over time.

        message   m_ij   = φ( h_i, h_j, e_ij )                    what j tells i about their relative motion
        score     s_ij   = a( h_i, m_ij )                         how much i should listen to j right now
        weights   α_ij   = softmax over i's incoming edges of s_ij
        aggregate g_i    = Σ_j α_ij m_ij
        update    h_i'   = LayerNorm( W_skip h_i + ψ( h_i, g_i ) )  fold the neighbourhood into the row
        time      h_i''  = LayerNorm( h_i' + TemporalMix(h') )

    φ, a and ψ (two-layer MLPs, SiLU between) are shared by every edge and every row, which is what lets one
    block run on skeletons of any size and topology. W_skip is the identity when in_channels == out_channels.
    A row with no incoming edge gets g_i = 0.

    The edges are an argument of `forward`, so nothing about a graph is kept here.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        edge_channels: int,
        # Hidden layer widths of φ, a and ψ (default: [out_channels]).
        hidden_channels: Optional[Sequence[int]] = None,
        # Kernel of the convolution over time.
        kernel_size: int = 5,
    ):
        super().__init__()

        hidden_layers = list(hidden_channels) if hidden_channels is not None else [out_channels]

        self.phi = MLP(2 * in_channels + edge_channels, out_channels, hidden_layers=hidden_layers, activation="silu")
        self.score = MLP(in_channels + out_channels, 1, hidden_layers=hidden_layers, activation="silu")
        self.psi = MLP(in_channels + out_channels, out_channels, hidden_layers=hidden_layers, activation="silu")
        self.skip = nn.Linear(in_channels, out_channels) if in_channels != out_channels else nn.Identity()
        self.temporal = TemporalMix(out_channels, kernel_size)
        self.norm1 = nn.LayerNorm(out_channels)
        self.norm2 = nn.LayerNorm(out_channels)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        x:          [B, T, N, C]
        edge_index: [B, 2, E], (sender, receiver) of every directed edge
        edge_attr:  [B, E, D], embedded edge features

        Returns:    [B, T, N, C_out], and the attention weights α of every edge, [B, T, E]
        """
        B, T, N, C = x.shape

        src, dst = edge_index.unbind(dim=1)

        # Gather sender and receiver features.
        x_src = x.gather(2, src[:, None, :, None].expand(-1, T, -1, C))
        x_dst = x.gather(2, dst[:, None, :, None].expand(-1, T, -1, C))

        # Broadcast static edge geometry across time.
        e = edge_attr[:, None].expand(-1, T, -1, -1)

        # 1. Messages: one per edge.
        messages = self.phi(torch.cat([x_dst, x_src, e], dim=-1))  # [B, T, E, C_out]

        # 2. Scores, softmax over each receiver's incoming edges.
        scores = self.score(torch.cat([x_dst, messages], dim=-1)).squeeze(-1)  # [B, T, E]
        alpha = scatter_softmax(scores, dst[:, None].expand(-1, T, -1), N)

        # 3. Weighted sum of messages at each receiver.
        C_out = messages.shape[-1]
        aggregated = x.new_zeros(B, T, N, C_out).scatter_add_(
            dim=2,
            index=dst[:, None, :, None].expand(-1, T, -1, C_out),
            src=alpha.unsqueeze(-1) * messages,
        )

        # 4. Update, then mix over time. Residuals keep the row's own information.
        h = self.norm1(self.skip(x) + self.psi(torch.cat([x, aggregated], dim=-1)))
        h = self.norm2(h + self.temporal(h))
        return h, alpha


def scatter_softmax(scores: torch.Tensor, index: torch.Tensor, num_nodes: int) -> torch.Tensor:
    """
    Softmax of the edges' scores within each receiver's group of incoming edges.

    scores:  [B, T, E]
    index:   [B, T, E], the receiver of every edge
    returns: [B, T, E]
    """
    B, T, _ = scores.shape

    # Subtract every group's max for stability; it cancels in the ratio.
    group_max = scores.new_full((B, T, num_nodes), float("-inf")).scatter_reduce(
        2, index, scores.detach(), reduce="amax", include_self=True
    )
    exp = (scores - group_max.gather(2, index)).exp()
    denominator = scores.new_zeros(B, T, num_nodes).scatter_add(2, index, exp)
    return exp / denominator.gather(2, index)
