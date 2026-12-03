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

    φ, a and ψ read concatenations ([h_i, h_j, e_ij], [h_i, m_ij], [h_i, g_i]), but none is ever built: a linear
    layer on a concatenation is the sum of its column blocks applied to each part, so each part goes through its
    block where that is cheapest. Row parts once per row, then gathered onto the edges (N rows, not E ≈ 2N edges);
    the edge part once per edge, not once per frame (it is static). Same function and same parameters as the
    concatenated form, without the [B, T, E, 2C + D] tensors it held for the backward pass.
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
        D = edge_attr.shape[-1]

        src, dst = edge_index.unbind(dim=1)

        phi_in, score_in, psi_in = first_layer(self.phi), first_layer(self.score), first_layer(self.psi)
        phi_dst, phi_src, phi_edge = phi_in.weight.split([C, C, D], dim=1)
        score_dst, score_msg = score_in.weight.split([C, score_in.in_features - C], dim=1)
        psi_x, psi_agg = psi_in.weight.split([C, psi_in.in_features - C], dim=1)

        # Receiver-side parts of φ and a in one pass over the rows, sender-side part of φ in another; then onto edges.
        receiver = gather_rows(nn.functional.linear(x, torch.cat([phi_dst, score_dst])), dst)  # [B, T, E, H_φ + H_a]
        receiver_phi, receiver_score = receiver.split([phi_dst.shape[0], score_dst.shape[0]], dim=-1)
        sender_phi = gather_rows(nn.functional.linear(x, phi_src), src)                      # [B, T, E, H_φ]

        # Static edge geometry: its part of φ once per edge, broadcast across time.
        edge_phi = nn.functional.linear(edge_attr, phi_edge, phi_in.bias)                   # [B, E, H_φ]

        # 1. Messages: one per edge.
        messages = after_first_layer(self.phi, receiver_phi + sender_phi + edge_phi[:, None])  # [B, T, E, C_out]

        # 2. Scores, softmax over each receiver's incoming edges.
        score_pre = receiver_score + nn.functional.linear(messages, score_msg, score_in.bias)
        scores = after_first_layer(self.score, score_pre).squeeze(-1)  # [B, T, E]
        alpha = scatter_softmax(scores, dst[:, None].expand(-1, T, -1), N)

        # 3. Weighted sum of messages at each receiver.
        C_out = messages.shape[-1]
        weighted = alpha.unsqueeze(-1) * messages
        aggregated = weighted.new_zeros(B, T, N, C_out).scatter_add_(
            dim=2,
            index=dst[:, None, :, None].expand(-1, T, -1, C_out),
            src=weighted,
        )

        # 4. Update, then mix over time. Residuals keep the row's own information.
        psi_pre = nn.functional.linear(x, psi_x, psi_in.bias) + nn.functional.linear(aggregated, psi_agg)
        h = self.norm1(self.skip(x) + after_first_layer(self.psi, psi_pre))
        h = self.norm2(h + self.temporal(h))
        return h, alpha


def first_layer(mlp: MLP) -> nn.Linear:
    """ The linear layer an `MLP` applies to its input. """
    return mlp.trunk[0] if len(mlp.trunk) > 0 else mlp.output_head


def after_first_layer(mlp: MLP, pre: torch.Tensor) -> torch.Tensor:
    """ The rest of `mlp`, from the output of its first linear layer `pre`: `mlp(x)` for pre = first_layer(mlp)(x). """
    if len(mlp.trunk) == 0:
        return pre
    return mlp.output_head(mlp.trunk[1:](pre))


def gather_rows(rows: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    """ rows [B, T, N, H], index [B, E] -> [B, T, E, H], row index[b, e] of every frame. """
    B, T, _, H = rows.shape
    return rows.gather(2, index[:, None, :, None].expand(-1, T, -1, H))


def scatter_softmax(scores: torch.Tensor, index: torch.Tensor, num_nodes: int) -> torch.Tensor:
    """
    Softmax of the edges' scores within each receiver's group of incoming edges.

    scores:  [B, T, E]
    index:   [B, T, E], the receiver of every edge
    returns: [B, T, E]
    """
    B, T, _ = scores.shape
    scores = scores.float()  # a no-op in float32; under bf16 autocast, keeps the exp and the sums in float32

    # Subtract every group's max for stability; it cancels in the ratio.
    group_max = scores.new_full((B, T, num_nodes), float("-inf")).scatter_reduce(
        2, index, scores.detach(), reduce="amax", include_self=True
    )
    exp = (scores - group_max.gather(2, index)).exp()
    denominator = scores.new_zeros(B, T, num_nodes).scatter_add(2, index, exp)
    return exp / denominator.gather(2, index)
