import math
from typing import Tuple

import torch
from torch import nn


class CrossSkeletonAttention(nn.Module):
    """
    Moves features from source rows onto target rows.

        q_j  = W_q c_j^tgt                                          target structure       [B, N_t, C]
        k_i  = W_k c_i^src, plus a learned key for the global token                        [B, N_s + 1, C]
        b_ji = -|p_j - p_i|^2 / tau                                 geometric prior on normalised rest positions
        A    = softmax_i( q_j · k_i / sqrt(C) + b_ji )                                     [B, N_t, N_s + 1]
        y_j  = Σ_i A_ji W_v z_i                                                            [B, T, N_t, C]

    Queries and keys come from structure only, never from motion, so A depends only on the two skeletons: one
    correspondence per pair, stable over time, easy to inspect.

    Every target row attends to every source row (no mask); the geometric prior is what makes each row of A
    concentrate on a few. The global token has no rest position, so its column gets the row's best geometric
    score plus a learned offset (starting at -2, i.e. about e^-2 of the best joint's weight). Measuring it against
    the row's best match, rather than giving it a fixed score, stops it from taking over whenever the bodies are
    far apart and every geometric score is very negative.

    Single head.
    """

    def __init__(self, channels: int, tau: float = 0.003):
        super().__init__()

        self.channels = channels
        self.tau = tau
        self.w_q = nn.Linear(channels, channels)
        self.w_k = nn.Linear(channels, channels)
        self.w_v = nn.Linear(channels, channels)
        self.global_key = nn.Parameter(torch.randn(1, channels) * 0.02)
        self.global_offset = nn.Parameter(torch.tensor(-2.0))

    def attention_matrix(
        self,
        struct_src: torch.Tensor,
        struct_tgt: torch.Tensor,
        pos_src: torch.Tensor,
        pos_tgt: torch.Tensor,
    ) -> torch.Tensor:
        """
        struct_src: [B, N_s, C], the source's embedded structure
        struct_tgt: [B, N_t, C], the target's embedded structure
        pos_src:    [B, N_s, 3], the source's rest positions relative to its root, over its height
        pos_tgt:    [B, N_t, 3], the same for the target
        returns:    [B, N_t, N_s + 1], rows summing to 1, the last column the global token's
        """
        B = struct_src.shape[0]

        q = self.w_q(struct_tgt)
        k = torch.cat([self.w_k(struct_src), self.global_key.expand(B, -1, -1)], dim=1)
        content = q @ k.transpose(-1, -2) / math.sqrt(self.channels)  # [B, N_t, N_s + 1]

        geometric = -torch.cdist(pos_tgt, pos_src) ** 2 / self.tau  # [B, N_t, N_s]
        best = geometric.max(dim=-1, keepdim=True).values  # [B, N_t, 1]
        bias = torch.cat([geometric, best + self.global_offset], dim=-1)  # [B, N_t, N_s + 1]

        return torch.softmax(content + bias, dim=-1)

    def forward(
        self,
        z: torch.Tensor,
        struct_src: torch.Tensor,
        struct_tgt: torch.Tensor,
        pos_src: torch.Tensor,
        pos_tgt: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        z:          [B, T, N_s + 1, C], the encoder's rows with the global token last
        struct_*:   [B, N, C], pos_*: [B, N, 3], as in `attention_matrix`
        returns:    y, [B, T, N_t, C], and A, [B, N_t, N_s + 1]
        """
        A = self.attention_matrix(struct_src, struct_tgt, pos_src, pos_tgt)
        v = self.w_v(z)  # [B, T, N_s + 1, C]
        y = torch.einsum("bts,bfsd->bftd", A, v)
        return y, A
