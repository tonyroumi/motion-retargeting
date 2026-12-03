from typing import Tuple

from torch import nn
import torch

from .mlp import MLP


class AttentionPool(nn.Module):
    """
    Pools the rows of every frame into one row by a learned weighted average. A two-layer scorer (SiLU between),
    shared by all rows, reads each row's features; its scores are softmaxed over the rows of each frame.

    Builds the encoder's global token and reads out the decoder's root velocity.
    """

    def __init__(self, channels: int):
        super().__init__()

        self.scorer = MLP(channels, 1, hidden_layers=[channels], activation="silu")

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        x:       [B, T, N, C]
        returns: [B, T, 1, C], and the weights of every row, [B, T, N, 1], summing to 1 over the rows
        """
        weights = self.scorer(x).softmax(dim=2)
        return (weights * x).sum(dim=2, keepdim=True), weights
