import torch
from torch import nn


class TemporalMix(nn.Module):
    """
    A 1D convolution over time followed by a SiLU, applied to every row with the same weights.

    Message passing works within a frame; this is what lets features carry velocity and phase (a row's motion
    over a short window). Zero padding keeps the number of frames.
    """

    def __init__(self, channels: int, kernel_size: int = 5):
        super().__init__()

        self.conv = nn.Conv1d(channels, channels, kernel_size, padding=kernel_size // 2)
        self.activation = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x:       [B, T, N, C]
        returns: [B, T, N, C]
        """
        B, T, N, C = x.shape

        # One sequence per row.
        y = x.permute(0, 2, 3, 1).reshape(B * N, C, T)
        y = self.activation(self.conv(y))
        return y.reshape(B, N, C, T).permute(0, 3, 1, 2)
