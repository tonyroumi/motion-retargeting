import torch
from torch import nn

from .mlp import MLP


class StructureEncoder(nn.Module):
    """
    Embeds each joint's structural features (its role in its body: rest position, bone, depth, descendants, ...)
    """

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()

        self.net = MLP(in_channels, out_channels, hidden_layers=[out_channels], activation="silu")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class EdgeEmbedding(nn.Module):
    """
    Embeds each directed edge's features (the bone between sender and receiver, seen from the receiver)
    """

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()

        self.net = MLP(in_channels, out_channels, hidden_layers=[out_channels], activation="silu")

    def forward(self, edge_attr: torch.Tensor) -> torch.Tensor:
        return self.net(edge_attr)
