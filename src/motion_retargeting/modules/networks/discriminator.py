import torch
from torch import nn

from motion_retargeting.modules.layers.embedding import EdgeEmbedding, StructureEncoder
from motion_retargeting.modules.layers.message_passing import MessagePassingBlock
from motion_retargeting.modules.layers.mlp import MLP


class Discriminator(nn.Module):
    """
    D(motion, skeleton) -> one realism score (a logit) per clip.

    It sees the body (structure and bones) as well as the motion, so it can learn what natural motion looks like
    for this body. That is the only training signal for target joints with no source counterpart (a gripper, a
    tail). Deliberately small: one message passing block, then the mean over rows and frames. It owns its
    structure and edge embeddings, apart from the generator's.
    """

    def __init__(
        self,
        in_channels: int,
        struct_channels: int,
        edge_feature_channels: int,
        channels: int = 64,
        edge_channels: int = 16,
        kernel_size: int = 5,
    ):
        super().__init__()

        self.structure = StructureEncoder(struct_channels, channels)
        self.edges = EdgeEmbedding(edge_feature_channels, edge_channels)
        self.in_proj = nn.Linear(in_channels, channels)
        self.block = MessagePassingBlock(channels, channels, edge_channels, kernel_size=kernel_size)
        self.out = MLP(channels, 1, hidden_layers=[channels], activation="silu")

    def forward(
        self,
        x: torch.Tensor,
        struct_features: torch.Tensor,
        edge_index: torch.Tensor,
        edge_features: torch.Tensor,
    ) -> torch.Tensor:
        """
        x:               [B, T, N, C_in], motion features
        struct_features: [B, N, C_struct], raw structural features
        edge_index:      [B, 2, E]
        edge_features:   [B, E, D], raw edge features
        returns:         [B]
        """
        h = self.in_proj(x) + self.structure(struct_features)[:, None]
        h, _ = self.block(h, edge_index, self.edges(edge_features))
        return self.out(h.mean(dim=(1, 2))).squeeze(-1)
