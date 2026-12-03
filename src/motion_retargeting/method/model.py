from __future__ import annotations

from dataclasses import dataclass
from typing import List

import torch
from torch import nn

from motion_retargeting.kinematics.rotations import sixd_to_matrix, world_to_local
from motion_retargeting.modules.layers.attention import CrossSkeletonAttention
from motion_retargeting.modules.layers.embedding import EdgeEmbedding, StructureEncoder
from motion_retargeting.modules.networks.decoder import Decoder
from motion_retargeting.modules.networks.encoder import Encoder

from .motion import MOTION_FEAT_DIM, Motion, motion_features
from .skeleton import EDGE_DIM, STRUCT_DIM, Skeleton


@dataclass
class RetargetOutput:
    motion: Motion                  # the retargeted motion on the target skeletons
    world_rot: torch.Tensor         # [B, T, Jt, 3, 3], the decoder's direct prediction
    attention: torch.Tensor         # [B, Jt, Js + 1], A; the last column is the global token's
    encoder_alphas: List[torch.Tensor]  # per block, [B, T, E_s] edge weights
    decoder_alphas: List[torch.Tensor]  # per block, [B, T, E_t]
    latent: torch.Tensor            # [B, T, Js, C], z, for probing what the encoder learned


@dataclass
class Encoding:
    """ The encoder's view of a source clip; it does not depend on the target, so one can be decoded many times. """
    z: torch.Tensor                     # [B, T, Js, C]
    global_token: torch.Tensor          # [B, T, 1, C]
    struct_src: torch.Tensor            # [B, Js, C], the source's embedded structure
    alphas: List[torch.Tensor]          # per block, [B, T, E_s]


class Retargeter(nn.Module):
    """
    retargeter(motion, source, target) -> RetargetOutput, clip i of the batch onto target skeleton i.

    `forward` is `decode(encode(motion, source), source, target)`; call the two halves directly to decode one source
    clip onto several targets without encoding it again.
    """

    def __init__(
        self,
        channels: int = 128,
        edge_channels: int = 32,
        num_blocks: int = 2,
        kernel_size: int = 5,
        tau: float = 0.003,
    ):
        super().__init__()

        self.structure = StructureEncoder(STRUCT_DIM, channels)
        self.edges = EdgeEmbedding(EDGE_DIM, edge_channels)
        self.encoder = Encoder(MOTION_FEAT_DIM, channels, edge_channels, num_blocks, kernel_size=kernel_size)
        self.attention = CrossSkeletonAttention(channels, tau)
        self.decoder = Decoder(channels, edge_channels, num_blocks, kernel_size=kernel_size)

    def forward(self, motion: Motion, source: Skeleton, target: Skeleton) -> RetargetOutput:
        return self.decode(self.encode(motion, source), source, target)

    def encode(self, motion: Motion, source: Skeleton) -> Encoding:
        """ 1. Encode the source motion on the source graph. """
        struct_src = self.structure(source.structure)
        z, global_token, alphas = self.encoder(
            motion_features(motion, source), struct_src, source.edge_index, self.edges(source.edge_features)
        )
        return Encoding(z, global_token, struct_src, alphas)

    def decode(self, encoding: Encoding, source: Skeleton, target: Skeleton) -> RetargetOutput:
        """ 2-3. Move the encoded features onto the target's joints and decode them on the target graph. """
        z, struct_src = encoding.z, encoding.struct_src
        struct_tgt = self.structure(target.structure)

        # 2. Move features onto the target's joints.
        y, A = self.attention(
            torch.cat([z, encoding.global_token], dim=2), struct_src, struct_tgt, source.rest_position, target.rest_position
        )

        # 3. Decode on the target graph; world rotations to local exactly, root velocity to the target's size. The
        # kinematics always run in float32, also when the networks run under bf16 autocast.
        rotation, root_velocity, decoder_alphas = self.decoder(
            y, struct_tgt, target.edge_index, self.edges(target.edge_features)
        )
        R_world = sixd_to_matrix(rotation.float())
        R_local = world_to_local(R_world, target.parents)
        root_velocity = root_velocity.float() * target.height[:, None, None]

        return RetargetOutput(Motion(R_local, root_velocity, R_world), R_world, A, encoding.alphas, decoder_alphas, z)
