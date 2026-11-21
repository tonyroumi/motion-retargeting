"""
DMP's model: one offset encoder, one motion encoder, one decoder and one discriminator for the single
motion domain every skeleton shares.
"""

from __future__ import annotations

from dataclasses import asdict
from typing import Iterator, List, Sequence

import torch
import torch.nn.functional as F
from torch import nn

from .config import DMPModelConfig
from .graph import Stage, skeleton_graph
from .networks import Decoder, Encoder, PatchDiscriminator


class DMPModel(nn.Module):
    """
    No network here is built for a skeleton and none is repeated per skeleton. A skeleton enters a forward
    pass as its offsets and the stages of its graph (`graph.skeleton_graph`), so the same instances encode a
    motion on one skeleton and decode it on another.

    Motion is [B, T, J + 1, 4] in the rows of `data.to_rows`: the edges, the global rotation and the global
    position.
    """

    def __init__(self, cfg: DMPModelConfig, max_joints: int):
        super().__init__()

        self.cfg = cfg

        self.offset_encoder = Encoder(cfg.offset_encoder.block1, cfg.offset_encoder.block2)
        self.motion_encoder = Encoder(cfg.motion_encoder.block1, cfg.motion_encoder.block2)
        self.decoder = Decoder(cfg.motion_decoder.block1, cfg.motion_decoder.block2)
        self.discriminator = PatchDiscriminator(max_joints, **asdict(cfg.motion_discriminator))

    def encode_offsets(self, offsets: torch.Tensor, stages: List[Stage]) -> List[torch.Tensor]:
        """
        offsets: [B, J, 3], metres -> the static features of every stage, [B, C, R, 1] each: every edge's own
        offset (zero on the global rows), then each offset block's output. The root position has no offset: its
        row is zero at every stage, so the messages it sends carry zeros in place of offset features.

        The motion encoder is injected stages 0 and 1 and the decoder stages 1 and 0, so the last stage, on
        the primitive graph, conditions nothing.
        """
        rows = F.pad(offsets[:, 1:], (0, 0, 0, 2))  # [B, E + 2, 3]
        features = self.offset_encoder(rows.transpose(1, 2).unsqueeze(-1), stages)
        return [F.pad(stage[:, :, :-1], (0, 0, 0, 1)) for stage in features]

    def encode(self, motion: torch.Tensor, stages: List[Stage], offset_features: List[torch.Tensor]) -> torch.Tensor:
        """ motion: [B, T, J + 1, 4] -> latent on the primitive graph, [B, C, R_primitive, T / 4]. """
        return self.motion_encoder(motion.permute(0, 3, 2, 1), stages, offset_features)[-1]

    def decode(self, latent: torch.Tensor, stages: List[Stage], offset_features: List[torch.Tensor]) -> torch.Tensor:
        """ latent: [B, C, R_primitive, T / 4] -> motion [B, T, J + 1, 4] on the skeleton the stages belong to. """
        return self.decoder(latent, stages, offset_features).permute(0, 3, 2, 1)

    def forward(
        self,
        motion: torch.Tensor,
        source_parents: Sequence[int],
        source_offsets: torch.Tensor,
        target_parents: Sequence[int],
        target_offsets: torch.Tensor,
    ) -> torch.Tensor:
        """
        The whole generator: motion [B, T, J_source + 1, 4] on the source skeleton -> [B, T, J_target + 1, 4]
        on the target's, a reconstruction when they are the same skeleton. Offsets are [B, J, 3].

        Both graphs are computed here. The source's offsets are injected into the encoder blocks and the
        target's into the decoder blocks, each at the block of its stage.
        """
        source = skeleton_graph(source_parents, motion.device)
        target = skeleton_graph(target_parents, motion.device)
        if source.primitive != target.primitive:
            raise ValueError(
                f"Skeletons must pool onto the same primitive graph, got {source.primitive} and {target.primitive}"
            )

        latent = self.encode(motion, source.stages, self.encode_offsets(source_offsets, source.stages))
        return self.decode(latent, target.stages, self.encode_offsets(target_offsets, target.stages))

    def generator_parameters(self) -> Iterator[nn.Parameter]:
        yield from self.offset_encoder.parameters()
        yield from self.motion_encoder.parameters()
        yield from self.decoder.parameters()

    def discriminator_parameters(self) -> Iterator[nn.Parameter]:
        yield from self.discriminator.parameters()
