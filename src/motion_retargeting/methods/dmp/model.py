"""
DMP networks: SAN's per-domain layout on dynamic message passing, with PAN's patch discriminator.
"""

from __future__ import annotations

from dataclasses import asdict
from typing import Dict, List

import torch
from torch import nn

from motion_retargeting.methods.san.config import DomainSpec
from motion_retargeting.methods.san.kinematics import EdgeForwardKinematics
from motion_retargeting.methods.san.model import SANModel
from motion_retargeting.modules.discriminators import MotionDiscriminator

from .config import DMPModelConfig
from .networks import MessagePassingDecoder, MessagePassingEncoder

# Offsets come in meters, while the static branch (scaled by 1/100, as in SAN) expects centimeters.
METERS_TO_CENTIMETERS = 100.0


class DMPDomain(nn.Module):
    """
    One offset encoder, motion encoder, motion decoder and motion discriminator for a single skeleton
    domain, with its skeleton banks as persistent buffers. Takes motion in SAN's data layout
    [B, T, 4E + 3]; the networks see it as [B, 4 * J, T], a row per edge and then the root position,
    padded to a full row by one zero channel.
    """

    def __init__(self, cfg: DMPModelConfig, spec: DomainSpec):
        super().__init__()

        # A target's identity selects these four together, for same-domain retargets as well.
        self.register_buffer("offsets", spec.offsets)
        self.register_buffer("mean", spec.mean)
        self.register_buffer("std", spec.std)
        self.register_buffer("heights", spec.heights)

        self.fk = EdgeForwardKinematics(spec.parents.tolist())
        self.end_effectors = spec.end_effectors

        edge_list = spec.edge_list

        self.offset_encoder = MessagePassingEncoder(
            edge_list,
            cfg.offset_encoder.block1,
            cfg.offset_encoder.block2,
            return_all=True,
        )
        self.motion_encoder = MessagePassingEncoder(
            edge_list,
            cfg.motion_encoder.block1,
            cfg.motion_encoder.block2,
        )
        # Built on the stages of the encoded offsets it is conditioned on.
        self.decoder = MessagePassingDecoder(
            self.offset_encoder,
            cfg.motion_decoder.block1,
            cfg.motion_decoder.block2,
        )
        self.discriminator = MotionDiscriminator(
            input_dim=spec.parents.shape[0] * 3,
            **asdict(cfg.motion_discriminator),
        )

    def encode_offsets(self) -> List[torch.Tensor]:
        """
        Static features of all K banks at every stage, [K, rows * channels, 1] each. Row e holds edge e's
        own offset, its child joint's, and the root-position row holds the root joint's.

        As in SAN, the motion encoder reads stages 0 and 1 and the decoder stages 1 and 0, so the last
        stage, on the primitive graph, conditions nothing.
        """
        rows = torch.cat([self.offsets[:, 1:], self.offsets[:, :1]], dim=1)
        return self.offset_encoder((rows * METERS_TO_CENTIMETERS).flatten(1).unsqueeze(-1))

    def encode(self, motion: torch.Tensor, offset_features: List[torch.Tensor]) -> torch.Tensor:
        """ motion: [B, T, 4E + 3] -> latent on the primitive graph, [B, rows * channels, T / 4]. """
        padded = torch.cat([motion, torch.zeros_like(motion[..., :1])], dim=-1)
        return self.motion_encoder(padded.transpose(1, 2), offset_features)

    def decode(self, latent: torch.Tensor, offset_features: List[torch.Tensor]) -> torch.Tensor:
        """ latent: [B, rows * channels, T / 4] -> motion [B, T, 4E + 3] on this domain's edges. """
        return self.decoder(latent, offset_features).transpose(1, 2)[..., :-1]

    def denormalize(self, motion: torch.Tensor, bank_ids: torch.Tensor) -> torch.Tensor:
        """ [B, T, 4E + 3], with each sample's bank statistics. """
        return motion * self.std[bank_ids][:, None] + self.mean[bank_ids][:, None]

    def bones(self, motion: torch.Tensor, bank_ids: torch.Tensor) -> torch.Tensor:
        """ Normalized motion -> bone_vectors_with_absolute_root on each sample's bank. """
        return self.fk.bone_vectors_with_absolute_root(self.denormalize(motion, bank_ids), self.offsets[bank_ids])

    def discriminate(self, bones: torch.Tensor) -> torch.Tensor:
        """ bones: [B, T, J, 3], in metres -> one realism score per temporal patch, [B, T - kernel_size + 1]. """
        return self.discriminator(bones)


class DMPModel(SANModel):
    """
    One `DMPDomain` per motion domain, run through SAN's routes (`SANModel.forward_generator`). Domains
    share a latent space, so their skeletons must pool onto the same primitive graph and have the same
    number of end-effectors.
    """

    def __init__(self, cfg: DMPModelConfig, domain_specs: Dict[str, DomainSpec]):
        # Not SANModel's constructor, which builds SAN's networks.
        nn.Module.__init__(self)

        if len(domain_specs) != 2:
            raise ValueError(f"DMP trains exactly two domains, got: {list(domain_specs)}")

        self.cfg = cfg
        self.specs = domain_specs
        self.domains = nn.ModuleDict(
            {name: DMPDomain(cfg, spec) for name, spec in domain_specs.items()}
        )

        primitive_graphs = {name: domain.motion_encoder.primitive_graph for name, domain in self.domains.items()}
        first, second = primitive_graphs.values()
        if first != second:
            raise ValueError(f"Domains must pool onto the same primitive graph, got: {primitive_graphs}")

        end_effectors = {name: len(spec.end_effectors) for name, spec in domain_specs.items()}
        if len(set(end_effectors.values())) > 1:
            raise ValueError(f"Domains must have the same end-effector count, got: {end_effectors}")
