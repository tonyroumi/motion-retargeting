from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Sequence, Tuple

import torch

from motion_retargeting.modules.networks.discriminator import Discriminator

from .losses import (
    contact_loss,
    discriminator_loss,
    end_effector_loss,
    generator_adversarial_loss,
    reconstruction_loss,
)
from .model import Retargeter, RetargetOutput
from .motion import MOTION_FEAT_DIM, Motion, motion_features
from .skeleton import EDGE_DIM, STRUCT_DIM, Skeleton


@dataclass
class LossWeights:
    reconstruction: float = 1.0
    cycle: float = 1.0
    end_effector: float = 50.0  # velocities in heights per frame are small numbers
    contact: float = 50.0
    adversarial: float = 0.1


@dataclass
class MethodConfig:
    model: Dict[str, Any] = field(default_factory=dict)          # Retargeter kwargs
    discriminator: Dict[str, Any] = field(default_factory=dict)  # Discriminator kwargs, besides its input widths
    weights: LossWeights = field(default_factory=LossWeights)
    learning_rate: float = 2e-4
    betas: Sequence[float] = (0.9, 0.999)
    contact_threshold: float = 0.002  # heights per frame under which a source foot counts as planted

    @classmethod
    def from_dict(cls, cfg: Dict[str, Any]) -> "MethodConfig":
        cfg = dict(cfg)
        cfg["weights"] = LossWeights(**cfg.get("weights", {}))
        return cls(**cfg)


class RetargetingMethod:
    def __init__(self, cfg: MethodConfig, device: torch.device | str = "cpu"):
        self.cfg = cfg
        self.device = torch.device(device)

        self.generator = Retargeter(**cfg.model).to(self.device)
        self.discriminator = Discriminator(MOTION_FEAT_DIM, STRUCT_DIM, EDGE_DIM, **cfg.discriminator).to(self.device)

        self.optimizer_g = torch.optim.Adam(self.generator.parameters(), lr=cfg.learning_rate, betas=tuple(cfg.betas))
        self.optimizer_d = torch.optim.Adam(self.discriminator.parameters(), lr=cfg.learning_rate, betas=tuple(cfg.betas))

    def train(self) -> None:
        self.generator.train()
        self.discriminator.train()

    def eval(self) -> None:
        self.generator.eval()
        self.discriminator.eval()

    def score(self, motion: Motion, skeleton: Skeleton) -> torch.Tensor:
        """ D's realism logit of every clip, [B]. """
        return self.discriminator(
            motion_features(motion, skeleton), skeleton.structure, skeleton.edge_index, skeleton.edge_features
        )

    def generator_losses(
        self,
        batch_a: Dict[str, torch.Tensor],
        batch_b: Dict[str, torch.Tensor],
    ) -> Tuple[Dict[str, torch.Tensor], RetargetOutput, RetargetOutput, Motion, Skeleton, Motion, Skeleton]:
        motion_a, skel_a = Motion.from_batch(batch_a), Skeleton.from_batch(batch_a)
        motion_b, skel_b = Motion.from_batch(batch_b), Skeleton.from_batch(batch_b)

        out_aa = self.generator(motion_a, skel_a, skel_a)          # same body: must reproduce
        out_ab = self.generator(motion_a, skel_a, skel_b)          # the actual retarget
        out_aba = self.generator(out_ab.motion, skel_b, skel_a)    # and back again

        losses = {
            "reconstruction": reconstruction_loss(out_aa.motion, motion_a, skel_a),
            "cycle": reconstruction_loss(out_aba.motion, motion_a, skel_a),
            "end_effector": end_effector_loss(motion_a, skel_a, out_ab.motion, skel_b),
            "contact": contact_loss(motion_a, skel_a, out_ab.motion, skel_b, self.cfg.contact_threshold),
            "adversarial": generator_adversarial_loss(self.score(out_ab.motion, skel_b)),
        }
        return losses, out_aa, out_ab, motion_a, skel_a, motion_b, skel_b

    def total(self, losses: Dict[str, torch.Tensor]) -> torch.Tensor:
        return sum(getattr(self.cfg.weights, name) * value for name, value in losses.items())

    def train_step(self, batch_a: Dict[str, torch.Tensor], batch_b: Dict[str, torch.Tensor]) -> Dict[str, float]:
        """ One update of G, then one of D. Returns every loss term, so each can be logged separately. """
        batch_a, batch_b = pair(batch_a, batch_b)

        # Retargeter.
        losses, _, out_ab, _, _, motion_b, skel_b = self.generator_losses(batch_a, batch_b)
        total = self.total(losses)
        self.optimizer_g.zero_grad()
        total.backward()
        self.optimizer_g.step()

        metrics = {f"train/{name}": value.item() for name, value in losses.items()}
        metrics["train/total"] = total.item()

        # Discriminator.
        d_loss = discriminator_loss(self.score(motion_b, skel_b), self.score(out_ab.motion.detach(), skel_b))
        self.optimizer_d.zero_grad()  # also clears the gradients D picked up in the retargeter's step
        d_loss.backward()
        self.optimizer_d.step()
        metrics["train/discriminator"] = d_loss.item()

        return metrics

    @torch.no_grad()
    def validation_step(self, batch_a: Dict[str, torch.Tensor], batch_b: Dict[str, torch.Tensor]) -> Dict[str, float]:
        """ The same terms without updates, plus the reconstruction's mean joint position error in metres. """
        batch_a, batch_b = pair(batch_a, batch_b)

        losses, out_aa, out_ab, motion_a, skel_a, motion_b, skel_b = self.generator_losses(batch_a, batch_b)
        metrics = {f"val/{name}": value.item() for name, value in losses.items()}
        metrics["val/total"] = self.total(losses).item()
        metrics["val/discriminator"] = discriminator_loss(
            self.score(motion_b, skel_b), self.score(out_ab.motion, skel_b)
        ).item()

        error = (out_aa.motion.positions(skel_a) - motion_a.positions(skel_a)).norm(dim=-1)
        metrics["val/reconstruction_position_m"] = error.mean().item()
        return metrics

    def state_dict(self) -> Dict[str, Any]:
        return {
            "generator": self.generator.state_dict(),
            "discriminator": self.discriminator.state_dict(),
            "optimizer_g": self.optimizer_g.state_dict(),
            "optimizer_d": self.optimizer_d.state_dict(),
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        self.generator.load_state_dict(state["generator"])
        self.discriminator.load_state_dict(state["discriminator"])
        self.optimizer_g.load_state_dict(state["optimizer_g"])
        self.optimizer_d.load_state_dict(state["optimizer_d"])


def pair(
    batch_a: Dict[str, torch.Tensor],
    batch_b: Dict[str, torch.Tensor],
) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
    """ Truncates both batches to the smaller one's size, so clip i of a pairs with skeleton i of b. """
    size = min(len(batch_a["rotations"]), len(batch_b["rotations"]))
    return {k: v[:size] for k, v in batch_a.items()}, {k: v[:size] for k, v in batch_b.items()}
