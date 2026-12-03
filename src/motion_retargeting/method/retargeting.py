from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Sequence, Tuple

import torch

from motion_retargeting.modules.layers.message_passing import MessagePassingBlock
from motion_retargeting.modules.networks.discriminator import Discriminator

from .losses import (
    contact_loss,
    discriminator_loss,
    end_effector_loss,
    end_effector_velocities,
    generator_adversarial_loss,
    reconstruction_loss,
    shared_tags,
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
class PerformanceConfig:
    """
    Speed switches, all off by default. Each changes the floating-point results, so a run with one on is not
    bit-comparable with a run without it. Kinematics and losses stay float32 whatever is switched on.

    Measured on an RTX 4070 Ti SUPER, batch 32, against 123 ms/step with all off: compile 98 ms (float32 throughout;
    tracks the uncompiled run within 0.02% over 300 steps), bf16 78 ms, bf16 + compile 56 ms (total loss ~2% off
    the float32 run after 300 steps: compare before adopting), tf32 114 ms (nothing on top of bf16).
    """
    # TF32 tensor-core matmuls (10-bit mantissa) for the networks. Convolutions already run in TF32: that is
    # PyTorch's default (torch.backends.cudnn.allow_tf32), untouched here.
    tf32: bool = False
    # bf16 autocast for the networks' forward passes; no loss scaling needed with bf16.
    bf16: bool = False
    # torch.compile every message passing block (in place: checkpoints keep their keys). The first steps of each
    # new input shape compile, which takes a while.
    compile: bool = False


@dataclass
class MethodConfig:
    model: Dict[str, Any] = field(default_factory=dict)          # Retargeter kwargs
    discriminator: Dict[str, Any] = field(default_factory=dict)  # Discriminator kwargs, besides its input widths
    weights: LossWeights = field(default_factory=LossWeights)
    learning_rate: float = 2e-4
    betas: Sequence[float] = (0.9, 0.999)
    contact_threshold: float = 0.002  # heights per frame under which a source foot counts as planted
    performance: PerformanceConfig = field(default_factory=PerformanceConfig)

    @classmethod
    def from_dict(cls, cfg: Dict[str, Any]) -> "MethodConfig":
        cfg = dict(cfg)
        cfg["weights"] = LossWeights(**cfg.get("weights", {}))
        cfg["performance"] = PerformanceConfig(**(cfg.get("performance") or {}))
        return cls(**cfg)


class RetargetingMethod:
    # Batch entries to leave on the host: `Skeleton.from_batch` reads the topology into a Python list, which from a
    # GPU tensor would wait for all queued GPU work.
    host_keys = ("parents",)

    def __init__(self, cfg: MethodConfig, device: torch.device | str = "cpu"):
        self.cfg = cfg
        self.device = torch.device(device)

        self.generator = Retargeter(**cfg.model).to(self.device)
        self.discriminator = Discriminator(MOTION_FEAT_DIM, STRUCT_DIM, EDGE_DIM, **cfg.discriminator).to(self.device)

        perf = cfg.performance
        if perf.tf32:
            torch.backends.cuda.matmul.allow_tf32 = True
        if perf.compile:
            # Symbolic shapes: batch size, joint and edge counts vary (topologies, partial batches, D's 2B), and with
            # static shapes every new combination recompiles. Measured as fast as static shapes here. Past
            # torch._dynamo's cache limit (8 per function by default) new variants would silently run uncompiled, and
            # every topology x partial batch x train/eval mode still reaches 8, hence the higher limit.
            torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 64)
            for module in list(self.generator.modules()) + list(self.discriminator.modules()):
                if isinstance(module, MessagePassingBlock):
                    module.compile(dynamic=True)

        self.optimizer_g = torch.optim.Adam(self.generator.parameters(), lr=cfg.learning_rate, betas=tuple(cfg.betas))
        self.optimizer_d = torch.optim.Adam(self.discriminator.parameters(), lr=cfg.learning_rate, betas=tuple(cfg.betas))

    def autocast(self) -> torch.autocast:
        """ The networks' precision context: bf16 autocast when `performance.bf16`, else a no-op. """
        return torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.cfg.performance.bf16)

    def train(self) -> None:
        self.generator.train()
        self.discriminator.train()

    def eval(self) -> None:
        self.generator.eval()
        self.discriminator.eval()

    def score(self, motion: Motion, skeleton: Skeleton) -> torch.Tensor:
        """ D's realism logit of every clip, [B]. """
        with self.autocast():
            scores = self.discriminator(
                motion_features(motion, skeleton), skeleton.structure, skeleton.edge_index, skeleton.edge_features
            )
        return scores.float()

    def score_real_fake(self, real: Motion, fake: Motion, skeleton: Skeleton) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        D's logits of real and fake clips on the same skeletons, [B] each, from one pass over the 2B clips. D treats
        every clip on its own (no batch statistics), so this equals `score` on each half.
        """
        def twice(x: torch.Tensor) -> torch.Tensor:
            return torch.cat([x, x])

        features = torch.cat([motion_features(real, skeleton), motion_features(fake, skeleton)])
        with self.autocast():
            scores = self.discriminator(
                features, twice(skeleton.structure), twice(skeleton.edge_index), twice(skeleton.edge_features)
            )
        scores = scores.float()
        return scores[: len(scores) // 2], scores[len(scores) // 2:]

    def generator_losses(
        self,
        batch_a: Dict[str, torch.Tensor],
        batch_b: Dict[str, torch.Tensor],
    ) -> Tuple[Dict[str, torch.Tensor], RetargetOutput, RetargetOutput, Motion, Skeleton, Motion, Skeleton]:
        motion_a, skel_a = Motion.from_batch(batch_a), Skeleton.from_batch(batch_a)
        motion_b, skel_b = Motion.from_batch(batch_b), Skeleton.from_batch(batch_b)

        # The encoding of a's clips does not depend on the target, so both decodes share it. (The decoded motions
        # come out float32 under autocast too: the retargeter casts before its kinematics.)
        with self.autocast():
            encoding_a = self.generator.encode(motion_a, skel_a)
            out_aa = self.generator.decode(encoding_a, skel_a, skel_a)  # same body: must reproduce
            out_ab = self.generator.decode(encoding_a, skel_a, skel_b)  # the actual retarget
            out_aba = self.generator(out_ab.motion, skel_b, skel_a)     # and back again

        # Tagged-joint velocities, once per motion for both terms that read them; the source's is data.
        shared = shared_tags(skel_a, skel_b)
        with torch.no_grad():
            velocity_a = end_effector_velocities(motion_a, skel_a)
        velocity_ab = end_effector_velocities(out_ab.motion, skel_b)

        losses = {
            "reconstruction": reconstruction_loss(out_aa.motion, motion_a, skel_a),
            "cycle": reconstruction_loss(out_aba.motion, motion_a, skel_a),
            "end_effector": end_effector_loss(velocity_a, velocity_ab, shared),
            "contact": contact_loss(velocity_a, velocity_ab, shared, self.cfg.contact_threshold),
            "adversarial": generator_adversarial_loss(self.score(out_ab.motion, skel_b)),
        }
        return losses, out_aa, out_ab, motion_a, skel_a, motion_b, skel_b

    def total(self, losses: Dict[str, torch.Tensor]) -> torch.Tensor:
        return sum(getattr(self.cfg.weights, name) * value for name, value in losses.items())

    def train_step(self, batch_a: Dict[str, torch.Tensor], batch_b: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """
        One update of G, then one of D. Returns every loss term, so each can be logged separately, as detached
        0-dim tensors on the device: reading them back here would stall the GPU queue every step.
        """
        batch_a, batch_b = pair(batch_a, batch_b)

        # Retargeter. D's weights are frozen meanwhile: the adversarial term still backpropagates through D to G, but
        # gradients for D's own weights, which D's step would discard, are never computed.
        self.discriminator.requires_grad_(False)
        try:
            losses, _, out_ab, _, _, motion_b, skel_b = self.generator_losses(batch_a, batch_b)
            total = self.total(losses)
            self.optimizer_g.zero_grad()
            total.backward()
        finally:
            self.discriminator.requires_grad_(True)
        self.optimizer_g.step()

        metrics = {f"train/{name}": value.detach() for name, value in losses.items()}
        metrics["train/total"] = total.detach()

        # Discriminator.
        d_loss = discriminator_loss(*self.score_real_fake(motion_b, out_ab.motion.detach(), skel_b))
        self.optimizer_d.zero_grad()
        d_loss.backward()
        self.optimizer_d.step()
        metrics["train/discriminator"] = d_loss.detach()

        return metrics

    @torch.no_grad()
    def validation_step(self, batch_a: Dict[str, torch.Tensor], batch_b: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """
        The same terms without updates, plus the reconstruction's mean joint position error in metres. 0-dim
        tensors on the device, as for `train_step`.
        """
        batch_a, batch_b = pair(batch_a, batch_b)

        losses, out_aa, out_ab, motion_a, skel_a, motion_b, skel_b = self.generator_losses(batch_a, batch_b)
        metrics = {f"val/{name}": value for name, value in losses.items()}
        metrics["val/total"] = self.total(losses)
        metrics["val/discriminator"] = discriminator_loss(*self.score_real_fake(motion_b, out_ab.motion, skel_b))

        error = (out_aa.motion.positions(skel_a) - motion_a.positions(skel_a)).norm(dim=-1)
        metrics["val/reconstruction_position_m"] = error.mean()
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
