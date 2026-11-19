"""
DMP (dynamic message passing) as a retargeting method.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Tuple

import torch
import torch.nn.functional as F

from motion_retargeting.data.visualization.visualize import visualize_motion
from motion_retargeting.methods.base import RetargetingMethod

from .config import DMPConfig, DMPModelConfig, DomainSpec
from .graph import skeleton_graph
from .kinematics import end_effectors, root_relative, skeleton_height, world_positions
from .model import DMPModel


@dataclass
class SourceState:
    """ One domain's batch, encoded and decoded back onto its own skeleton banks. """
    bank_ids: torch.Tensor
    motion: torch.Tensor
    positions: torch.Tensor  # See `DMPMethod.positions`
    latent: torch.Tensor
    reconstruction: torch.Tensor
    reconstruction_positions: torch.Tensor


@dataclass
class RouteState:
    """ One source -> destination retarget (same-domain routes included). """
    target_ids: torch.Tensor   # [B], the destination bank each sample is retargeted onto
    fake: torch.Tensor         # [B, T, J + 1, 4], normalized with the target bank's statistics
    fake_positions: torch.Tensor
    fake_latent: torch.Tensor  # fake re-encoded on its target bank


@dataclass
class ForwardState:
    """ One generator forward and its kinematics; both optimizer steps of a train step reuse it. """
    sources: Dict[str, SourceState]
    routes: Dict[Tuple[str, str], RouteState]


class DMPMethod(RetargetingMethod):
    """
    DMP retargeting method. Owns the one model every skeleton shares (`DMPModel`) and the generator /
    discriminator optimizers.

    A dataset group is a motion domain: a skeleton topology with its skeleton banks. The domains differ only
    in what is passed to the model in a forward pass, their offsets and graph, and in the condition the
    discriminator judges their motion under.
    """

    def __init__(
        self,
        model_cfg: DMPModelConfig,
        domain_specs: Dict[str, DomainSpec],
        learning_rate: float = 2e-4,
        device: str | torch.device = "cpu",
        cfg: DMPConfig | None = None,
    ):
        super().__init__()

        self.model_cfg = model_cfg
        self.cfg = cfg if cfg is not None else DMPConfig()

        self.device = torch.device(device)

        self.domain_specs = {name: spec.to(self.device) for name, spec in domain_specs.items()}
        # The condition the discriminator judges each domain's motion under.
        self.domain_ids = {name: index for index, name in enumerate(domain_specs)}
        # Each domain's end effectors, and the skeleton height of each of its banks, [K].
        self.end_effectors = {name: end_effectors(spec.parents.tolist()) for name, spec in domain_specs.items()}
        self.heights = {
            name: skeleton_height(spec.offsets, spec.parents.tolist()) for name, spec in self.domain_specs.items()
        }

        # One latent space: a latent row means the same chain on every skeleton.
        primitives = {name: skeleton_graph(spec.parents.tolist()).primitive for name, spec in domain_specs.items()}
        if any(primitive != next(iter(primitives.values())) for primitive in primitives.values()):
            raise ValueError(f"Domains must pool onto the same primitive graph, got: {primitives}")

        self.model = DMPModel(
            model_cfg,
            num_domains=len(domain_specs),
            max_joints=max(spec.num_joints for spec in domain_specs.values()),
        ).to(self.device)

        self.generator_optimizer = torch.optim.Adam(
            self.model.generator_parameters(), lr=learning_rate, betas=tuple(self.cfg.betas)
        )
        self.discriminator_optimizer = torch.optim.Adam(
            self.model.discriminator_parameters(), lr=learning_rate, betas=tuple(self.cfg.betas)
        )

    def train(self):
        self.model.train()

    def eval(self):
        self.model.eval()

    def train_step(self, batch: Dict[str, Dict[str, torch.Tensor]]) -> Dict[str, float]:
        """
        One generator forward, then in order:
          - generator (encoders + decoder) update, with discriminator parameters frozen; its adversarial
            gradient still flows through them
          - discriminator update, on the fakes of that same forward
        An update whose objective is not finite is skipped with a warning: its optimizer does not step.
        Returns scalar metrics for logging, keyed "<domain or route>/<term>" (plus "total/...").
        """
        state = self.forward_state(batch)

        self.set_discriminator_requires_grad(False)
        generator_info = self.step(
            self.generator_optimizer, self.compute_generator_losses(state), "total/generator"
        )

        self.set_discriminator_requires_grad(True)
        discriminator_info = self.step(
            self.discriminator_optimizer, self.compute_discriminator_losses(state), "total/discriminator"
        )

        return {**generator_info, **discriminator_info}

    def step(
        self,
        optimizer: torch.optim.Optimizer,
        losses: Dict[str, torch.Tensor],
        total_name: str,
    ) -> Dict[str, float]:
        """
        One optimizer step on the sum of the loss terms. With a term that is not finite the step is skipped:
        the gradients are zeroed, no parameter changes and a warning names the terms.
        Returns the scalar metrics (terms + total), of a skipped step too.
        """
        total = sum(losses.values())
        optimizer.zero_grad()

        bad = [name for name, loss in losses.items() if not torch.isfinite(loss)]
        if bad:
            warnings.warn(f"Non-finite loss terms, {total_name} step skipped: {bad}", stacklevel=2)
        else:
            total.backward()
            optimizer.step()

        return {**{name: loss.item() for name, loss in losses.items()}, total_name: total.item()}

    @torch.no_grad()
    def validation_step(self, batch: Dict[str, Dict[str, torch.Tensor]]) -> Dict[str, float]:
        """
        Unpaired diagnostics. "<domain>/val/<metric>", for the domain's own motion:
          - reconstruction_mse:        the normalized rows
          - reconstruction_position_m: mean Euclidean joint position error, in metres
        and "<source>_to_<destination>/val/<metric>", for every retarget:
          - latent_l1: between the source's latent and the retargeted motion's
          - realism:   mean patch score of the retargeted motion, judged as the destination domain

        There is no paired ground truth here: none of these is paired retarget accuracy.
        """
        state = self.forward_state(batch)
        metrics = {}

        for name, source in state.sources.items():
            error = torch.linalg.vector_norm(source.reconstruction_positions - source.positions, dim=-1)
            metrics[f"{name}/val/reconstruction_mse"] = F.mse_loss(source.reconstruction, source.motion).item()
            metrics[f"{name}/val/reconstruction_position_m"] = error.mean().item()

        for (source, destination), route in state.routes.items():
            prefix = f"{source}_to_{destination}/val/"
            metrics[prefix + "latent_l1"] = F.l1_loss(route.fake_latent, state.sources[source].latent).item()
            metrics[prefix + "realism"] = self.discriminate(destination, route.fake_positions).mean().item()

        return metrics

    def set_discriminator_requires_grad(self, requires_grad: bool) -> None:
        for parameter in self.model.discriminator_parameters():
            parameter.requires_grad_(requires_grad)

    def forward_state(self, batch: Dict[str, Dict[str, torch.Tensor]]) -> ForwardState:
        """
        batch: {domain: {"motion": [B, T, J + 1, 4], "bank_id": [B]}}

        Reconstructs every domain on its own banks, then retargets it onto every domain, itself included,
        on a uniformly drawn target bank per sample. Each domain's graph is computed here, once, and passed
        to the shared networks wherever that domain's skeleton is encoded or decoded.
        """
        model = self.model
        stages = {
            name: skeleton_graph(spec.parents.tolist(), self.device).stages
            for name, spec in self.domain_specs.items()
        }

        sources = {}
        for name, spec in self.domain_specs.items():
            bank_ids, motion = batch[name]["bank_id"], batch[name]["motion"]

            offset_features = model.encode_offsets(spec.offsets[bank_ids], stages[name])
            latent = model.encode(motion, stages[name], offset_features)
            reconstruction = model.decode(latent, stages[name], offset_features)

            sources[name] = SourceState(
                bank_ids=bank_ids,
                motion=motion,
                positions=self.positions(name, motion, bank_ids),
                latent=latent,
                reconstruction=reconstruction,
                reconstruction_positions=self.positions(name, reconstruction, bank_ids),
            )

        routes = {}
        for source, state in sources.items():
            for destination, spec in self.domain_specs.items():
                target_ids = torch.randint(spec.num_banks, state.bank_ids.shape, device=self.device)

                offset_features = model.encode_offsets(spec.offsets[target_ids], stages[destination])
                fake = model.decode(state.latent, stages[destination], offset_features)

                routes[(source, destination)] = RouteState(
                    target_ids=target_ids,
                    fake=fake,
                    fake_positions=self.positions(destination, fake, target_ids),
                    fake_latent=model.encode(fake, stages[destination], offset_features),
                )

        return ForwardState(sources=sources, routes=routes)

    def world_positions(self, domain: str, motion: torch.Tensor, bank_ids: torch.Tensor) -> torch.Tensor:
        """ Normalized motion [B, T, J + 1, 4] -> world joint positions [B, T, J, 3], on each sample's bank. """
        spec = self.domain_specs[domain]
        denormalized = motion * spec.std[bank_ids][:, None] + spec.mean[bank_ids][:, None]
        return world_positions(denormalized, spec.offsets[bank_ids], spec.parents)

    def positions(self, domain: str, motion: torch.Tensor, bank_ids: torch.Tensor) -> torch.Tensor:
        """
        The positions the losses and the discriminator read, [B, T, J, 3] in metres: the root's world
        position, then every other joint relative to the root.
        """
        return root_relative(self.world_positions(domain, motion, bank_ids))

    def end_effector_velocity(self, domain: str, positions: torch.Tensor, bank_ids: torch.Tensor) -> torch.Tensor:
        """
        Positions [B, T, J, 3] (see `positions`) -> every end effector's world displacement between frames,
        over the skeleton height of each sample's bank: [B, T - 1, E, 3].
        """
        # World: the root's position plus the root-relative one.
        ends = positions[:, :, :1] + positions[:, :, self.end_effectors[domain]]
        return (ends[:, 1:] - ends[:, :-1]) / self.heights[domain][bank_ids][:, None, None, None]

    def discriminate(self, domain: str, positions: torch.Tensor) -> torch.Tensor:
        """ Patch scores of positions [B, T, J, 3], judged as motion of `domain`: [B, T - kernel_size + 1]. """
        condition = torch.full((positions.shape[0],), self.domain_ids[domain], device=positions.device)
        return self.model.discriminator(positions, condition)

    def compute_generator_losses(self, state: ForwardState) -> Dict[str, torch.Tensor]:
        """
        Weighted generator terms, each logged on its own:
          - "<domain>/reconstruction": the normalized rows of the motion decoded back onto its own bank
          - "<domain>/position":       that reconstruction's joint positions
          - "<domain>/root_position":  that reconstruction's root position, over the skeleton height of its bank
        and on every "<source>_to_<destination>" route:
          - latent_consistency: L1 between the source's latent and the retargeted motion's, re-encoded
          - end_effector:       the retargeted motion's end-effector velocities against the source's, each
                                over its own skeleton's height (see `end_effector_velocity`)
          - adversarial:        the retargeted motion's patches, judged as the destination domain, pushed to 1
        """
        cfg = self.cfg
        losses = {}

        for name, source in state.sources.items():
            losses[f"{name}/reconstruction"] = cfg.reconstruction_lambda * F.mse_loss(
                source.reconstruction, source.motion
            )
            losses[f"{name}/position"] = cfg.position_lambda * F.mse_loss(
                source.reconstruction_positions, source.positions
            )
            # Entry 0 of the positions is the root's world position.
            heights = self.heights[name][source.bank_ids][:, None, None]
            losses[f"{name}/root_position"] = cfg.root_position_lambda * F.mse_loss(
                source.reconstruction_positions[:, :, 0] / heights, source.positions[:, :, 0] / heights
            )

        for (source, destination), route in state.routes.items():
            prefix = f"{source}_to_{destination}"
            scores = self.discriminate(destination, route.fake_positions)

            losses[f"{prefix}/latent_consistency"] = cfg.latent_consistency_lambda * F.l1_loss(
                route.fake_latent, state.sources[source].latent
            )
            losses[f"{prefix}/end_effector"] = cfg.end_effector_lambda * F.mse_loss(
                self.end_effector_velocity(destination, route.fake_positions, route.target_ids),
                self.end_effector_velocity(source, state.sources[source].positions, state.sources[source].bank_ids),
            )
            losses[f"{prefix}/adversarial"] = cfg.adversarial_lambda * F.mse_loss(scores, torch.ones_like(scores))

        return losses

    def compute_discriminator_losses(self, state: ForwardState) -> Dict[str, torch.Tensor]:
        """
        Least-squares discriminator loss per domain, logged as "<domain>/discriminator": judged as that
        domain, its real motion is pushed to 1 and every motion retargeted into it, detached, to 0.
        """
        losses = {}
        for name, source in state.sources.items():
            real = self.discriminate(name, source.positions)
            fake = self.discriminate(name, torch.cat([
                route.fake_positions.detach()
                for (_, destination), route in state.routes.items()
                if destination == name
            ]))
            losses[f"{name}/discriminator"] = 0.5 * (
                F.mse_loss(real, torch.ones_like(real)) + F.mse_loss(fake, torch.zeros_like(fake))
            )
        return losses

    @torch.no_grad()
    def visualize(
        self,
        batch: Dict[str, Dict[str, torch.Tensor]],
        save_dir: str | Path,
        fps: float = 30.0,
    ) -> None:
        """
        Save one animation per cross-domain route of the batch's first sample: the source motion (left)
        next to it on a drawn target bank (right), both in world positions, as
        "<source>_to_<destination>.gif" in `save_dir`.
        """
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)

        batch = {domain: {key: value[:1] for key, value in item.items()} for domain, item in batch.items()}
        state = self.forward_state(batch)

        for (source, destination), route in state.routes.items():
            if source == destination:
                continue

            left = self.world_positions(source, state.sources[source].motion, state.sources[source].bank_ids)[0]
            right = self.world_positions(destination, route.fake, route.target_ids)[0]
            # Half a metre beyond the source, along X.
            shift = (left[..., 0].max() - right[..., 0].min() + 0.5).item()
            right = right + right.new_tensor([shift, 0.0, 0.0])

            parents = self.domain_specs[source].parents.tolist() + [
                parent + left.shape[1] if parent >= 0 else -1
                for parent in self.domain_specs[destination].parents.tolist()
            ]
            visualize_motion(
                torch.cat([left, right], dim=1),
                parent_indices=parents,
                fps=fps,
                save_path=save_dir / f"{source}_to_{destination}.gif",
            )

    def checkpoint_metadata(self) -> Dict[str, Any]:
        """ What a checkpoint was trained on: the domains, in the order the discriminator numbers them. """
        return {
            "method": "dmp",
            "domains": [[name, spec.parents.tolist()] for name, spec in self.domain_specs.items()],
        }

    def state_dict(self) -> Dict[str, Any]:
        return {
            "model": self.model.state_dict(),
            "generator_optimizer": self.generator_optimizer.state_dict(),
            "discriminator_optimizer": self.discriminator_optimizer.state_dict(),
            "metadata": self.checkpoint_metadata(),
        }

    def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
        """ Rejects checkpoints of another method or of other domains rather than reusing their weights. """
        if state_dict.get("metadata") != self.checkpoint_metadata():
            raise ValueError("Checkpoint is incompatible with this DMP setup: its method or its domains differ")

        self.model.load_state_dict(state_dict["model"])
        self.generator_optimizer.load_state_dict(state_dict["generator_optimizer"])
        self.discriminator_optimizer.load_state_dict(state_dict["discriminator_optimizer"])
