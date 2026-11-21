"""
DMP (dynamic message passing) as a retargeting method.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
import torch.nn.functional as F

from motion_retargeting.data.visualization.visualize import visualize_motion
from motion_retargeting.methods.base import RetargetingMethod
from motion_retargeting.resources.replay_buffer import ReplayBuffer

from .config import DMPConfig, DMPModelConfig, DomainSpec
from .graph import skeleton_graph
from .kinematics import end_effectors, skeleton_height, world_positions
from .model import DMPModel

# The networks' architecture, recorded in checkpoints: "root-graph-self" is MessageAggregation with a W_self self term
# on the graph where the root rotation is a joint row and the root position reads the end effectors
# (graph.adjacency). Earlier ones: "root-graph" (the same graph, a concatenated skip connection),
# "message-passing-roles-self" (global rows reading every edge), "message-passing-roles" and "message-passing";
# checkpoints without any were saved with the neighbor-averaging aggregation.
ARCHITECTURE = "root-graph-self"


@dataclass
class SourceState:
    """ The batch, all of one skeleton topology, encoded and decoded back onto its own skeleton banks. """
    skeleton: int              # its topology, an index into `DomainSpec.skeletons`
    bank_ids: torch.Tensor     # [B], each sample's bank among that topology's banks
    motion: torch.Tensor
    positions: torch.Tensor  # [B, T, J, 3], world joint positions (see `DMPMethod.positions`)
    latent: torch.Tensor
    reconstruction: torch.Tensor
    reconstruction_positions: torch.Tensor  # [B, T, J, 3], world joint positions


@dataclass
class RouteState:
    """ The samples of the batch retargeted onto banks of one skeleton topology (the source's own included). """
    skeleton: int              # the target topology
    samples: torch.Tensor      # [b], the samples of the batch retargeted onto it
    target_ids: torch.Tensor   # [b], the bank each of them is retargeted onto, among that topology's banks
    fake: torch.Tensor         # [b, T, J + 1, 4], normalized with the target bank's statistics
    fake_positions: torch.Tensor  # [b, T, J, 3], world joint positions
    fake_latent: torch.Tensor  # fake re-encoded on its target bank


@dataclass
class ForwardState:
    """ One generator forward and its kinematics; both optimizer steps of a train step reuse it. """
    source: SourceState
    routes: List[RouteState]


class DMPMethod(RetargetingMethod):
    """
    DMP retargeting method. Owns the one model every skeleton shares (`DMPModel`) and the generator /
    discriminator optimizers.

    All data sources form one motion domain: the skeleton banks of every topology among them. Every sample is
    retargeted from its bank onto a bank of that domain; the topologies differ only in what is passed to the
    model in a forward pass, their offsets and graph.
    """

    def __init__(
        self,
        model_cfg: DMPModelConfig,
        domain_spec: DomainSpec,
        learning_rate: float = 2e-4,
        device: str | torch.device = "cpu",
        cfg: DMPConfig | None = None,
    ):
        super().__init__()

        self.model_cfg = model_cfg
        self.cfg = cfg if cfg is not None else DMPConfig()

        self.device = torch.device(device)

        self.domain_spec = domain_spec.to(self.device)
        # Each topology's end effectors, and the skeleton height of each of its banks, [K].
        self.end_effectors = [end_effectors(skeleton.parents.tolist()) for skeleton in domain_spec.skeletons]
        self.heights = [
            skeleton_height(skeleton.offsets, skeleton.parents.tolist()) for skeleton in self.domain_spec.skeletons
        ]

        # One latent space: a latent row means the same chain on every skeleton.
        primitives = [skeleton_graph(skeleton.parents.tolist()).primitive for skeleton in domain_spec.skeletons]
        if any(primitive != primitives[0] for primitive in primitives):
            raise ValueError(
                "Every skeleton topology of the data sources must pool onto the same primitive graph, got: "
                + ", ".join(
                    f"{primitive} ({skeleton.num_joints} joints)"
                    for primitive, skeleton in zip(primitives, domain_spec.skeletons)
                )
            )

        self.model = DMPModel(model_cfg, max_joints=domain_spec.max_joints).to(self.device)
        # Past fakes the discriminator is also trained on, in its input shape: positions padded to max_joints, so
        # retargets onto every skeleton share the one pool.
        self.replay_buffer = ReplayBuffer(self.cfg.replay_buffer_size)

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

    def train_step(self, batch: Dict[str, torch.Tensor]) -> Dict[str, float]:
        """
        One generator forward, then in order:
          - generator (encoders + decoder) update, with discriminator parameters frozen; its adversarial
            gradient still flows through them
          - discriminator update, on the fakes of that same forward
        An update whose objective is not finite is skipped with a warning: its optimizer does not step.
        Returns scalar metrics for logging, each under one group: "generator/<term>", "discriminator/<term>" and
        "total/<optimizer>".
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
    def validation_step(self, batch: Dict[str, torch.Tensor]) -> Dict[str, float]:
        """
        Unpaired diagnostics, "val/<metric>". For the batch's own motion:
          - reconstruction_mse:        the normalized rows
          - reconstruction_position_m: mean Euclidean world joint position error, in metres
        and for its retargets:
          - latent_l1: between the source's latent and the retargeted motion's
          - realism:   mean patch score of the retargeted motion

        There is no paired ground truth here: none of these is paired retarget accuracy.
        """
        state = self.forward_state(batch)
        source = state.source

        error = torch.linalg.vector_norm(source.reconstruction_positions - source.positions, dim=-1)
        fake_latent, source_latent = self.route_latents(state)
        return {
            "val/reconstruction_mse": F.mse_loss(source.reconstruction, source.motion).item(),
            "val/reconstruction_position_m": error.mean().item(),
            "val/latent_l1": F.l1_loss(fake_latent, source_latent).item(),
            "val/realism": self.route_scores(state).mean().item(),
        }

    def set_discriminator_requires_grad(self, requires_grad: bool) -> None:
        for parameter in self.model.discriminator_parameters():
            parameter.requires_grad_(requires_grad)

    def forward_state(self, batch: Dict[str, torch.Tensor]) -> ForwardState:
        """
        batch: {"motion": [B, T, J + 1, 4], "bank_id": [B]}, every sample of one skeleton topology (see
        `data.SkeletonBatchSampler`), bank ids numbering the banks of the domain.

        Reconstructs the batch on its own banks, then retargets every sample onto a bank drawn uniformly from all
        banks of the domain, its own topology's included; the samples drawn onto one topology are decoded together.
        Each topology's graph is computed here, once, and passed to the shared networks wherever its skeleton is
        encoded or decoded.
        """
        model, domain = self.model, self.domain_spec
        stages = [skeleton_graph(skeleton.parents.tolist(), self.device).stages for skeleton in domain.skeletons]

        motion = batch["motion"]
        skeletons, bank_ids = domain.locate(batch["bank_id"])
        skeleton = int(skeletons[0])
        if not (skeletons == skeleton).all():
            raise ValueError("A DMP batch must be of one skeleton topology; batch it with data.SkeletonBatchSampler")
        spec = domain.skeletons[skeleton]

        offset_features = model.encode_offsets(spec.offsets[bank_ids], stages[skeleton])
        latent = model.encode(motion, stages[skeleton], offset_features)
        reconstruction = model.decode(latent, stages[skeleton], offset_features)

        source = SourceState(
            skeleton=skeleton,
            bank_ids=bank_ids,
            motion=motion,
            positions=self.positions(skeleton, motion, bank_ids),
            latent=latent,
            reconstruction=reconstruction,
            reconstruction_positions=self.positions(skeleton, reconstruction, bank_ids),
        )

        target_skeletons, target_banks = domain.locate(
            torch.randint(domain.num_banks, bank_ids.shape, device=self.device)
        )
        routes = []
        for target, target_spec in enumerate(domain.skeletons):
            samples = (target_skeletons == target).nonzero().flatten()
            if samples.numel() == 0:
                continue
            target_ids = target_banks[samples]

            offset_features = model.encode_offsets(target_spec.offsets[target_ids], stages[target])
            fake = model.decode(latent[samples], stages[target], offset_features)

            routes.append(RouteState(
                skeleton=target,
                samples=samples,
                target_ids=target_ids,
                fake=fake,
                fake_positions=self.positions(target, fake, target_ids),
                fake_latent=model.encode(fake, stages[target], offset_features),
            ))

        return ForwardState(source=source, routes=routes)

    def world_positions(self, skeleton: int, motion: torch.Tensor, bank_ids: torch.Tensor) -> torch.Tensor:
        """
        Normalized motion [B, T, J + 1, 4] of topology `skeleton` -> world joint positions [B, T, J, 3], on each
        sample's bank (among that topology's banks).
        """
        spec = self.domain_spec.skeletons[skeleton]
        denormalized = motion * spec.std[bank_ids][:, None] + spec.mean[bank_ids][:, None]
        return world_positions(denormalized, spec.offsets[bank_ids], spec.parents)

    def positions(self, skeleton: int, motion: torch.Tensor, bank_ids: torch.Tensor) -> torch.Tensor:
        """
        The positions the losses and the discriminator read: plain world joint positions, [B, T, J, 3] in metres.
        """
        return self.world_positions(skeleton, motion, bank_ids)

    def end_effector_velocity(self, skeleton: int, positions: torch.Tensor, bank_ids: torch.Tensor) -> torch.Tensor:
        """
        Positions [B, T, J, 3] (see `positions`) -> every end effector's world displacement between frames,
        over the skeleton height of each sample's bank: [B, T - 1, E, 3].
        """
        ends = positions[:, :, self.end_effectors[skeleton]]
        return (ends[:, 1:] - ends[:, :-1]) / self.heights[skeleton][bank_ids][:, None, None, None]

    def route_latents(self, state: ForwardState) -> Tuple[torch.Tensor, torch.Tensor]:
        """ Every retarget's re-encoded latent, and its source sample's latent, in route order: [B, ...] each. """
        samples = torch.cat([route.samples for route in state.routes])
        return torch.cat([route.fake_latent for route in state.routes]), state.source.latent[samples]

    def route_scores(self, state: ForwardState) -> torch.Tensor:
        """ Patch scores of every retarget, in route order: [B, T - kernel_size + 1]. """
        return torch.cat([self.model.discriminator(route.fake_positions) for route in state.routes])

    def compute_generator_losses(self, state: ForwardState) -> Dict[str, torch.Tensor]:
        """
        Weighted generator terms, each logged on its own as "generator/<term>". On the batch's own motion:
          - reconstruction: the normalized rows of the motion decoded back onto its own bank
          - position:       that reconstruction's joint positions
          - root_position:  that reconstruction's root position, over the skeleton height of its bank
        and on its retargets, every sample onto its drawn bank:
          - latent_consistency: L1 between the source's latent and the retargeted motion's, re-encoded
          - end_effector:       the retargeted motion's end-effector velocities against the source's, each
                                over its own skeleton's height (see `end_effector_velocity`)
          - adversarial:        the retargeted motion's patches pushed to 1
        """
        cfg = self.cfg
        source = state.source
        losses = {}

        losses["generator/reconstruction"] = cfg.reconstruction_lambda * F.mse_loss(source.reconstruction, source.motion)
        losses["generator/position"] = cfg.position_lambda * F.mse_loss(source.reconstruction_positions, source.positions)
        # Joint 0 of the positions is the root.
        heights = self.heights[source.skeleton][source.bank_ids][:, None, None]
        losses["generator/root_position"] = cfg.root_position_lambda * F.mse_loss(
            source.reconstruction_positions[:, :, 0] / heights, source.positions[:, :, 0] / heights
        )

        fake_latent, source_latent = self.route_latents(state)
        losses["generator/latent_consistency"] = cfg.latent_consistency_lambda * F.l1_loss(fake_latent, source_latent)

        source_velocity = self.end_effector_velocity(source.skeleton, source.positions, source.bank_ids)
        losses["generator/end_effector"] = cfg.end_effector_lambda * F.mse_loss(
            torch.cat([
                self.end_effector_velocity(route.skeleton, route.fake_positions, route.target_ids)
                for route in state.routes
            ]),
            torch.cat([source_velocity[route.samples] for route in state.routes]),
        )

        scores = self.route_scores(state)
        losses["generator/adversarial"] = cfg.adversarial_lambda * F.mse_loss(scores, torch.ones_like(scores))

        return losses

    def compute_discriminator_losses(self, state: ForwardState) -> Dict[str, torch.Tensor]:
        """
        Least-squares discriminator loss, logged as "discriminator/loss": the batch's real motion is pushed to 1 and
        its retargets to 0. The retargets are detached, padded to the discriminator's `max_joints` and mixed with
        past ones through the replay buffer (`DMPConfig.replay_buffer_size`; 0 passes them straight through).
        """
        discriminator = self.model.discriminator
        real = discriminator(state.source.positions)
        fake = discriminator(self.replay_buffer.query(torch.cat([
            F.pad(route.fake_positions.detach(), (0, 0, 0, discriminator.max_joints - route.fake_positions.shape[2]))
            for route in state.routes
        ])))
        return {
            "discriminator/loss": 0.5 * (F.mse_loss(real, torch.ones_like(real)) + F.mse_loss(fake, torch.zeros_like(fake)))
        }

    @torch.no_grad()
    def visualize(
        self,
        batch: List[Dict[str, torch.Tensor]],
        save_dir: str | Path,
        fps: float = 30.0,
    ) -> None:
        """
        Save one animation per ordered pair of different data sources: the source's sample (left) next to it
        retargeted onto a bank of the destination source, drawn at random (right), both in world positions, as
        "<source>_to_<destination>.gif" in `save_dir`. Routes from a source to itself are skipped.

        batch: one batch of one sample per source, {"motion", "bank_id", "source"} (see `DMPDataset.first_samples`);
        a source without a sample has no routes from it. Without the domain's sources there is nothing to pair.
        """
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)

        domain, model = self.domain_spec, self.model
        if domain.bank_sources is None:
            return
        bank_sources = domain.bank_sources.to(self.device)
        stages = [skeleton_graph(skeleton.parents.tolist(), self.device).stages for skeleton in domain.skeletons]

        for sample in batch:
            source = int(sample["source"][0])
            (skeleton,), bank_ids = domain.locate(sample["bank_id"][:1])
            skeleton, spec, motion = int(skeleton), domain.skeletons[int(skeleton)], sample["motion"][:1]

            offset_features = model.encode_offsets(spec.offsets[bank_ids], stages[skeleton])
            latent = model.encode(motion, stages[skeleton], offset_features)
            left = self.world_positions(skeleton, motion, bank_ids)[0]

            for destination, name in enumerate(domain.sources):
                banks = (bank_sources == destination).nonzero().flatten()
                if destination == source or banks.numel() == 0:
                    continue
                (target,), target_ids = domain.locate(banks[torch.randint(banks.numel(), (1,), device=self.device)])
                target, target_spec = int(target), domain.skeletons[int(target)]

                target_features = model.encode_offsets(target_spec.offsets[target_ids], stages[target])
                fake = model.decode(latent, stages[target], target_features)
                right = self.world_positions(target, fake, target_ids)[0]
                # Half a metre beyond the source, along X.
                shift = (left[..., 0].max() - right[..., 0].min() + 0.5).item()
                right = right + right.new_tensor([shift, 0.0, 0.0])

                parents = spec.parents.tolist() + [
                    parent + left.shape[1] if parent >= 0 else -1 for parent in target_spec.parents.tolist()
                ]
                visualize_motion(
                    torch.cat([left, right], dim=1),
                    parent_indices=parents,
                    fps=fps,
                    save_path=save_dir / f"{domain.sources[source]}_to_{name}.gif",
                )

    def checkpoint_metadata(self) -> Dict[str, Any]:
        """
        What a checkpoint was trained on: the one motion domain, each skeleton topology with its banks' offsets and
        normalization statistics, in the order the bank ids number them.
        """
        return {
            "method": "dmp",
            "architecture": ARCHITECTURE,
            "skeletons": [
                {
                    "parents": skeleton.parents.tolist(),
                    "offsets": skeleton.offsets.cpu(),
                    "mean": skeleton.mean.cpu(),
                    "std": skeleton.std.cpu(),
                }
                for skeleton in self.domain_spec.skeletons
            ],
        }

    def state_dict(self) -> Dict[str, Any]:
        return {
            "model": self.model.state_dict(),
            "generator_optimizer": self.generator_optimizer.state_dict(),
            "discriminator_optimizer": self.discriminator_optimizer.state_dict(),
            "metadata": self.checkpoint_metadata(),
        }

    def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
        """
        Rejects, rather than reusing its weights, a checkpoint of another method, of the per-group domains DMP had
        before the single motion domain, of an earlier network architecture (`ARCHITECTURE`), or of other skeleton
        topologies, banks or normalization statistics.
        """
        incompatible = "Checkpoint is incompatible with this DMP setup: "
        saved = state_dict.get("metadata") or {}
        if saved.get("method") != "dmp":
            raise ValueError(incompatible + "it is not a DMP checkpoint")
        if "skeletons" not in saved:
            raise ValueError(
                incompatible + "it was saved with separate dataset groups (domains), before DMP had one motion domain"
            )
        if saved.get("architecture") != ARCHITECTURE:
            raise ValueError(
                incompatible + "it was saved with an earlier network architecture "
                f"({saved.get('architecture', 'the neighbor-averaging aggregation with plain-mean pooling')!r}, "
                f"not {ARCHITECTURE!r}); retrain it"
            )

        current = self.checkpoint_metadata()["skeletons"]
        saved_skeletons = saved["skeletons"]
        if [skeleton["parents"] for skeleton in saved_skeletons] != [skeleton["parents"] for skeleton in current]:
            raise ValueError(incompatible + "its skeleton topologies differ")
        for saved_skeleton, skeleton in zip(saved_skeletons, current):
            if not torch.equal(saved_skeleton["offsets"].cpu(), skeleton["offsets"]):
                raise ValueError(incompatible + "its skeleton banks differ")
            for name in ("mean", "std"):
                if not torch.equal(saved_skeleton[name].cpu(), skeleton[name]):
                    raise ValueError(
                        incompatible + "its normalization statistics differ (also the case for checkpoints saved "
                        "before the two global rows shared their statistics across banks; retrain those)"
                    )

        self.model.load_state_dict(state_dict["model"])
        self.generator_optimizer.load_state_dict(state_dict["generator_optimizer"])
        self.discriminator_optimizer.load_state_dict(state_dict["discriminator_optimizer"])
