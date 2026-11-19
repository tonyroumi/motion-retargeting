"""
DMP (dynamic message passing) as a retargeting method: SAN's training on DMP's networks.
"""

from __future__ import annotations

from typing import Any, Dict

import torch

from motion_retargeting.methods.base import RetargetingMethod
from motion_retargeting.methods.san.config import DomainSpec, SANConfig
from motion_retargeting.methods.san.method import SANMethod
from motion_retargeting.resources.replay_buffer import ReplayBuffer

from .config import DMPModelConfig
from .model import DMPModel


class DMPMethod(SANMethod):
    """
    DMP retargeting method. Owns the per-domain networks (`DMPModel`) and the generator / discriminator
    optimizers. The data view, kinematics, objective and update order are SAN's, inherited as they are;
    its adversarial terms score the positional patches of each domain's discriminator.
    """

    def __init__(
        self,
        model_cfg: DMPModelConfig,
        domain_specs: Dict[str, DomainSpec],
        learning_rate: float = 2e-4,
        device: str | torch.device = "cpu",
        cfg: SANConfig | None = None,
    ):
        # Not SANMethod's constructor, which builds SAN's networks; the rest of its setup is repeated here.
        RetargetingMethod.__init__(self)

        self.model_cfg = model_cfg
        self.cfg = cfg if cfg is not None else SANConfig()
        self.domain_specs = domain_specs

        self.device = torch.device(device)

        self.model = DMPModel(model_cfg, domain_specs).to(self.device)

        self.generator_optimizer = torch.optim.Adam(
            self.model.generator_parameters(), lr=learning_rate, betas=tuple(self.cfg.betas)
        )
        self.discriminator_optimizer = torch.optim.Adam(
            self.model.discriminator_parameters(), lr=learning_rate, betas=tuple(self.cfg.betas)
        )

        self.buffers = {
            domain: ReplayBuffer(
                self.cfg.replay_buffer_size,
                self.cfg.swap_probability,
            )
            for domain in self.domain_specs
        }

        # Counts train steps, for `cfg.loss_grad_norm_interval`.
        self.num_steps = 0

    def computation_metadata(self) -> Dict[str, Any]:
        """ What a checkpoint's weights mean. The banks' values live in the model's persistent buffers. """
        return {
            "method": "dmp",
            "representation": "edge_parent_quaternions_absolute_root_xyz",
            "physical_units": "metres_with_static_path_offsets_in_centimetres",
            "normalization_scope": "per_skeleton_bank_all_channels_before_holdout",
            "domains": {
                name: {
                    "parents": spec.parents.tolist(),
                    "num_skeleton_banks": spec.num_banks,
                    "end_effector_ids": spec.end_effectors,
                }
                for name, spec in self.domain_specs.items()
            },
        }

    def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
        """ Rejects checkpoints of any other method or setup rather than reusing their weights. """
        expected, found = self.computation_metadata(), state_dict.get("computation", {})
        different = [key for key in expected if found.get(key) != expected[key]]
        if different:
            raise ValueError(f"Checkpoint is incompatible with this DMP setup, differing in: {different}")

        self.model.load_state_dict(state_dict["model"])
        self.generator_optimizer.load_state_dict(state_dict["generator_optimizer"])
        self.discriminator_optimizer.load_state_dict(state_dict["discriminator_optimizer"])
