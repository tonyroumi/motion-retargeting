"""
A batch of clips, each on its own skeleton of a `Skeleton` batch.

    local_rot  [B, T, J, 3, 3]  each joint's rotation relative to its parent (the root's: its world rotation)
    root_vel   [B, T, 3]        root displacement per frame, world frame, metres; zero on the first frame

Root velocity rather than root position, because velocity is what transfers between bodies: divide by the source's
height, multiply by the target's, and a short body takes the same steps with a shorter stride.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import torch

from motion_retargeting.kinematics.rotations import forward_kinematics, matrix_to_6d, quat_to_matrix

from .skeleton import Skeleton

MOTION_FEAT_DIM = 9  # 6D rotation + 3 root velocity channels (non-zero on the root only)


@dataclass
class Motion:
    local_rot: torch.Tensor
    root_vel: torch.Tensor

    @classmethod
    def from_batch(cls, batch: Dict[str, torch.Tensor]) -> "Motion":
        return cls(quat_to_matrix(batch["rotations"]), batch["root_velocity"])

    def root_position(self) -> torch.Tensor:
        """ [B, T, 3] root trajectory, integrated from velocity, starting at the origin. """
        return torch.cumsum(self.root_vel, dim=1)

    def positions(self, skeleton: Skeleton) -> torch.Tensor:
        """ [B, T, J, 3] joint positions by forward kinematics. """
        return forward_kinematics(self.local_rot, skeleton.offsets, skeleton.parents, self.root_position())

    def detach(self) -> "Motion":
        return Motion(self.local_rot.detach(), self.root_vel.detach())


def motion_features(motion: Motion, skeleton: Skeleton) -> torch.Tensor:
    """
    The per-joint network input, [B, T, J, MOTION_FEAT_DIM]: every joint's local rotation in 6D, and the root
    velocity over the height on the root (zeros on the other joints).
    """
    B, T, J = motion.local_rot.shape[:3]
    root = (motion.root_vel / skeleton.height[:, None, None])[:, :, None]  # [B, T, 1, 3]
    velocity = torch.cat([root, root.new_zeros(B, T, J - 1, 3)], dim=2)
    return torch.cat([matrix_to_6d(motion.local_rot), velocity], dim=-1)
