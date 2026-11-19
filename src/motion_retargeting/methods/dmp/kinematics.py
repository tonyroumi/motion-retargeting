"""
Joint positions of DMP's motion rows.
"""

from __future__ import annotations

import torch

from motion_retargeting.kinematics import ForwardKinematics


def world_positions(motion: torch.Tensor, offsets: torch.Tensor, parents: torch.Tensor) -> torch.Tensor:
    """
    motion:  [B, T, J + 1, 4], denormalized rows: the edges, the global rotation, the global position
    offsets: [B, J, 3]
    parents: [J]
    returns: [B, T, J, 3]
    """
    # Joint order: the root's rotation is the global rotation, and joint e + 1's is on edge e.
    rotations = torch.cat([motion[:, :, -2:-1], motion[:, :, :-2]], dim=2)
    offsets = offsets[:, None].expand(-1, motion.shape[1], -1, -1)

    positions, _ = ForwardKinematics(parents, offsets)(rotations, motion[:, :, -1, :3])
    return positions


def root_relative(positions: torch.Tensor) -> torch.Tensor:
    """ [B, T, J, 3] -> [B, T, J, 3]: the root's world position, then every other joint relative to the root. """
    root = positions[:, :, :1]
    return torch.cat([root, positions[:, :, 1:] - root], dim=2)
