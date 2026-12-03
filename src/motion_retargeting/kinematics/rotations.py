"""
Rotation matrices, the 6D representation, local <-> world, and forward kinematics on matrices.

* Rotations are 3x3 matrices in the last two dimensions, [..., 3, 3]. The adapters' quaternions are (w, x, y, z).
* The networks read and write the continuous 6D representation of Zhou et al. (2019): the first two columns
  of the matrix. Unlike quaternions it has no q / -q ambiguity and no discontinuity.
* A joint's local rotation is relative to its parent's frame; its world rotation composes the chain:

        R_world[j] = R_world[parent(j)] @ R_local[j],      R_local[j] = R_world[parent(j)]^T @ R_world[j]

  The root's local rotation is its world rotation.
* Parents come before their children (parents[j] < j), root first, so every function walks the tree in order.
"""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn.functional as F


def quat_to_matrix(q: torch.Tensor) -> torch.Tensor:
    """ [..., 4] quaternions (w, x, y, z) -> [..., 3, 3] rotation matrices. """
    w, x, y, z = F.normalize(q, dim=-1).unbind(dim=-1)
    return torch.stack(
        [
            1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
            2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
            2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
        ],
        dim=-1,
    ).reshape(*q.shape[:-1], 3, 3)


def matrix_to_6d(R: torch.Tensor) -> torch.Tensor:
    """ [..., 3, 3] -> [..., 6]: the first two columns, concatenated. """
    return torch.cat([R[..., :, 0], R[..., :, 1]], dim=-1)


def sixd_to_matrix(x: torch.Tensor) -> torch.Tensor:
    """ [..., 6] -> [..., 3, 3] by Gram-Schmidt. Any 6 numbers map to a valid rotation. """
    a1, a2 = x[..., :3], x[..., 3:]
    b1 = F.normalize(a1, dim=-1)
    b2 = F.normalize(a2 - (b1 * a2).sum(-1, keepdim=True) * b1, dim=-1)
    b3 = torch.cross(b1, b2, dim=-1)
    return torch.stack([b1, b2, b3], dim=-1)  # as columns


def local_to_world(R_local: torch.Tensor, parents: Sequence[int]) -> torch.Tensor:
    """ [..., J, 3, 3] local rotations -> [..., J, 3, 3] world rotations. """
    world = []
    for j, p in enumerate(parents):
        world.append(R_local[..., j, :, :] if p < 0 else world[p] @ R_local[..., j, :, :])
    return torch.stack(world, dim=-3)


def world_to_local(R_world: torch.Tensor, parents: Sequence[int]) -> torch.Tensor:
    """ [..., J, 3, 3] world rotations -> [..., J, 3, 3] local rotations. Exact. """
    local = []
    for j, p in enumerate(parents):
        if p < 0:
            local.append(R_world[..., j, :, :])
        else:
            local.append(R_world[..., p, :, :].transpose(-1, -2) @ R_world[..., j, :, :])
    return torch.stack(local, dim=-3)


def forward_kinematics(
    R_local: torch.Tensor,
    offsets: torch.Tensor,
    parents: Sequence[int],
    root_position: torch.Tensor,
) -> torch.Tensor:
    """
    Joint positions: a joint sits at its parent's position plus its bone, rotated by the parent's world rotation,

        p[j] = p[parent] + R_world[parent] @ offset[j]

    R_local:       [B, T, J, 3, 3]
    offsets:       [B, J, 3], rest-pose vectors from parent to joint
    root_position: [B, T, 3]
    returns:       [B, T, J, 3]
    """
    R_world = local_to_world(R_local, parents)
    offsets = offsets[:, None, :, :, None]  # [B, 1, J, 3, 1]
    positions = []
    for j, p in enumerate(parents):
        if p < 0:
            positions.append(root_position)
        else:
            positions.append(positions[p] + (R_world[..., p, :, :] @ offsets[:, :, j]).squeeze(-1))
    return torch.stack(positions, dim=-2)
