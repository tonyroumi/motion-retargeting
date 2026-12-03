"""
Rotation matrices, the 6D representation, local <-> world, and forward kinematics on matrices.

* Rotations are 3x3 matrices in the last two dimensions, [..., 3, 3]. The adapters' quaternions are (w, x, y, z).
* The networks read and write the continuous 6D representation of Zhou et al. (2019): the first two columns
  of the matrix. Unlike quaternions it has no q / -q ambiguity and no discontinuity.
* A joint's local rotation is relative to its parent's frame; its world rotation composes the chain:

        R_world[j] = R_world[parent(j)] @ R_local[j],      R_local[j] = R_world[parent(j)]^T @ R_world[j]

  The root's local rotation is its world rotation.
* Parents come before their children (parents[j] < j), root first, so every function walks the tree in order.
* The 3x3 products here are written as broadcast multiply-and-sum, never `@`: they stay exact float32 when TF32
  matmuls or bf16 autocast are switched on for the networks (contact detection compares position differences
  against thresholds around 1e-3 body heights, about the size of a TF32 rounding error).
"""

from __future__ import annotations

from functools import lru_cache
from typing import Optional, Sequence, Tuple

import torch
import torch.nn.functional as F


def matmul3(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    """ [..., 3, 3] @ [..., 3, 3], in plain float arithmetic (see the module notes). """
    return (A[..., :, :, None] * B[..., None, :, :]).sum(-2)


def matvec3(R: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """ [..., 3, 3] @ [..., 3], in plain float arithmetic. """
    return (R * v[..., None, :]).sum(-1)


@lru_cache(maxsize=None)
def _tree(parents: Tuple[int, ...], device: torch.device) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Index tensors of one topology, built once per device (building them per call would copy host to device, and
    a blocking copy waits for all queued GPU work):

        parent_index [J]     each joint's parent, a root its own index
        is_root      [J]     bool
        chain        [J, J]  chain[j, k] = 1 where k lies on the path from j up to the root, j included, root excluded
    """
    J = len(parents)
    chain = torch.zeros(J, J)
    for j, p in enumerate(parents):
        if p >= 0:
            chain[j] = chain[p]
            chain[j, j] = 1.0
    parent_index = torch.tensor([j if p < 0 else p for j, p in enumerate(parents)], dtype=torch.long)
    is_root = torch.tensor([p < 0 for p in parents])
    return parent_index.to(device), is_root.to(device), chain.to(device)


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
        world.append(R_local[..., j, :, :] if p < 0 else matmul3(world[p], R_local[..., j, :, :]))
    return torch.stack(world, dim=-3)


def world_to_local(R_world: torch.Tensor, parents: Sequence[int]) -> torch.Tensor:
    """ [..., J, 3, 3] world rotations -> [..., J, 3, 3] local rotations. Exact; every joint at once. """
    parent_index, is_root, _ = _tree(tuple(parents), R_world.device)
    local = matmul3(R_world.index_select(-3, parent_index).transpose(-1, -2), R_world)
    return torch.where(is_root[:, None, None], R_world, local)


def joint_positions(
    R_world: torch.Tensor,
    offsets: torch.Tensor,
    parents: Sequence[int],
    root_position: torch.Tensor,
    joints: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Joint positions from WORLD rotations. A joint sits at its parent's position plus its bone, rotated by the
    parent's world rotation, p[j] = p[parent] + R_world[parent] @ offset[j]. Unrolled, p[j] is the root position
    plus the rotated bones along j's chain, so with world rotations in hand there is no recursion left: every bone
    at once, then one sum per joint over its chain.

    R_world:       [B, T, J, 3, 3]
    offsets:       [B, J, 3], rest-pose vectors from parent to joint
    root_position: [B, T, 3]
    joints:        optional [B, K] joint indices: only those joints' positions
    returns:       [B, T, J, 3], or [B, T, K, 3] with `joints`
    """
    parent_index, _, chain = _tree(tuple(parents), R_world.device)
    bones = matvec3(R_world.index_select(-3, parent_index), offsets[:, None])  # [B, T, J, 3]
    weights = chain[None, None] if joints is None else chain[joints][:, None]   # [1 or B, 1, J or K, J]
    return root_position[:, :, None] + (weights[..., None] * bones[:, :, None]).sum(-2)


def forward_kinematics(
    R_local: torch.Tensor,
    offsets: torch.Tensor,
    parents: Sequence[int],
    root_position: torch.Tensor,
) -> torch.Tensor:
    """
    Joint positions from LOCAL rotations, [B, T, J, 3]; see `joint_positions`.

    R_local:       [B, T, J, 3, 3]
    offsets:       [B, J, 3], rest-pose vectors from parent to joint
    root_position: [B, T, 3]
    returns:       [B, T, J, 3]
    """
    return joint_positions(local_to_world(R_local, parents), offsets, parents, root_position)
