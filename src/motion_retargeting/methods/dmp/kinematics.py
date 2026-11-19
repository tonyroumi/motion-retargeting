"""
Joint positions of DMP's motion rows, and a skeleton's end effectors and height.
"""

from __future__ import annotations

from typing import List, Sequence

import torch

from motion_retargeting.kinematics import ForwardKinematics

from .graph import chains, edge_list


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


def end_effectors(parents: Sequence[int]) -> List[int]:
    """
    The leaf joints, in the order of the chains they end. Skeletons that pool onto the same primitive graph
    have as many of them, in the same order.
    """
    edges = edge_list(parents)
    inner = {parent for parent, _ in edges}
    ends = [edges[chain[-1]][1] for chain in chains(edges)]
    return [joint for joint in ends if joint not in inner]


def skeleton_height(offsets: torch.Tensor, parents: Sequence[int]) -> torch.Tensor:
    """
    offsets: [K, J, 3] -> [K], metres: the skeleton's height as a tree, the longest path along its bones
    from the root to an end effector. Not a vertical extent.
    """
    lengths = torch.linalg.vector_norm(offsets, dim=-1)  # [K, J]
    depths = [torch.zeros_like(lengths[:, 0])]
    for joint in range(1, len(parents)):
        depths.append(depths[int(parents[joint])] + lengths[:, joint])
    return torch.stack(depths, dim=1).amax(dim=1)
