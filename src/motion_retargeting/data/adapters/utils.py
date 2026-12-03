"""Quaternion continuity, canonical rest poses, and capture-glitch detection."""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from motion_retargeting.kinematics.quaternions import quat_apply, quat_conjugate, quat_mul

# Canonical body frame: +Y up, +X forward, +Z right.
UP = (0.0, 1.0, 0.0)
DOWN = (0.0, -1.0, 0.0)
FORWARD = (1.0, 0.0, 0.0)
LEFT = (0.0, 0.0, -1.0)
RIGHT = (0.0, 0.0, 1.0)

# Capture-glitch thresholds; angular thresholds apply to individual frame steps.
MAX_ROOT_SPEED = 15.0  # meters per second
MAX_JUMP = 90.0  # degrees, when larger than JUMP_RATIO times the local median
JUMP_RATIO = 4.0
JUMP_WINDOW = 4  # neighboring steps on each side
MAX_STEP = 120.0  # degrees, regardless of neighboring motion


def continuous_signs(rotations: torch.Tensor) -> torch.Tensor:
    """Choose continuous quaternion signs for each joint in [T, J, 4].

    Flip a quaternion when its dot product with the previous returned frame is
    negative. Since q and -q represent the same rotation, joint positions stay fixed.
    """
    flips = (rotations[1:] * rotations[:-1]).sum(dim=-1) < 0  # [T - 1, J]
    signs = torch.cat([torch.zeros_like(flips[:1]), flips]).long().cumsum(dim=0) % 2
    return torch.where(signs[..., None] == 1, -rotations, rotations)


def swing(source: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Return the shortest rotation from `source` [3] to `target` [3], as wxyz."""
    source, target = F.normalize(source, dim=0), F.normalize(target, dim=0)
    w = 1.0 + torch.dot(source, target)
    axis = torch.linalg.cross(source, target)
    if w < 1e-6:
        # Opposite directions need a half turn about a perpendicular axis.
        other = source.new_tensor([1.0, 0.0, 0.0] if abs(source[0]) < 0.9 else [0.0, 1.0, 0.0])
        w, axis = source.new_zeros(()), torch.linalg.cross(source, other)
    return F.normalize(torch.cat([w.reshape(1), axis]), dim=0)


def frame_rotation(up: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    """Return a wxyz quaternion aligning `up` with +Y and perpendicular `right` with +Z."""
    from scipy.spatial.transform import Rotation

    y = F.normalize(up, dim=0)
    z = F.normalize(right - torch.dot(right, y) * y, dim=0)
    source = torch.stack([torch.linalg.cross(y, z), y, z], dim=1)  # Source-frame axes.
    x, y, z, w = Rotation.from_matrix(source.T.double().numpy()).as_quat()
    return up.new_tensor([w, x, y, z])


def canonical_rest(
    parents: Sequence[int],
    names: Sequence[str],
    offsets: torch.Tensor,
    rotations: torch.Tensor,
    bones: Dict[str, Tuple[float, float, float]],
    branches: Dict[str, Tuple[str, str, str]],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Re-express the rest pose without changing world joint positions.

    parents:   [J], root first, parents before children
    offsets:   [J, 3], parent-relative rest offsets
    rotations: [T, J, 4], local wxyz quaternions; the root rotation is global

    A fixed frame correction R_j changes each non-root joint as follows:

        offset_j' = R_parent * offset_j
        q_j' = R_parent * q_j * R_j^-1

    The root keeps its frame. Branch joints use `branches[name] = (up, left,
    right)` to align their children with +Y and +Z. Single-child joints use the
    shortest turn toward `bones[child_name]`; leaves inherit their parent's
    correction. Return the corrected (rotations, offsets).
    """
    children: List[List[int]] = [[] for _ in parents]
    for joint, parent in enumerate(parents[1:], 1):
        children[parent].append(joint)

    corrections: List[torch.Tensor] = []
    for joint, parent in enumerate(parents):
        if parent < 0:
            correction = offsets.new_tensor([1.0, 0.0, 0.0, 0.0])
        elif len(children[joint]) > 1:
            up, left, right = (names.index(name) for name in branches[names[joint]])
            correction = frame_rotation(offsets[up], offsets[right] - offsets[left])
        elif len(children[joint]) == 1:
            (child,) = children[joint]
            bone = quat_apply(corrections[parent], offsets[child])
            correction = quat_mul(
                swing(bone, offsets.new_tensor(bones[names[child]])), corrections[parent]
            )
        else:
            correction = corrections[parent]
        corrections.append(correction)

    correction = torch.stack(corrections)  # [J, 4]
    parent_correction = torch.stack([corrections[max(parent, 0)] for parent in parents])

    new_offsets = quat_apply(parent_correction, offsets)
    new_offsets[0] = offsets[0]

    new_rotations = quat_mul(rotations, quat_conjugate(correction).expand_as(rotations))
    new_rotations[:, 1:] = quat_mul(
        parent_correction[1:].expand_as(new_rotations[:, 1:]), new_rotations[:, 1:]
    )
    return new_rotations, new_offsets


def find_glitch(
    rotations: torch.Tensor,
    root_position: torch.Tensor,
    fps: float,
    names: Optional[Sequence[str]] = None,
) -> Optional[str]:
    """Return the first capture-glitch reason, or None for a usable clip.

    rotations:     [T, J, 4], local wxyz quaternions
    root_position: [T, 3]

    Check non-finite values, root speed, then abrupt local rotations at every
    joint. Angular jumps use both an absolute limit and a neighboring-step median.
    """
    if not (torch.isfinite(rotations).all() and torch.isfinite(root_position).all()):
        return "non-finite values"
    if rotations.shape[0] < 2:
        return None

    speed = (root_position[1:] - root_position[:-1]).norm(dim=-1) * fps  # [T - 1]
    max_speed = speed.max()
    if max_speed > MAX_ROOT_SPEED:
        frame = int(speed.argmax()) + 1
        return f"root moves at {max_speed:.1f} m/s at frame {frame}"

    dot = (rotations[1:] * rotations[:-1]).sum(dim=-1).abs().clamp(max=1.0)
    steps = torch.rad2deg(2.0 * torch.acos(dot))  # [T - 1, J], independent of quaternion sign
    typical = _neighboring_steps(steps)

    glitches = (steps > MAX_STEP) | ((steps > MAX_JUMP) & (steps > JUMP_RATIO * typical))
    if glitches.any():
        step, joint = (int(i) for i in torch.nonzero(glitches)[0])
        name = names[joint] if names else f"joint {joint}"
        return f"{name} turns {steps[step, joint]:.0f} degrees in one frame at frame {step + 1}"
    return None


def _neighboring_steps(steps: torch.Tensor) -> torch.Tensor:
    """Return neighboring-step medians, excluding the center and clamping to 1 degree."""
    padded = F.pad(steps.T[None], (JUMP_WINDOW, JUMP_WINDOW), mode="replicate")[0]
    windows = padded.unfold(1, 2 * JUMP_WINDOW + 1, 1)
    neighbors = torch.cat([windows[..., :JUMP_WINDOW], windows[..., JUMP_WINDOW + 1 :]], dim=-1)
    return neighbors.median(dim=-1).values.T.clamp(min=1.0)
