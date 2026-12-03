"""Adapter for BANDAI-Namco BVHs: Y-up, Z-forward, with lengths in centimeters.

The ground anchor is folded into Hips, which becomes the moving root. Joint frames
are then re-expressed as an upright, X-forward body with a canonical rest pose.
"""

from __future__ import annotations

import math
import warnings
from typing import Callable, List, Optional, Tuple

import torch

from motion_retargeting.data.representations.motion import MotionData
from motion_retargeting.kinematics.quaternions import quat_apply, quat_conjugate, quat_mul

from .base import MotionSourceAdapter
from .cmu import (
    zforward_to_xforward_body,
    zforward_to_xforward_quaternion,
    zforward_to_xforward_vector,
)
from .utils import DOWN, FORWARD, LEFT, RIGHT, UP, canonical_rest, continuous_signs

CENTIMETERS_TO_METERS = 0.01
TRANSLATION_TOLERANCE = 0.1  # Centimeters from a non-root joint's fixed offset.

# Hips has its local X axis along the spine: upright is +90 degrees about Z.
HIPS_UPRIGHT = (math.cos(math.pi / 4), 0.0, 0.0, math.sin(math.pi / 4))

REST_BONES = {
    "Chest": UP,
    "Head": UP,
    "UpperArm_L": LEFT,
    "LowerArm_L": LEFT,
    "Hand_L": LEFT,
    "UpperArm_R": RIGHT,
    "LowerArm_R": RIGHT,
    "Hand_R": RIGHT,
    "LowerLeg_L": DOWN,
    "Foot_L": DOWN,
    "Toes_L": FORWARD,
    "LowerLeg_R": DOWN,
    "Foot_R": DOWN,
    "Toes_R": FORWARD,
}
REST_BRANCHES = {"Chest": ("Neck", "Shoulder_L", "Shoulder_R")}


class BANDAIAdapter(MotionSourceAdapter):
    end_effectors = {
        "head": "Head",
        "left_hand": "Hand_L",
        "right_hand": "Hand_R",
        "left_foot": "Foot_L",
        "right_foot": "Foot_R",
    }

    def __init__(self, device: str = "cpu"):
        super().__init__("bandai", device=device)

    def _extract(self) -> List[MotionData]:
        files = sorted(p for p in self.raw_dir.rglob("*.bvh"))

        import bvhio
        from tqdm import tqdm

        motions: List[MotionData] = []
        for bvh_file in tqdm(files, desc="Extracting BANDAI Data"):
            data = bvhio.readAsBvh(str(bvh_file))
            motion = self._convert_clip(data, bvh_file)
            if motion is None:
                continue
            if self._keep(motion, bvh_file):
                motions.append(motion)

        return motions

    def _convert_clip(self, data, bvh_file) -> Optional[MotionData]:
        """Convert one parsed BVH, skipping clips with invalid timing or non-finite values."""
        if data.FrameCount < 1 or not math.isfinite(data.FrameTime) or data.FrameTime <= 0:
            warnings.warn(f"{bvh_file}: skipped, no frames or no positive Frame Time")
            return None

        # Keep legs before the spine so the chain order matches the other sources.
        joints, parents = flatten_hierarchy(
            data.Root.Children[0], child_order=lambda joint: joint.Name == "Spine"
        )
        offsets = rest_offsets(joints)
        warn_translated_joints(bvh_file, joints[1:])

        # bvhio composes the intrinsic channel order and exposes (w, x, y, z).
        joint_rotations = torch.as_tensor(
            [[list(pose.Rotation) for pose in joint.Keyframes] for joint in joints],
            dtype=torch.float32,
        ).transpose(0, 1)  # [T, J, 4]

        # The dropped ground anchor can translate; compose its full transform with Hips.
        anchor = torch.as_tensor(
            [list(pose.Rotation) for pose in data.Root.Keyframes], dtype=torch.float32
        )
        root_position = CENTIMETERS_TO_METERS * (
            keyframe_positions(data.Root) + quat_apply(anchor, keyframe_positions(joints[0]))
        )
        joint_rotations[:, 0] = quat_mul(anchor, joint_rotations[:, 0])

        if not all(
            torch.isfinite(tensor).all() for tensor in (offsets, joint_rotations, root_position)
        ):
            warnings.warn(f"{bvh_file}: skipped, non-finite motion values")
            return None

        joint_rotations, offsets = uprighten_root(joint_rotations, offsets, parents)
        joint_rotations[:, 0] = zforward_to_xforward_quaternion(joint_rotations[:, 0])
        joint_rotations, offsets = zforward_to_xforward_body(joint_rotations, offsets)

        joint_names = [joint.Name for joint in joints]
        joint_rotations, offsets = canonical_rest(
            parents, joint_names, offsets, joint_rotations, REST_BONES, REST_BRANCHES
        )
        joint_rotations = continuous_signs(joint_rotations)

        return self._construct_motion(
            parents=parents,
            offsets=offsets,
            joint_rotations=joint_rotations,
            root_position=zforward_to_xforward_vector(root_position),
            fps=float(round(1.0 / data.FrameTime)),  # BVH frame times are rounded decimals.
            joint_names=joint_names,
        )


def flatten_hierarchy(root, child_order: Optional[Callable] = None) -> Tuple[list, List[int]]:
    """Return joints and parent indices in depth-first order, including the root.

    Children retain file order unless child_order supplies a stable sorting key.
    """
    joints: list = []
    parents: List[int] = []

    def visit(joint, parent: int) -> None:
        joints.append(joint)
        parents.append(parent)

        index = len(joints) - 1
        children = sorted(joint.Children, key=child_order) if child_order else joint.Children
        for child in children:
            visit(child, index)

    visit(root, -1)
    return joints, parents


def rest_offsets(joints: list) -> torch.Tensor:
    """Return parent-relative offsets [J, 3] in meters, with a zero root offset."""
    offsets = torch.as_tensor([list(joint.Offset) for joint in joints], dtype=torch.float32)
    offsets[0] = 0.0
    return offsets * CENTIMETERS_TO_METERS


def keyframe_positions(joint) -> torch.Tensor:
    """Return a joint's position channels [T, 3] in centimeters."""
    return torch.as_tensor([list(pose.Position) for pose in joint.Keyframes], dtype=torch.float32)


def uprighten_root(
    joint_rotations: torch.Tensor,
    offsets: torch.Tensor,
    parents: List[int],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Move HIPS_UPRIGHT out of the root frame and into its direct children.

    World joint positions are unchanged. For A = HIPS_UPRIGHT:

        q_root' = q_root * A^-1
        q_child' = A * q_child
        offset_child' = A * offset_child

    joint_rotations: [T, J, 4], (w, x, y, z)
    offsets:         [J, 3]
    """
    joint_rotations = joint_rotations.clone()
    offsets = offsets.clone()
    upright = joint_rotations.new_tensor(HIPS_UPRIGHT)

    joint_rotations[:, 0] = quat_mul(joint_rotations[:, 0], quat_conjugate(upright))
    for joint, parent in enumerate(parents):
        if parent != 0:
            continue
        joint_rotations[:, joint] = quat_mul(upright, joint_rotations[:, joint])
        offsets[joint] = quat_apply(upright, offsets[joint])

    return joint_rotations, offsets


def warn_translated_joints(path, joints: list) -> None:
    """Warn when discarded non-root translation exceeds the fixed-offset tolerance."""
    for joint in joints:
        deviation = (
            (keyframe_positions(joint) - torch.as_tensor(list(joint.Offset))).abs().max().item()
        )
        if deviation > TRANSLATION_TOLERANCE:
            warnings.warn(
                f"{path}: {joint.Name} translates up to {deviation:.2f} cm off its offset; kept fixed"
            )
