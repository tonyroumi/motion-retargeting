"""LAFAN1 human and the PAN reference dog, from centimeter, Y-up BVHs."""

from __future__ import annotations

import math
from pathlib import Path

from .reference_bvh import ReferenceBVHAdapter
from motion_retargeting.data.representations.motion import MotionData

from .utils import DOWN, FORWARD, LEFT, RIGHT, UP, continuous_signs


class LAFAN1Adapter(ReferenceBVHAdapter):
    # LAFAN authors its Hips with local +X up the spine and +Y forward, so the builder's
    # heading axis would point at the ceiling. This half turn about (1, 1, 0) swaps them to
    # +X forward, +Y up, +Z right, so that a character walking forward moves along canonical +X.
    root_rest = (0.0, math.sqrt(0.5), math.sqrt(0.5), 0.0)
    # Its captures face +Z in the world, where the other sources face +X.
    zforward_world = True
    # Its joint frames are bone-aligned: the canonical rest pose is a T-pose, standing on straight legs.
    rest_bones = {
        "LeftLeg": DOWN, "LeftFoot": DOWN, "LeftToe": FORWARD,
        "RightLeg": DOWN, "RightFoot": DOWN, "RightToe": FORWARD,
        "Spine1": UP, "Spine2": UP, "Head": UP,
        "LeftArm": LEFT, "LeftForeArm": LEFT, "LeftHand": LEFT,
        "RightArm": RIGHT, "RightForeArm": RIGHT, "RightHand": RIGHT,
    }
    rest_branches = {"Spine2": ("Neck", "LeftShoulder", "RightShoulder")}
    joint_names = [
        "Hips", "LeftUpLeg", "LeftLeg", "LeftFoot", "LeftToe",
        "RightUpLeg", "RightLeg", "RightFoot", "RightToe",
        "Spine", "Spine1", "Spine2", "Neck", "Head",
        "LeftShoulder", "LeftArm", "LeftForeArm", "LeftHand",
        "RightShoulder", "RightArm", "RightForeArm", "RightHand",
    ]
    # This architecture requires a complete, disjoint joint partition. Keep the
    # same three semantic keys across human/dog: limbs, trunk, head. Unlike the
    # reference's partial masks, arms and tail must not be left unassigned.
    body_names = {
        0: joint_names[1:9] + joint_names[14:],
        1: ["Hips", "Spine", "Spine1", "Spine2"],
        2: ["Neck", "Head"],
    }

    def __init__(self, device: str = "cpu"):
        super().__init__("lafan1", device=device)

    def _read_clip(self, path: Path) -> MotionData:
        # Its quaternions change sign between frames; make every joint's continuous.
        motion = super()._read_clip(path)
        motion.joint_rotations = continuous_signs(motion.joint_rotations)
        return motion


class DogAdapter(ReferenceBVHAdapter):
    # The dog's Hips has +Y up but +X pointing at its tail, with the half turn undone by `Spine`.
    # This half turn about Y gives the same frame as the human, so both domains' canonical root
    # velocities agree instead of having opposite signs.
    root_rest = (0.0, 0.0, 1.0, 0.0)
    joint_names = [
        "Hips", "Spine", "Spine1", "Neck", "Head",
        "LeftShoulder", "LeftArm", "LeftForeArm", "LeftHand",
        "RightShoulder", "RightArm", "RightForeArm", "RightHand",
        "LeftUpLeg", "LeftLeg", "LeftFoot", "RightUpLeg", "RightLeg", "RightFoot",
        "Tail", "Tail1",
    ]
    body_names = {
        0: joint_names[5:19],
        1: ["Hips", "Spine", "Spine1", "Tail", "Tail1"],
        2: ["Neck", "Head"],
    }

    def __init__(self, device: str = "cpu"):
        super().__init__("dog", device=device)
