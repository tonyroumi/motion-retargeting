"""Adapter for LAFAN1 human motion, stored as Y-up BVHs in centimeters."""

from __future__ import annotations

import math
from pathlib import Path

from motion_retargeting.data.representations.motion import MotionData

from .reference_bvh import ReferenceBVHAdapter
from .utils import DOWN, FORWARD, LEFT, RIGHT, UP, continuous_signs


class LAFAN1Adapter(ReferenceBVHAdapter):
    # Hips has local +X up and +Y forward. This half turn swaps them to +X forward, +Y up.
    root_rest = (0.0, math.sqrt(0.5), math.sqrt(0.5), 0.0)
    zforward_world = True
    rest_bones = {
        "LeftLeg": DOWN,
        "LeftFoot": DOWN,
        "LeftToe": FORWARD,
        "RightLeg": DOWN,
        "RightFoot": DOWN,
        "RightToe": FORWARD,
        "Spine1": UP,
        "Spine2": UP,
        "Head": UP,
        "LeftArm": LEFT,
        "LeftForeArm": LEFT,
        "LeftHand": LEFT,
        "RightArm": RIGHT,
        "RightForeArm": RIGHT,
        "RightHand": RIGHT,
    }
    rest_branches = {"Spine2": ("Neck", "LeftShoulder", "RightShoulder")}
    joint_names = [
        "Hips",
        "LeftUpLeg",
        "LeftLeg",
        "LeftFoot",
        "LeftToe",
        "RightUpLeg",
        "RightLeg",
        "RightFoot",
        "RightToe",
        "Spine",
        "Spine1",
        "Spine2",
        "Neck",
        "Head",
        "LeftShoulder",
        "LeftArm",
        "LeftForeArm",
        "LeftHand",
        "RightShoulder",
        "RightArm",
        "RightForeArm",
        "RightHand",
    ]

    def __init__(self, device: str = "cpu"):
        super().__init__("lafan1", device=device)

    def _read_clip(self, path: Path) -> MotionData:
        motion = super()._read_clip(path)
        motion.joint_rotations = continuous_signs(motion.joint_rotations)
        return motion
