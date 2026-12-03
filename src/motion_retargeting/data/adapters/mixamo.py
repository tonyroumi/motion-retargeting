"""Adapter for Mixamo characters, exported as Y-up BVHs in centimeters.

All BVHs are reduced to the same body joints, without fingers or end sites. The
Blender exports have a Z-forward bind pose; character-specific bends are removed
from the rest pose while preserving the motion through joint-frame corrections.
"""

from __future__ import annotations

from pathlib import Path
from typing import List

from motion_retargeting.data.representations.motion import MotionData

from .cmu import zforward_to_xforward_body
from .reference_bvh import ReferenceBVHAdapter
from .utils import DOWN, FORWARD, LEFT, RIGHT, UP, canonical_rest

REST_BONES = {
    "LeftLeg": DOWN,
    "LeftFoot": DOWN,
    "LeftToeBase": FORWARD,
    "RightLeg": DOWN,
    "RightFoot": DOWN,
    "RightToeBase": FORWARD,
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
REST_BRANCHES = {"Spine2": ("Neck", "LeftShoulder", "RightShoulder")}


class MixamoAdapter(ReferenceBVHAdapter):
    zforward_world = True
    # Selection order must place each parent before its children.
    joint_names = [
        "Hips",
        "LeftUpLeg",
        "LeftLeg",
        "LeftFoot",
        "LeftToeBase",
        "RightUpLeg",
        "RightLeg",
        "RightFoot",
        "RightToeBase",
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
        super().__init__("mixamo", device=device)

    def _files(self) -> List[Path]:
        """Load every character folder without applying a training manifest."""
        return sorted(self.raw_dir.rglob("*.bvh"))

    def _read_clip(self, path: Path) -> MotionData:
        motion = super()._read_clip(path)
        motion.joint_rotations, motion.offsets = zforward_to_xforward_body(
            motion.joint_rotations, motion.offsets
        )
        # Rest directions are canonical, so the body-frame conversion must come first.
        motion.joint_rotations, motion.offsets = canonical_rest(
            self._topology.parents.tolist(),
            self.joint_names,
            motion.offsets,
            motion.joint_rotations,
            REST_BONES,
            REST_BRANCHES,
        )
        return motion
