"""Shared conversion of Y-up, centimeter BVHs to a fixed named joint topology."""

from __future__ import annotations

import math
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch

from motion_retargeting.data.representations.motion import MotionData
from motion_retargeting.data.representations.skeleton import SkeletonTopology
from motion_retargeting.kinematics.forward import ForwardKinematics
from motion_retargeting.kinematics.quaternions import quat_apply, quat_conjugate, quat_mul

from .bandai import flatten_hierarchy, keyframe_positions, rest_offsets
from .base import MotionSourceAdapter
from .cmu import zforward_to_xforward_quaternion, zforward_to_xforward_vector
from .utils import canonical_rest


class ReferenceBVHAdapter(MotionSourceAdapter):
    """Load named BVH joints with local rotations and a world-relative root.

    root_rest makes an identity root upright with local +X forward.
    zforward_world turns the source world from Z-forward to X-forward.
    rest_bones and rest_branches define the canonical rest pose.

    Source frames are retained; resampling and heading removal belong to the builder.
    """

    joint_names: List[str]
    root_rest: Optional[Tuple[float, float, float, float]] = None
    zforward_world: bool = False
    rest_bones: Optional[Dict[str, Tuple[float, float, float]]] = None
    rest_branches: Optional[Dict[str, Tuple[str, str, str]]] = None
    end_effectors = {
        "head": "Head",
        "left_hand": "LeftHand",
        "right_hand": "RightHand",
        "left_foot": "LeftFoot",
        "right_foot": "RightFoot",
    }

    def _files(self) -> List[Path]:
        """Find BVHs, applying the optional training manifest by filename stem."""
        files = sorted(self.raw_dir.rglob("*.bvh"))
        manifest = self.raw_dir / "train.txt"
        if manifest.exists():
            wanted = {
                Path(line.strip()).stem
                for line in manifest.read_text().splitlines()
                if line.strip()
            }
            available = {path.stem for path in files}
            missing = wanted - available
            if missing:
                raise FileNotFoundError(f"{manifest}: missing clips: {sorted(missing)}")
            files = [path for path in files if path.stem in wanted]
        else:
            warnings.warn(
                f"{self.dataset_name}: no {manifest}; using every BVH, not the reference train split",
                stacklevel=2,
            )
        return files

    def _extract(self) -> List[MotionData]:
        from tqdm import tqdm

        motions = [
            (path, self._read_clip(path))
            for path in tqdm(self._files(), desc=f"Extracting {self.dataset_name}")
        ]
        return [motion for path, motion in motions if self._keep(motion, path)]

    def _read_clip(self, path: Path) -> MotionData:
        import bvhio

        data = bvhio.readAsBvh(str(path))
        if data.FrameCount < 1 or not math.isfinite(data.FrameTime) or data.FrameTime <= 0:
            raise ValueError(f"{path}: expected frames and a positive finite Frame Time")

        joints, parents = flatten_hierarchy(data.Root)
        names = [joint.Name.rsplit(":", 1)[-1] for joint in joints]
        _validate_joint_names(path, names, self.joint_names)

        offsets = rest_offsets(joints)
        # bvhio composes intrinsic channel order and exposes (w, x, y, z).
        rotations = torch.tensor(
            [[list(pose.Rotation) for pose in joint.Keyframes] for joint in joints],
            dtype=torch.float32,
        ).transpose(0, 1)
        # Position channels replace OFFSET; adding the root offset would count it twice.
        root_position = keyframe_positions(joints[0]) * 0.01
        _validate_joint_positions(path, joints[1:])
        if not all(torch.isfinite(tensor).all() for tensor in (offsets, rotations, root_position)):
            raise ValueError(f"{path}: non-finite motion values")

        selected = [names.index(name) for name in self.joint_names]
        parents, offsets, rotations, root_position = select_joints(
            parents, offsets, rotations, root_position, selected, path
        )
        if self.root_rest is not None:
            rotations, offsets = rebase_root(rotations, offsets, parents, self.root_rest)
        if self.zforward_world:
            rotations[:, 0] = zforward_to_xforward_quaternion(rotations[:, 0])
            root_position = zforward_to_xforward_vector(root_position)
        if self.rest_bones is not None:
            rotations, offsets = canonical_rest(
                parents, self.joint_names, offsets, rotations, self.rest_bones, self.rest_branches
            )

        # Warn rather than reject: valid crawling motions can also have a vertical root.
        facing = quat_apply(
            rotations[:, 0],
            rotations.new_tensor([1.0, 0.0, 0.0]).expand(rotations.shape[0], 3),
        )
        if facing[:, [0, 2]].norm(dim=-1).median() < 0.5:
            warnings.warn(
                f"{path}: root +X is mostly vertical, so the builder's heading is unreliable",
                stacklevel=2,
            )

        if self._topology is None:
            self._topology = SkeletonTopology(
                parents=torch.tensor(parents, dtype=torch.long),
                joint_names=list(self.joint_names),
            )

        return self._construct_motion(
            parents,
            offsets,
            rotations,
            root_position,
            float(round(1.0 / data.FrameTime)),  # BVH frame times are rounded decimals.
            list(self.joint_names),
        )


def _validate_joint_names(path, names, required) -> None:
    """Require unique names after namespace removal and all requested joints."""
    if len(set(names)) != len(names):
        raise ValueError(f"{path}: duplicate joint names after removing namespaces")
    missing = set(required) - set(names)
    if missing:
        raise ValueError(f"{path}: missing required joints: {sorted(missing)}")


def _validate_joint_positions(path, joints) -> None:
    """Require non-root position channels to match their fixed rest offsets."""
    for joint in joints:
        positions = keyframe_positions(joint)
        rest = positions.new_tensor(list(joint.Offset))
        if not torch.allclose(positions, rest.expand_as(positions), atol=1e-4, rtol=1e-5):
            raise ValueError(
                f"{path}: non-root translation at {joint.Name} cannot use fixed offsets"
            )


def rebase_root(rotations, offsets, parents, rest):
    """Move a fixed rotation out of the root and into its direct children.

    World joint positions and non-root world rotations are unchanged:

        q_root' = q_root * rest^-1
        q_child' = rest * q_child
        offset_child' = rest * offset_child
    """
    rotations = rotations.clone()
    offsets = offsets.clone()
    rest = rotations.new_tensor(rest)

    rotations[:, 0] = quat_mul(rotations[:, 0], quat_conjugate(rest))
    for joint, parent in enumerate(parents):
        if parent == 0:
            rotations[:, joint] = quat_mul(rest, rotations[:, joint])
            offsets[joint] = quat_apply(rest, offsets[joint])
    return rotations, offsets


def select_joints(parents, offsets, rotations, root_position, selected, path):
    """Prune or re-root a skeleton while preserving its world motion.

    selected must list retained joints with parents before children. Unchanged
    edges keep their exact local data. Collapsed or reversed edges must have a
    constant parent-relative offset; moving offsets raise ValueError.
    """
    new_parents = _selected_parents(parents, selected, path)
    new_offsets = offsets[selected].clone()
    new_offsets[0] = 0
    new_rotations = rotations[:, selected].clone()
    changed_edges = [
        i for i in range(1, len(selected)) if parents[selected[i]] != selected[new_parents[i]]
    ]

    if selected[0] != 0 or changed_edges:
        # A zero root avoids mistaking float32 error at large translations for offset motion.
        batched_offsets = offsets.expand(rotations.shape[0], -1, -1)
        positions, global_rotations = ForwardKinematics(torch.tensor(parents), batched_offsets)(
            rotations, torch.zeros_like(root_position)
        )
        root_position = root_position + positions[:, selected[0]]
        new_rotations[:, 0] = global_rotations[:, selected[0]]

        for i in changed_edges:
            joint, parent = selected[i], selected[new_parents[i]]
            inverse = quat_conjugate(global_rotations[:, parent])
            local_offset = quat_apply(inverse, positions[:, joint] - positions[:, parent])
            if not torch.allclose(
                local_offset, local_offset[:1].expand_as(local_offset), atol=1e-5, rtol=1e-4
            ):
                raise ValueError(
                    f"{path}: pruning/re-rooting joint {joint} would create a moving offset"
                )
            new_offsets[i] = local_offset[0]
            new_rotations[:, i] = quat_mul(inverse, global_rotations[:, joint])

    return new_parents, new_offsets, new_rotations, root_position


def _selected_parents(parents, selected, path):
    """Find retained parents by traversing the original tree from the selected root."""
    neighbors = [[] for _ in parents]
    for joint, parent in enumerate(parents[1:], 1):
        neighbors[parent].append(joint)
        neighbors[joint].append(parent)
    index = {joint: i for i, joint in enumerate(selected)}
    new_parents = [-1] * len(selected)

    def visit(joint, previous, retained_parent):
        if joint in index:
            new_parents[index[joint]] = retained_parent
            retained_parent = index[joint]
        for neighbor in neighbors[joint]:
            if neighbor != previous:
                visit(neighbor, joint, retained_parent)

    visit(selected[0], -1, -1)
    if any(parent < 0 or parent >= i for i, parent in enumerate(new_parents[1:], 1)):
        raise ValueError(f"{path}: selected joint order is not parent-before-child")
    return new_parents
