"""Load CMU motion from ASF skeletons and AMC clips.

Subjects share a topology but retain their own bone lengths. Joint names identify
the ASF bone whose rotation they carry. Native trial rates are 120 or 60 fps.
"""

from __future__ import annotations

import math
import warnings
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from scipy.spatial.transform import Rotation as R

from motion_retargeting.data.representations.motion import MotionData
from motion_retargeting.kinematics.quaternions import quat_apply, quat_conjugate, quat_mul

from .base import MotionSourceAdapter
from .utils import swing

INCHES_TO_METERS = 2.54 / 100.0

# Drop bones below the wrists; toes do not receive synthetic end sites.
EXCLUDED_BONES = ("lhand", "lthumb", "lfingers", "rhand", "rthumb", "rfingers")
NO_END_SITE_BONES = ("ltoes", "rtoes")

# Symmetric mean AMASS rest directions, facing +X, for each parent-to-child leg bone.
REST_LEG_BONES: Dict[str, Tuple[float, float, float]] = {
    "ltibia": (0.0029, -0.9938, -0.1111),
    "lfoot": (-0.0874, -0.9955, 0.0373),
    "ltoes": (0.8734, -0.4182, -0.2496),
    "rtibia": (0.0029, -0.9938, 0.1111),
    "rfoot": (-0.0874, -0.9955, -0.0373),
    "rtoes": (0.8734, -0.4182, 0.2496),
}

# AMC omits frame rates. These subjects use 60 fps except the listed 120-fps takes.
# Rates come from matching AMASS clips, duplicate takes, and capture-session inference.
SIXTY_FPS_SUBJECTS: Dict[str, Tuple[str, ...]] = {
    "60": (),
    "61": (),
    "62": (),
    "74": ("09",),
    "75": (),
    "77": ("21", "28"),
    "79": (),
    "80": (),
    "84": ("09",),
    "88": ("03",),
    "89": ("02",),
    "93": (),
    "103": (),
    "106": (),
    "107": (),
    "115": (),
    "139": ("21", "28"),
    "141": (),
    "143": (),
}
# Individual 60-fps takes from otherwise 120-fps subjects.
SIXTY_FPS_TAKES = ("90_08", "90_09", "90_11", "121_08", "121_09", "121_11")


def trial_fps(trial: str) -> float:
    """Return a CMU trial's native frame rate, given a name such as '07_01'."""
    subject, take = trial.split("_")
    if trial in SIXTY_FPS_TAKES or (
        subject in SIXTY_FPS_SUBJECTS and take not in SIXTY_FPS_SUBJECTS[subject]
    ):
        return 60.0
    return 120.0


class CMUAdapter(MotionSourceAdapter):
    end_effectors = {
        "head": "head",
        "left_hand": "lwrist",
        "right_hand": "rwrist",
        "left_foot": "lfoot",
        "right_foot": "rfoot",
    }

    def __init__(self, device: str = "cpu"):
        super().__init__("cmu", device=device)
        self._asfs = {}

    def _extract(self) -> List[MotionData]:
        files = sorted(self.raw_dir.rglob("*.amc"))

        from tqdm import tqdm

        motions: List[MotionData] = []

        for amc_file in tqdm(files, desc="Extracting CMU Data"):
            motion = self._read_clip(amc_file)
            if self._keep(motion, amc_file):
                motions.append(motion)

        return motions

    def _read_clip(self, amc_file: Path) -> MotionData | None:
        """Read one clip, warning and returning None if fewer than two frames remain."""
        asf = self._asf_model(amc_file)
        frames = trim_dropouts(parse_amc(amc_file))

        if len(frames) < 2:
            warnings.warn(f"cmu: skipping {amc_file}: {len(frames)} frame(s)")
            return None

        root_positions, _, local_rotations = amc_to_tensors(asf, frames)

        root_position = zforward_to_xforward_vector(torch.as_tensor(root_positions))
        root_rotation = zforward_to_xforward_quaternion(torch.as_tensor(local_rotations[:, 0]))
        local_rotations[:, 0] = root_rotation

        # ASF subjects face +Z in their own frame.
        local_rotations, offsets = zforward_to_xforward_body(
            torch.as_tensor(local_rotations), torch.as_tensor(asf.offsets)
        )
        local_rotations, offsets = amass_rest_legs(
            asf.parents, asf.joint_names, offsets, local_rotations
        )

        return self._construct_motion(
            parents=asf.parents,
            offsets=offsets,
            joint_rotations=local_rotations,
            root_position=root_position,
            fps=trial_fps(amc_file.stem),
            joint_names=asf.joint_names,
        )

    def _asf_model(self, amc_file: Path) -> "_ASF":
        """Cache each subject's skeleton ('01_02.amc' uses '01.asf')."""
        subject = amc_file.stem.split("_")[0]
        if subject not in self._asfs:
            self._asfs[subject] = parse_asf(amc_file.with_name(f"{subject}.asf"))
        return self._asfs[subject]


class _ASF:
    """Parsed ASF bone data and its flattened joint hierarchy."""

    def __init__(self):
        self.scale: float = 1.0

        self.root_order: List[str] = []
        self.root_axis: Tuple[List[float], str] = ([0.0, 0.0, 0.0], "XYZ")

        self.bone_vectors: Dict[str, np.ndarray] = {}
        self.bone_axes: Dict[str, Tuple[List[float], str]] = {}
        self.bone_dofs: Dict[str, List[str]] = {}
        self.children: Dict[str, List[str]] = {}

        self.joint_names: List[str] = []
        self.parents: List[int] = []
        self.offsets: List[np.ndarray] = []
        # The bone driving each joint's rotation; end sites have no bone.
        self.joint_bone: List[str | None] = []


def parse_asf(path: Path) -> _ASF:
    """Read an ASF skeleton, convert lengths to meters, and flatten its hierarchy."""
    asf = _ASF()

    section = None
    bone: Dict[str, object] = {}
    length_unit = 1.0

    for raw_line in path.read_text().splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue

        if line.startswith(":"):
            parts = line.split()
            section = parts[0][1:]
            continue

        tokens = line.split()

        if section == "units":
            if tokens[0] == "length":
                length_unit = float(tokens[1])
            elif tokens[0] == "angle" and tokens[1].lower() != "deg":
                raise ValueError(f"{path}: angle unit {tokens[1]!r}, only 'deg' is supported")

        elif section == "root":
            if tokens[0] == "order":
                asf.root_order = [t.lower() for t in tokens[1:]]
            elif tokens[0] == "axis":
                asf.root_axis = ([0.0, 0.0, 0.0], tokens[1])
            elif tokens[0] == "orientation":
                asf.root_axis = ([float(v) for v in tokens[1:4]], asf.root_axis[1])

        elif section == "bonedata":
            if tokens[0] == "begin":
                bone = {"dof": []}
            elif tokens[0] == "end":
                name = bone["name"]
                if name in EXCLUDED_BONES:
                    continue
                asf.bone_vectors[name] = np.asarray(bone["direction"]) * bone["length"]
                asf.bone_axes[name] = bone["axis"]
                asf.bone_dofs[name] = bone["dof"]
            elif tokens[0] == "name":
                bone["name"] = tokens[1]
            elif tokens[0] == "direction":
                bone["direction"] = [float(v) for v in tokens[1:4]]
            elif tokens[0] == "length":
                bone["length"] = float(tokens[1])
            elif tokens[0] == "axis":
                bone["axis"] = ([float(v) for v in tokens[1:4]], tokens[4])
            elif tokens[0] == "dof":
                bone["dof"] = tokens[1:]

        elif section == "hierarchy":
            if tokens[0] in ("begin", "end") or tokens[0] in EXCLUDED_BONES:
                continue
            asf.children[tokens[0]] = [child for child in tokens[1:] if child not in EXCLUDED_BONES]

    asf.scale = (1.0 / length_unit) * INCHES_TO_METERS
    for name in asf.bone_vectors:
        asf.bone_vectors[name] = asf.bone_vectors[name] * asf.scale

    _flatten_asf(asf)
    return asf


def _flatten_asf(asf: _ASF) -> None:
    """Build depth-first joint arrays, omitting fixed root bones and excluded end sites."""

    def add_joint(name: str, parent: int, offset: np.ndarray, bone_name: str | None) -> int:
        asf.joint_names.append(name)
        asf.parents.append(parent)
        asf.offsets.append(offset)
        asf.joint_bone.append(bone_name)
        return len(asf.joint_names) - 1

    def visit(bone_name: str, parent_joint: int, offset: np.ndarray) -> None:
        joint = add_joint(bone_name, parent_joint, offset, bone_name)

        for child in asf.children.get(bone_name, []):
            visit(child, joint, asf.bone_vectors[bone_name])

        # Pruned wrists still have a hierarchy entry, so they receive no end site.
        if bone_name not in asf.children and bone_name not in NO_END_SITE_BONES:
            add_joint(f"{bone_name}_end", joint, asf.bone_vectors[bone_name], None)

    root = add_joint("root", -1, np.zeros(3), "root")
    for child in asf.children.get("root", []):
        if asf.bone_dofs.get(child):
            # Rotating root bones begin at the root position.
            visit(child, root, np.zeros(3))
        else:
            # Fixed hip bones contribute offsets without duplicating the root joint.
            for grandchild in asf.children.get(child, []):
                visit(grandchild, root, asf.bone_vectors[child])

    asf.offsets = np.stack(asf.offsets)


def parse_amc(path: Path) -> List[Dict[str, List[float]]]:
    """Read one {bone_name: degree-of-freedom values} dictionary per frame."""
    frames: List[Dict[str, List[float]]] = []

    for raw_line in path.read_text().splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or line.startswith(":"):
            continue

        tokens = line.split()
        if len(tokens) == 1 and tokens[0].isdigit():
            frames.append({})
            continue

        if tokens[0] in EXCLUDED_BONES:
            continue

        frames[-1][tokens[0]] = [float(v) for v in tokens[1:]]

    return frames


def trim_dropouts(frames: List[Dict[str, List[float]]]) -> List[Dict[str, List[float]]]:
    """Trim all-zero frames at the clip boundaries, preserving interior frames."""

    def empty(frame: Dict[str, List[float]]) -> bool:
        return not any(value for values in frame.values() for value in values)

    start, end = 0, len(frames)
    while start < end and empty(frames[start]):
        start += 1
    while end > start and empty(frames[end - 1]):
        end -= 1
    return frames[start:end]


def axis_rotation(axis: Tuple[List[float], str]) -> R:
    """Convert an ASF axis (XYZ angles in degrees, Euler order) to its frame rotation."""
    angles, order = axis
    values = {c: a for c, a in zip("xyz", angles)}
    order = order.lower()
    return R.from_euler(order, [values[c] for c in order], degrees=True)


def amc_to_tensors(
    asf: _ASF,
    frames: List[Dict[str, List[float]]],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert AMC channels to positions and (w, x, y, z) quaternions.

    Returns root positions [T, 3] in meters, root rotations [T, 4], and local
    rotations [T, J, 4]. Bone rotations are C * M * C^-1 in the ASF axis frame.
    """
    num_frames = len(frames)
    num_joints = len(asf.joint_names)

    local_rotations = np.zeros((num_frames, num_joints, 4))
    local_rotations[..., 0] = 1.0  # identity for end sites and dof-less bones

    # Root: order e.g. TX TY TZ RX RY RZ.
    root_values = np.asarray([frame["root"] for frame in frames])
    translation_idx = [asf.root_order.index(c) for c in ("tx", "ty", "tz")]
    rotation_dofs = [dof for dof in asf.root_order if dof.startswith("r")]
    rotation_idx = [asf.root_order.index(dof) for dof in rotation_dofs]

    root_positions = root_values[:, translation_idx] * asf.scale

    bone_dofs = dict(asf.bone_dofs)
    bone_dofs["root"] = rotation_dofs
    axes = dict(asf.bone_axes)
    axes["root"] = asf.root_axis

    for joint, bone_name in enumerate(asf.joint_bone):
        if bone_name is None or not bone_dofs.get(bone_name):
            continue

        dofs = bone_dofs[bone_name]
        if bone_name == "root":
            angles = root_values[:, rotation_idx]
        else:
            angles = np.asarray([frame.get(bone_name, [0.0] * len(dofs)) for frame in frames])

        # Extrinsic rotation applied in the listed dof order (e.g. "rx ry rz" -> Rz Ry Rx).
        motion = R.from_euler("".join(dof[1] for dof in dofs), angles, degrees=True)
        frame = axis_rotation(axes[bone_name])

        quat = (frame * motion * frame.inv()).as_quat()  # (x, y, z, w)
        local_rotations[:, joint] = quat[:, [3, 0, 1, 2]]

    # The ASF root bone is the pelvis; its rotation comes from the AMC root line.
    root_rotations = local_rotations[:, asf.joint_bone.index("root")].copy()

    return root_positions, root_rotations, local_rotations


def amass_rest_legs(
    parents: List[int],
    names: List[str],
    offsets: torch.Tensor,
    rotations: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Align leg offsets to REST_LEG_BONES while preserving world joint positions.

    Each joint inherits its parent's correction, adjusted by the smallest swing
    when its only child is a listed leg bone. Other branches retain their frames;
    CMU's coincident clavicle origins do not define a usable shoulder direction.

        offset_child' = R_parent * offset_child
        q_joint' = R_parent * q_joint * R_joint^-1

    offsets:   [J, 3], with the body already facing +X
    rotations: [T, J, 4], local rotations with a global root
    """
    identity = offsets.new_tensor([1.0, 0.0, 0.0, 0.0])
    corrections: List[torch.Tensor] = []
    for joint, parent in enumerate(parents):
        correction = identity if parent < 0 else corrections[parent]
        children = [child for child, p in enumerate(parents) if p == joint]
        if len(children) == 1 and names[children[0]] in REST_LEG_BONES:
            bone = quat_apply(correction, offsets[children[0]])
            target = offsets.new_tensor(REST_LEG_BONES[names[children[0]]])
            correction = quat_mul(swing(bone, target), correction)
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


def zforward_to_xforward_quaternion(q: torch.Tensor) -> torch.Tensor:
    """Rotate (w, x, y, z) orientations by +90 degrees about world Y."""
    q_convert = torch.tensor(
        [math.cos(math.pi / 4), 0.0, math.sin(math.pi / 4), 0.0],
        dtype=q.dtype,
        device=q.device,
    )
    return quat_mul(q_convert, q)


def zforward_to_xforward_vector(v: torch.Tensor) -> torch.Tensor:
    """Turn Y-up vectors [..., 3] from +Z forward to +X: (x, y, z) -> (z, y, -x)."""
    x, y, z = v.unbind(dim=-1)
    return torch.stack([z, y, -x], dim=-1)


def zforward_to_xforward_body(
    joint_rotations: torch.Tensor,
    offsets: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Turn a skeleton's body frame from +Z forward to canonical +X forward.

    Re-express offsets and local rotations by a +90-degree Y turn A, preserving
    world joint positions. The root's local +X then defines the heading.

        q_root' = q_root * A^-1
        q_joint' = A * q_joint * A^-1
        offset_joint' = A * offset_joint

    joint_rotations: [T, J, 4], (w, x, y, z), with a global root at joint 0
    offsets:         [J, 3]
    """
    turn = joint_rotations.new_tensor([math.cos(math.pi / 4), 0.0, math.sin(math.pi / 4), 0.0])
    turn_inverse = quat_conjugate(turn)

    joint_rotations = joint_rotations.clone()
    joint_rotations[:, 0] = quat_mul(joint_rotations[:, 0], turn_inverse)
    joint_rotations[:, 1:] = quat_mul(quat_mul(turn, joint_rotations[:, 1:]), turn_inverse)

    return joint_rotations, quat_apply(
        turn.to(offsets.dtype).expand(*offsets.shape[:-1], 4), offsets
    )
