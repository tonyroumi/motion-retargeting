"""Load AMASS body motion from SMPL-H NPZ clips.

Clips share a joint topology; each clip keeps the offsets defined by its shape
parameters. Finger joints are excluded.
"""

from __future__ import annotations

import math
import warnings
from pathlib import Path
from typing import List

import numpy as np
import torch

from motion_retargeting.config.paths import PATHS
from motion_retargeting.data.representations.motion import MotionData
from motion_retargeting.kinematics.quaternions import quat_mul

from .base import MotionSourceAdapter
from .cmu import zforward_to_xforward_body
from .utils import continuous_signs


class AMASSAdapter(MotionSourceAdapter):
    NUM_JOINTS = 22
    joint_names = [
        "pelvis",
        "L_hip",
        "R_hip",
        "spine1",
        "L_knee",
        "R_knee",
        "spine2",
        "L_ankle",
        "R_ankle",
        "spine3",
        "L_foot",
        "R_foot",
        "neck",
        "L_collar",
        "R_collar",
        "head",
        "L_shoulder",
        "R_shoulder",
        "L_elbow",
        "R_elbow",
        "L_wrist",
        "R_wrist",
    ]
    end_effectors = {
        "head": "head",
        "left_hand": "L_wrist",
        "right_hand": "R_wrist",
        "left_foot": "L_ankle",
        "right_foot": "R_ankle",
    }

    def __init__(
        self,
        model_type: str = "smplh",
        num_betas: int = 16,
        device: str = "cpu",
    ):
        super().__init__("amass", device=device)
        self.model_type = model_type
        self.num_betas = num_betas
        self._bms = {}

    def _files(self) -> List[Path]:
        """Find clips, excluding the subject-only shape files."""
        return sorted(path for path in self.raw_dir.rglob("*.npz") if path.name != "shape.npz")

    def _extract(self) -> List[MotionData]:
        from tqdm import tqdm

        motions: List[MotionData] = []
        for npz_file in tqdm(self._files(), desc="Extracting AMASS Data"):
            try:
                motion = self._read_clip(npz_file)
            except InvalidClip as error:
                warnings.warn(f"amass: skipping {npz_file}: {error}", stacklevel=2)
                continue

            if self._keep(motion, npz_file):
                motions.append(motion)

        return motions

    def _read_clip(self, npz_file: Path) -> MotionData:
        with np.load(npz_file) as data:
            if "poses" not in data.files:
                raise InvalidClip("no 'poses' (not a motion clip)")

            body_model = self._body_model(_gender(data["gender"]))
            fps = _frame_rate(data)
            poses = torch.as_tensor(data["poses"], dtype=torch.float32, device=self.device)
            trans = torch.as_tensor(data["trans"], dtype=torch.float32, device=self.device)
            betas = torch.as_tensor(data["betas"], dtype=torch.float32, device=self.device)

        num_frames = self._validate_clip(poses, trans, betas)
        parents = body_model.kintree_table[0].long()[: self.NUM_JOINTS]

        rest_positions = body_model(betas=self._fit_betas(betas).unsqueeze(0)).Jtr[
            0, : self.NUM_JOINTS
        ]
        offsets = torch.zeros_like(rest_positions)
        offsets[1:] = rest_positions[1:] - rest_positions[parents[1:]]

        rotations = axis_angle_to_quaternion(poses.reshape(num_frames, -1, 3))
        root_position = zup_to_yup_vector(rest_positions[0] + trans)
        root_rotation = zup_to_yup_quaternion(rotations[:, 0])
        joint_rotations = torch.cat(
            [root_rotation[:, None], rotations[:, 1 : self.NUM_JOINTS]], dim=1
        )

        # Convert the SMPL body frame from +Z forward to canonical +X forward.
        joint_rotations, offsets = zforward_to_xforward_body(joint_rotations, offsets)
        joint_rotations = continuous_signs(joint_rotations)

        return self._construct_motion(
            parents=parents,
            offsets=offsets,
            joint_rotations=joint_rotations,
            root_position=root_position,
            fps=fps,
            joint_names=self.joint_names,
        )

    def _validate_clip(
        self,
        poses: torch.Tensor,
        trans: torch.Tensor,
        betas: torch.Tensor,
    ) -> int:
        """Validate the raw arrays and return their frame count."""
        num_frames = poses.shape[0]
        if (
            poses.ndim != 2
            or poses.shape[1] < 3 * self.NUM_JOINTS
            or poses.shape[1] % 3
            or num_frames < 2
            or trans.shape != (num_frames, 3)
        ):
            raise InvalidClip(
                f"poses {tuple(poses.shape)}, trans {tuple(trans.shape)}: "
                "need >= 2 frames of body joints"
            )

        if not (
            torch.isfinite(poses).all()
            and torch.isfinite(trans).all()
            and torch.isfinite(betas).all()
        ):
            raise InvalidClip("non-finite poses, trans or betas")

        return num_frames

    def _fit_betas(self, betas: torch.Tensor) -> torch.Tensor:
        """Truncate or zero-pad shape parameters to the model's length."""
        betas = betas.reshape(-1)[: self.num_betas]
        return torch.nn.functional.pad(betas, (0, self.num_betas - betas.shape[0]))

    def _body_model(self, gender: str):
        """Load each gender's body model once."""
        if gender not in self._bms:
            from human_body_prior.body_model.body_model import BodyModel

            model_path = str(PATHS.body_models / self.model_type / gender / "model.npz")
            self._bms[gender] = BodyModel(
                model_path,
                model_type=self.model_type,
                num_betas=self.num_betas,
            ).to(self.device)

        return self._bms[gender]


class InvalidClip(ValueError):
    """An unusable motion clip that extraction skips with a warning."""


def _gender(value: np.ndarray) -> str:
    """Read gender labels stored as either text or bytes."""
    gender = np.asarray(value).item()
    return (gender.decode() if isinstance(gender, bytes) else str(gender)).strip()


def _frame_rate(data) -> float:
    """Read either AMASS frame-rate field, preferring the older spelling."""
    for key in ("mocap_framerate", "mocap_frame_rate"):
        if key in data.files:
            fps = float(data[key])
            if not (np.isfinite(fps) and fps > 0):
                raise InvalidClip(f"{key} = {fps}")
            return fps

    # An unknown layout stops extraction; it is not a skippable bad clip.
    raise KeyError("AMASS clip has neither mocap_framerate nor mocap_frame_rate")


def axis_angle_to_quaternion(axis_angle: torch.Tensor) -> torch.Tensor:
    """Convert axis-angle vectors [..., 3] to (w, x, y, z) quaternions [..., 4]."""
    angle = torch.linalg.vector_norm(axis_angle, dim=-1, keepdim=True)
    half_angle = angle * 0.5

    # sin(half_angle) / angle = 0.5 * sinc(half_angle / pi), including at zero.
    axis_scale = 0.5 * torch.sinc(half_angle / torch.pi)
    w = torch.cos(half_angle)
    xyz = axis_angle * axis_scale
    return torch.cat([w, xyz], dim=-1)


def zup_to_yup_quaternion(q: torch.Tensor) -> torch.Tensor:
    """Rotate (w, x, y, z) orientations by -90 degrees about world X."""
    q_convert = q.new_tensor(
        [
            math.cos(-math.pi / 4),
            math.sin(-math.pi / 4),
            0.0,
            0.0,
        ]
    )
    return quat_mul(q_convert, q)


def zup_to_yup_vector(x: torch.Tensor) -> torch.Tensor:
    """Convert Z-up vectors [..., 3] to Y-up: (x, y, z) -> (x, z, -y)."""
    return torch.stack([x[..., 0], x[..., 2], -x[..., 1]], dim=-1)
