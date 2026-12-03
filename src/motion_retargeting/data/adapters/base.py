"""Shared loading, caching, and topology checks for motion capture adapters."""

from __future__ import annotations

import warnings
from abc import ABC, abstractmethod
from typing import Dict, List, Optional

import torch

from motion_retargeting.config.paths import PATHS
from motion_retargeting.data.representations.motion import MotionCollection, MotionData
from motion_retargeting.data.representations.skeleton import SkeletonTopology

from .utils import find_glitch


class MotionSourceAdapter(ABC):
    """Load one dataset as clips with a shared topology and per-clip offsets."""

    # Sources without joint names in their files provide a fixed order here.
    joint_names: Optional[List[str]] = None
    # Semantic body-part names map to dataset joints for cross-skeleton matching.
    end_effectors: Dict[str, str] = {}

    def __init__(self, dataset_name: str, device: str = "cpu"):
        data_dir = PATHS.data_root

        self.dataset_name = dataset_name
        self.device = device

        self.raw_dir = data_dir / "raw" / dataset_name
        self.cache_dir = data_dir / "processed"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.motion_cache_path = self.cache_dir / f"{dataset_name}.pt"
        self._topology: Optional[SkeletonTopology] = None

    def load(self) -> MotionCollection:
        """Return the cached collection, or extract and cache the raw clips."""
        if self.motion_cache_path.exists():
            return torch.load(self.motion_cache_path, weights_only=False)

        motions = self._extract()
        if not motions:
            # An empty cache would hide raw clips added on a later run.
            raise FileNotFoundError(
                f"{self.dataset_name}: no motion clips found under {self.raw_dir}"
            )

        data = MotionCollection(source=self.dataset_name, topology=self._topology, motions=motions)
        torch.save(data, self.motion_cache_path)
        return data

    @abstractmethod
    def _extract(self) -> List[MotionData]:
        """Read usable clips, each built with `_construct_motion`."""
        raise NotImplementedError

    def _keep(self, motion: Optional[MotionData], clip) -> bool:
        """Keep a present clip unless its motion contains a capture glitch."""
        if motion is None:
            return False

        names = self._topology.joint_names if self._topology is not None else None
        reason = find_glitch(motion.joint_rotations, motion.root_position, motion.fps, names)
        if reason is not None:
            warnings.warn(f"{self.dataset_name}: dropping {clip}: glitch, {reason}", stacklevel=2)
            return False
        return True

    def _construct_motion(
        self,
        parents,
        offsets,
        joint_rotations,
        root_position,
        fps: float,
        joint_names: Optional[List[str]] = None,
    ) -> MotionData:
        """Build a clip in the canonical frame: +Y up, +X forward, +Z right.

        parents:         [J], root first with parent -1
        offsets:         [J, 3], parent-relative meters, with a zero root offset
        joint_rotations: [T, J, 4], (w, x, y, z); the root rotation is global
        root_position:   [T, 3], meters

        The first clip establishes the dataset's topology. Later clips must have
        identical parent indices and joint names. Stored tensors are on the CPU.
        """
        parents = torch.as_tensor(parents, dtype=torch.long, device=self.device)
        offsets = torch.as_tensor(offsets, dtype=torch.float32, device=self.device)
        joint_rotations = torch.as_tensor(joint_rotations, dtype=torch.float32, device=self.device)
        root_position = torch.as_tensor(root_position, dtype=torch.float32, device=self.device)

        if self._topology is None:
            self._topology = SkeletonTopology(
                parents=parents.detach().cpu(),
                joint_names=joint_names,
            )
        elif (
            not torch.equal(parents.detach().cpu(), self._topology.parents)
            or joint_names != self._topology.joint_names
        ):
            raise ValueError(
                f"{self.dataset_name}: clip joint topology differs from the dataset's first clip"
            )

        return MotionData(
            fps=fps,
            offsets=offsets.detach().cpu(),
            joint_rotations=joint_rotations.detach().cpu(),
            root_position=root_position.detach().cpu(),
        )
