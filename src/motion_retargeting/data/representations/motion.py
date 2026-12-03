from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import torch

from .skeleton import SkeletonTopology


@dataclass
class MotionData:
    fps: float
    offsets: torch.Tensor             
    joint_rotations: torch.Tensor
    root_position: Optional[torch.Tensor] = None
    height: Optional[torch.Tensor] = None  


@dataclass
class MotionCollection:
    """ Every clip of one dataset, sharing a single joint topology. Can have different offsets """
    source: str
    topology: SkeletonTopology
    motions: List[MotionData]

    def __len__(self) -> int:
        return len(self.motions)

    def __getitem__(self, idx: int) -> MotionData:
        return self.motions[idx]
