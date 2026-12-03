from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import torch


@dataclass
class SkeletonTopology:
    parents: torch.Tensor
    joint_names: Optional[List[str]] = None

    @property
    def num_joints(self) -> int:
        return self.parents.shape[0]
