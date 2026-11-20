"""
Quaternion signs made continuous over time (`adapters.utils.continuous_signs`), as the BANDAI and LAFAN1 adapters
apply them: world positions unchanged, and no sign flip left between consecutive frames of those sources.
"""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from motion_retargeting.data.adapters import BANDAIAdapter, LAFAN1Adapter
from motion_retargeting.data.adapters.utils import continuous_signs
from motion_retargeting.kinematics import ForwardKinematics


def flips(rotations: torch.Tensor) -> torch.Tensor:
    """ [T, J, 4] -> [T - 1, J]: True where a joint's quaternion changes sign from the previous frame. """
    return (rotations[1:] * rotations[:-1]).sum(dim=-1) < 0


def test_signs_become_continuous_and_world_positions_stay():
    generator = torch.Generator().manual_seed(0)
    parents = torch.tensor([-1, 0, 1, 2, 0, 4, 5, 0, 7])
    # A smooth motion, then a random sign on every joint of every frame.
    steps = 0.05 * torch.randn(200, 9, 4, generator=generator)
    smooth = F.normalize(torch.tensor([1.0, 0.0, 0.0, 0.0]) + steps.cumsum(dim=0), dim=-1)
    signs = torch.where(torch.rand(200, 9, 1, generator=generator) < 0.5, -1.0, 1.0)
    rotations = smooth * signs
    assert flips(rotations).any()

    fixed = continuous_signs(rotations)
    assert not flips(fixed).any()
    # Each quaternion is the original or its negation, and the first frame is kept.
    assert torch.equal(fixed.abs(), rotations.abs()) and torch.equal(fixed[0], rotations[0])

    offsets = 0.1 * torch.randn(200, 9, 3, generator=generator)
    root = torch.randn(200, 3, generator=generator)
    fk = ForwardKinematics(parents, offsets)
    before, _ = fk(rotations, root)
    after, _ = fk(fixed, root)
    assert torch.allclose(before, after, atol=1e-6)


@pytest.mark.parametrize("adapter", [BANDAIAdapter, LAFAN1Adapter])
def test_no_sign_flips_remain_in_the_sources(adapter):
    source = adapter()
    if not source.motion_cache_path.exists() and not source.raw_dir.exists():
        pytest.skip(f"no {source.dataset_name} data")
    collection = source.load()
    # A cache written before the adapters made the signs continuous still has its flips: delete it to rebuild.
    for index, clip in enumerate(collection.motions):
        assert not flips(clip.joint_rotations).any(), f"{source.dataset_name} clip {index} (stale cache?)"
