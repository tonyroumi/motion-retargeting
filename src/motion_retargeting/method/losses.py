from __future__ import annotations

import torch

from .motion import Motion
from .skeleton import CONTACT_TAGS, TAGS, Skeleton


def rotation_loss(pred: Motion, target: Motion) -> torch.Tensor:
    """ Mean squared Frobenius distance between local rotation matrices. """
    return ((pred.local_rot - target.local_rot) ** 2).sum(dim=(-1, -2)).mean()


def root_velocity_loss(pred: Motion, target: Motion, skeleton: Skeleton) -> torch.Tensor:
    """ Root velocity error in body heights per frame. """
    return (((pred.root_vel - target.root_vel) / skeleton.height[:, None, None]) ** 2).sum(-1).mean()


def reconstruction_loss(pred: Motion, target: Motion, skeleton: Skeleton) -> torch.Tensor:
    return rotation_loss(pred, target) + root_velocity_loss(pred, target, skeleton)


def end_effector_velocities(motion: Motion, skeleton: Skeleton) -> torch.Tensor:
    """
    [B, T - 1, len(TAGS), 3] velocities of the tagged joints, in body heights per frame (an untagged slot holds the
    root's, and is masked out by `shared_tags`). Forward kinematics runs for the tagged joints only.
    """
    tagged = motion.positions(skeleton, joints=skeleton.end_effectors.clamp(min=0))  # [B, T, len(TAGS), 3]
    return (tagged[:, 1:] - tagged[:, :-1]) / skeleton.height[:, None, None, None]


def shared_tags(source: Skeleton, target: Skeleton) -> torch.Tensor:
    """ [B, len(TAGS)], True where both skeletons of a pair have the tag. """
    return (source.end_effectors >= 0) & (target.end_effectors >= 0)


def end_effector_loss(source_velocity: torch.Tensor, target_velocity: torch.Tensor, shared: torch.Tensor) -> torch.Tensor:
    """
    Tagged joints present on both bodies move at the same height-normalised velocity.

    source_velocity, target_velocity: [B, T - 1, len(TAGS), 3], from `end_effector_velocities`
    shared:                           [B, len(TAGS)], from `shared_tags`
    """
    error = ((source_velocity - target_velocity) ** 2).sum(-1)
    mask = shared[:, None].expand_as(error).to(error.dtype)
    return (error * mask).sum() / mask.sum().clamp(min=1)


# The contact tags as a slice of TAGS (a slice, not a list: indexing a CUDA tensor with a list copies the list to
# the device first).
_FEET = [TAGS.index(tag) for tag in CONTACT_TAGS]
assert _FEET == list(range(_FEET[0], _FEET[-1] + 1)), "CONTACT_TAGS must be consecutive in TAGS"
FEET = slice(_FEET[0], _FEET[-1] + 1)


def contact_loss(
    source_velocity: torch.Tensor,
    target_velocity: torch.Tensor,
    shared: torch.Tensor,
    threshold: float = 0.002,
) -> torch.Tensor:
    """
    Where a source foot is nearly still (speed under `threshold` heights per frame), penalise any movement of the
    matching target foot. Contacts are read from the source, so this never pushes on the source. Arguments as for
    `end_effector_loss`.
    """
    with torch.no_grad():
        planted = source_velocity[:, :, FEET].norm(dim=-1) < threshold  # [B, T - 1, F]
        planted = planted & shared[:, None, FEET]
    speed = target_velocity[:, :, FEET].norm(dim=-1)
    return (planted * speed ** 2).sum() / planted.sum().clamp(min=1)


def discriminator_loss(real_scores: torch.Tensor, fake_scores: torch.Tensor) -> torch.Tensor:
    """ D should output 1 for real clips and 0 for retargeted ones. """
    return ((real_scores - 1) ** 2).mean() + (fake_scores ** 2).mean()


def generator_adversarial_loss(fake_scores: torch.Tensor) -> torch.Tensor:
    """ The retargeter wants D to output 1 for its clips. """
    return ((fake_scores - 1) ** 2).mean()
