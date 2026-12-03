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
    """ [B, T - 1, len(TAGS), 3] velocities of the tagged joints, in body heights per frame (zero where untagged). """
    positions = motion.positions(skeleton)  # [B, T, J, 3]
    index = skeleton.end_effectors.clamp(min=0)[:, None, :, None].expand(-1, positions.shape[1], -1, 3)
    tagged = positions.gather(2, index)
    return (tagged[:, 1:] - tagged[:, :-1]) / skeleton.height[:, None, None, None]


def shared_tags(source: Skeleton, target: Skeleton) -> torch.Tensor:
    """ [B, len(TAGS)], True where both skeletons of a pair have the tag. """
    return (source.end_effectors >= 0) & (target.end_effectors >= 0)


def end_effector_loss(source_motion: Motion, source: Skeleton, target_motion: Motion, target: Skeleton) -> torch.Tensor:
    """ Tagged joints present on both bodies move at the same height-normalised velocity. """
    error = ((end_effector_velocities(source_motion, source) - end_effector_velocities(target_motion, target)) ** 2).sum(-1)
    mask = shared_tags(source, target)[:, None].expand_as(error).to(error.dtype)
    return (error * mask).sum() / mask.sum().clamp(min=1)


def contact_loss(
    source_motion: Motion,
    source: Skeleton,
    target_motion: Motion,
    target: Skeleton,
    threshold: float = 0.002,
) -> torch.Tensor:
    """
    Where a source foot is nearly still (speed under `threshold` heights per frame), penalise any movement of the
    matching target foot. Contacts are read from the source, so this never pushes on the source.
    """
    feet = [TAGS.index(tag) for tag in CONTACT_TAGS]
    with torch.no_grad():
        planted = end_effector_velocities(source_motion, source)[:, :, feet].norm(dim=-1) < threshold  # [B, T - 1, F]
        planted = planted & shared_tags(source, target)[:, None, feet]
    speed = end_effector_velocities(target_motion, target)[:, :, feet].norm(dim=-1)
    return (planted * speed ** 2).sum() / planted.sum().clamp(min=1)


def discriminator_loss(real_scores: torch.Tensor, fake_scores: torch.Tensor) -> torch.Tensor:
    """ D should output 1 for real clips and 0 for retargeted ones. """
    return ((real_scores - 1) ** 2).mean() + (fake_scores ** 2).mean()


def generator_adversarial_loss(fake_scores: torch.Tensor) -> torch.Tensor:
    """ The retargeter wants D to output 1 for its clips. """
    return ((fake_scores - 1) ** 2).mean()
