"""
Every motion source adapter produces one axis convention, measured on its real clips:
+Y up, right-handed, and a root whose local +X is the character's forward (what
`extract_heading_yup` reads) and +Z its right. The training sources also share one rest pose and
one world: their offsets alone stand a human-sized figure upright facing +X, and their walking
clips start out facing +X, both judged by the body's geometry rather than by the root's axes.

Reads a few walking clips per source from data/raw and skips a source whose clips are missing.
Caches are written to a temporary data root, never to data/processed.
"""

from __future__ import annotations

import math
import warnings
from pathlib import Path
from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")

import pytest
import torch

from motion_retargeting.data.adapters import base
from motion_retargeting.data.adapters.cmu import zforward_to_xforward_body
from motion_retargeting.data.adapters.factory import build_adapter
from motion_retargeting.data.adapters import utils as adapter_utils
from motion_retargeting.kinematics.forward import ForwardKinematics
from motion_retargeting.kinematics.quaternions import quat_apply, quat_conjugate, quat_normalize

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"

UP = torch.tensor([0.0, 1.0, 0.0])
FORWARD = torch.tensor([1.0, 0.0, 0.0])

SMPL = dict(lhip=1, rhip=2, lshoulder=16, rshoulder=17, head=15, lfoot=10, rfoot=11)
BVH_HUMAN = dict(lhip="LeftUpLeg", rhip="RightUpLeg", lshoulder="LeftArm", rshoulder="RightArm", head="Head",
                 lfoot="LeftFoot", rfoot="RightFoot")
MIXAMO_WALK = "Run Arc Left.bvh"

# The sources of configs/methods/dmp.yaml.
TRAINING_SOURCES = ("amass", "cmu", "bandai", "lafan1")

# source -> ({path under the adapter's temporary raw root: path under data/raw}, joints, humanoid)
SOURCES = {
    "amass": ({f"amass/CMU/{s}/{c}_poses.npz": f"amass/CMU/{s}/{c}_poses.npz" for s, c in (("07", "07_01"), ("08", "08_01"))},
              SMPL, True),
    "cmu": ({f"cmu/07/{n}": f"cmu/all_asfamc/subjects/07/{n}" for n in ("07.asf", "07_01.amc", "07_02.amc")},
            dict(lhip="lfemur", rhip="rfemur", lshoulder="lhumerus", rshoulder="rhumerus", head="head",
                 lfoot="lfoot", rfoot="rfoot"), True),
    "bandai": ({f"bandai/{n}": f"bandai/{n}" for n in ("dataset-1_walk_normal_001.bvh", "dataset-1_run_normal_001.bvh")},
               dict(lhip="UpperLeg_L", rhip="UpperLeg_R", lshoulder="UpperArm_L", rshoulder="UpperArm_R", head="Head",
                    lfoot="Foot_L", rfoot="Foot_R"), True),
    "lafan1": ({f"lafan1/{n}": f"lafan1/{n}" for n in ("walk1_subject1.bvh", "walk2_subject1.bvh")}, BVH_HUMAN, True),
    # The dog's "shoulders" are its front legs; its up check uses the hips, its head being ahead, not above.
    "dog": ({f"dog/{n}": f"dog/{n}" for n in ("D1_009_KAN01_001.bvh", "D1_ex01_KAN01_001.bvh")}, BVH_HUMAN, False),
    "mixamo_a": ({f"mixamo/{c}/{MIXAMO_WALK}": f"mixamo/{c}/{MIXAMO_WALK}" for c in ("Aj", "Kaya")}, BVH_HUMAN, True),
    "mixamo_b": ({f"mixamo/{c}/{MIXAMO_WALK}": f"mixamo/{c}/{MIXAMO_WALK}" for c in ("Malcolm_m", "Remy_m")}, BVH_HUMAN, True),
}


@pytest.fixture
def collection(request, tmp_path, monkeypatch):
    source = request.param
    clips, _, _ = SOURCES[source]
    missing = [real for real in clips.values() if not (RAW / real).exists()]
    if missing:
        pytest.skip(f"{source}: raw data missing under {RAW}: {missing}")
    if source == "amass":
        from motion_retargeting.data.adapters import amass

        if not (amass.PATHS.body_models / "smplh").exists():
            pytest.skip("amass: SMPL-H body models missing")

    monkeypatch.setattr(base, "PATHS", SimpleNamespace(data_root=tmp_path))
    # Body parts do not matter here; never open the interactive labeler.
    monkeypatch.setattr(base, "label_joint_bodies", lambda topology, offsets: {0: list(range(topology.num_joints))})
    for link, real in clips.items():
        (tmp_path / "raw" / link).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / "raw" / link).symlink_to(RAW / real)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # missing train.txt / incomplete Mixamo group
        return source, build_adapter(source).load()


def joint_indices(source, topology):
    _, joints, _ = SOURCES[source]
    if source == "amass":
        return joints
    return {key: topology.joint_names.index(name) for key, name in joints.items()}


def world_positions(topology, motion):
    frames = motion.joint_rotations.shape[0]
    fk = ForwardKinematics(topology.parents, motion.offsets.expand(frames, -1, -1))
    return fk(motion.joint_rotations, motion.root_position)[0]


def body_facing(positions, j):
    """ The body's horizontal facing, +Y x (right - left) over the hips and shoulders: [..., 3], unit. """
    right = (positions[..., j["rhip"], :] - positions[..., j["lhip"], :]) + (
        positions[..., j["rshoulder"], :] - positions[..., j["lshoulder"], :]
    )
    right[..., 1] = 0
    return torch.nn.functional.normalize(torch.linalg.cross(UP.expand_as(right), right, dim=-1), dim=-1)


@pytest.mark.parametrize("collection", list(SOURCES), indirect=True)
def test_source_follows_the_shared_axis_convention(collection):
    source, data = collection
    _, _, humanoid = SOURCES[source]
    j = joint_indices(source, data.topology)

    for clip, motion in enumerate(data.motions):
        name = f"{source}[{clip}]"
        positions = world_positions(data.topology, motion)
        root = motion.joint_rotations[:, 0]
        frames = root.shape[0]
        early = positions[:30]

        # Up is +Y: the head (a dog's hips) sits above the feet, along Y.
        top = early[:, j["head"] if humanoid else 0].mean(0)
        feet = 0.5 * (early[:, j["lfoot"]] + early[:, j["rfoot"]]).mean(0)
        rise = top - feet
        assert rise[1] > 0.9 * rise.norm() and rise[1] > (0.5 if humanoid else 0.2), (name, rise)
        assert (motion.root_position[:30, 1] - early[..., 1].amin(-1)).mean() > (0.5 if humanoid else 0.2), name
        assert quat_apply(root, UP.expand(frames, 3))[:, 1].median() > 0.8, name

        # Forward is the root's local +X: it agrees with the body's facing, +Y x (right - left).
        facing = body_facing(positions, j)
        root_forward = quat_apply(root, FORWARD.expand(frames, 3))
        assert (root_forward * facing).sum(-1).mean() > 0.9, name

        # Walking clips travel mostly forward. With the up / forward checks above, this pins the
        # handedness: mirrored data would put the right side's joints on the left and walk backward.
        step = motion.root_position[1:] - motion.root_position[:-1]
        step[:, 1] = 0
        along = (step * facing[:-1]).sum() / step.norm(dim=-1).sum()
        assert along > 0.4, (name, along)

        # Right-handed, +Z right: the left hip sits on the root's -Z side.
        left = quat_apply(quat_conjugate(root), positions[:, j["lhip"]] - positions[:, j["rhip"]])
        assert (left[:, 2] < 0).float().mean() > 0.9, name


@pytest.mark.parametrize("collection", TRAINING_SOURCES, indirect=True)
def test_training_sources_share_an_upright_rest_pose_and_face_plus_x(collection):
    source, data = collection
    j = joint_indices(source, data.topology)
    parents = data.topology.parents
    identity = torch.tensor([1.0, 0.0, 0.0, 0.0])

    for clip, motion in enumerate(data.motions):
        name = f"{source}[{clip}]"

        # The offsets alone: a standing, human-sized figure, the head above the feet along +Y.
        rest = ForwardKinematics(parents, motion.offsets[None])(identity.expand(1, len(parents), 4), torch.zeros(1, 3))[0][0]
        extent = rest.amax(0) - rest.amin(0)
        assert 1.25 < extent[1] < 2.0, (name, extent)
        rise = rest[j["head"]] - 0.5 * (rest[j["lfoot"]] + rest[j["rfoot"]])
        assert rise[1] > 1.0 and rise[1] > 0.95 * rise.norm(), (name, rise)
        # It faces +X by its body, its left side on -Z.
        assert body_facing(rest, j) @ FORWARD > 0.95, (name, body_facing(rest, j))
        assert rest[j["lhip"], 2] < rest[j["rhip"], 2] and rest[j["lshoulder"], 2] < rest[j["rshoulder"], 2], name

        # The walking clips start out facing +X by the body (that they walk along their facing is checked above;
        # some turn off within their first metre).
        positions = world_positions(data.topology, motion)
        start = body_facing(positions[:int(motion.fps)], j).mean(0)
        assert start @ FORWARD > 0.9 * start.norm(), (name, start)


def test_zforward_to_xforward_body_keeps_world_positions():
    generator = torch.Generator().manual_seed(0)
    parents = torch.tensor([-1, 0, 1, 1, 0])
    rotations = quat_normalize(torch.randn(6, 5, 4, generator=generator))
    offsets = torch.randn(5, 3, generator=generator)
    offsets[0] = 0
    root_position = torch.randn(6, 3, generator=generator)

    turned, turned_offsets = zforward_to_xforward_body(rotations, offsets)

    before = ForwardKinematics(parents, offsets.expand(6, -1, -1))(rotations, root_position)[0]
    after = ForwardKinematics(parents, turned_offsets.expand(6, -1, -1))(turned, root_position)[0]
    assert torch.allclose(before, after, atol=1e-5)

    # The old local +Z (the facing of a Z-forward skeleton) is the new local +X.
    old_forward = quat_apply(rotations[:, 0], torch.tensor([0.0, 0.0, 1.0]).expand(6, 3))
    new_forward = quat_apply(turned[:, 0], FORWARD.expand(6, 3))
    assert torch.allclose(old_forward, new_forward, atol=1e-5)
    assert math.isclose(turned_offsets.norm().item(), offsets.norm().item(), rel_tol=1e-5)


def test_canonical_rest_keeps_world_positions_and_poses_the_bones():
    generator = torch.Generator().manual_seed(0)
    names = ["root", "spine", "chest", "neck", "lclav", "rclav", "head", "larm", "rarm", "lleg", "lfoot"]
    parents = [-1, 0, 1, 2, 2, 2, 3, 4, 5, 0, 9]
    rest = adapter_utils
    bones = {"chest": rest.UP, "head": rest.UP, "larm": rest.LEFT, "rarm": rest.RIGHT, "lfoot": rest.DOWN}
    branches = {"chest": ("neck", "lclav", "rclav")}
    rotations = quat_normalize(torch.randn(6, len(names), 4, generator=generator))
    offsets = torch.randn(len(names), 3, generator=generator)
    offsets[0] = 0
    root_position = torch.randn(6, 3, generator=generator)

    posed, posed_offsets = rest.canonical_rest(parents, names, offsets, rotations, bones, branches)

    before = ForwardKinematics(torch.tensor(parents), offsets.expand(6, -1, -1))(rotations, root_position)[0]
    after = ForwardKinematics(torch.tensor(parents), posed_offsets.expand(6, -1, -1))(posed, root_position)[0]
    assert torch.allclose(before, after, atol=1e-5)

    # The root keeps its frame, and so its children's offsets.
    assert torch.equal(posed[:, 0], rotations[:, 0])
    assert torch.allclose(posed_offsets[[1, 9]], offsets[[1, 9]])
    # Each single-child bone points its rest direction, at its own length.
    for name, direction in bones.items():
        joint = names.index(name)
        assert torch.allclose(posed_offsets[joint], offsets[joint].norm() * torch.tensor(direction), atol=1e-5), name
    # The branching joint: its up child along +Y, its left -> right children across +Z.
    neck, lclav, rclav = posed_offsets[3], posed_offsets[4], posed_offsets[5]
    assert torch.allclose(torch.nn.functional.normalize(neck, dim=0), UP, atol=1e-5)
    across = rclav - lclav
    assert abs(across[0]) < 1e-5 and across[2] > 0
