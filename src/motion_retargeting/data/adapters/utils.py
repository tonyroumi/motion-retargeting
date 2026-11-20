"""
Adapter helpers: interactive labeling of which joints form each body part, and re-posing a skeleton into the
canonical rest pose.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Sequence, Tuple

import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F

from motion_retargeting.data.representations.skeleton import SkeletonTopology
from motion_retargeting.kinematics.quaternions import quat_apply, quat_conjugate, quat_mul
from motion_retargeting.data.visualization.visualize import visualize_offsets

# Canonical rest directions: +Y up, the character facing +X, +Z its right (so -Z its left).
UP = (0.0, 1.0, 0.0)
DOWN = (0.0, -1.0, 0.0)
FORWARD = (1.0, 0.0, 0.0)
LEFT = (0.0, 0.0, -1.0)
RIGHT = (0.0, 0.0, 1.0)


def continuous_signs(rotations: torch.Tensor) -> torch.Tensor:
    """
    [T, J, 4] quaternions -> the same rotations with each joint's sign continuous over time: q becomes -q wherever
    its dot product with the previous frame's (as returned) is negative. q and -q are the same rotation, so world
    positions are unchanged; only the sign jumps the networks would otherwise see between frames go away.
    """
    flips = (rotations[1:] * rotations[:-1]).sum(dim=-1) < 0  # [T - 1, J]
    signs = torch.cat([torch.zeros_like(flips[:1]), flips]).long().cumsum(dim=0) % 2  # [T, J], odd: flipped
    return torch.where(signs[..., None] == 1, -rotations, rotations)


def swing(source: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """ The smallest rotation taking direction `source` [3] onto direction `target` [3], (w, x, y, z). """
    source, target = F.normalize(source, dim=0), F.normalize(target, dim=0)
    w = 1.0 + torch.dot(source, target)
    axis = torch.linalg.cross(source, target)
    if w < 1e-6:  # Opposite: a half turn about any axis perpendicular to them.
        other = source.new_tensor([1.0, 0.0, 0.0] if abs(source[0]) < 0.9 else [0.0, 1.0, 0.0])
        w, axis = source.new_zeros(()), torch.linalg.cross(source, other)
    return F.normalize(torch.cat([w.reshape(1), axis]), dim=0)


def frame_rotation(up: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    """ The rotation taking direction `up` [3] onto +Y and the part of `right` [3] across it onto +Z, (w, x, y, z). """
    from scipy.spatial.transform import Rotation

    y = F.normalize(up, dim=0)
    z = F.normalize(right - torch.dot(right, y) * y, dim=0)
    source = torch.stack([torch.linalg.cross(y, z), y, z], dim=1)  # Columns: the source's x, y, z
    x, y, z, w = Rotation.from_matrix(source.T.double().numpy()).as_quat()
    return up.new_tensor([w, x, y, z])


def canonical_rest(
    parents: Sequence[int],
    names: Sequence[str],
    offsets: torch.Tensor,
    rotations: torch.Tensor,
    bones: Dict[str, Tuple[float, float, float]],
    branches: Dict[str, Tuple[str, str, str]],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Re-express a skeleton in the canonical rest pose, standing upright and facing +X like AMASS and CMU, leaving
    every world joint position unchanged. A BVH authored with bone-aligned joint frames has offsets that do not
    form a standing figure at identity rotations; this moves a fixed correction R_j into every joint's frame:

        offset_c' = R_p offset_c  (p the parent of c),  q_j' = R_p q_j R_j^-1  (j not the root)

    so that every joint's world frame changes by the same fixed R_j^-1 on every frame, and identity rotations
    are the canonical rest pose. The root keeps its frame (R_root = identity): the adapters already make an
    identity root upright and facing +X, which its local +X, the heading, relies on. Every other joint's R_j is
    chosen by its children:
      - several children: `branches[name]` = (up, left, right) children. The joint's child `up` is turned onto
        +Y and its `left` -> `right` direction onto +Z, so its children keep their shape relative to each other.
      - one child c: `bones[names[c]]` is that bone's rest direction. R_j is the parent's R turned by the
        smallest rotation that points the bone that way, so it adds no twist about the bone.
      - none: the parent's R.

    parents:   [J], root first
    offsets:   [J, 3]
    rotations: [T, J, 4], local (the root's world)
    returns:   (rotations, offsets) re-expressed
    """
    children: List[List[int]] = [[] for _ in parents]
    for joint, parent in enumerate(parents[1:], 1):
        children[parent].append(joint)

    corrections: List[torch.Tensor] = []
    for joint, parent in enumerate(parents):
        if parent < 0:
            correction = offsets.new_tensor([1.0, 0.0, 0.0, 0.0])
        elif len(children[joint]) > 1:
            up, left, right = (names.index(name) for name in branches[names[joint]])
            correction = frame_rotation(offsets[up], offsets[right] - offsets[left])
        elif len(children[joint]) == 1:
            child, = children[joint]
            bone = quat_apply(corrections[parent], offsets[child])
            correction = quat_mul(swing(bone, offsets.new_tensor(bones[names[child]])), corrections[parent])
        else:
            correction = corrections[parent]
        corrections.append(correction)

    correction = torch.stack(corrections)  # [J, 4]
    parent_correction = torch.stack([corrections[max(parent, 0)] for parent in parents])

    new_offsets = quat_apply(parent_correction, offsets)
    new_offsets[0] = offsets[0]

    new_rotations = quat_mul(rotations, quat_conjugate(correction).expand_as(rotations))
    new_rotations[:, 1:] = quat_mul(parent_correction[1:].expand_as(new_rotations[:, 1:]), new_rotations[:, 1:])
    return new_rotations, new_offsets


def label_joint_bodies(
    topology: SkeletonTopology,
    offsets: torch.Tensor,
) -> Dict[int, List[int]]:
    """
    Interactively assign each joint of `topology` to a body part, shown in the
    rest pose given by one clip's `offsets` ([J, 3]).

    All joints, including the root joint at index 0, can be grouped.
    """
    num_joints = topology.num_joints
    selectable_joints = set(range(num_joints))

    _, fig, ax, scatter = visualize_offsets(
        offsets.detach().cpu().numpy(),
        parent_indices=topology.parents.tolist(),
        joint_names=topology.joint_names,
        save_path=None,
        show=False,
        close=False,
    )

    ax.set_title(
        "Click joints, <enter> to commit a body, "
        "'q' once all joints are assigned"
    )

    joint_group: dict[int, int] = {}
    selected: set[int] = set()
    next_group_id = 0

    body_colors = plt.get_cmap("tab20")

    def colors():
        colors = []

        for idx in range(num_joints):
            if idx in selected:
                colors.append("red")
            elif idx in joint_group:
                colors.append(body_colors(joint_group[idx] % 20))
            else:
                colors.append("gray")

        return colors

    def redraw():
        scatter.set_color(colors())
        fig.canvas.draw_idle()

    def on_pick(event):
        for idx in event.ind:
            idx = int(idx)

            if idx in joint_group:
                continue

            selected.symmetric_difference_update({idx})

        redraw()

    def on_key(event):
        nonlocal next_group_id

        if event.key == "enter":
            if not selected:
                return

            for idx in selected:
                joint_group[idx] = next_group_id

            next_group_id += 1
            selected.clear()
            redraw()

        elif event.key == "q":
            if not selectable_joints.issubset(joint_group):
                return

            plt.close(fig)

    fig.canvas.mpl_connect("pick_event", on_pick)
    fig.canvas.mpl_connect("key_press_event", on_key)

    redraw()
    plt.show()

    # Any joint never explicitly grouped becomes its own singleton body.
    for idx in range(num_joints):
        if idx not in joint_group:
            joint_group[idx] = next_group_id
            next_group_id += 1

    body_joints: Dict[int, List[int]] = defaultdict(list)

    for idx in range(num_joints):
        body_joints[joint_group[idx]].append(idx)

    return dict(body_joints)
