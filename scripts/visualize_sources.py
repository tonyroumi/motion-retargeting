"""
Visualize one skeleton's offsets and one motion clip per training source, to check units and axes.

Canonical convention (MotionSourceAdapter._construct_motion): +Y up, right-handed, root-local +X
is the character's forward (+Z its right); offsets are parent-relative rest-pose offsets in
metres, root position is in metres.

For each source the chosen clip is read from data/raw through the adapter's own extraction code
(so a stale data/processed cache cannot hide an adapter change). Nothing is cached and body
parts are not labeled; neither matters for a units check.

    python scripts/visualize_sources.py                      # all four sources
    python scripts/visualize_sources.py --sources lafan1 --index 3 --show

Writes, per source, <source>_offsets.png, <source>_motion.png and <source>_motion.gif, plus
summary_rest_poses.png, to --out.
"""

from __future__ import annotations

import argparse
import os
import tempfile
import warnings
from pathlib import Path

os.environ.setdefault("TQDM_DISABLE", "1")  # the adapters' extraction loops use tqdm

import matplotlib
import numpy as np
import torch

from motion_retargeting.config.paths import PATHS
from motion_retargeting.data.adapters import base
from motion_retargeting.data.adapters.factory import build_adapter
from motion_retargeting.kinematics.forward import ForwardKinematics
from motion_retargeting.kinematics.quaternions import quat_apply

SOURCES = ["amass", "bandai", "cmu", "lafan1"]

# Clip used when --index is not given: a walking clip, so facing and travel agree.
DEFAULT_CLIPS = {
    "amass": "CMU/07/07_01_poses.npz",
    "bandai": "dataset-1_walk_normal_001.bvh",
    "cmu": "07_01.amc",
    "lafan1": "walk1_subject1.bvh",
}

SMPL_NAMES = [
    "pelvis", "L_hip", "R_hip", "spine1", "L_knee", "R_knee", "spine2", "L_ankle", "R_ankle",
    "spine3", "L_foot", "R_foot", "neck", "L_collar", "R_collar", "head", "L_shoulder",
    "R_shoulder", "L_elbow", "R_elbow", "L_wrist", "R_wrist",
]

# Landmark joints per source: hips / shoulders (facing), head, ankles and toes (feet).
LANDMARKS = {
    "amass": dict(lhip="L_hip", rhip="R_hip", lsh="L_shoulder", rsh="R_shoulder", head="head",
                  lankle="L_ankle", rankle="R_ankle", ltoe="L_foot", rtoe="R_foot"),
    "cmu": dict(lhip="lfemur", rhip="rfemur", lsh="lhumerus", rsh="rhumerus", head="head",
                lankle="lfoot", rankle="rfoot", ltoe="ltoes", rtoe="rtoes"),
    "bandai": dict(lhip="UpperLeg_L", rhip="UpperLeg_R", lsh="UpperArm_L", rsh="UpperArm_R", head="Head",
                   lankle="Foot_L", rankle="Foot_R", ltoe="Toes_L", rtoe="Toes_R"),
    "lafan1": dict(lhip="LeftUpLeg", rhip="RightUpLeg", lsh="LeftArm", rsh="RightArm", head="Head",
                   lankle="LeftFoot", rankle="RightFoot", ltoe="LeftToe", rtoe="RightToe"),
}

AXIS_NAMES = ["+X", "+Y", "+Z", "-X", "-Y", "-Z"]
AXIS_LABELS = ("X forward [m]", "Z right [m]", "Y up [m]")  # matplotlib (x, y, z) = world (X, Z, Y)
EX = torch.tensor([1.0, 0.0, 0.0])


# --------------------------------------------------------------------------- loading


def raw_dir_for(source: str, adapter) -> Path:
    """ The adapter's raw directory, tolerating the data/raw/LAFAN1 vs data/raw/lafan1 case mismatch. """
    raw_dir = adapter.raw_dir
    if raw_dir.is_dir():
        return raw_dir
    if raw_dir.parent.is_dir():
        for other in raw_dir.parent.iterdir():
            if other.is_dir() and other.name.lower() == raw_dir.name.lower():
                print(
                    f"WARNING [{source}]: the adapter reads {raw_dir}, but the data is at {other}. "
                    f"This script uses {other.name}/, but training will not find it until you run:\n"
                    f"    ln -s {other.name} {raw_dir}\n"
                    f"(or rename the directory to {raw_dir.name})."
                )
                return other
    raise FileNotFoundError(f"{source}: no raw data at {raw_dir}")


def list_clips(source: str, adapter, raw_dir: Path) -> list[Path]:
    """ The source's clip files, in the adapter's own (sorted) order. """
    if source == "amass":
        return sorted(p for p in raw_dir.rglob("*.npz") if p.name != "shape.npz")
    if source == "cmu":
        return sorted(raw_dir.rglob("*.amc"))
    if source == "bandai":
        return sorted(raw_dir.rglob("*.bvh"))
    adapter.raw_dir = raw_dir
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # "no train.txt" is expected outside the reference split
        return adapter._files()


def load_clip(source: str, index: int | None):
    """ (clip path, topology, MotionData) for one clip, extracted by the source's adapter. """
    adapter = build_adapter(source)
    raw_dir = raw_dir_for(source, adapter)
    files = list_clips(source, adapter, raw_dir)
    if not files:
        raise FileNotFoundError(f"{source}: no clips under {raw_dir}")

    if index is None:
        wanted = [f for f in files if f.as_posix().endswith(DEFAULT_CLIPS[source])]
        path = wanted[0] if wanted else files[0]
    else:
        path = files[index % len(files)]

    cache = adapter.motion_cache_path
    if cache.exists():
        print(f"[{source}] note: {cache} exists and is what training loads; this script reads raw data "
              f"with the current adapter code. Delete the cache if it predates the last adapter change.")

    # Run the adapter's extraction on a directory holding only the chosen clip (and, for CMU,
    # its subject's .asf). Body-part labeling is interactive and irrelevant here, so stub it.
    with tempfile.TemporaryDirectory() as tmp:
        clip_dir = Path(tmp)
        (clip_dir / path.name).symlink_to(path.resolve())
        if source == "cmu":
            asf = path.with_name(f"{path.stem.split('_')[0]}.asf")
            (clip_dir / asf.name).symlink_to(asf.resolve())
        adapter.raw_dir = clip_dir
        label = base.label_joint_bodies
        base.label_joint_bodies = lambda topology, offsets: {0: list(range(topology.num_joints))}
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                motions = adapter._extract()
        finally:
            base.label_joint_bodies = label

    if not motions:
        raise ValueError(f"{source}: {path} produced no motion")
    topology = adapter._topology
    if topology.joint_names is None and source == "amass":
        topology.joint_names = list(SMPL_NAMES)
    return path, topology, motions[0]


# --------------------------------------------------------------------------- measurements


def axis_name(v) -> str:
    v = np.asarray(v)
    i = int(np.abs(v).argmax())
    return AXIS_NAMES[i + (3 if v[i] < 0 else 0)]


def unit(v):
    return v / max(np.linalg.norm(v), 1e-9)


def body_facing(pos, j):
    """ Horizontal body facing per frame, from the hips and shoulders: up x right. [..., 3] """
    right = (pos[..., j["rhip"], :] - pos[..., j["lhip"], :]) + (pos[..., j["rsh"], :] - pos[..., j["lsh"], :])
    right[..., 1] = 0
    facing = np.cross(np.array([0.0, 1.0, 0.0]), right)
    return facing / np.maximum(np.linalg.norm(facing, axis=-1, keepdims=True), 1e-9)


def rest_pose(topology, motion) -> np.ndarray:
    """ [J, 3] rest pose from the offsets alone (identity rotations, root at the origin). """
    num_joints = topology.num_joints
    rotations = torch.zeros(num_joints, 4)
    rotations[:, 0] = 1.0
    positions, _ = ForwardKinematics(topology.parents, motion.offsets[None])(rotations[None], torch.zeros(1, 3))
    return positions[0].numpy()


def world_motion(topology, motion):
    """ [T, J, 3] world joint positions and [T, 3] root-local +X in world. """
    T = motion.joint_rotations.shape[0]
    fk = ForwardKinematics(topology.parents, motion.offsets.expand(T, -1, -1))
    positions, _ = fk(motion.joint_rotations, motion.root_position)
    root_x = quat_apply(motion.joint_rotations[:, 0], EX.expand(T, 3))
    return positions.numpy(), root_x.numpy()


def units_verdict(size_m: float) -> str:
    if 1.0 <= size_m <= 2.3:
        return "metres (plausible human size)"
    if 100.0 <= size_m <= 230.0:
        return "CENTIMETRES? (size ~100x too large)"
    return f"SUSPICIOUS (size {size_m:.3g})"


def offsets_stats(source, topology, motion):
    rest = rest_pose(topology, motion)
    j = {k: topology.joint_names.index(n) for k, n in LANDMARKS[source].items()}
    names = topology.joint_names
    bones = motion.offsets[1:].norm(dim=-1).numpy()
    nonzero = np.flatnonzero(bones > 1e-6)
    lo, hi = nonzero[bones[nonzero].argmin()], nonzero[bones[nonzero].argmax()]
    extent = rest.max(0) - rest.min(0)
    feet = 0.5 * (rest[j["ltoe"]] + rest[j["rtoe"]])
    up = rest[j["head"]] - feet
    right = (rest[j["rhip"]] - rest[j["lhip"]]) + (rest[j["rsh"]] - rest[j["lsh"]])
    return dict(
        rest=rest, j=j,
        height=float(extent[1]), size=float(extent.max()), extent=extent,
        bone_min=(float(bones[lo]), names[lo + 1]), bone_max=(float(bones[hi]), names[hi + 1]),
        num_zero_bones=int((bones <= 1e-6).sum()),
        feet={k: rest[j[k]] for k in ("lankle", "rankle", "ltoe", "rtoe")},
        up=axis_name(up), facing=axis_name(np.cross(unit(up), right)),
    )


def motion_stats(source, topology, motion, positions, root_x):
    j = {k: topology.joint_names.index(n) for k, n in LANDMARKS[source].items()}
    root = motion.root_position.numpy()
    T = root.shape[0]
    fps = float(motion.fps)
    feet = positions[:, [j["lankle"], j["rankle"], j["ltoe"], j["rtoe"]]]
    steps = np.linalg.norm(np.diff(root[:, [0, 2]], axis=0), axis=-1)
    travel = float(steps.sum())
    duration = (T - 1) / fps if T > 1 else 0.0
    early = slice(0, min(T, 30))
    up = (positions[early, j["head"]] - 0.5 * (positions[early, j["ltoe"]] + positions[early, j["rtoe"]])).mean(0)

    facing = body_facing(positions, j)
    root_x_h = root_x.copy()
    root_x_h[:, 1] = 0
    root_x_h /= np.maximum(np.linalg.norm(root_x_h, axis=-1, keepdims=True), 1e-9)
    fwd_dot = float((root_x_h * facing).sum(-1).mean())
    step_vec = np.diff(root, axis=0)
    step_vec[:, 1] = 0
    along = float((step_vec * facing[:-1]).sum() / max(steps.sum(), 1e-9))
    return dict(
        fps=fps, frames=T, duration=duration,
        root_y=(float(root[:, 1].min()), float(root[:, 1].max())),
        travel=travel, net=float(np.linalg.norm(root[-1, [0, 2]] - root[0, [0, 2]])),
        speed=travel / duration if duration > 0 else 0.0,
        foot_min=float(feet[..., 1].min()), lowest_joint=float(positions[..., 1].min()),
        up=axis_name(up), root_x_vs_body=fwd_dot, travel_along_facing=along,
        root_x_frame0=axis_name(root_x[0]),
    )


# --------------------------------------------------------------------------- plotting


def mpl(p):
    """ World (X, Y, Z) -> matplotlib 3D (x, y, z) = (X, Z, Y), so +Y is drawn up. """
    return np.asarray(p)[..., [0, 2, 1]]


def setup_3d(ax, lo, hi):
    """ Metric, equal-aspect, Y-up axes. The plotted Z axis is inverted to keep the view right-handed. """
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    ax.set_xlim(lo[0], hi[0])
    ax.set_ylim(hi[1], lo[1])  # inverted: (X, Z, Y) with Z flipped is a proper rotation of (X, Y, Z)
    ax.set_zlim(lo[2], hi[2])
    ax.set_box_aspect(hi - lo)
    ax.set_xlabel(AXIS_LABELS[0])
    ax.set_ylabel(AXIS_LABELS[1])
    ax.set_zlabel(AXIS_LABELS[2])
    ax.view_init(elev=15, azim=-60)


def cube_limits(points, pad=0.15, min_span=0.0):
    """ Equal-span (lo, hi) in matplotlib coordinates around `points` [N, 3] (world). """
    p = mpl(points).reshape(-1, 3)
    mid = 0.5 * (p.min(0) + p.max(0))
    half = max(0.5 * (p.max(0) - p.min(0)).max() + pad, 0.5 * min_span)
    return mid - half, mid + half


def draw_triad(ax, origin=(0.0, 0.0, 0.0), length=0.3):
    for axis, color, label in ((0, "tab:red", "+X fwd"), (1, "tab:green", "+Y up"), (2, "tab:blue", "+Z right")):
        d = np.zeros(3)
        d[axis] = length
        o, v = mpl(np.asarray(origin, float)), mpl(d)
        ax.quiver(*o, *v, color=color, linewidth=2.5, arrow_length_ratio=0.15)
        ax.text(*(o + 1.12 * v), label, color=color, fontsize=9, fontweight="bold")


def draw_skeleton(ax, pose, parents, color="tab:blue", alpha=1.0, lw=2.0, joints=True):
    p = mpl(pose)
    for child, parent in enumerate(parents):
        if parent >= 0:
            ax.plot(*p[[parent, child]].T, color=color, alpha=alpha, linewidth=lw)
    if joints:
        ax.scatter(*p.T, color="tab:red", s=10, alpha=alpha, depthshade=False)


def draw_ground(ax, lo, hi):
    xs = np.array([lo[0], hi[0]])
    zs = np.array([lo[1], hi[1]])
    X, Z = np.meshgrid(xs, zs)
    ax.plot_surface(X, Z, np.zeros_like(X), color="tab:gray", alpha=0.15)
    ax.text(hi[0], lo[1], 0.0, "ground y=0", color="dimgray", fontsize=8)


def draw_2d_view(ax, pose, parents, h, v, title, invert_h=False):
    for child, parent in enumerate(parents):
        if parent >= 0:
            ax.plot(pose[[parent, child], h], pose[[parent, child], v], color="tab:blue", linewidth=2)
    ax.scatter(pose[:, h], pose[:, v], color="tab:red", s=10, zorder=3)
    ax.axhline(0, color="gray", linewidth=0.8)
    ax.axvline(0, color="gray", linewidth=0.8)
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(True, alpha=0.4)
    ax.set_xlabel(["X forward [m]", "Y up [m]", "Z right [m]"][h])
    ax.set_ylabel(["X forward [m]", "Y up [m]", "Z right [m]"][v])
    if invert_h:
        ax.invert_xaxis()
    ax.set_title(title, fontsize=10)


def plot_offsets(source, path, topology, motion, s, out: Path):
    import matplotlib.pyplot as plt

    rest, j, parents = s["rest"], s["j"], topology.parents.tolist()
    fig = plt.figure(figsize=(18, 7))
    ax = fig.add_subplot(1, 3, 1, projection="3d")
    draw_skeleton(ax, rest, parents)
    draw_triad(ax)
    for key in ("head", "ltoe", "rtoe"):
        ax.text(*mpl(rest[j[key]]), f" {topology.joint_names[j[key]]}", fontsize=8)
    ax.text(*mpl(rest[0]), " root", fontsize=8)
    setup_3d(ax, *cube_limits(np.concatenate([rest, np.eye(3) * 0.4]), min_span=2.0))
    ax.set_title("rest pose from offsets (identity rotations, root at origin)", fontsize=10)

    # Orthographic views with metric grids: side (looking along -Z, X to the right) and
    # front (looking along -X from in front of a +X-facing character, so +Z appears on the left).
    draw_2d_view(fig.add_subplot(1, 3, 2), rest, parents, 0, 1, "side view (from +Z): X right, Y up")
    draw_2d_view(fig.add_subplot(1, 3, 3), rest, parents, 2, 1, "front view (from +X): Z (right) to the left, Y up",
                 invert_h=True)

    feet = s["feet"]
    text = (
        f"{source}: {path.name}   J={topology.num_joints}\n"
        f"rest-pose height (Y extent) {s['height']:.3f} m, largest extent {s['size']:.3f} m "
        f"-> {units_verdict(s['size'])}\n"
        f"extent X/Y/Z = {s['extent'][0]:.3f} / {s['extent'][1]:.3f} / {s['extent'][2]:.3f} m;   "
        f"rest up (feet->head) {s['up']}, rest facing {s['facing']} (canonical: +Y, +X)\n"
        f"bone length min {s['bone_min'][0]:.3f} m ({s['bone_min'][1]}), max {s['bone_max'][0]:.3f} m "
        f"({s['bone_max'][1]}), zero-length {s['num_zero_bones']}\n"
        f"root (0, 0, 0);  L/R toe {fmt(feet['ltoe'])} / {fmt(feet['rtoe'])};  "
        f"L/R ankle {fmt(feet['lankle'])} / {fmt(feet['rankle'])} m"
    )
    fig.text(0.01, 0.01, text, fontsize=10, family="monospace", va="bottom")
    fig.subplots_adjust(bottom=0.25)
    save(fig, out / f"{source}_offsets.png")
    return fig


def plot_motion(source, path, topology, motion, positions, root_x, m, out: Path, gif: bool, seconds: float):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    parents = topology.parents.tolist()
    fps = m["fps"]
    # Plot only the first `seconds` of a long clip (the summary numbers cover the whole clip).
    T = min(m["frames"], max(2, int(round(seconds * fps)) + 1))
    positions, root_x = positions[:T], root_x[:T]
    root = motion.root_position.numpy()[:T]
    lo, hi = cube_limits(np.concatenate([positions.reshape(-1, 3), [[0, 0, 0]]]), min_span=2.0)
    lo[2] = min(lo[2], -0.1)
    marks = np.unique(np.linspace(0, T - 1, 5).round().astype(int))
    arrow_frames = np.arange(0, T, max(1, int(round(fps * 0.5))))  # facing arrows every 0.5 s
    title = (f"{source}: {path.name}   {fps:g} fps, {m['frames']} frames, {m['duration']:.2f} s   "
             f"travel {m['travel']:.2f} m, mean speed {m['speed']:.2f} m/s")
    if T < m["frames"]:
        title += f"\nplots show the first {(T - 1) / fps:.1f} s; the numbers cover the whole clip"

    def annotate(ax):
        draw_ground(ax, lo, hi)
        draw_triad(ax, length=0.3)
        r = mpl(root)
        ax.plot(*r.T, color="black", linewidth=1, label="root path")
        fx = root_x.copy()
        fx[:, 1] = 0
        fx = 0.35 * fx / np.maximum(np.linalg.norm(fx, axis=-1, keepdims=True), 1e-9)
        ax.quiver(*r[arrow_frames].T, *mpl(fx[arrow_frames]).T, color="tab:orange", linewidth=1.5,
                  arrow_length_ratio=0.25)
        travel = root[-1] - root[0]
        travel[1] = 0
        if np.linalg.norm(travel) > 1e-3:
            ax.quiver(*r[0], *mpl(travel), color="tab:purple", linewidth=2.5, arrow_length_ratio=0.08)

    legend = [Line2D([], [], color="tab:orange", lw=2, label="facing (root-local +X), every 0.5 s"),
              Line2D([], [], color="tab:purple", lw=2.5, label="root travel (start -> end)"),
              Line2D([], [], color="black", lw=1, label="root path")]

    # Static overview: 5 snapshots, top-down view, and height traces.
    fig = plt.figure(figsize=(18, 11))
    ax = fig.add_subplot(2, 2, 1, projection="3d")
    for k, f in enumerate(marks):
        draw_skeleton(ax, positions[f], parents, color=plt.cm.viridis(k / max(len(marks) - 1, 1)), lw=1.5)
    annotate(ax)
    setup_3d(ax, lo, hi)
    ax.set_title(f"world space, frames {marks.tolist()} (dark -> light)", fontsize=10)
    ax.legend(handles=legend, fontsize=8, loc="upper left")

    top = fig.add_subplot(2, 2, 2)
    top.plot(root[:, 0], root[:, 2], color="black", linewidth=1)
    fx = root_x[arrow_frames]
    top.quiver(root[arrow_frames, 0], root[arrow_frames, 2], fx[:, 0], fx[:, 2], color="tab:orange",
               angles="xy", scale_units="xy", scale=1 / 0.3, width=0.004)
    top.annotate("", xy=(root[-1, 0], root[-1, 2]), xytext=(root[0, 0], root[0, 2]),
                 arrowprops=dict(arrowstyle="->", color="tab:purple", lw=2.5))
    top.plot(*root[0, [0, 2]], "go", label="start")
    for f in marks:
        top.plot(positions[f, :, 0], positions[f, :, 2], ".", color="tab:blue", markersize=3)
    top.set_aspect("equal", adjustable="datalim")
    top.invert_yaxis()  # looking down from +Y: X right, Z down the page (right-handed)
    top.grid(True, alpha=0.4)
    top.set_xlabel("X forward [m]")
    top.set_ylabel("Z right [m] (down the page)")
    top.set_title("top view from +Y (orange: facing every 0.5 s, purple: start -> end)", fontsize=10)
    top.legend(handles=legend + [Line2D([], [], color="g", marker="o", ls="", label="start")], fontsize=8)

    j = {k: topology.joint_names.index(n) for k, n in LANDMARKS[source].items()}
    t = np.arange(T) / fps
    hgt = fig.add_subplot(2, 2, 3)
    hgt.plot(t, root[:, 1], label="root height")
    hgt.plot(t, positions[:, [j["ltoe"], j["rtoe"]], 1].min(-1), label="lower toe height")
    hgt.plot(t, positions[:, [j["lankle"], j["rankle"]], 1].min(-1), label="lower ankle height")
    hgt.plot(t, positions[:, :, 1].min(-1), ":", label="lowest joint")
    hgt.axhline(0, color="gray", linewidth=0.8)
    hgt.grid(True, alpha=0.4)
    hgt.set_xlabel("time [s]")
    hgt.set_ylabel("Y [m]")
    hgt.legend(fontsize=8)
    hgt.set_title("heights over time (ground at y=0)", fontsize=10)

    txt = fig.add_subplot(2, 2, 4)
    txt.axis("off")
    txt.text(0, 1, motion_summary(m), family="monospace", fontsize=10, va="top")
    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    save(fig, out / f"{source}_motion.png")
    figs = [fig]

    if gif:
        from motion_retargeting.data.visualization.visualize import visualize_motion

        stride = max(1, int(np.ceil(T / 150)))  # at most ~150 animation frames
        anim, gfig, gax = visualize_motion(mpl(positions[::stride]), parents, fps=fps / stride, close=False)
        annotate(gax)
        setup_3d(gax, lo, hi)
        gax.legend(handles=legend, fontsize=8, loc="upper left")
        gfig.suptitle(title + (f"  (1 of every {stride} frames)" if stride > 1 else ""), fontsize=10)
        anim.save(str(out / f"{source}_motion.gif"), fps=fps / stride, dpi=60)
        print(f"  wrote {out / f'{source}_motion.gif'}")
        figs.append(gfig)
        figs.append(anim)
    return figs


def plot_summary(results, out: Path):
    import matplotlib.pyplot as plt

    n = len(results)
    fig = plt.figure(figsize=(5 * n, 10))
    rest_all = np.concatenate([r["offsets"]["rest"] for r in results])
    first = []
    for r in results:
        pose = r["positions"][0].copy()
        pose[:, [0, 2]] -= r["positions"][0, 0, [0, 2]]
        first.append(pose)
    rows = [(rest_all, [r["offsets"]["rest"] for r in results], "rest pose (offsets only)"),
            (np.concatenate(first), first, "clip frame 0, root moved to x=z=0")]
    for row, (all_pts, poses, label) in enumerate(rows):
        lo, hi = cube_limits(np.concatenate([all_pts, [[0, 0, 0]]]), min_span=2.0)
        for col, (r, pose) in enumerate(zip(results, poses)):
            ax = fig.add_subplot(2, n, row * n + col + 1, projection="3d")
            draw_skeleton(ax, pose, r["topology"].parents.tolist())
            draw_triad(ax)
            if row == 1:
                draw_ground(ax, lo, hi)
            setup_3d(ax, lo, hi)
            o = r["offsets"]
            sub = (f"height {o['height']:.2f} m, up {o['up']}, facing {o['facing']}" if row == 0 else
                   f"root y {pose[0, 1]:.2f} m, root +X {r['motion_stats']['root_x_frame0']}")
            ax.set_title(f"{r['source']}: {label}\n{sub}", fontsize=10)
    fig.suptitle("All sources on the same metric axes (+X forward, +Y up, +Z right)", fontsize=13)
    fig.tight_layout()
    save(fig, out / "summary_rest_poses.png")
    return fig


def fmt(v):
    return "(" + ", ".join(f"{x:+.3f}" for x in v) + ")"


def motion_summary(m):
    return (
        f"fps {m['fps']:g}, {m['frames']} frames, duration {m['duration']:.2f} s\n"
        f"root height range      {m['root_y'][0]:.3f} .. {m['root_y'][1]:.3f} m\n"
        f"total root travel      {m['travel']:.2f} m (net {m['net']:.2f} m, horizontal)\n"
        f"mean speed             {m['speed']:.2f} m/s\n"
        f"min foot height        {m['foot_min']:+.3f} m (ankles/toes, joint centres)\n"
        f"lowest joint           {m['lowest_joint']:+.3f} m\n"
        f"world up (feet->head)  {m['up']} (canonical +Y)\n"
        f"root +X . body facing  {m['root_x_vs_body']:+.2f} (1 = root-local +X is forward)\n"
        f"travel along facing    {m['travel_along_facing']:+.2f} (1 = walks straight forward)"
    )


def save(fig, path: Path):
    fig.savefig(path, dpi=110)
    print(f"  wrote {path}")


# --------------------------------------------------------------------------- main


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sources", nargs="+", default=SOURCES, choices=SOURCES)
    parser.add_argument("--out", type=Path, default=PATHS.project_root / "outputs" / "visualize_sources")
    parser.add_argument("--index", type=int, default=None,
                        help="clip index into each source's sorted clip list (default: a fixed walking clip)")
    parser.add_argument("--seconds", type=float, default=10.0,
                        help="plot / animate at most this many seconds from the clip start (default 10)")
    parser.add_argument("--no-gif", action="store_true", help="skip the motion animations (faster)")
    parser.add_argument("--show", action="store_true", help="open the figures interactively")
    args = parser.parse_args()

    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    args.out.mkdir(parents=True, exist_ok=True)
    results, failed, keep = [], [], []
    for source in args.sources:
        print(f"\n=== {source} ===")
        try:
            path, topology, motion = load_clip(source, args.index)
        except Exception as error:  # report and keep going with the other sources
            print(f"[{source}] FAILED to load: {type(error).__name__}: {error}")
            failed.append(source)
            continue
        print(f"clip: {path}")
        s = offsets_stats(source, topology, motion)
        positions, root_x = world_motion(topology, motion)
        m = motion_stats(source, topology, motion, positions, root_x)

        print(f"offsets: J={topology.num_joints}, rest height (Y extent) {s['height']:.3f} m, "
              f"largest extent {s['size']:.3f} m -> {units_verdict(s['size'])}")
        print(f"  rest up {s['up']}, rest facing {s['facing']} (canonical +Y up, +X forward)")
        print(f"  bone length min {s['bone_min'][0]:.4f} m ({s['bone_min'][1]}), "
              f"max {s['bone_max'][0]:.4f} m ({s['bone_max'][1]}), zero-length bones {s['num_zero_bones']}")
        print("  root (0, 0, 0); " + ", ".join(f"{k} {fmt(v)}" for k, v in s["feet"].items()))
        print("motion:\n  " + motion_summary(m).replace("\n", "\n  "))

        keep += [plot_offsets(source, path, topology, motion, s, args.out),
                 *plot_motion(source, path, topology, motion, positions, root_x, m, args.out,
                              not args.no_gif, args.seconds)]
        results.append(dict(source=source, topology=topology, offsets=s, motion_stats=m, positions=positions))
        if not args.show:  # otherwise keep the figures (and the animations alive) until plt.show()
            plt.close("all")
            keep.clear()

    if results:
        plot_summary(results, args.out)
    if args.show:
        plt.show()
    if failed:
        raise SystemExit(f"failed sources: {failed}")


if __name__ == "__main__":
    main()
