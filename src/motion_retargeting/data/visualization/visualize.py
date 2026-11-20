"""
Matplotlib rendering of skeleton rest poses and motion animations.
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation


def visualize_offsets(
    offsets,
    parent_indices=None,
    joint_names=None,
    save_path=None,
    show=False,
    close=True,
):
    """
    Plot a skeleton in its rest pose from per-joint parent-relative offsets.

    Returns (positions, fig, ax, scatter) so callers can keep annotating or
    attaching interaction callbacks to the plot before it is shown, saved,
    or closed.
    """
    num_joints = len(offsets)

    # Compute global positions by accumulating offsets
    positions = np.zeros((num_joints, 3))

    if parent_indices is None:
        # Assume simple chain: each joint's parent is the previous joint
        parent_indices = [-1] + list(range(num_joints - 1))

    # Forward pass: accumulate offsets to get global positions
    for i in range(num_joints):
        if parent_indices[i] == -1:
            # Root joint
            positions[i] = offsets[i]
        else:
            # Child joint: parent position + offset
            positions[i] = positions[parent_indices[i]] + offsets[i]

    # Create 3D plot
    fig = plt.figure(figsize=(10, 10))
    ax = fig.add_subplot(111, projection='3d')

    # Plot joints as points
    scatter = ax.scatter(positions[:, 0], positions[:, 1], positions[:, 2],
            c='red', s=50, marker='o', picker=True, label='Joints')

    # Plot bones (connections between parent and child)
    for i in range(num_joints):
        if parent_indices[i] != -1:
            parent_pos = positions[parent_indices[i]]
            child_pos = positions[i]
            ax.plot([parent_pos[0], child_pos[0]],
                [parent_pos[1], child_pos[1]],
                [parent_pos[2], child_pos[2]], 'b-', linewidth=2)

    # Label joints
    labels = [f'{i}: {name}' for i, name in enumerate(joint_names)] if joint_names is not None else [f'J{i}' for i in range(num_joints)]
    for i in range(num_joints):
        ax.text(positions[i, 0], positions[i, 1], positions[i, 2],
                labels[i], fontsize=8)

    # Set labels and title
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.set_title('Skeleton Structure (T-Pose from Offsets)')
    ax.legend()

    # Equal aspect ratio
    max_range = np.array([positions[:, 0].max() - positions[:, 0].min(),
                        positions[:, 1].max() - positions[:, 1].min(),
                        positions[:, 2].max() - positions[:, 2].min()]).max() / 2.0
    mid_x = (positions[:, 0].max() + positions[:, 0].min()) * 0.5
    mid_y = (positions[:, 1].max() + positions[:, 1].min()) * 0.5
    mid_z = (positions[:, 2].max() + positions[:, 2].min()) * 0.5
    ax.set_xlim(mid_x - max_range, mid_x + max_range)
    ax.set_ylim(mid_y - max_range, mid_y + max_range)
    ax.set_zlim(mid_z - max_range, mid_z + max_range)

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Skeleton visualization saved to: {save_path}")

    if show:
        plt.show()

    if close:
        plt.close(fig)

    return positions, fig, ax, scatter


def visualize_motion(
    positions,
    parent_indices,
    joint_names=None,
    fps=30.0,
    save_path=None,
    show=False,
    close=True,
):
    """
    Animate a skeleton from per-frame global joint positions [T, J, 3]
    (e.g. the output of ForwardKinematics).

    `save_path` may end in .gif (Pillow) or .mp4 (ffmpeg).

    Returns (anim, fig, ax) so callers can keep customizing the animation
    before it is shown, saved, or closed.
    """
    if hasattr(positions, "detach"):
        positions = positions.detach().cpu().numpy()
    positions = np.asarray(positions)
    num_frames, num_joints, _ = positions.shape

    bones = [(parent_indices[i], i) for i in range(num_joints) if parent_indices[i] != -1]

    # Create 3D plot
    fig = plt.figure(figsize=(10, 10))
    ax = fig.add_subplot(111, projection='3d')

    # Plot joints as points
    scatter = ax.scatter(positions[0, :, 0], positions[0, :, 1], positions[0, :, 2],
            c='red', s=50, marker='o', label='Joints')

    # Plot bones (connections between parent and child)
    lines = [ax.plot([], [], [], 'b-', linewidth=2)[0] for _ in bones]

    # Label joints
    texts = []
    if joint_names is not None:
        texts = [ax.text(*positions[0, i], joint_names[i], fontsize=8) for i in range(num_joints)]

    # Set labels and title
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.legend()

    # Equal aspect ratio, fixed over the whole sequence
    flat = positions.reshape(-1, 3)
    max_range = (flat.max(axis=0) - flat.min(axis=0)).max() / 2.0
    mid = (flat.max(axis=0) + flat.min(axis=0)) * 0.5
    ax.set_xlim(mid[0] - max_range, mid[0] + max_range)
    ax.set_ylim(mid[1] - max_range, mid[1] + max_range)
    ax.set_zlim(mid[2] - max_range, mid[2] + max_range)

    def update(frame):
        pose = positions[frame]
        scatter._offsets3d = (pose[:, 0], pose[:, 1], pose[:, 2])
        for line, (parent, child) in zip(lines, bones):
            line.set_data_3d(*pose[[parent, child]].T)
        for i, text in enumerate(texts):
            text.set_position_3d(pose[i])
        ax.set_title(f'Skeleton Motion (frame {frame + 1}/{num_frames})')
        return [scatter, *lines, *texts]

    anim = FuncAnimation(fig, update, frames=num_frames, interval=1000.0 / fps)

    if save_path:
        anim.save(str(save_path), fps=fps, dpi=100)
        print(f"Motion visualization saved to: {save_path}")

    if show:
        plt.show()

    if close:
        plt.close(fig)

    return anim, fig, ax


def _ffmpeg_path():
    """ Point matplotlib's ffmpeg writer at imageio-ffmpeg's bundled binary when ffmpeg is not on PATH. """
    import shutil

    if shutil.which(plt.rcParams["animation.ffmpeg_path"]) is None:
        try:
            import imageio_ffmpeg
        except ImportError as error:
            raise RuntimeError("Writing .mp4 needs ffmpeg on PATH or `pip install imageio-ffmpeg`") from error
        plt.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()


def visualize_presentation(
    subjects,
    labels,
    fps=30.0,
    save_path=None,
    size=(1920, 1080),
    background="#f8f8f8",
    grid_color="#b4b4b4",
    colors=("#3d4a5c", "#d9822b"),
    label_color="#555555",
    grid_spacing=0.5,
    elevation=12.0,
):
    """
    Animate skeletons side by side for a presentation: no axes, ticks, panes, box, title or legend, only a grey
    ground grid reaching the horizon under a fixed camera, and a label beneath each subject.

    `subjects` is a list of (positions [T, J, 3] world joint positions in metres, Y up, joint 0 the root,
    parent indices); all share T. Each subject walks in place: its root's horizontal travel is removed and the grid
    scrolls under the first subject by that travel instead. The subjects are laid out left to right along the first
    subject's travel direction (its +X when it barely travels), seen from the side, and framed to fill a
    `size` (width, height) pixel frame. `save_path` may end in .mp4 (H.264, needs ffmpeg or imageio-ffmpeg) or .gif.

    Returns (anim, fig).
    """
    from matplotlib.animation import FFMpegWriter, PillowWriter
    from matplotlib.collections import LineCollection

    subjects = [
        (np.asarray(p.detach().cpu().numpy() if hasattr(p, "detach") else p, dtype=np.float64), list(parents))
        for p, parents in subjects
    ]
    num_frames = subjects[0][0].shape[0]
    first_root = subjects[0][0][:, 0, [0, 2]]
    travel = first_root[-1] - first_root[0]
    direction = travel / np.linalg.norm(travel) if np.linalg.norm(travel) > 0.3 else np.array([1.0, 0.0])
    right = np.array([direction[0], 0.0, direction[1]])

    ground = min(p[..., 1].min() for p, _ in subjects)
    height = max(p[..., 1].max() for p, _ in subjects) - ground
    separation = 0.9 * height
    placed = []
    for index, (positions, parents) in enumerate(subjects):
        positions = positions.copy()
        positions[..., [0, 2]] -= positions[:, :1, [0, 2]]  # Walk in place.
        positions += right * (index - (len(subjects) - 1) / 2) * separation
        placed.append((positions, parents))

    # A fixed camera beside the subjects, looking at them slightly from above; screen right is `right`.
    up = np.array([0.0, 1.0, 0.0])
    tilt = np.radians(elevation)
    level = np.cross(up, right)  # Horizontal viewing direction, so that cross(forward, up) = right.
    forward = np.cos(tilt) * level - np.sin(tilt) * up
    camera_up = np.cross(right, forward)
    target = np.array([0.0, ground + 0.5 * height, 0.0])
    camera = target - forward * 3.5 * max(height, separation * len(subjects) / 2)
    rotation = np.stack([right, camera_up, forward])

    def project(points):
        local = (points - camera) @ rotation.T
        return local[..., :2] / local[..., 2:3], local[..., 2]

    # Scale and centre so that every pose, plus room for the labels, fills the frame.
    width, frame_height = size
    screen = np.concatenate([project(p.reshape(-1, 3))[0] for p, _ in placed])
    low, high = screen.min(axis=0), screen.max(axis=0)
    label_room = 0.12 * (high[1] - low[1])
    low[1] -= label_room
    scale = min(0.86 * width / (high[0] - low[0]), 0.86 * frame_height / (high[1] - low[1]))
    centre = (low + high) / 2

    def to_pixels(xy):
        return (xy - centre) * scale + np.array([width, frame_height]) / 2

    fig = plt.figure(figsize=(width / 100, frame_height / 100), dpi=100, facecolor=background)
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_axis_off()
    ax.set_facecolor(background)
    ax.set_xlim(0, width)
    ax.set_ylim(0, frame_height)

    # Ground grid lines, cut into short pieces that fade with distance and are dropped behind the camera.
    reach = 40.0
    ticks = np.arange(-reach, reach + grid_spacing, grid_spacing)
    pieces = np.linspace(-reach, reach, 321)
    lines_u = np.stack(np.broadcast_arrays(ticks[:, None], pieces[None, :]), axis=-1)  # [L, P, 2] (along u, v)
    grid_rgb = np.array(plt.matplotlib.colors.to_rgb(grid_color))
    background_rgb = np.array(plt.matplotlib.colors.to_rgb(background))
    grid = LineCollection([], linewidths=1.0, zorder=1)
    ax.add_collection(grid)
    other = np.array([direction[1], 0.0, -direction[0]])  # The horizontal axis perpendicular to `right`.

    def grid_segments(frame):
        shift = first_root[frame] - first_root[0]
        shift = np.array([shift @ direction, shift @ other[[0, 2]]])
        shift = np.mod(shift, grid_spacing)
        segments = []
        for lines in (lines_u, lines_u[..., ::-1]):
            a = lines[..., 0] - shift[0]
            b = lines[..., 1] - shift[1]
            world = a[..., None] * right + b[..., None] * other
            world[..., 1] = ground
            xy, depth = project(world)
            xy = to_pixels(xy)
            starts, ends = xy[:, :-1], xy[:, 1:]
            near = np.minimum(depth[:, :-1], depth[:, 1:])
            segments.append((np.stack([starts, ends], axis=2).reshape(-1, 2, 2), near.reshape(-1),
                             np.linalg.norm(world[:, :-1] - camera, axis=-1).reshape(-1)))
        segments, near, distance = (np.concatenate(parts) for parts in zip(*segments))
        keep = near > 0.3
        fade = np.clip(1.0 - distance[keep] / (0.75 * reach), 0.0, 1.0) ** 1.5
        colours = fade[:, None] * grid_rgb + (1.0 - fade[:, None]) * background_rgb
        return segments[keep], colours

    bones = []
    joints = []
    for index, (positions, parents) in enumerate(placed):
        colour = colors[index % len(colors)]
        bones.append(ax.add_collection(LineCollection([], colors=colour, linewidths=0.0045 * frame_height,
                                                      capstyle="round", zorder=3)))
        joints.append(ax.scatter([], [], s=(0.009 * frame_height) ** 2, c=colour, zorder=4, linewidths=0))
        foot = to_pixels(project(np.array([positions[0, 0, 0], ground, positions[0, 0, 2]]))[0])
        ax.text(foot[0], foot[1] - 0.05 * frame_height, labels[index], ha="center", va="top", color=label_color,
                fontsize=0.03 * frame_height * 72 / 100, family="sans-serif", zorder=5)

    def update(frame):
        segments, colours = grid_segments(frame)
        grid.set_segments(segments)
        grid.set_color(colours)
        for (positions, parents), bone, joint in zip(placed, bones, joints):
            xy = to_pixels(project(positions[frame])[0])
            bone.set_segments([xy[[parent, child]] for child, parent in enumerate(parents) if parent >= 0])
            joint.set_offsets(xy)
        return [grid, *bones, *joints]

    anim = FuncAnimation(fig, update, frames=num_frames, interval=1000.0 / fps)

    if save_path:
        if str(save_path).endswith(".mp4"):
            _ffmpeg_path()
            writer = FFMpegWriter(fps=fps, codec="libx264", extra_args=[
                "-pix_fmt", "yuv420p", "-crf", "28", "-preset", "slow", "-movflags", "+faststart"])
        else:
            writer = PillowWriter(fps=fps)
        anim.save(str(save_path), writer=writer, dpi=100, savefig_kwargs={"facecolor": background})
        print(f"Motion visualization saved to: {save_path}")

    plt.close(fig)
    return anim, fig
