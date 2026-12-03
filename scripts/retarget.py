"""
Retarget one motion clip onto another clip's skeleton with a trained checkpoint.

    python scripts/retarget.py --checkpoint logs/<run>/checkpoints/epoch_20.pt \
        --source data/raw/cmu/all_asfamc/subjects/07/07_01.amc \
        --target data/raw/bandai/dataset-1_walk_normal_001.bvh
"""

from __future__ import annotations

import argparse
import tempfile
import warnings
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import torch
import yaml

from motion_retargeting.config.paths import PATHS
from motion_retargeting.data.adapters.factory import ADAPTERS, build_adapter
from motion_retargeting.data.representations.motion import MotionData
from motion_retargeting.data.visualization.visualize import visualize_motion, visualize_presentation
from motion_retargeting.kinematics.rotations import quat_to_matrix
from motion_retargeting.method.model import Retargeter
from motion_retargeting.method.motion import Motion
from motion_retargeting.method.skeleton import Skeleton, skeleton_features
from motion_retargeting.training.dataset import resample


class Clip:
    """ One raw file, read by its source's adapter. """

    def __init__(self, path: str):
        self.path = resolve(path)
        self.source = self.path.relative_to(PATHS.raw_data.resolve()).parts[0].lower()
        if self.source not in ADAPTERS:
            raise SystemExit(f"{self.path}: no adapter for '{self.source}' (available: {sorted(ADAPTERS)})")

        adapter = build_adapter(self.source)
        self.motion = read_clip(adapter, self.path)
        topology = adapter._topology
        self.parents: List[int] = topology.parents.tolist()
        self.joint_names: List[str] = list(topology.joint_names or adapter.joint_names or [])
        self.end_effectors = {tag: self.joint_names.index(name) for tag, name in adapter.end_effectors.items()}

    def skeleton(self, device: torch.device) -> Skeleton:
        """ A batch of one: this clip's skeleton. """
        features = skeleton_features(self.parents, self.motion.offsets, self.end_effectors)
        return Skeleton.from_batch({key: value[None].to(device) for key, value in features.items()})


def resolve(path: str) -> Path:
    """ A raw file, given from the working directory, the repository, or data/raw. """
    for candidate in (Path(path), PATHS.project_root / path, PATHS.raw_data / path):
        if candidate.is_file():
            candidate = candidate.resolve()
            if not candidate.is_relative_to(PATHS.raw_data.resolve()):
                raise SystemExit(f"{path}: not under {PATHS.raw_data}")
            return candidate
    raise SystemExit(f"{path}: no such file (looked in ., {PATHS.project_root} and {PATHS.raw_data})")


def read_clip(adapter, path: Path) -> MotionData:
    """
    One clip through the adapter's own extraction. Adapters that read a file at a time do so directly; the others
    extract a directory, so they get one holding only the clip and its directory's files of other kinds (a CMU
    subject's .asf).
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if hasattr(adapter, "_read_clip"):
            return adapter._read_clip(path)
        with tempfile.TemporaryDirectory() as tmp:
            for file in path.parent.iterdir():
                if file == path or (file.is_file() and file.suffix != path.suffix):
                    (Path(tmp) / file.name).symlink_to(file)
            adapter.raw_dir = Path(tmp)
            motions = adapter._extract()
    if not motions:
        raise SystemExit(f"{path}: the {adapter.dataset_name} adapter read no motion")
    return motions[0]


def source_motion(clip: Clip, fps: Optional[float], start: int, frames: Optional[int]) -> Tuple[Motion, float]:
    """ The clip as the networks see it in training: resampled, cut, its root as a per-frame displacement. """
    rotations = resample(clip.motion.joint_rotations, clip.motion.fps, fps)
    root_position = resample(clip.motion.root_position, clip.motion.fps, fps)
    end = None if frames is None else start + frames
    rotations, root_position = rotations[start:end], root_position[start:end]
    if rotations.shape[0] < 2:
        raise SystemExit(f"{clip.path}: {rotations.shape[0]} frames after --start/--frames")
    root_velocity = torch.zeros_like(root_position)
    root_velocity[1:] = root_position[1:] - root_position[:-1]
    return Motion(quat_to_matrix(rotations)[None], root_velocity[None]), fps or clip.motion.fps


def matrix_to_quat(R: torch.Tensor) -> torch.Tensor:
    """ [..., 3, 3] -> [..., 4] (w, x, y, z), w >= 0. """
    m = R.reshape(-1, 3, 3)
    w = 0.5 * torch.sqrt((1 + m[:, 0, 0] + m[:, 1, 1] + m[:, 2, 2]).clamp(min=0))
    x = 0.5 * torch.sqrt((1 + m[:, 0, 0] - m[:, 1, 1] - m[:, 2, 2]).clamp(min=0))
    y = 0.5 * torch.sqrt((1 - m[:, 0, 0] + m[:, 1, 1] - m[:, 2, 2]).clamp(min=0))
    z = 0.5 * torch.sqrt((1 - m[:, 0, 0] - m[:, 1, 1] + m[:, 2, 2]).clamp(min=0))
    x = torch.copysign(x, m[:, 2, 1] - m[:, 1, 2])
    y = torch.copysign(y, m[:, 0, 2] - m[:, 2, 0])
    z = torch.copysign(z, m[:, 1, 0] - m[:, 0, 1])
    q = torch.stack([w, x, y, z], dim=-1)
    return (q / q.norm(dim=-1, keepdim=True)).reshape(*R.shape[:-2], 4)


def export(motion: Motion, skeleton: Skeleton, clip: Clip, fps: float, path: Path) -> np.ndarray:
    """ Saves one motion as plain arrays; returns its grounded world positions [T, J, 3]. """
    positions = motion.positions(skeleton)[0]
    root_position = motion.root_position()[0]
    lift = -positions[..., 1].min()
    positions[..., 1] += lift
    root_position[..., 1] += lift
    np.savez(
        path,
        positions=positions.cpu().numpy(),
        rotations=matrix_to_quat(motion.local_rot[0]).cpu().numpy(),
        root_position=root_position.cpu().numpy(),
        parents=np.asarray(skeleton.parents),
        offsets=skeleton.offsets[0].cpu().numpy(),
        joint_names=np.asarray(clip.joint_names, dtype=str),
        fps=np.float64(fps),
    )
    return positions.cpu().numpy()


def visualize(
    original: Tuple[np.ndarray, List[int]],
    retargeted: Tuple[np.ndarray, List[int]],
    fps: float,
    folder: Path,
    presentation: bool,
    format: str,
) -> None:
    if presentation:
        visualize_presentation([original, retargeted], ["original", "retargeted"], fps=fps,
                               save_path=folder / f"presentation.{format}")
        return

    # One plot of both skeletons, the target to the source's right (+Z). The plot's axes are drawn as given, with
    # its third axis vertical, so the world (X, Y, Z) is turned to (X, -Z, Y), a rotation: Y up, nothing mirrored.
    (a, parents_a), (b, parents_b) = original, retargeted
    side = 0.75 * max(np.ptp(a[0, :, 1]), np.ptp(b[0, :, 1]))
    both = np.concatenate([a, b + np.array([0.0, 0.0, side])], axis=1)
    parents = list(parents_a) + [p + len(parents_a) if p >= 0 else -1 for p in parents_b]
    visualize_motion(both[..., [0, 2, 1]] * np.array([1.0, -1.0, 1.0]), parents, fps=fps,
                     save_path=folder / "side_by_side.gif")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True, help="a checkpoint of scripts/train.py")
    parser.add_argument("--source", required=True, help="the raw clip to retarget, under data/raw/<source>/")
    parser.add_argument("--target", required=True, help="a raw clip whose skeleton to retarget onto")
    parser.add_argument("--config", default="configs/retarget.yaml", help="the config the checkpoint was trained with")
    parser.add_argument("--output-dir", default="outputs/retarget")
    parser.add_argument("--start", type=int, default=0, help="first frame, at the config's target_fps")
    parser.add_argument("--frames", type=int, default=None, help="number of frames (default: to the end)")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--presentation", action="store_true",
                        help="render a 1920x1080 presentation video instead of the 3D plot")
    parser.add_argument("--format", choices=["mp4", "gif"], default="mp4", help="of the presentation video")
    parser.add_argument("--no-visualize", action="store_true")
    args = parser.parse_args()

    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)
    fps = (cfg["dataset"].get("params") or {}).get("target_fps", 30.0)
    device = torch.device(args.device)

    generator = Retargeter(**cfg["method"].get("model", {})).to(device).eval()
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
    generator.load_state_dict(checkpoint["method"]["generator"])

    source, target = Clip(args.source), Clip(args.target)
    motion, fps = source_motion(source, fps, args.start, args.frames)
    motion = Motion(motion.local_rot.to(device), motion.root_vel.to(device))
    skel_src, skel_tgt = source.skeleton(device), target.skeleton(device)

    with torch.no_grad():
        output = generator(motion, skel_src, skel_tgt)
        # Fed back to its own skeleton, the source must come out unchanged; a sanity check on the checkpoint.
        own = generator(motion, skel_src, skel_src).motion
        mine, real = own.positions(skel_src), motion.positions(skel_src)
        pose_error = ((mine - mine[:, :, :1]) - (real - real[:, :, :1])).norm(dim=-1).mean().item()
        drift = (own.root_position()[0, -1] - motion.root_position()[0, -1]).norm().item()

    folder = Path(args.output_dir) / f"{source.path.stem}_to_{target.path.stem}"
    folder.mkdir(parents=True, exist_ok=True)
    original = export(motion, skel_src, source, fps, folder / "original.npz")
    retargeted = export(output.motion, skel_tgt, target, fps, folder / "retargeted.npz")

    print(f"Source:  {source.source} {source.path.name}, {len(source.parents)} joints, "
          f"{skel_src.height.item():.2f} m, {motion.local_rot.shape[1]} frames at {fps:g} fps")
    print(f"Target:  {target.source} {target.path.name}, {len(target.parents)} joints, {skel_tgt.height.item():.2f} m")
    print(f"Self-reconstruction of the source: {100 * pose_error:.1f} cm mean root-relative joint error, "
          f"root {100 * drift:.0f} cm off by the last frame")
    print(f"Saved:   {folder}/original.npz, retargeted.npz")

    if not args.no_visualize:
        visualize((original, skel_src.parents), (retargeted, skel_tgt.parents), fps, folder, args.presentation,
                  args.format)


if __name__ == "__main__":
    main()
