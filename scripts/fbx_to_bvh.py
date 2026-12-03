"""
Convert the Mixamo FBX clips from collect_mixamo.py into the BVHs MixamoAdapter reads.

    python scripts/fbx_to_bvh.py --input datasets/mixamo/raw --blender ~/blender-4.2/blender
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def blender_main(jobs_path: Path) -> None:
    """Runs inside Blender: convert every (fbx, bvh) pair in jobs_path, write results next to it."""
    import bpy
    from mathutils import Vector

    jobs = json.loads(jobs_path.read_text())
    results = {"blender": bpy.app.version_string, "converted": [], "failed": []}
    for job in jobs:
        source, target = Path(job["fbx"]), Path(job["bvh"])
        try:
            bpy.ops.wm.read_factory_settings(use_empty=True)
            bpy.ops.import_scene.fbx(filepath=str(source))
            armatures = [obj for obj in bpy.context.scene.objects if obj.type == "ARMATURE"]
            if len(armatures) != 1:
                raise ValueError(f"expected one armature, found {len(armatures)}")
            armature = armatures[0]
            action = armature.animation_data.action if armature.animation_data else None
            if action is None:
                raise ValueError("no animation on the armature")

            # The BVH exporter writes the armature's own space and ignores the object transform, which
            # holds the importer's unit and axis conversion. Mixamo's armature space is Y-up FBX space.
            world = armature.matrix_world
            up = (world.inverted().to_3x3() @ Vector((0.0, 0.0, 1.0))).normalized()
            if up.y < 0.99:
                raise ValueError(f"armature space is not Y-up (world up is {tuple(round(v, 3) for v in up)})")
            scale = world.to_scale()
            if max(scale) - min(scale) > 1e-6 * max(scale):
                raise ValueError(f"non-uniform armature scale {tuple(scale)}")
            to_centimeters = scale[0] * 100.0  # armature units -> Blender meters -> centimeters

            start, end = (int(round(frame)) for frame in action.frame_range)
            scene = bpy.context.scene
            fps = scene.render.fps / scene.render.fps_base
            bpy.context.view_layer.objects.active = armature
            armature.select_set(True)
            target.parent.mkdir(parents=True, exist_ok=True)
            bpy.ops.export_anim.bvh(
                filepath=str(target),
                frame_start=start,
                frame_end=end,
                global_scale=to_centimeters,
                root_transform_only=True,
            )
            results["converted"].append({
                "fbx": str(source), "bvh": str(target), "frames": end - start + 1, "fps": fps,
            })
            print(f"converted {source.name}: {end - start + 1} frames at {fps:g} fps", flush=True)
        except Exception as error:  # one bad file should not stop the batch
            target.unlink(missing_ok=True)  # a partial BVH would count as converted on the next run
            results["failed"].append({"fbx": str(source), "error": str(error)})
            print(f"FAILED {source}: {error}", flush=True)
    jobs_path.with_suffix(".results.json").write_text(json.dumps(results, indent=2) + "\n")


def main() -> None:
    import argparse
    import os
    import shutil
    import subprocess
    import tempfile

    from motion_retargeting.config.paths import PATHS

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, required=True,
                        help="collect_mixamo.py's raw/ directory")
    parser.add_argument("--output", type=Path, default=PATHS.raw_data / "mixamo",
                        help="MixamoAdapter's raw directory")
    parser.add_argument("--blender", default=os.environ.get("BLENDER", "blender"),
                        help="Blender executable (default: $BLENDER, else blender on PATH)")
    parser.add_argument("--overwrite", action="store_true", help="convert clips whose BVH already exists")
    args = parser.parse_args()

    source_root, target_root = args.input.resolve(), args.output.resolve()
    if not source_root.is_dir():
        parser.error(f"no FBX directory at {source_root}; run collect_mixamo.py first")
    blender = shutil.which(args.blender)
    if blender is None:
        parser.error(f"Blender not found ({args.blender}); install it, or pass --blender or set $BLENDER")

    fbxs = sorted(path for path in source_root.rglob("*") if path.suffix.lower() == ".fbx")
    clips = [path for path in fbxs if path.stem.lower() != "rest" and path.stat().st_size > 0]
    jobs = []
    for fbx in clips:
        bvh = target_root / fbx.relative_to(source_root).with_suffix(".bvh")
        if args.overwrite or not bvh.exists():
            jobs.append({"fbx": str(fbx), "bvh": str(bvh)})
    print(f"{len(fbxs)} FBX files, {len(fbxs) - len(clips)} rest poses or empty, "
          f"{len(clips) - len(jobs)} already converted, {len(jobs)} to convert")
    if not jobs:
        return

    with tempfile.TemporaryDirectory() as scratch:
        jobs_path = Path(scratch) / "jobs.json"
        jobs_path.write_text(json.dumps(jobs))
        subprocess.run(
            [blender, "--background", "--factory-startup", "--python-exit-code", "1",
             "--python", str(Path(__file__).resolve()), "--", str(jobs_path)],
            check=True,
        )
        results = json.loads(jobs_path.with_suffix(".results.json").read_text())

    for entry in results["converted"] + results["failed"]:
        for key in ("fbx", "bvh"):
            if key in entry:
                entry[key] = str(Path(entry[key]).relative_to(source_root if key == "fbx" else target_root))
    # Keep earlier runs' records: a clip converted now replaces its old entry or failure.
    manifest = target_root / "conversion.json"
    previous = json.loads(manifest.read_text()) if manifest.exists() else {"converted": [], "failed": []}
    attempted = {entry["fbx"] for entry in results["converted"] + results["failed"]}
    converted = [entry for entry in previous["converted"] if entry["fbx"] not in attempted] + results["converted"]
    failed = [entry for entry in previous["failed"] if entry["fbx"] not in attempted] + results["failed"]
    target_root.mkdir(parents=True, exist_ok=True)
    manifest.write_text(json.dumps({
        "source": str(source_root), "blender": results["blender"],
        "converted": sorted(converted, key=lambda entry: entry["fbx"]),
        "failed": sorted(failed, key=lambda entry: entry["fbx"]),
    }, indent=2) + "\n")
    print(f"{len(results['converted'])} converted, {len(results['failed'])} failed; "
          f"see {manifest}")
    if results["failed"]:
        sys.exit(1)


if __name__ == "__main__":
    # main() launches Blender on this file with "-- <jobs.json>"; bpy alone is no sign of that, since it is also
    # importable as a pip package outside Blender.
    if "--" in sys.argv:
        blender_main(Path(sys.argv[sys.argv.index("--") + 1]))
    else:
        main()
