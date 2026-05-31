"""
Convert bottle dataset renders from NeRF-style (cameras.json + flat PNGs)
to OpenLRM-style layout (rgba/*.png + pose/*.npy + intrinsics.npy).

INPUT  layout (current):
    data/lrm/{source}/{mid}/
        000.png ... 031.png
        cameras.json
        meta.json

OUTPUT layout (OpenLRM expects):
    data/lrm_openlrm/{source}/{mid}/
        rgba/000.png ... 031.png
        pose/000.npy ... 031.npy
        intrinsics.npy

Pose convention check:
    - OpenLRM blender_script.py decomposes camera.matrix_world directly.
    - matrix_world IS OpenGL camera-to-world.
    - cameras.json stores frames[].transform_matrix which IS the same matrix_world.
    -> No conversion math needed. Just drop bottom row to get 3x4.

Run from project root after activating the bottle-data env (or any env with numpy).
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np
from tqdm import tqdm


def build_intrinsics_openlrm(fov_x_rad: float, image_size: int) -> np.ndarray:
    """
    OpenLRM ObjaverseDataset expects intrinsics shape (3, 2):
        [[fx,    fy   ],
         [cx,    cy   ],
         [width, height]]
    Square image with horizontal FOV. fx = fy because square pixels.
    """
    fx = (image_size / 2.0) / np.tan(fov_x_rad / 2.0)
    fy = fx
    cx = image_size / 2.0
    cy = image_size / 2.0
    intrinsics = np.array(
        [[fx, fy], [cx, cy], [image_size, image_size]],
        dtype=np.float32,
    )
    return intrinsics


def convert_one_object(src_dir: Path, dst_dir: Path, link_pngs: bool) -> int:
    """Convert one object's renders. Returns number of frames converted, or 0 on failure."""
    cam_json = src_dir / "cameras.json"
    if not cam_json.is_file():
        return 0

    with open(cam_json) as f:
        cam = json.load(f)

    frames = cam["frames"]
    fov_x = cam["camera_angle_x"]
    img_size = int(cam.get("size", 512))

    rgba_dir = dst_dir / "rgba"
    pose_dir = dst_dir / "pose"
    rgba_dir.mkdir(parents=True, exist_ok=True)
    pose_dir.mkdir(parents=True, exist_ok=True)

    n_ok = 0
    for idx, frame in enumerate(frames):
        src_png_name = None
        if "file_path" in frame:
            cand = frame["file_path"]
            if not cand.endswith(".png"):
                cand = cand + ".png"
            src_png_name = Path(cand).name
        else:
            src_png_name = f"{idx:03d}.png"
        src_png = src_dir / src_png_name
        if not src_png.is_file():
            alt = src_dir / f"{idx:03d}.png"
            if alt.is_file():
                src_png = alt
            else:
                print(f"[skip frame] missing PNG {src_png}")
                continue

        dst_png = rgba_dir / f"{idx:03d}.png"
        if dst_png.exists() or dst_png.is_symlink():
            dst_png.unlink()
        if link_pngs:
            os.symlink(src_png.resolve(), dst_png)
        else:
            import shutil

            shutil.copy2(src_png, dst_png)

        c2w = np.asarray(frame["transform_matrix"], dtype=np.float32)
        if c2w.shape == (4, 4):
            c2w_3x4 = c2w[:3, :]
        elif c2w.shape == (3, 4):
            c2w_3x4 = c2w
        else:
            print(f"[skip frame] bad pose shape {c2w.shape} in {cam_json}")
            continue
        np.save(pose_dir / f"{idx:03d}.npy", c2w_3x4)

        n_ok += 1

    intrinsics = build_intrinsics_openlrm(fov_x, img_size)
    np.save(dst_dir / "intrinsics.npy", intrinsics)

    return n_ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src_root", default="data/lrm", help="Root of NeRF-style renders (per-object dirs).")
    ap.add_argument("--dst_root", default="data/lrm_openlrm", help="Root of OpenLRM-style output.")
    ap.add_argument("--copy", action="store_true", help="Copy PNGs instead of symlinking (default: symlink).")
    args = ap.parse_args()

    src_root = Path(args.src_root)
    dst_root = Path(args.dst_root)
    dst_root.mkdir(parents=True, exist_ok=True)

    object_dirs = []
    for source_dir in sorted(src_root.iterdir()):
        if not source_dir.is_dir():
            continue
        for mid_dir in sorted(source_dir.iterdir()):
            if mid_dir.is_dir() and (mid_dir / "cameras.json").is_file():
                object_dirs.append((source_dir.name, mid_dir.name, mid_dir))

    print(f"Found {len(object_dirs)} objects to convert")

    n_total_frames = 0
    n_ok_objects = 0
    for source, mid, src_dir in tqdm(object_dirs, desc="convert"):
        dst_dir = dst_root / source / mid

        if (dst_dir / "intrinsics.npy").is_file() and (dst_dir / "pose").is_dir():
            existing = sum(1 for _ in (dst_dir / "pose").glob("*.npy"))
            if existing >= 32:
                n_ok_objects += 1
                continue
        n = convert_one_object(src_dir, dst_dir, link_pngs=not args.copy)
        if n > 0:
            n_ok_objects += 1
            n_total_frames += n

    print(f"Done. Converted {n_ok_objects} objects, {n_total_frames} frames (+ skipped pre-existing).")


if __name__ == "__main__":
    main()
