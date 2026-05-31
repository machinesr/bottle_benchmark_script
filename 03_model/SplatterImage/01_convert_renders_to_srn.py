"""
Convert bottle dataset renders to Splatter Image's SRN-style dataset layout.

INPUT layout (current):
    data/lrm/{source}/{model_id}/
        000.png ... 031.png
        cameras.json
        meta.json

OUTPUT layout (Splatter Image SRN dataset expects):
    data/srn_bottle/bottle_train/{model_id}/
        rgb/000000.png ... 000031.png
        pose/000000.txt ... 000031.txt
        intrinsics.txt
    data/srn_bottle/bottle_val/...
    data/srn_bottle/bottle_test/...

Key transforms applied:
    1. OpenGL camera-to-world  ->  OpenCV camera-to-world
       OpenGL: +X right, +Y up,   +Z toward camera (i.e., -Z forward)
       OpenCV: +X right, +Y down, +Z away from camera (i.e., +Z forward)
       Flip Y and Z of the rotation/translation:  M_opencv = M_opengl @ diag(1, -1, -1, 1)

    2. Split routing from metadata/08_splits.csv (columns: source, model_id, ..., split).

    3. Symlinks for PNGs (no duplication). Pose files are written fresh.

Run from project root after activating any env with numpy + pandas:
    python scripts/03_model/SplatterImage/01_convert_renders_to_srn.py
"""

import argparse
import csv
import json
import logging
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from tqdm import tqdm

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger("srn_convert")


OPENGL_TO_OPENCV = np.diag([1.0, -1.0, -1.0, 1.0]).astype(np.float32)


@dataclass
class ConvertResult:
    model_id: str
    split: str
    n_frames: int
    ok: bool
    reason: str = ""


def opengl_c2w_to_opencv_c2w(c2w_gl: np.ndarray) -> np.ndarray:
    """Convert a 4x4 OpenGL camera-to-world matrix to OpenCV convention.

    OpenGL camera axes:  +X right, +Y up,   +Z toward camera (-Z is forward)
    OpenCV camera axes:  +X right, +Y down, +Z away from camera (+Z is forward)

    The transform is right-multiplication by diag(1, -1, -1, 1), which flips
    the Y and Z basis vectors of the camera. World position (last column) is
    unchanged because the camera origin is the same point in space.
    """
    assert c2w_gl.shape == (4, 4), f"expected 4x4, got {c2w_gl.shape}"
    return (c2w_gl @ OPENGL_TO_OPENCV).astype(np.float32)


def write_srn_intrinsics(out_path: Path, fov_x_deg: float, image_size: int) -> None:
    """Write SRN-format intrinsics.txt.

    Splatter Image's readCamerasFromTxt() hardcodes FOV from config, so the
    numeric content here is not actually consumed for camera math. But the
    file must exist for the dataset class's glob() to pick the object up.

    Standard SRN format (4 lines):
        f cx cy 0
        0 0 0
        1
        H W
    """
    fov_x_rad = np.deg2rad(fov_x_deg)
    focal = (image_size / 2.0) / np.tan(fov_x_rad / 2.0)
    cx = image_size / 2.0
    cy = image_size / 2.0
    with open(out_path, "w") as f:
        f.write(f"{focal:.6f} {cx:.6f} {cy:.6f} 0.\n")
        f.write("0. 0. 0.\n")
        f.write("1.\n")
        f.write(f"{image_size} {image_size}\n")


def convert_one_object(
    src_dir: Path,
    dst_dir: Path,
    link_pngs: bool,
    fov_x_deg_fallback: float,
) -> tuple[int, str]:
    """Convert one object's renders. Returns (n_frames_ok, reason_if_zero)."""
    cam_json = src_dir / "cameras.json"
    if not cam_json.is_file():
        return 0, f"missing cameras.json at {cam_json}"

    with open(cam_json) as f:
        cam = json.load(f)

    frames = cam.get("frames")
    if not frames:
        return 0, "cameras.json has no frames"

    fov_x_rad = cam.get("camera_angle_x")
    if fov_x_rad is None:
        fov_x_deg = fov_x_deg_fallback
    else:
        fov_x_deg = float(np.rad2deg(fov_x_rad))
    img_size = int(cam.get("size", 512))

    rgb_dir = dst_dir / "rgb"
    pose_dir = dst_dir / "pose"
    rgb_dir.mkdir(parents=True, exist_ok=True)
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
                log.warning(f"[{src_dir.name}] missing PNG {src_png}; skipping frame {idx}")
                continue

        dst_png = rgb_dir / f"{idx:06d}.png"
        if dst_png.exists() or dst_png.is_symlink():
            dst_png.unlink()
        if link_pngs:
            os.symlink(src_png.resolve(), dst_png)
        else:
            import shutil

            shutil.copy2(src_png, dst_png)

        c2w_gl = np.asarray(frame["transform_matrix"], dtype=np.float32)
        if c2w_gl.shape == (3, 4):
            c2w_gl = np.vstack([c2w_gl, np.array([[0, 0, 0, 1]], dtype=np.float32)])
        if c2w_gl.shape != (4, 4):
            log.warning(f"[{src_dir.name}] bad pose shape {c2w_gl.shape} frame {idx}; skipping")
            continue

        c2w_cv = opengl_c2w_to_opencv_c2w(c2w_gl)

        pose_flat = c2w_cv.reshape(-1)
        pose_path = pose_dir / f"{idx:06d}.txt"
        with open(pose_path, "w") as f:
            f.write(" ".join(f"{v:.7f}" for v in pose_flat) + "\n")

        n_ok += 1

    if n_ok == 0:
        return 0, "no frames converted"

    write_srn_intrinsics(dst_dir / "intrinsics.txt", fov_x_deg, img_size)
    return n_ok, ""


def already_converted(dst_dir: Path, n_expected: int) -> bool:
    """Resume check: skip if intrinsics + n_expected poses exist."""
    if not (dst_dir / "intrinsics.txt").is_file():
        return False
    pose_dir = dst_dir / "pose"
    if not pose_dir.is_dir():
        return False
    return sum(1 for _ in pose_dir.glob("*.txt")) >= n_expected


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src_root", default="data/lrm", help="Root of input renders ({source}/{model_id}/).")
    ap.add_argument("--dst_root", default="data/srn_bottle", help="Root for SRN-format output.")
    ap.add_argument(
        "--splits_csv", default="metadata/08_splits.csv", help="Splits CSV; columns: source, model_id, ..., split."
    )
    ap.add_argument("--category", default="bottle", help="Used to name srn_{category}/{category}_{split}/.")
    ap.add_argument("--copy", action="store_true", help="Copy PNGs instead of symlinking (default: symlink).")
    ap.add_argument("--limit", type=int, default=None, help="Convert only first N objects (for testing).")
    ap.add_argument("--expected_views", type=int, default=32, help="Expected views per object; used for resume check.")
    ap.add_argument(
        "--fov_x_deg_fallback", type=float, default=40.0, help="Fallback FOV if cameras.json missing camera_angle_x."
    )
    args = ap.parse_args()

    src_root = Path(args.src_root)
    dst_root = Path(args.dst_root)
    splits_csv = Path(args.splits_csv)

    if not src_root.is_dir():
        log.error(f"src_root not found: {src_root.resolve()}")
        sys.exit(1)
    if not splits_csv.is_file():
        log.error(f"splits_csv not found: {splits_csv.resolve()}")
        sys.exit(1)

    rows: list[dict] = []
    with open(splits_csv, newline="") as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows.append(r)
    log.info(f"Loaded {len(rows)} rows from {splits_csv}")

    if args.limit is not None:
        rows = rows[: args.limit]
        log.info(f"--limit {args.limit}: processing first {len(rows)} only")

    split_dirs = {}
    for split_name in {r["split"] for r in rows}:
        d = dst_root / f"srn_{args.category}" / f"{args.category}_{split_name}"
        d.mkdir(parents=True, exist_ok=True)
        split_dirs[split_name] = d
        log.info(f"  {split_name:5s} -> {d}")

    results: list[ConvertResult] = []
    n_skipped = 0
    n_ok = 0
    n_fail = 0
    n_frames_total = 0

    for r in tqdm(rows, desc="convert"):
        source = r["source"]
        mid = r["model_id"]
        split = r["split"]

        src_dir = src_root / source / mid
        dst_dir = split_dirs[split] / mid

        if not src_dir.is_dir():
            results.append(ConvertResult(mid, split, 0, False, "src_dir missing"))
            n_fail += 1
            continue

        if already_converted(dst_dir, args.expected_views):
            results.append(ConvertResult(mid, split, args.expected_views, True, "skipped (exists)"))
            n_skipped += 1
            continue

        n_frames, reason = convert_one_object(
            src_dir,
            dst_dir,
            link_pngs=not args.copy,
            fov_x_deg_fallback=args.fov_x_deg_fallback,
        )
        if n_frames > 0:
            results.append(ConvertResult(mid, split, n_frames, True))
            n_ok += 1
            n_frames_total += n_frames
        else:
            results.append(ConvertResult(mid, split, 0, False, reason))
            n_fail += 1
            log.warning(f"FAIL {mid}: {reason}")

    log.info(f"Done. ok={n_ok} skipped={n_skipped} fail={n_fail} new_frames={n_frames_total}")

    per_split = {}
    for res in results:
        per_split.setdefault(res.split, [0, 0])
        if res.ok:
            per_split[res.split][0] += 1
        else:
            per_split[res.split][1] += 1
    for sp, (ok, fail) in sorted(per_split.items()):
        log.info(f"  {sp:5s}: ok={ok} fail={fail}")


if __name__ == "__main__":
    main()
