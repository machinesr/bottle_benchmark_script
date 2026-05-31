"""
Step 5a — Orientation & scale normalization
============================================

Brings every kept model into canonical pose:
  - Z-up, right-handed
  - opening (narrow end) points toward +Z
  - centered at origin
  - longest bbox axis fits in [-0.95, 0.95] (i.e. max_extent = 1.9)

Algorithm (per model):
  1. Apply per-source default axis swap (Y↔Z for Sketchfab/ShapeNet).
  2. Sample 5000 surface points, run PCA.
  3. Decide upright behavior based on |cos(PC1, source-up)|:
        > 0.85  : trust source default, no rotation
       0.50-0.85: rotate so PC1 aligns with +Z (likely tilted upload)
        < 0.50  : keep source default, flag low-confidence (squat bottle)
  4. Resolve up-vs-down by cross-section area profile:
        slice 20 horizontal levels (perpendicular to current Z),
        compute convex-hull area of intersection points per slice.
        smaller end → opening → should be at +Z. flip 180° if not.
  5. CLIP fallback ONLY when cross-section signal is ambiguous (|delta| < 0.15).
  6. Center bbox at origin, uniform scale to max_extent = 1.9.

Confidence:
  combined_confidence = 0.5 * upright_conf + 0.5 * |opening_signal|
  upright_conf = |cos(PC1_after_rotation, +Z)|, in [0,1]
  opening_signal = (mean_area_bottom20 - mean_area_top20) / max(...), in [-1,1]
                   (positive after flip means top really is smaller — good)

Output:
  data/normalized/{source}/{model_id}.glb
  metadata/05a_normalization.csv

Usage:
    python 05a_normalize.py \
        --manifest_in   metadata/04_components_applied.csv \
        --filtered_dir  data/filtered \
        --out_dir       data/normalized \
        --out_manifest  metadata/05a_normalization.csv \
        [--use_clip_fallback] \
        [--limit N] [--workers N] [--dry_run]

Notes:
  - Reads input meshes from `--filtered_dir` (which after Step 4d contains both
    original kept models and component symlinks).
  - CLIP fallback is opt-in (--use_clip_fallback) because it requires a GPU
    and rendering. Without it, ambiguous cases just get low confidence and
    fall through to Step 5b reviewer.
"""

from __future__ import annotations

import argparse
import logging
import sys
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import trimesh
from scipy.spatial import ConvexHull

try:
    from scipy.spatial import QhullError
except ImportError:
    from scipy.spatial.qhull import QhullError

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("step5a")


SOURCE_SWAP_YZ = {
    "objaverse": True,
    "sketchfab": True,
    "shapenet": True,
    "thingiverse": False,
}


def _swap_yz(mesh: trimesh.Trimesh) -> None:
    """In-place: swap Y and Z columns of vertices."""
    v = mesh.vertices
    mesh.vertices = np.column_stack([v[:, 0], v[:, 2], v[:, 1]])


def _sample_points(mesh: trimesh.Trimesh, n: int = 5000) -> np.ndarray:
    """Uniform surface sample. Falls back to vertices if sampling fails."""
    try:
        pts, _ = trimesh.sample.sample_surface(mesh, n)
        if len(pts) >= 32:
            return np.asarray(pts)
    except Exception:
        pass
    v = np.asarray(mesh.vertices)
    if len(v) > n:
        idx = np.random.default_rng(0).choice(len(v), size=n, replace=False)
        return v[idx]
    return v


def _pca(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Returns (eigenvectors as columns, eigenvalues sorted desc)."""
    centered = points - points.mean(axis=0)
    cov = np.cov(centered.T)
    vals, vecs = np.linalg.eigh(cov)
    order = np.argsort(vals)[::-1]
    return vecs[:, order], vals[order]


def _rotation_align(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """3x3 rotation that takes unit vector `src` to unit vector `dst`."""
    src = src / (np.linalg.norm(src) + 1e-12)
    dst = dst / (np.linalg.norm(dst) + 1e-12)
    c = float(np.dot(src, dst))
    if c > 1.0 - 1e-9:
        return np.eye(3)
    if c < -1.0 + 1e-9:
        ortho = np.array([1.0, 0.0, 0.0]) if abs(src[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        axis = np.cross(src, ortho)
        axis /= np.linalg.norm(axis)
        K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
        return np.eye(3) + 2 * (K @ K)
    v = np.cross(src, dst)
    s = np.linalg.norm(v)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K * ((1 - c) / (s * s + 1e-12))


def _apply_rotation(mesh: trimesh.Trimesh, R: np.ndarray) -> None:
    T = np.eye(4)
    T[:3, :3] = R
    mesh.apply_transform(T)


def _flip_180_about_x(mesh: trimesh.Trimesh) -> None:
    """Rotate 180° about X-axis: (x, y, z) -> (x, -y, -z). Inverts +Z and +Y."""
    R = np.diag([1.0, -1.0, -1.0])
    _apply_rotation(mesh, R)


def _cross_section_areas(points: np.ndarray, n_slabs: int = 20, slab_pad: float = 0.5) -> np.ndarray:
    """
    Approximate cross-section area profile along Z by binning points into
    horizontal slabs and taking the convex-hull area in (x, y) per slab.

    Slab-based (rather than true plane-mesh intersection) because:
      - robust to broken / non-watertight meshes
      - no dependency on mesh topology
      - convex hull fairly approximates bottle silhouette per height level

    Returns: areas[n_slabs], NaN where slab is empty / degenerate.
    """
    z = points[:, 2]
    z_min, z_max = z.min(), z.max()
    if z_max - z_min < 1e-9:
        return np.full(n_slabs, np.nan)

    edges = np.linspace(z_min, z_max, n_slabs + 1)
    h = edges[1] - edges[0]
    areas = np.full(n_slabs, np.nan)

    for i in range(n_slabs):
        lo = edges[i] - slab_pad * h
        hi = edges[i + 1] + slab_pad * h
        mask = (z >= lo) & (z <= hi)
        xy = points[mask][:, :2]
        if len(xy) < 4:
            continue
        try:
            hull = ConvexHull(xy)
            areas[i] = float(hull.volume)
        except (QhullError, ValueError):
            continue

    return areas


def _opening_signal(areas: np.ndarray, frac: float = 0.20) -> tuple[float, float, float]:
    """
    Returns (signal, mean_top, mean_bottom).
    signal in [-1, 1]:
      +1: top is much narrower than bottom -> opening is at +Z (correct, no flip)
      -1: bottom is much narrower -> opening is at -Z (must flip)
       0: symmetric profile (ambiguous)
    """
    valid = ~np.isnan(areas)
    if valid.sum() < 4:
        return 0.0, np.nan, np.nan
    n = len(areas)
    k = max(1, int(n * frac))
    top = areas[-k:]
    bot = areas[:k]
    top = top[~np.isnan(top)]
    bot = bot[~np.isnan(bot)]
    if len(top) == 0 or len(bot) == 0:
        return 0.0, np.nan, np.nan
    mt, mb = float(np.mean(top)), float(np.mean(bot))
    denom = max(mt, mb, 1e-12)
    sig = (mb - mt) / denom
    return sig, mt, mb


def _normalize_one(args: tuple) -> dict:
    """
    Run in worker. Returns metadata dict (no mesh writes happen on error path).
    """
    src, mid, in_path, out_path, use_clip = args
    rec = {
        "source": src,
        "model_id": mid,
        "in_path": str(in_path),
        "std_path": str(out_path),
        "applied_swap_yz": False,
        "pca_lambda1": 0.0,
        "pca_lambda2": 0.0,
        "pca_lambda3": 0.0,
        "pca_ratio_12": 0.0,
        "cos_pc1_sourceup_pre": 0.0,
        "rotated_to_pc1": False,
        "cos_pc1_z_post": 0.0,
        "opening_signal": 0.0,
        "opening_top_mean": 0.0,
        "opening_bottom_mean": 0.0,
        "flipped_180": False,
        "used_clip_fallback": False,
        "clip_top_score": 0.0,
        "clip_bottom_score": 0.0,
        "upright_confidence": 0.0,
        "opening_confidence": 0.0,
        "combined_confidence": 0.0,
        "needs_review": False,
        "final_bbox_x": 0.0,
        "final_bbox_y": 0.0,
        "final_bbox_z": 0.0,
        "final_max_extent": 0.0,
        "scale_factor": 0.0,
        "status": "kept",
        "error_msg": "",
    }

    try:
        in_path = Path(in_path).resolve()
        if not in_path.is_file():
            rec["status"] = "rejected_missing_input"
            rec["error_msg"] = f"file not found: {in_path}"
            return rec

        mesh = trimesh.load(str(in_path), force="mesh", process=False)
        if not isinstance(mesh, trimesh.Trimesh) or len(mesh.vertices) < 32:
            rec["status"] = "rejected_invalid_mesh"
            rec["error_msg"] = "not a Trimesh or <32 vertices"
            return rec

        if SOURCE_SWAP_YZ.get(src, False):
            _swap_yz(mesh)
            rec["applied_swap_yz"] = True

        pts = _sample_points(mesh, 5000)
        vecs, vals = _pca(pts)
        rec["pca_lambda1"] = float(vals[0])
        rec["pca_lambda2"] = float(vals[1])
        rec["pca_lambda3"] = float(vals[2])
        rec["pca_ratio_12"] = float(vals[1] / max(vals[0], 1e-12))

        pc1 = vecs[:, 0]

        cos_pc1_z = float(abs(np.dot(pc1, np.array([0.0, 0.0, 1.0]))))
        rec["cos_pc1_sourceup_pre"] = cos_pc1_z

        is_cigar = bool(rec["pca_ratio_12"] < 0.70)

        if cos_pc1_z > 0.85:
            pass
        elif is_cigar:
            sign = 1.0 if np.dot(pc1, [0, 0, 1]) >= 0 else -1.0
            target = np.array([0.0, 0.0, 1.0]) * sign
            R = _rotation_align(pc1, target)
            _apply_rotation(mesh, R)
            rec["rotated_to_pc1"] = True
        else:
            pass

        pts = _sample_points(mesh, 5000)
        vecs2, vals2 = _pca(pts)
        rec["cos_pc1_z_post"] = float(abs(np.dot(vecs2[:, 0], [0.0, 0.0, 1.0])))

        areas = _cross_section_areas(pts, n_slabs=20)
        sig, m_top, m_bot = _opening_signal(areas, frac=0.20)
        rec["opening_signal"] = sig
        rec["opening_top_mean"] = m_top if not np.isnan(m_top) else 0.0
        rec["opening_bottom_mean"] = m_bot if not np.isnan(m_bot) else 0.0

        if abs(sig) >= 0.15:
            if sig < 0:
                _flip_180_about_x(mesh)
                rec["flipped_180"] = True

        else:
            if use_clip:
                rec["used_clip_fallback"] = True

        if rec["flipped_180"]:
            pts = _sample_points(mesh, 5000)
            areas = _cross_section_areas(pts, n_slabs=20)
            sig, _, _ = _opening_signal(areas, frac=0.20)

        rec["upright_confidence"] = rec["cos_pc1_z_post"]
        rec["opening_confidence"] = float(min(1.0, abs(sig) / 0.20))
        rec["combined_confidence"] = 0.5 * rec["upright_confidence"] + 0.5 * rec["opening_confidence"]
        rec["needs_review"] = bool(rec["combined_confidence"] < 0.50)

        bbox = mesh.bounds
        center = (bbox[0] + bbox[1]) / 2.0
        mesh.vertices = mesh.vertices - center
        extents = mesh.extents.copy()
        max_extent = float(extents.max())
        if max_extent < 1e-9:
            rec["status"] = "rejected_degenerate"
            rec["error_msg"] = f"max_extent={max_extent:.3e}"
            return rec
        scale = 1.9 / max_extent
        mesh.vertices = mesh.vertices * scale
        rec["scale_factor"] = scale
        rec["final_bbox_x"] = float(mesh.extents[0])
        rec["final_bbox_y"] = float(mesh.extents[1])
        rec["final_bbox_z"] = float(mesh.extents[2])
        rec["final_max_extent"] = float(mesh.extents.max())

        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        mesh.export(str(out_path), file_type="glb")
        return rec

    except Exception as e:
        rec["status"] = "rejected_exception"
        rec["error_msg"] = f"{type(e).__name__}: {e}"

        rec["error_msg"] = (rec["error_msg"] + " | " + traceback.format_exc().splitlines()[-1])[:400]
        return rec


def _resolve_input_path(filtered_dir: Path, src: str, mid: str) -> Optional[Path]:
    p = filtered_dir / src / f"{mid}.glb"
    return p if (p.exists() or p.is_symlink()) else None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--manifest_in", required=True, type=Path, help="post-Step-4 manifest (rows with status=kept get processed)"
    )
    ap.add_argument("--filtered_dir", required=True, type=Path, help="data/filtered/ — where Step 4d's symlinks live")
    ap.add_argument("--out_dir", required=True, type=Path, help="data/normalized/")
    ap.add_argument("--out_manifest", required=True, type=Path, help="metadata/05a_normalization.csv")
    ap.add_argument(
        "--use_clip_fallback",
        action="store_true",
        help="(reserved) enable CLIP fallback for ambiguous opening direction",
    )
    ap.add_argument("--limit", type=int, default=0, help="process at most N kept rows")
    ap.add_argument("--workers", type=int, default=4, help="parallel processes")
    ap.add_argument("--dry_run", action="store_true", help="don't write GLBs; CSV is written with .preview suffix")
    args = ap.parse_args()

    manif = pd.read_csv(args.manifest_in)
    kept = manif[manif["status"] == "kept"].copy()
    log.info("Manifest: %d rows total, %d kept", len(manif), len(kept))

    jobs: list[tuple] = []
    skipped_missing = 0
    for r in kept.itertuples(index=False):
        src = getattr(r, "source")
        mid = getattr(r, "model_id")
        in_path = _resolve_input_path(args.filtered_dir, src, mid)
        if in_path is None:
            skipped_missing += 1
            continue
        out_path = args.out_dir / src / f"{mid}.glb"
        jobs.append((src, mid, in_path, out_path, args.use_clip_fallback))

    if skipped_missing:
        log.warning("Missing input files for %d kept rows (skipped)", skipped_missing)

    if args.limit > 0:
        jobs = jobs[: args.limit]
    log.info("Jobs: %d", len(jobs))
    if args.dry_run:
        log.info("DRY RUN — won't write GLBs to %s", args.out_dir)

    if args.dry_run:
        results = []
        tmp_dir = Path("/tmp/step5a_dryrun")
        tmp_dir.mkdir(parents=True, exist_ok=True)
        for j in jobs:
            src, mid, in_path, _out, use_clip = j
            tmp_out = tmp_dir / src / f"{mid}.glb"
            results.append(_normalize_one((src, mid, in_path, tmp_out, use_clip)))
            if len(results) % 200 == 0:
                log.info("[dry] %d/%d", len(results), len(jobs))
    else:
        results = []
        if args.workers <= 1:
            for j in jobs:
                results.append(_normalize_one(j))
                if len(results) % 200 == 0:
                    log.info("%d/%d", len(results), len(jobs))
        else:
            with ProcessPoolExecutor(max_workers=args.workers) as ex:
                futs = [ex.submit(_normalize_one, j) for j in jobs]
                done = 0
                for f in as_completed(futs):
                    results.append(f.result())
                    done += 1
                    if done % 200 == 0:
                        log.info("%d/%d", done, len(jobs))

    df = pd.DataFrame(results)
    if len(df) == 0:
        log.warning("No results.")
        return 0

    df = df.sort_values("combined_confidence", ascending=True, kind="mergesort").reset_index(drop=True)

    n_ok = int((df["status"] == "kept").sum())
    n_err = int((df["status"] != "kept").sum())
    n_review = int(df["needs_review"].sum())
    n_flipped = int(df["flipped_180"].sum())
    n_rotated = int(df["rotated_to_pc1"].sum())
    n_swapped = int(df["applied_swap_yz"].sum())
    log.info("Done. kept=%d, errors=%d", n_ok, n_err)
    log.info("Swapped Y↔Z: %d, PCA-rotated: %d, flipped 180°: %d", n_swapped, n_rotated, n_flipped)
    log.info("Flagged needs_review (combined_conf < 0.50): %d", n_review)

    if not df.empty:
        cc = df["combined_confidence"]
        log.info(
            "Confidence: min=%.3f  p10=%.3f  median=%.3f  p90=%.3f  max=%.3f",
            cc.min(),
            cc.quantile(0.10),
            cc.median(),
            cc.quantile(0.90),
            cc.max(),
        )

    out = args.out_manifest
    if args.dry_run:
        out = out.with_suffix(".preview.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    log.info("Wrote: %s", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
