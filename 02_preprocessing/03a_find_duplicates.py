"""
Step 3a — Duplicate Detection: Hash + D2 + Candidate Pairs
==========================================================

For every model in metadata/02_category_verification_manual.csv with status=kept:
  1. Compute SHA-256 file hash → groups byte-identical files
  2. Compute D2 shape descriptor (1024-bin histogram of pairwise surface
     distances after centering+unit-scaling) — rotation/translation/scale invariant
  3. Compute bbox aspect ratio and face count for prefilter

Then enumerate ALL pairs (within + across source) and emit candidates that
satisfy: D2 cosine ≥ d2_thresh AND bbox aspect close AND face count ratio close.

Output: metadata/03_candidate_pairs.csv — one row per candidate pair.
The actual rejection happens in Step 3b after DINOv2 confirms.

This is purely CPU. Expected runtime for ~4,200 models:
  - Hashing: <1 min
  - D2 fingerprints: ~5-10 min
  - Pair search: ~30 sec (vectorized cosine sim on ~9M pairs)

Usage:
    python 03a_find_duplicates.py \
        --manifest      metadata/02_category_verification_manual.csv \
        --filtered_dir  data/filtered \
        --out_pairs     metadata/03_candidate_pairs.csv \
        --out_fp        metadata/03_fingerprints.parquet \
        --d2_thresh     0.95
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import sys
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import pandas as pd
import trimesh
from tqdm import tqdm

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("step3a")


D2_N_PAIRS = 2048
D2_N_BINS = 64
D2_RANGE = (0.0, 1.5)


def _file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_mesh_concat(path: Path) -> trimesh.Trimesh:
    obj = trimesh.load(str(path), force="mesh", process=False)
    if isinstance(obj, trimesh.Scene):
        obj = trimesh.util.concatenate(tuple(obj.geometry.values()))
    if not isinstance(obj, trimesh.Trimesh):
        raise RuntimeError(f"not a Trimesh: {type(obj).__name__}")
    if len(obj.faces) == 0:
        raise RuntimeError("zero faces")
    return obj


def _d2_descriptor(
    mesh: trimesh.Trimesh, n_pairs: int = D2_N_PAIRS, n_bins: int = D2_N_BINS
) -> tuple[np.ndarray, np.ndarray]:
    """Returns (d2_normalized_histogram, normalized_bbox_extents_sorted_desc)."""
    bbox = mesh.bounds[1] - mesh.bounds[0]
    scale = float(bbox.max()) if bbox.max() > 0 else 1.0
    pts, _ = trimesh.sample.sample_surface(mesh, n_pairs * 2)
    pts = pts / scale
    a = pts[:n_pairs]
    b = pts[n_pairs:]
    d = np.linalg.norm(a - b, axis=1)
    hist, _ = np.histogram(d, bins=n_bins, range=D2_RANGE, density=True)
    n = np.linalg.norm(hist) + 1e-12
    hist = hist / n

    bbox_norm = np.sort(bbox / scale)[::-1]
    return hist.astype(np.float32), bbox_norm.astype(np.float32)


def _find_candidate_pairs(
    fps: np.ndarray,
    bboxes: np.ndarray,
    face_counts: np.ndarray,
    d2_thresh: float,
    bbox_tol: float = 0.10,
    face_ratio_min: float = 0.5,
    face_ratio_max: float = 2.0,
    block_size: int = 512,
) -> list[tuple[int, int, float]]:
    """
    Returns a list of (i, j, d2_cosine) pairs where i < j and the pair satisfies
    all the prefilter conditions plus D2 cosine >= d2_thresh.

    We blockwise-multiply fps @ fps.T to find candidates, then filter by bbox
    and face count.
    """
    n = len(fps)
    candidates: list[tuple[int, int, float]] = []

    for start in tqdm(range(0, n, block_size), desc="pair search", unit="block"):
        end = min(start + block_size, n)
        block = fps[start:end]

        sims = block @ fps.T

        for i_local in range(end - start):
            i = start + i_local
            row = sims[i_local]

            j_mask = row >= d2_thresh
            j_mask[: i + 1] = False
            if not j_mask.any():
                continue
            js = np.flatnonzero(j_mask)
            for j in js:
                bd = np.abs(bboxes[i] - bboxes[j]).max()
                if bd > bbox_tol:
                    continue

                fa, fb = face_counts[i], face_counts[j]
                if fa <= 0 or fb <= 0:
                    continue
                ratio = fa / fb if fa < fb else fb / fa
                if ratio < min(face_ratio_min, 1 / face_ratio_max):
                    continue
                candidates.append((i, j, float(row[j])))
    return candidates


@dataclass
class FpRow:
    source: str
    model_id: str
    std_path: str
    file_hash: str
    n_faces: int
    n_vertices: int


def _resolve_path(stored: str, std_dir: Path, filtered_dir: Path) -> Path:
    """Try several places to find the model file."""
    candidates = []
    p = Path(stored)
    if p.is_absolute():
        candidates.append(p)
    candidates.append(p)
    if filtered_dir is not None:
        if len(p.parts) >= 2:
            candidates.append(filtered_dir / Path(*p.parts[-2:]))
    if std_dir is not None:
        if len(p.parts) >= 2:
            candidates.append(std_dir / Path(*p.parts[-2:]))
    for c in candidates:
        if c.is_file():
            return c.resolve()
    raise FileNotFoundError(f"could not resolve: {stored}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True, type=Path, help="metadata/02_category_verification_manual.csv")
    ap.add_argument(
        "--filtered_dir", required=True, type=Path, help="data/filtered (where the kept .glb symlinks live)"
    )
    ap.add_argument("--std_dir", type=Path, default=None, help="optional fallback path resolver")
    ap.add_argument("--out_pairs", required=True, type=Path, help="output CSV of candidate duplicate pairs")
    ap.add_argument(
        "--out_fp",
        required=True,
        type=Path,
        help="output parquet/CSV with per-model fingerprints (used by 03b for reuse)",
    )
    ap.add_argument("--d2_thresh", type=float, default=0.95, help="D2 cosine similarity threshold for candidate pairs")
    ap.add_argument("--limit", type=int, default=0, help="if >0, fingerprint only the first N models (debug)")
    args = ap.parse_args()

    args.out_pairs.parent.mkdir(parents=True, exist_ok=True)
    args.out_fp.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.manifest)
    kept = df[df["status"] == "kept"].copy().reset_index(drop=True)
    log.info("Loaded manifest: %d total rows, %d kept", len(df), len(kept))
    if args.limit > 0:
        kept = kept.head(args.limit)
        log.info("--limit %d", args.limit)

    n = len(kept)
    fp_rows: list[FpRow] = []
    fps = np.zeros((n, D2_N_BINS), dtype=np.float32)
    bboxes = np.zeros((n, 3), dtype=np.float32)
    face_counts = np.zeros(n, dtype=np.int64)
    valid = np.zeros(n, dtype=bool)

    log.info("Computing hashes + D2 descriptors...")
    for i, r in enumerate(tqdm(kept.itertuples(), total=n, desc="fingerprint", unit="model")):
        try:
            path = _resolve_path(r.std_path, args.std_dir, args.filtered_dir)
            h = _file_hash(path)
            mesh = _load_mesh_concat(path)
            d2, bb = _d2_descriptor(mesh)
            fps[i] = d2
            bboxes[i] = bb
            face_counts[i] = len(mesh.faces)
            valid[i] = True
            fp_rows.append(
                FpRow(
                    source=r.source,
                    model_id=r.model_id,
                    std_path=str(path),
                    file_hash=h,
                    n_faces=int(len(mesh.faces)),
                    n_vertices=int(len(mesh.vertices)),
                )
            )
        except Exception as e:
            log.warning("[%s/%s] fingerprint failed: %s", r.source, r.model_id, e)
            fp_rows.append(
                FpRow(
                    source=r.source,
                    model_id=r.model_id,
                    std_path=str(r.std_path),
                    file_hash="",
                    n_faces=0,
                    n_vertices=0,
                )
            )

    fp_df = pd.DataFrame([asdict(x) for x in fp_rows])
    fp_csv = args.out_fp.with_suffix(".csv")
    fp_npz = args.out_fp.with_suffix(".npz")
    fp_df.to_csv(fp_csv, index=False)
    np.savez_compressed(fp_npz, fps=fps, bboxes=bboxes, face_counts=face_counts, valid=valid)
    log.info("Wrote fingerprints: %s and %s", fp_csv, fp_npz)

    log.info("Finding byte-identical pairs (SHA-256 collisions)...")
    hash_groups: dict[str, list[int]] = {}
    for i, fr in enumerate(fp_rows):
        if fr.file_hash:
            hash_groups.setdefault(fr.file_hash, []).append(i)
    hash_pairs: list[tuple[int, int]] = []
    for h, idxs in hash_groups.items():
        if len(idxs) < 2:
            continue
        for a_idx in range(len(idxs)):
            for b_idx in range(a_idx + 1, len(idxs)):
                hash_pairs.append((idxs[a_idx], idxs[b_idx]))
    log.info("  exact-hash pairs: %d", len(hash_pairs))

    valid_idx = np.where(valid)[0]
    log.info("Searching D2 candidates among %d valid models...", len(valid_idx))
    sub_fps = fps[valid_idx]
    sub_bboxes = bboxes[valid_idx]
    sub_faces = face_counts[valid_idx]
    sub_pairs = _find_candidate_pairs(
        sub_fps,
        sub_bboxes,
        sub_faces,
        d2_thresh=args.d2_thresh,
    )

    d2_pairs: list[tuple[int, int, float]] = [(int(valid_idx[i]), int(valid_idx[j]), s) for i, j, s in sub_pairs]
    log.info("  D2 candidate pairs (>= %.2f): %d", args.d2_thresh, len(d2_pairs))

    pair_rows = []
    seen_pairs: set[tuple[int, int]] = set()
    for i, j in hash_pairs:
        a, b = (i, j) if i < j else (j, i)
        if (a, b) in seen_pairs:
            continue
        seen_pairs.add((a, b))
        pair_rows.append(
            {
                "i": a,
                "j": b,
                "source_a": fp_rows[a].source,
                "model_id_a": fp_rows[a].model_id,
                "source_b": fp_rows[b].source,
                "model_id_b": fp_rows[b].model_id,
                "n_faces_a": fp_rows[a].n_faces,
                "n_faces_b": fp_rows[b].n_faces,
                "hash_match": True,
                "d2_cosine": 1.0,
            }
        )
    for i, j, s in d2_pairs:
        a, b = (i, j) if i < j else (j, i)
        if (a, b) in seen_pairs:
            continue
        seen_pairs.add((a, b))
        pair_rows.append(
            {
                "i": a,
                "j": b,
                "source_a": fp_rows[a].source,
                "model_id_a": fp_rows[a].model_id,
                "source_b": fp_rows[b].source,
                "model_id_b": fp_rows[b].model_id,
                "n_faces_a": fp_rows[a].n_faces,
                "n_faces_b": fp_rows[b].n_faces,
                "hash_match": False,
                "d2_cosine": s,
            }
        )

    pairs_df = pd.DataFrame(pair_rows)
    pairs_df.to_csv(args.out_pairs, index=False)
    log.info("Wrote candidate pairs: %s (%d pairs)", args.out_pairs, len(pairs_df))

    if len(pairs_df) > 0:
        cross = pairs_df[pairs_df["source_a"] != pairs_df["source_b"]]
        within = pairs_df[pairs_df["source_a"] == pairs_df["source_b"]]
        log.info("  cross-source: %d", len(cross))
        log.info("  within-source: %d", len(within))
        log.info("  source-pair counts:")
        for s, c in pairs_df.groupby(["source_a", "source_b"]).size().items():
            log.info("    %-12s vs %-12s: %d", s[0], s[1], c)

    return 0


if __name__ == "__main__":
    sys.exit(main())
