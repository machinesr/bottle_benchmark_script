"""
Sanity-check the metrics on real bottle GT meshes.

Tests:
  T1. metrics(mesh, mesh) -> IoU=1.0, Chamfer=0.0, NC=1.0 (degenerate sanity)
  T2. metrics(mesh_a, mesh_b) on two different bottles -> finite real numbers
  T3. metrics(mesh_a, mesh_a_perturbed) -> small but non-zero deltas
        (verifies metrics are sensitive to small shape changes)

Run from project root:
    python scripts/04_evaluation/00_validate_metrics.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import trimesh


sys.path.insert(0, str(Path(__file__).resolve().parent / "lib"))

from metrics import compute_all_metrics
from mesh_utils import (
    load_mesh,
    normalize_to_unit_bbox,
    make_watertight,
)


def prepare_gt_only(path: Path, verbose: bool = False):
    """Load + watertight + normalize a GT GLB."""
    m = load_mesh(path)
    m = make_watertight(m, verbose=verbose)
    m = normalize_to_unit_bbox(m)
    return m


def perturb_mesh(m: trimesh.Trimesh, noise: float = 0.01, seed: int = 42) -> trimesh.Trimesh:
    """Add small Gaussian noise to vertex positions; remains watertight if mild."""
    rng = np.random.default_rng(seed)
    out = m.copy()
    out.vertices = out.vertices + rng.normal(0, noise, out.vertices.shape).astype(out.vertices.dtype)
    return out


def main():

    cleaned_root = Path("data/cleaned")
    if not cleaned_root.is_dir():
        print(f"ERROR: {cleaned_root} not found. Run from project root.")
        sys.exit(1)

    glbs = sorted(cleaned_root.rglob("*.glb"))[:2]
    if len(glbs) < 2:
        print(f"ERROR: need >=2 GLBs under {cleaned_root}, found {len(glbs)}")
        sys.exit(1)

    print(f"Using GLBs:\n  A: {glbs[0]}\n  B: {glbs[1]}")
    print()

    print("Loading + watertighting + normalizing...")
    t0 = time.time()
    a = prepare_gt_only(glbs[0], verbose=True)
    b = prepare_gt_only(glbs[1], verbose=True)
    print(f"  Done in {time.time() - t0:.1f}s")
    print(f"  A: V={len(a.vertices)} F={len(a.faces)} watertight={a.is_watertight}")
    print(f"  B: V={len(b.vertices)} F={len(b.faces)} watertight={b.is_watertight}")
    print()

    print("T1: metrics(A, A) — expect IoU=1, Chamfer=0, NC=1")
    t0 = time.time()
    m1 = compute_all_metrics(a, a)
    print(f"  {m1}  ({time.time() - t0:.1f}s)")
    assert m1["iou"] > 0.99, f"T1 IoU too low: {m1['iou']}"
    assert m1["chamfer_l1"] < 0.05, f"T1 Chamfer too high: {m1['chamfer_l1']}"
    assert m1["normal_consistency"] > 0.75, f"T1 NC too low: {m1['normal_consistency']}"
    print("  T1 PASS")
    print()

    print("T2: metrics(A, B) — expect finite values, IoU<1, Chamfer>0")
    t0 = time.time()
    m2 = compute_all_metrics(a, b)
    print(f"  {m2}  ({time.time() - t0:.1f}s)")
    assert 0.0 <= m2["iou"] < 1.0
    assert m2["chamfer_l1"] > 0.0
    assert 0.0 <= m2["normal_consistency"] <= 1.0
    print("  T2 PASS")
    print()

    print("T3: metrics(A, A+noise) — expect small but non-zero deltas")
    a_noisy = perturb_mesh(a, noise=0.005)
    t0 = time.time()
    m3 = compute_all_metrics(a, a_noisy)
    print(f"  {m3}  ({time.time() - t0:.1f}s)")
    assert 0.7 < m3["iou"] < 1.0, f"T3 IoU outside expected range: {m3['iou']}"
    assert 0.0 < m3["chamfer_l1"] < 0.1
    print("  T3 PASS")
    print()

    print("All metric sanity checks passed.")
    print("Summary:")
    print(
        pd.DataFrame(
            [
                {"test": "T1 self", **m1},
                {"test": "T2 A vs B", **m2},
                {"test": "T3 A vs A+noise", **m3},
            ]
        ).to_string(index=False)
    )


if __name__ == "__main__":
    main()
