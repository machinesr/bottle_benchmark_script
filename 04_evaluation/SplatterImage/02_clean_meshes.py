"""
Clean up Splatter Image's TSDF-output meshes so the eval pipeline's
metrics computation can succeed on them.

Why this exists:
  TSDF fusion of Splatter Image's rasterized depth produces meshes that
  have non-manifold edges and small holes wherever the predicted Gaussians
  had uneven coverage. pymeshlab.close_holes refuses non-manifold input,
  and the voxel-MC fallback in the eval pipeline can't recover a closed
  surface from a mesh that has tunnels through it.

  PyMeshFix (wrapper around MeshFix) is purpose-built for exactly this:
  takes any mesh (non-manifold, holes, self-intersections) and outputs a
  guaranteed watertight manifold mesh. One function call. No tuning.

What this does (in-place by default, or to --out_root):
  1. Load OBJ.
  2. Run pymeshfix.clean_from_arrays.
  3. Decimate to target face count (the eval pipeline's tractability cap).
  4. Save back.

After this, run scripts/04_evaluation/02_run_metrics.py as normal.

Run:
    python scripts/04_evaluation/SplatterImage/02_clean_meshes.py \
        --in_root data/eval/splatter \
        --target_faces 30000
"""

from __future__ import annotations

import argparse
import logging
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pymeshfix
import trimesh


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger(__name__)


@dataclass
class CleanResult:
    path: str
    v_in: int
    f_in: int
    v_out: int
    f_out: int
    watertight: bool
    elapsed_s: float
    status: str


def _decimate(verts: np.ndarray, faces: np.ndarray, target_faces: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Quadric decimation via fast_simplification. Matches what the eval
    pipeline's lib/mesh_utils._decimate uses. No-op if already under target.
    """
    if len(faces) <= target_faces:
        return verts, faces
    import fast_simplification as fs

    reduction = 1.0 - (target_faces / len(faces))
    new_v, new_f = fs.simplify(
        verts.astype(np.float32),
        faces.astype(np.int32),
        target_reduction=reduction,
    )
    return new_v, new_f


def _clean_one(in_path: Path, out_path: Path, target_faces: int) -> CleanResult:
    t0 = time.time()
    m = trimesh.load(str(in_path), force="mesh", process=False)
    v_in, f_in = len(m.vertices), len(m.faces)

    try:
        v, f = pymeshfix.clean_from_arrays(np.asarray(m.vertices), np.asarray(m.faces))
        if len(f) == 0:
            raise RuntimeError("pymeshfix produced empty mesh")

        v, f = _decimate(v, f, target_faces)

        out = trimesh.Trimesh(vertices=v, faces=f, process=False)

        out_path.parent.mkdir(parents=True, exist_ok=True)
        out.export(str(out_path))

        return CleanResult(
            path=str(out_path),
            v_in=v_in,
            f_in=f_in,
            v_out=len(out.vertices),
            f_out=len(out.faces),
            watertight=out.is_watertight,
            elapsed_s=time.time() - t0,
            status="ok",
        )
    except Exception as e:
        return CleanResult(
            path=str(out_path),
            v_in=v_in,
            f_in=f_in,
            v_out=0,
            f_out=0,
            watertight=False,
            elapsed_s=time.time() - t0,
            status=f"fail:{type(e).__name__}: {str(e)[:80]}",
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_root", required=True, type=Path, help="Predictions root: {source}/{mid}__v000.obj")
    ap.add_argument("--out_root", type=Path, default=None, help="Output root. Default: overwrite --in_root in place.")
    ap.add_argument(
        "--target_faces", type=int, default=30_000, help="Decimate to roughly this many faces after fixing."
    )
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    in_paths = sorted(args.in_root.rglob("*__v*.obj"))
    log.info(f"Found {len(in_paths)} OBJ files under {args.in_root}")
    if args.limit:
        in_paths = in_paths[: args.limit]
        log.info(f"Limiting to {len(in_paths)}")

    n_ok = n_fail = n_watertight = 0
    t_start = time.time()
    for idx, p in enumerate(in_paths):
        if args.out_root is not None:
            rel = p.relative_to(args.in_root)
            out_p = args.out_root / rel
        else:
            out_p = p

        res = _clean_one(p, out_p, args.target_faces)
        if res.status == "ok":
            n_ok += 1
            if res.watertight:
                n_watertight += 1
        else:
            n_fail += 1
            log.warning(f"  [{idx + 1}/{len(in_paths)}] {p.name}: {res.status}")

        if (idx + 1) % 25 == 0 or (idx + 1) == len(in_paths):
            elapsed = time.time() - t_start
            rate = (idx + 1) / max(elapsed, 1e-6)
            log.info(
                f"  [{idx + 1}/{len(in_paths)}] ok={n_ok} fail={n_fail} "
                f"watertight={n_watertight} rate={rate:.1f}/s "
                f"eta={(len(in_paths) - idx - 1) / max(rate, 1e-6):.0f}s"
            )

    log.info(
        f"Done. ok={n_ok} fail={n_fail} watertight={n_watertight}/{n_ok} total_time={(time.time() - t_start):.1f}s"
    )


if __name__ == "__main__":
    main()
