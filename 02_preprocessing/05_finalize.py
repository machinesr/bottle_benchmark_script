"""
Step 5 (finalize) — apply environment-attached filter, write final manifest
=============================================================================

Replaces the (unused) 05b CLIP review and 05c apply-decisions steps.

Empirical finding: 05a's geometric pipeline got orientation right for
~99% of the dataset (cos(PC1, Z) median = 0.9999 across all sources).
The 05b CLIP pass was confused by ~60 models that contain attached
environment geometry (tables, shelves, display stands fused into the same
mesh) — these dominated CLIP's view and produced misleading flip decisions.

This script does one job: detect "embedded environment" by aspect ratio
and reject those models. The threshold xy/z > 1.5 catches the cases where
the bottle is dwarfed by attached geometry. Real squat bottles (perfume,
ink) stay well under 1.5.

Output:
  metadata/05_normalization.csv  — one row per processed model
                                   status = kept / rejected_environment_attached
                                            / (existing rejection reasons from 05a)

Usage:
    python 05_finalize.py \
        --auto_manifest  metadata/05a_normalization.csv \
        --out_manifest   metadata/05_normalization.csv \
        --normalized_dir data/normalized \
        [--xyz_threshold 1.5] [--dry_run]
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("step5_final")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--auto_manifest", required=True, type=Path, help="metadata/05a_normalization.csv")
    ap.add_argument("--out_manifest", required=True, type=Path, help="metadata/05_normalization.csv")
    ap.add_argument(
        "--normalized_dir", required=True, type=Path, help="data/normalized/ — env-rejected GLBs are removed from here"
    )
    ap.add_argument(
        "--xyz_threshold",
        type=float,
        default=1.5,
        help="reject if max(bbox_x, bbox_y) / bbox_z > this value "
        "(default 1.5: catches embedded environment, keeps real squat bottles)",
    )
    ap.add_argument("--dry_run", action="store_true", help="don't write CSV or remove GLBs; print summary only")
    args = ap.parse_args()

    df = pd.read_csv(args.auto_manifest)
    log.info("Loaded %d rows from %s", len(df), args.auto_manifest)
    log.info("Status breakdown (pre-finalize):")
    log.info("\n%s", df["status"].value_counts().to_string())

    out = df.copy()
    out["status_pre_5_final"] = out["status"]
    out["xy_extent"] = out[["final_bbox_x", "final_bbox_y"]].max(axis=1)
    out["z_extent"] = out["final_bbox_z"]
    out["xy_z_ratio"] = out["xy_extent"] / out["z_extent"].clip(lower=1e-9)

    kept_mask = out["status"] == "kept"
    env_mask = kept_mask & (out["xy_z_ratio"] > args.xyz_threshold)
    n_env = int(env_mask.sum())
    log.info("xy/z > %.2f (embedded environment): %d models", args.xyz_threshold, n_env)
    if n_env > 0:
        log.info("  by source:")
        log.info("\n%s", out[env_mask].groupby("source").size().to_string())

    out.loc[env_mask, "status"] = "rejected_environment_attached"

    n_removed = 0
    if not args.dry_run and n_env > 0:
        for _, r in out[env_mask].iterrows():
            glb = args.normalized_dir / r["source"] / f"{r['model_id']}.glb"
            if glb.exists() or glb.is_symlink():
                try:
                    glb.unlink()
                    n_removed += 1
                except Exception as e:
                    log.warning("could not remove %s: %s", glb, e)
        log.info("Removed %d/%d GLBs from %s", n_removed, n_env, args.normalized_dir)

    log.info("\n=== Final status × source breakdown ===")
    log.info("\n%s", out.groupby(["source", "status"]).size().unstack(fill_value=0).to_string())
    log.info("Final kept: %d", int((out["status"] == "kept").sum()))

    if args.dry_run:
        out_path = args.out_manifest.with_suffix(".preview.csv")
    else:
        out_path = args.out_manifest
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False)
    log.info("Wrote: %s", out_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
