"""
Step 6 (finalize) — apply QC review decisions
================================================

Reads 06b_qc_review.csv (from one or more paginated review sessions) and:
  Y -> status=kept, qc_flag=clean
       MOVES   data/normalized/{src}/{mid}.glb  ->  data/cleaned/{src}/{mid}.glb
  U -> status=kept, qc_flag=needs_fix
       LEAVES the GLB in data/normalized/ for Step 6.5 cleanup
  N -> status=rejected_qc_failed; GLB removed from data/normalized/
  blank (unreviewed) -> status=kept, qc_flag=unreviewed
       LEAVES the GLB in data/normalized/ (re-run finalize after more review)

Once Step 6.5 cleanup completes for a U-flagged model, that script writes the
cleaned GLB into data/cleaned/ and bumps qc_flag to 'cleaned'. The unified
final manifest covers both the "Y direct" and "U then cleaned" rows.

Usage:
    python 06_finalize.py \
        --manifest_in    metadata/05e_redup.csv \
        --review         metadata/06b_qc_review.csv \
        --queue          metadata/06a_qc_queue.csv \
        --normalized_dir data/normalized \
        --cleaned_dir    data/cleaned \
        --out_manifest   metadata/06_quality_control.csv \
        [--dry_run]
"""

from __future__ import annotations

import argparse
import logging
import shutil
import sys
from pathlib import Path

import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("step6_final")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest_in", required=True, type=Path)
    ap.add_argument("--review", required=True, type=Path)
    ap.add_argument("--queue", required=True, type=Path)
    ap.add_argument("--normalized_dir", required=True, type=Path)
    ap.add_argument("--cleaned_dir", required=True, type=Path)
    ap.add_argument("--out_manifest", required=True, type=Path)
    ap.add_argument("--dry_run", action="store_true")
    args = ap.parse_args()

    manif = pd.read_csv(args.manifest_in)
    review = pd.read_csv(args.review)
    queue = pd.read_csv(args.queue)

    log.info("Manifest: %d rows (%d kept)", len(manif), int((manif["status"] == "kept").sum()))
    log.info("Review rows: %d", len(review))

    dec_map: dict[tuple[str, str], str] = {}
    for r in review.itertuples(index=False):
        d = str(getattr(r, "manual_decision", "") or "").strip().upper()
        if d in ("Y", "U", "N"):
            dec_map[(r.source, r.model_id)] = d

    qmap: dict[tuple[str, str], tuple[float, str]] = {}
    for r in queue.itertuples(index=False):
        qmap[(r.source, r.model_id)] = (
            float(getattr(r, "suspicion_score", 0.0) or 0.0),
            str(getattr(r, "suspicion_reasons", "") or ""),
        )

    out = manif.copy()
    out["status_pre_6"] = out["status"]
    out["qc_flag"] = ""
    out["qc_suspicion"] = 0.0
    out["qc_reasons"] = ""

    n_y = n_u = n_n = n_unreviewed = 0
    n_moved = n_removed = 0

    for i, row in out.iterrows():
        if row["status"] != "kept":
            continue
        key = (row["source"], row["model_id"])
        if key in qmap:
            out.at[i, "qc_suspicion"] = qmap[key][0]
            out.at[i, "qc_reasons"] = qmap[key][1]

        d = dec_map.get(key, "")
        if d == "Y":
            out.at[i, "qc_flag"] = "clean"
            n_y += 1
            if not args.dry_run:
                src_path = args.normalized_dir / row["source"] / f"{row['model_id']}.glb"
                dst_path = args.cleaned_dir / row["source"] / f"{row['model_id']}.glb"
                if src_path.is_file() or src_path.is_symlink():
                    dst_path.parent.mkdir(parents=True, exist_ok=True)
                    try:
                        shutil.move(str(src_path), str(dst_path))
                        n_moved += 1
                    except Exception as e:
                        log.warning("could not move %s -> %s: %s", src_path, dst_path, e)
        elif d == "U":
            out.at[i, "qc_flag"] = "needs_fix"
            n_u += 1

        elif d == "N":
            out.at[i, "status"] = "rejected_qc_failed"
            out.at[i, "qc_flag"] = "rejected_not_bottle"
            n_n += 1
            if not args.dry_run:
                glb = args.normalized_dir / row["source"] / f"{row['model_id']}.glb"
                if glb.exists() or glb.is_symlink():
                    try:
                        glb.unlink()
                        n_removed += 1
                    except Exception as e:
                        log.warning("rm %s: %s", glb, e)
        else:
            out.at[i, "qc_flag"] = "unreviewed"
            n_unreviewed += 1

    log.info("Decisions:")
    log.info("  Y (clean, moved to data/cleaned)   : %d  (moved=%d)", n_y, n_moved)
    log.info("  U (needs_fix, kept in normalized)  : %d", n_u)
    log.info("  N (rejected, GLB removed)          : %d  (removed=%d)", n_n, n_removed)
    log.info("  Unreviewed (kept, in normalized)   : %d", n_unreviewed)

    log.info("\nFinal status × source breakdown:")
    log.info("\n%s", out.groupby(["source", "status"]).size().unstack(fill_value=0).to_string())
    log.info(
        "Final kept: %d  (clean=%d + needs_fix=%d + unreviewed=%d)",
        int((out["status"] == "kept").sum()),
        n_y,
        n_u,
        n_unreviewed,
    )

    out_path = args.out_manifest
    if args.dry_run:
        out_path = out_path.with_suffix(".preview.csv")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False)
    log.info("Wrote: %s", out_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
