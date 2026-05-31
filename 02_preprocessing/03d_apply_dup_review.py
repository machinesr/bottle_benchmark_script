"""
Step 3d — Apply manual duplicate review decisions
==================================================

Reads 03_dup_review.csv (from the 03c reviewer) and updates the manifest:
  - decision = Y → keep the auto rejection (no change)
  - decision = N → "rescue": flip the loser's status from rejected_duplicate
                   back to 'kept'. The winner stays kept.
  - decision = U → keep auto rejection (default; configurable)

Then optionally re-creates symlinks for rescued models in data/filtered/.

Usage:
    python 03d_apply_dup_review.py \
        --manifest_in    metadata/03_duplicates.csv \
        --review_csv     metadata/03_dup_review.csv \
        --filtered_dir   data/filtered \
        --std_dir        data/standardized \
        --out_manifest   metadata/03_duplicates_final.csv \
        --apply
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("step3d")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest_in", required=True, type=Path)
    ap.add_argument("--review_csv", required=True, type=Path)
    ap.add_argument("--filtered_dir", required=True, type=Path)
    ap.add_argument(
        "--std_dir", required=True, type=Path, help="data/standardized — used to recreate symlinks for rescued models"
    )
    ap.add_argument("--out_manifest", required=True, type=Path)
    ap.add_argument("--treat_unsure", choices=["keep_rejection", "rescue"], default="keep_rejection")
    ap.add_argument("--apply", action="store_true", help="if set, recreate symlinks in filtered_dir for rescued models")
    args = ap.parse_args()

    manif = pd.read_csv(args.manifest_in)
    review = pd.read_csv(args.review_csv)
    log.info("Manifest: %d rows; review: %d entries", len(manif), len(review))

    if args.treat_unsure == "rescue":
        rescue_decisions = {"N", "U"}
    else:
        rescue_decisions = {"N"}

    rescued = set()
    for r in review.itertuples():
        if r.decision in rescue_decisions:
            rescued.add((r.loser_source, r.loser_id))
    log.info("Models to rescue (override auto rejection): %d", len(rescued))

    out = manif.copy()
    n_rescued = 0
    for src, mid in rescued:
        mask = (out["source"] == src) & (out["model_id"] == mid)
        sub = out[mask]
        if len(sub) == 0:
            log.warning("not in manifest: %s/%s", src, mid)
            continue
        if (sub["status"] != "rejected_duplicate").any():
            log.warning("%s/%s wasn't rejected_duplicate (status=%s); skipping", src, mid, sub["status"].iloc[0])
            continue
        out.loc[mask, "status"] = "kept"
        out.loc[mask, "dup_of"] = ""
        n_rescued += 1
    log.info("Rescued: %d", n_rescued)

    args.out_manifest.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out_manifest, index=False)
    log.info("Wrote: %s", args.out_manifest)

    summary = out.groupby(["source", "status"]).size().unstack(fill_value=0)
    log.info("\nFinal status summary:\n%s", summary.to_string())

    if args.apply and n_rescued > 0:
        n_done = n_skip = 0
        for src, mid in rescued:
            link = args.filtered_dir / src / f"{mid}.glb"
            if link.exists() or link.is_symlink():
                n_skip += 1
                continue
            std = args.std_dir / src / f"{mid}.glb"
            if not std.is_file():
                log.warning("standardized file missing for %s/%s: %s", src, mid, std)
                continue
            link.parent.mkdir(parents=True, exist_ok=True)
            os.symlink(std.resolve(), link)
            n_done += 1
        log.info("Symlinks: created=%d, already-present=%d", n_done, n_skip)

    return 0


if __name__ == "__main__":
    sys.exit(main())
