"""
Step 2e — Apply manual review decisions
========================================

Takes one or more CSVs from the manual reviewer (02d output: Y/N/U decisions)
and merges them back into the Step 2 manifest. Updates data/filtered/ to
reflect the manual decisions.

Final logic:
  - Y → status = 'kept'                (final accepted bottle)
  - N → status = 'rejected_manual_not_bottle'
  - U → status = 'rejected_manual_unsure'  (treated as reject, stricter for the paper)
  - blank → keep the existing CLIP-based status (e.g. 'kept' from auto-accept)

Use --treat_unsure as 'kept' if you want to keep U as a bottle. Default rejects U
for stricter precision.

Usage:
    python 02e_apply_manual.py \
        --manifest          metadata/02_category_verification.csv \
        --decisions         metadata/02_manual_thingiverse.csv \
                            metadata/02_manual_objaverse.csv \
                            metadata/02_manual_sketchfab.csv \
                            metadata/02_manual_shapenet.csv \
        --filtered_dir      data/filtered \
        --out_manifest      metadata/02_category_verification_manual.csv \
        --link_mode         symlink

For each source's manifest decisions, models marked N or U get their symlinks
removed from data/filtered/{source}/.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("step2e")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True, type=Path, help="metadata/02_category_verification.csv (post-auto)")
    ap.add_argument(
        "--decisions",
        required=True,
        nargs="+",
        type=Path,
        help="one or more 02_manual_<source>.csv files from the reviewer",
    )
    ap.add_argument("--out_manifest", required=True, type=Path, help="output manifest with manual decisions merged in")
    ap.add_argument("--filtered_dir", type=Path, default=None, help="if set, will remove symlinks for N/U models")
    ap.add_argument(
        "--treat_unsure",
        choices=["kept", "rejected"],
        default="rejected",
        help="how to treat U decisions (default: rejected for stricter precision)",
    )
    ap.add_argument("--dry_run", action="store_true")
    args = ap.parse_args()

    df = pd.read_csv(args.manifest)
    log.info("Loaded auto manifest: %d rows", len(df))

    all_decisions = []
    for p in args.decisions:
        if not p.is_file():
            log.warning("decisions file not found: %s", p)
            continue
        d = pd.read_csv(p)
        log.info("Loaded %s: %d rows", p, len(d))
        all_decisions.append(d)

    if not all_decisions:
        log.error("No valid decisions files. Aborting.")
        return 2

    decisions = pd.concat(all_decisions, ignore_index=True)
    decisions = decisions[decisions["manual_decision"].isin(["Y", "N", "U"])]
    log.info("Total non-blank decisions: %d", len(decisions))

    tally = decisions.groupby(["source", "manual_decision"]).size().unstack(fill_value=0)
    log.info("\nDecision tally:\n%s", tally.to_string())

    df = df.merge(decisions[["source", "model_id", "manual_decision"]], on=["source", "model_id"], how="left")

    def _new_status(row):
        d = row.get("manual_decision")
        if pd.isna(d) or d == "":
            return row["status"]
        if d == "Y":
            return "kept"
        if d == "N":
            return "rejected_manual_not_bottle"
        if d == "U":
            return "kept" if args.treat_unsure == "kept" else "rejected_manual_unsure"
        return row["status"]

    df["status_pre_manual"] = df["status"]
    df["status"] = df.apply(_new_status, axis=1)

    log.info("\nFinal status summary:")
    summary = df.groupby(["source", "status"]).size().unstack(fill_value=0)
    log.info("\n%s", summary.to_string())

    n_final = (df["status"] == "kept").sum()
    log.info("\nFinal kept (true bottles): %d", int(n_final))

    if args.dry_run:
        log.info("--dry_run: not writing files")
        preview = args.out_manifest.with_suffix(".preview.csv")
        preview.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(preview, index=False)
        log.info("Preview written: %s", preview)
        return 0

    args.out_manifest.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out_manifest, index=False)
    log.info("Wrote: %s", args.out_manifest)

    if args.filtered_dir is not None:
        nowadays_rejected = df[(df["status_pre_manual"] == "kept") & (df["status"] != "kept")]
        log.info("Removing %d newly-rejected models from %s", len(nowadays_rejected), args.filtered_dir)
        n_removed = n_missing = 0
        for r in nowadays_rejected.itertuples():
            link = args.filtered_dir / r.source / f"{r.model_id}.glb"
            if link.exists() or link.is_symlink():
                try:
                    link.unlink()
                    n_removed += 1
                except Exception as e:
                    log.warning("could not remove %s: %s", link, e)
            else:
                n_missing += 1
        log.info("filtered: removed=%d, missing=%d", n_removed, n_missing)

    return 0


if __name__ == "__main__":
    sys.exit(main())
