"""
Step 2b — Apply CLIP thresholds (decision pass)
================================================

Reads metadata/02_clip_scores.csv (output of Step 2a), applies decision
thresholds to determine which models pass as "bottle", and writes:
  - metadata/02_category_verification.csv (the canonical Step 2 manifest)
  - data/filtered/{source}/{model_id}.glb  (kept models, copied or symlinked)
  - optionally: data/rejects/02_not_bottle/{source}/{model_id}.glb

Decision rule:
    is_bottle = (score_pos > pos_thresh) AND (margin > margin_thresh)

Both thresholds are hyperparameters. Defaults are starting points; you should
inspect the score histograms first and tune. The 'review HTML' (Step 2c) shows
borderline cases — anything within --borderline_band of either threshold gets
included in the review page.

Why not include rejects in `data/filtered/`? Because Step 3 onward assumes
data/filtered/ contains only valid bottles, so iteration is cleaner. The full
score record stays in the manifest.

Usage:
    
    python 02b_apply_thresholds.py \
        --scores       metadata/02_clip_scores.csv \
        --out_manifest metadata/02_category_verification.csv \
        --pos_thresh   0.22 \
        --margin_thresh 0.02 \
        --dry_run

    
    python 02b_apply_thresholds.py \
        --scores       metadata/02_clip_scores.csv \
        --std_dir      data/standardized \
        --filtered_dir data/filtered \
        --out_manifest metadata/02_category_verification.csv \
        --pos_thresh   0.22 \
        --margin_thresh 0.02 \
        --link_mode    symlink
"""

from __future__ import annotations

import argparse
import logging
import os
import shutil
import sys
from pathlib import Path

import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("step2b")


def _link_or_copy(src: Path, dst: Path, mode: str) -> None:
    """Place src at dst using one of: symlink, hardlink, copy."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if mode == "symlink":
        os.symlink(src.resolve(), dst)
    elif mode == "hardlink":
        os.link(src, dst)
    elif mode == "copy":
        shutil.copyfile(src, dst)
    else:
        raise ValueError(f"unknown link_mode: {mode}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", required=True, type=Path, help="metadata/02_clip_scores.csv from Step 2a")
    ap.add_argument("--out_manifest", required=True, type=Path, help="output Step 2 manifest CSV")
    ap.add_argument("--std_dir", type=Path, default=None, help="root of standardized .glb files (data/standardized)")
    ap.add_argument(
        "--filtered_dir", type=Path, default=None, help="if set, link/copy kept models here (data/filtered)"
    )
    ap.add_argument(
        "--rejects_dir", type=Path, default=None, help="if set, link/copy rejected models here for inspection"
    )
    ap.add_argument(
        "--link_mode",
        choices=["symlink", "hardlink", "copy"],
        default="symlink",
        help="how to populate filtered_dir / rejects_dir",
    )
    ap.add_argument("--pos_thresh", type=float, default=0.22, help="default minimum score_pos for is_bottle=True")
    ap.add_argument(
        "--margin_thresh", type=float, default=0.02, help="default minimum (score_pos - score_neg) for is_bottle=True"
    )
    ap.add_argument(
        "--per_source_pos",
        default="",
        help="per-source overrides for pos_thresh, e.g. 'objaverse=0.22,thingiverse=0.20'",
    )
    ap.add_argument(
        "--per_source_margin",
        default="",
        help="per-source overrides for margin_thresh, e.g. 'objaverse=-0.02,thingiverse=-0.05'",
    )
    ap.add_argument(
        "--borderline_band",
        type=float,
        default=0.05,
        help="margin tolerance for marking 'borderline' (for review HTML)",
    )
    ap.add_argument("--dry_run", action="store_true", help="just print decisions, don't link/copy or write manifest")
    args = ap.parse_args()

    df = pd.read_csv(args.scores)
    log.info("Loaded scores: %d rows", len(df))

    def _parse_overrides(spec: str) -> dict[str, float]:
        out = {}
        if not spec.strip():
            return out
        for kv in spec.split(","):
            k, _, v = kv.strip().partition("=")
            if not k:
                continue
            out[k] = float(v)
        return out

    pos_overrides = _parse_overrides(args.per_source_pos)
    margin_overrides = _parse_overrides(args.per_source_margin)
    if pos_overrides or margin_overrides:
        log.info("Per-source pos overrides: %s", pos_overrides)
        log.info("Per-source margin overrides: %s", margin_overrides)

    df["_pos_thresh"] = df["source"].map(pos_overrides).fillna(args.pos_thresh)
    df["_margin_thresh"] = df["source"].map(margin_overrides).fillna(args.margin_thresh)

    valid = df["error_msg"].fillna("") == ""
    df["is_bottle"] = (df["score_pos"] > df["_pos_thresh"]) & (df["margin"] > df["_margin_thresh"]) & valid
    df["status"] = df["is_bottle"].map({True: "kept", False: "rejected_not_bottle"})

    df.loc[~valid, "status"] = "rejected_score_failed"

    near_pos = (df["score_pos"] - df["_pos_thresh"]).abs() < args.borderline_band
    near_margin = (df["margin"] - df["_margin_thresh"]).abs() < args.borderline_band
    df["borderline"] = (near_pos | near_margin) & valid

    log.info("\nDecision summary:")
    summary = df.groupby(["source", "status"]).size().unstack(fill_value=0)
    log.info("\n%s", summary.to_string())
    log.info("\nBorderline cases: %d", int(df["borderline"].sum()))
    log.info(
        "Total kept (bottles): %d / %d (%.1f%%)",
        int((df["status"] == "kept").sum()),
        len(df),
        100.0 * (df["status"] == "kept").sum() / max(1, len(df)),
    )

    if args.dry_run:
        log.info("--dry_run: no files written")

        preview_path = args.out_manifest.with_suffix(".preview.csv")
        preview_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(preview_path, index=False)
        log.info("Decision preview written to %s", preview_path)
        return 0

    args.out_manifest.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out_manifest, index=False)
    log.info("Wrote manifest: %s (%d rows)", args.out_manifest, len(df))

    if args.filtered_dir is not None:
        if args.std_dir is None:
            log.error("--filtered_dir requires --std_dir")
            return 2
        kept_rows = df[df["status"] == "kept"]
        log.info("Populating %s with %d kept models (mode=%s)...", args.filtered_dir, len(kept_rows), args.link_mode)
        n_done = n_skip = 0
        for r in kept_rows.itertuples():
            src = Path(r.std_path)
            if not src.is_absolute():
                src = (args.std_dir.parent / src).resolve()
            if not src.exists():
                log.warning("std_path missing for %s/%s: %s", r.source, r.model_id, src)
                n_skip += 1
                continue
            dst = args.filtered_dir / r.source / f"{r.model_id}.glb"
            _link_or_copy(src, dst, args.link_mode)
            n_done += 1
        log.info("filtered: %d done, %d skipped", n_done, n_skip)

    if args.rejects_dir is not None:
        if args.std_dir is None:
            log.error("--rejects_dir requires --std_dir")
            return 2
        rej_rows = df[df["status"] == "rejected_not_bottle"]
        log.info("Populating %s with %d rejected models (mode=%s)...", args.rejects_dir, len(rej_rows), args.link_mode)
        n_done = 0
        for r in rej_rows.itertuples():
            src = Path(r.std_path)
            if not src.is_absolute():
                src = (args.std_dir.parent / src).resolve()
            if not src.exists():
                continue
            dst = args.rejects_dir / r.source / f"{r.model_id}.glb"
            _link_or_copy(src, dst, args.link_mode)
            n_done += 1
        log.info("rejects: %d done", n_done)

    return 0


if __name__ == "__main__":
    sys.exit(main())
