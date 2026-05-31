"""
Step 7 (validate apply) — compute classification accuracy from manual review
================================================================================

Reads the validation CSV from 07_validate_sample, prints overall + per-class
accuracy, optionally writes a summary file.

Usage:
    python 07_validate_apply.py \
        --review     metadata/07_validation.csv \
        [--out_summary metadata/07_validation_summary.txt]
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("step7_val_apply")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--review", required=True, type=Path)
    ap.add_argument("--out_summary", type=Path, default=None)
    args = ap.parse_args()

    df = pd.read_csv(args.review)
    df["manual_decision"] = df["manual_decision"].fillna("").astype(str).str.upper().str.strip()
    valid = df[df["manual_decision"].isin(["Y", "N"])].copy()
    log.info("Total reviewed: %d / %d", len(valid), len(df))

    if len(valid) == 0:
        log.warning("No Y/N decisions found.")
        return 0

    lines: list[str] = []

    n_y = int((valid["manual_decision"] == "Y").sum())
    n_n = int((valid["manual_decision"] == "N").sum())
    overall_acc = 100.0 * n_y / max(1, n_y + n_n)
    lines.append(f"Overall accuracy: {overall_acc:.1f}%  ({n_y} correct / {n_y + n_n} reviewed)")

    lines.append("")
    lines.append("Per-class accuracy:")
    lines.append(f"  {'class':<14} {'reviewed':>8} {'correct':>8} {'accuracy':>10}")
    lines.append("  " + "-" * 44)
    for cls, grp in valid.groupby("class_shape"):
        n = len(grp)
        c = int((grp["manual_decision"] == "Y").sum())
        a = 100.0 * c / max(1, n)
        lines.append(f"  {cls:<14} {n:>8d} {c:>8d} {a:>9.1f}%")

    lines.append("")
    lines.append("Accuracy by confidence band:")
    lines.append(f"  {'band':<18} {'reviewed':>8} {'correct':>8} {'accuracy':>10}")
    lines.append("  " + "-" * 48)
    bands = [
        ("conf < 0.10", lambda c: c < 0.10),
        ("0.10 <= conf < 0.30", lambda c: (c >= 0.10) & (c < 0.30)),
        ("conf >= 0.30", lambda c: c >= 0.30),
    ]
    for label, mask_fn in bands:
        sub = valid[valid["class_confidence"].apply(mask_fn)]
        n = len(sub)
        c = int((sub["manual_decision"] == "Y").sum())
        a = 100.0 * c / max(1, n) if n else 0.0
        lines.append(f"  {label:<18} {n:>8d} {c:>8d} {a:>9.1f}%")

    text = "\n".join(lines)
    print(text)

    if args.out_summary:
        args.out_summary.parent.mkdir(parents=True, exist_ok=True)
        args.out_summary.write_text(text + "\n", encoding="utf-8")
        log.info("Wrote: %s", args.out_summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
