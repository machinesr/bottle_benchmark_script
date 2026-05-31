"""
Step 8a — Train/Val/Test split (stratified by class, 70/15/15, seed=42)
==========================================================================

Reads metadata/07_classification.csv and assigns each kept model to one of
{train, val, test}. Stratification is per-class (5 classes), with a fixed
70/15/15 ratio achieved by deterministic shuffle + slice using seed 42.

The split is class-balanced. Source distribution falls out naturally — the
test set will contain models from all 4 sources at roughly the same
proportions as the input data.

Output: metadata/08_splits.csv
  columns: source, model_id, class_shape, class_confidence, split

Convention:
  train  = 70%  used to fit model parameters
  val    = 15%  used during training for early stopping / model selection
  test   = 15%  held out, used ONLY for final benchmark metrics

Usage:
    python 08_split_train_eval.py \
        --classification metadata/07_classification.csv \
        --out_csv        metadata/08_splits.csv \
        [--seed 42]
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger("step8a")


CLASSES = ["bulb", "contoured", "other", "straight", "tapered"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--classification", required=True, type=Path)
    ap.add_argument("--out_csv", required=True, type=Path)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--ratios", type=str, default="0.70,0.15,0.15",
                    help="comma-sep train,val,test ratios (must sum to 1.0)")
    args = ap.parse_args()

    df = pd.read_csv(args.classification)
    df = df[df["error_msg"].fillna("") == ""].copy()
    log.info("Classified rows: %d", len(df))

    ratios = [float(x) for x in args.ratios.split(",")]
    if abs(sum(ratios) - 1.0) > 1e-6 or len(ratios) != 3:
        log.error("Ratios must be 3 values summing to 1.0; got %s", ratios)
        return 1
    r_train, r_val, r_test = ratios
    log.info("Ratios: train=%.2f, val=%.2f, test=%.2f", r_train, r_val, r_test)

    rng = np.random.default_rng(args.seed)

    rows: list[dict] = []
    log.info("\nPer-class allocation:")
    log.info("  %-12s %8s %8s %8s %8s", "class", "total", "train", "val", "test")
    log.info("  " + "-" * 50)
    for cls in CLASSES:
        sub = df[df["class_shape"] == cls].copy()
        n = len(sub)
        if n == 0:
            log.info("  %-12s %8d %8d %8d %8d", cls, 0, 0, 0, 0)
            continue
        
        idx = np.arange(n)
        rng.shuffle(idx)
        sub = sub.iloc[idx].reset_index(drop=True)

        n_train = int(round(n * r_train))
        n_val   = int(round(n * r_val))
        
        n_test  = n - n_train - n_val
        
        if n_test < 0:
            n_train += n_test
            n_test = 0
        log.info("  %-12s %8d %8d %8d %8d", cls, n, n_train, n_val, n_test)

        splits = (["train"] * n_train) + (["val"] * n_val) + (["test"] * n_test)
        for i, row in enumerate(sub.itertuples(index=False)):
            rows.append({
                "source": row.source,
                "model_id": row.model_id,
                "class_shape": row.class_shape,
                "class_confidence": float(row.class_confidence),
                "split": splits[i],
            })

    out = pd.DataFrame(rows)
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out_csv, index=False)
    log.info("\nWrote: %s (%d rows)", args.out_csv, len(out))

    
    log.info("\nSplit totals:")
    log.info("\n%s", out["split"].value_counts().reindex(["train","val","test"]).to_string())

    log.info("\nClass × split:")
    log.info("\n%s", out.groupby(["class_shape","split"]).size().unstack(fill_value=0)
                       .reindex(columns=["train","val","test"]).to_string())

    log.info("\nSource × split:")
    log.info("\n%s", out.groupby(["source","split"]).size().unstack(fill_value=0)
                       .reindex(columns=["train","val","test"]).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())