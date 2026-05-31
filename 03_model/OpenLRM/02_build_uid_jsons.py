"""
Convert metadata/08_splits.csv into OpenLRM-style train/val UID JSON files.

OpenLRM's loader expects a JSON list like:
    ["source_a/model_id_001", "source_a/model_id_002", ...]
where each entry is a relative path under root_dirs/.

We hold out test split entirely (used later for benchmark evaluation, not training).
"""

import argparse
import json
from pathlib import Path

import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="metadata/08_splits.csv")
    ap.add_argument("--out_dir", default="metadata/openlrm")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.csv)
    needed = {"source", "model_id", "split"}
    missing = needed - set(df.columns)
    if missing:
        raise ValueError(f"CSV missing columns: {missing}")

    df["uid"] = df["source"].astype(str) + "/" + df["model_id"].astype(str)

    for split_name, fname in [("train", "train_uids.json"), ("val", "val_uids.json"), ("test", "test_uids.json")]:
        uids = df.loc[df["split"] == split_name, "uid"].tolist()
        with open(out_dir / fname, "w") as f:
            json.dump(uids, f, indent=2)
        print(f"{fname}: {len(uids)} objects")

    print(f"Wrote splits to {out_dir.resolve()}")


if __name__ == "__main__":
    main()
