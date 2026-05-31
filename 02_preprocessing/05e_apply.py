"""
Step 5e (apply) — apply duplicate-pair review decisions
=========================================================

Reads:
  --manifest_in  : metadata/05_normalization.csv  (post-Step-5)
  --pairs        : metadata/05e_duplicate_pairs.csv  (auto-found pairs)
  --review       : metadata/05e_pairs_review.csv  (manual D/K decisions)

For each pair:
  D = real duplicate -> reject the lower-face-count member
  K = false positive -> keep both
  blank = unreviewed -> default behavior controlled by --treat_unreviewed
        : 'reject' (default — trust the auto pipeline) drops the loser
        : 'keep'   keeps both (conservative)

Writes:
  metadata/05e_redup.csv  — final manifest with rejections applied

Also removes the rejected GLBs from data/normalized/.

Usage:
    python 05e_apply.py \
        --manifest_in     metadata/05_normalization.csv \
        --pairs           metadata/05e_duplicate_pairs.csv \
        --review          metadata/05e_pairs_review.csv \
        --normalized_dir  data/normalized \
        --out_manifest    metadata/05e_redup.csv \
        [--treat_unreviewed reject|keep] [--dry_run]

If --review is omitted, all auto-detected pairs are applied as 'D'
(equivalent to running 05e_redup.py without manual review).
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("step5e_apply")


class DSU:
    def __init__(self, keys):
        self.p = {k: k for k in keys}

    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[ra] = rb


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest_in", required=True, type=Path)
    ap.add_argument("--pairs", required=True, type=Path)
    ap.add_argument(
        "--review", type=Path, default=None, help="optional manual review CSV; without this, all pairs are applied as D"
    )
    ap.add_argument("--normalized_dir", required=True, type=Path)
    ap.add_argument("--out_manifest", required=True, type=Path)
    ap.add_argument("--treat_unreviewed", choices=["reject", "keep"], default="reject")
    ap.add_argument("--dry_run", action="store_true")
    args = ap.parse_args()

    manif = pd.read_csv(args.manifest_in)
    pairs = pd.read_csv(args.pairs)
    log.info("Manifest in: %d rows (%d kept)", len(manif), int((manif["status"] == "kept").sum()))
    log.info("Auto-found pairs: %d", len(pairs))

    dec_map: dict[tuple[tuple[str, str], tuple[str, str]], str] = {}
    if args.review is not None and args.review.is_file():
        rev = pd.read_csv(args.review)
        log.info("Manual review rows: %d", len(rev))
        for r in rev.itertuples(index=False):
            d = str(getattr(r, "manual_decision", "") or "").strip().upper()
            if d not in ("D", "K"):
                continue
            ka = (r.source_a, r.model_id_a)
            kb = (r.source_b, r.model_id_b)

            key = tuple(sorted([ka, kb]))
            dec_map[key] = d
        from collections import Counter

        c = Counter(dec_map.values())
        log.info("Decision tally: %s", dict(c))
    else:
        log.info("No --review supplied — treating all auto pairs as D (full auto)")

    resolved_pairs: list[tuple[tuple[str, str], tuple[str, str], int, int]] = []
    n_d = n_k = n_unreviewed = 0
    for r in pairs.itertuples(index=False):
        ka = (r.source_a, r.model_id_a)
        kb = (r.source_b, r.model_id_b)
        nk = tuple(sorted([ka, kb]))
        d = dec_map.get(nk, "")
        if not d:
            d = "D" if args.treat_unreviewed == "reject" else "K"
            n_unreviewed += 1
        if d == "D":
            n_d += 1
            resolved_pairs.append((ka, kb, int(r.n_faces_a), int(r.n_faces_b)))
        else:
            n_k += 1
    log.info("Resolved: D=%d, K=%d (unreviewed counted as %s = %d)", n_d, n_k, args.treat_unreviewed, n_unreviewed)

    nodes = set()
    for ka, kb, _, _ in resolved_pairs:
        nodes.add(ka)
        nodes.add(kb)
    dsu = DSU(nodes)
    for ka, kb, _, _ in resolved_pairs:
        dsu.union(ka, kb)

    clusters: dict[tuple[str, str], list[tuple[str, str]]] = defaultdict(list)
    for n in nodes:
        clusters[dsu.find(n)].append(n)

    nf_lookup: dict[tuple[str, str], int] = {}
    for r in manif.itertuples(index=False):
        try:
            nf_lookup[(r.source, r.model_id)] = int(r.n_faces or 0)
        except Exception:
            nf_lookup[(r.source, r.model_id)] = 0

    for ka, kb, fa, fb in resolved_pairs:
        if nf_lookup.get(ka, 0) <= 0:
            nf_lookup[ka] = fa
        if nf_lookup.get(kb, 0) <= 0:
            nf_lookup[kb] = fb

    rejected: set[tuple[str, str]] = set()
    winner_of: dict[tuple[str, str], str] = {}
    n_singleton = 0
    n_multi = 0
    for cid, members in clusters.items():
        if len(members) == 1:
            n_singleton += 1
            continue
        n_multi += 1
        winner = max(members, key=lambda m: nf_lookup.get(m, 0))
        for m in members:
            if m != winner:
                rejected.add(m)
                winner_of[m] = winner[1]

    log.info("Multi-clusters: %d (singletons: %d). Rejected models: %d", n_multi, n_singleton, len(rejected))

    out = manif.copy()
    out["status_pre_5e"] = out["status"]
    if "redup_winner_id" not in out.columns:
        out["redup_winner_id"] = ""

    n_marked = 0
    n_removed = 0
    for i, row in out.iterrows():
        key = (row["source"], row["model_id"])
        if key in rejected and row["status"] == "kept":
            out.at[i, "status"] = "rejected_duplicate_post_step5"
            out.at[i, "redup_winner_id"] = winner_of.get(key, "")
            n_marked += 1
            if not args.dry_run:
                glb = args.normalized_dir / row["source"] / f"{row['model_id']}.glb"
                if glb.exists() or glb.is_symlink():
                    try:
                        glb.unlink()
                        n_removed += 1
                    except Exception as e:
                        log.warning("could not remove %s: %s", glb, e)

    log.info("Rows marked rejected_duplicate_post_step5: %d  (GLBs removed: %d)", n_marked, n_removed)

    log.info("\nFinal status × source breakdown:")
    log.info("\n%s", out.groupby(["source", "status"]).size().unstack(fill_value=0).to_string())
    log.info("Final kept: %d", int((out["status"] == "kept").sum()))

    out_path = args.out_manifest
    if args.dry_run:
        out_path = out_path.with_suffix(".preview.csv")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False)
    log.info("Wrote: %s", out_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
