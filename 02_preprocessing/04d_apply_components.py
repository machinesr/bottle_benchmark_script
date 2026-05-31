"""
Step 4d — Apply component review decisions
============================================

Reads 04c_component_review.csv (Y/N/U decisions on components from 04b).

For each parent multi-object model:
  - Original parent is REMOVED from the kept set (status -> 'rejected_split')
  - For each accepted (Y) component: a NEW model_id is added to the manifest
    with status='kept'. The component GLB is symlinked into data/filtered/.
  - N and U components are dropped (no symlink, status='rejected_component_not_bottle')

Single-object models (is_multi_object=False) pass through unchanged.

After this step, you may want to run dedup again against the new components —
04e (separate script) handles that.

Usage:
    python 04d_apply_components.py \
        --manifest_in     metadata/03_duplicates_final.csv \
        --detection       metadata/04a_multi_object_detection.csv \
        --component_scores metadata/04b_component_scores.csv \
        --review          metadata/04c_component_review.csv \
        --components_dir  data/components \
        --filtered_dir    data/filtered \
        --out_manifest    metadata/04_components_applied.csv \
        --treat_unsure    rejected
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("step4d")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--manifest_in",
        required=True,
        type=Path,
        help="metadata/03_duplicates_final.csv (or whatever upstream manifest)",
    )
    ap.add_argument("--detection", required=True, type=Path, help="metadata/04a_multi_object_detection.csv")
    ap.add_argument("--component_scores", required=True, type=Path, help="metadata/04b_component_scores.csv")
    ap.add_argument(
        "--review", required=True, type=Path, help="metadata/04c_component_review.csv (exported from 04c HTML)"
    )
    ap.add_argument(
        "--components_dir", required=True, type=Path, help="data/components (where 04b wrote the split GLBs)"
    )
    ap.add_argument("--filtered_dir", required=True, type=Path)
    ap.add_argument("--out_manifest", required=True, type=Path)
    ap.add_argument("--treat_unsure", choices=["kept", "rejected"], default="rejected")
    ap.add_argument("--dry_run", action="store_true")
    args = ap.parse_args()

    manif = pd.read_csv(args.manifest_in)
    det = pd.read_csv(args.detection)
    comps = pd.read_csv(args.component_scores)
    review = pd.read_csv(args.review)

    log.info("In manifest: %d rows (%d kept)", len(manif), int((manif["status"] == "kept").sum()))
    log.info("Multi-object parents: %d", int(det["is_multi_object"].sum()))
    log.info("Components scored: %d", len(comps))
    if "manual_decision" in review.columns:
        n_dec = int(review["manual_decision"].fillna("").astype(str).isin(["Y", "N", "U"]).sum())
        log.info("Review decisions: %d", n_dec)

    if "manual_decision" in review.columns:
        tally = review["manual_decision"].fillna("").value_counts()
        log.info("\nDecision tally:\n%s", tally.to_string())

    dec_map = {
        r.component_id: r.manual_decision
        for r in review.itertuples()
        if isinstance(getattr(r, "manual_decision", ""), str) and r.manual_decision in ("Y", "N", "U")
    }

    multi_parents = {(r.source, r.model_id) for r in det[det["is_multi_object"] == True].itertuples()}

    out = manif.copy()
    out["status_pre_4d"] = out["status"]

    for src, mid in multi_parents:
        mask = (out["source"] == src) & (out["model_id"] == mid)
        if mask.any() and out.loc[mask, "status"].iloc[0] == "kept":
            out.loc[mask, "status"] = "rejected_split"

    new_rows = []
    n_y = n_n = n_u = n_missing = 0
    component_meta = {r.component_id: r for r in comps.itertuples()}

    for cid, dec in dec_map.items():
        c = component_meta.get(cid)
        if c is None:
            n_missing += 1
            continue
        if dec == "Y" or (dec == "U" and args.treat_unsure == "kept"):
            new_rows.append(
                {
                    "source": c.parent_source,
                    "model_id": c.component_id,
                    "raw_path": "(component split)",
                    "std_path": str(c.component_path),
                    "raw_format": "glb",
                    "n_vertices": 0,
                    "n_faces": int(c.n_faces),
                    "has_uv": False,
                    "has_texture": False,
                    "n_components": -1,
                    "raw_bbox_x": 0,
                    "raw_bbox_y": 0,
                    "raw_bbox_z": 0,
                    "raw_bbox_max_extent": 0,
                    "sibling_variants_discarded": 0,
                    "status": "kept",
                    "error_msg": "from_component_split",
                    "manual_decision": dec,
                    "parent_model_id": c.parent_model_id,
                    "score_pos": float(c.score_pos),
                    "score_neg": float(c.score_neg),
                    "margin": float(c.margin),
                }
            )
            n_y += 1 if dec == "Y" else 0
            n_u += 1 if dec == "U" else 0
        elif dec == "N":
            n_n += 1
        elif dec == "U" and args.treat_unsure == "rejected":
            n_u += 1

    log.info(
        "Components: kept=%d, rejected_N=%d, U=%d (treated as %s), missing=%d",
        n_y + (n_u if args.treat_unsure == "kept" else 0),
        n_n,
        n_u,
        args.treat_unsure,
        n_missing,
    )

    if new_rows:
        new_df = pd.DataFrame(new_rows)
        for col in out.columns:
            if col not in new_df.columns:
                new_df[col] = ""
        for col in new_df.columns:
            if col not in out.columns:
                out[col] = ""
        out = pd.concat([out, new_df[out.columns.tolist()]], ignore_index=True)

    log.info("\nFinal status summary:")
    log.info("\n%s", out.groupby(["source", "status"]).size().unstack(fill_value=0).to_string())
    log.info("Final kept: %d", int((out["status"] == "kept").sum()))

    if args.dry_run:
        preview = args.out_manifest.with_suffix(".preview.csv")
        preview.parent.mkdir(parents=True, exist_ok=True)
        out.to_csv(preview, index=False)
        log.info("--dry_run preview: %s", preview)
        return 0

    args.out_manifest.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out_manifest, index=False)
    log.info("Wrote: %s", args.out_manifest)

    n_removed = n_added = n_skipped = 0
    for src, mid in multi_parents:
        link = args.filtered_dir / src / f"{mid}.glb"
        if link.exists() or link.is_symlink():
            try:
                link.unlink()
                n_removed += 1
            except Exception as e:
                log.warning("could not remove %s: %s", link, e)

    for r in new_rows:
        link = args.filtered_dir / r["source"] / f"{r['model_id']}.glb"
        link.parent.mkdir(parents=True, exist_ok=True)
        target = Path(r["std_path"]).resolve()
        if not target.is_file():
            log.warning("component file missing: %s", target)
            n_skipped += 1
            continue
        if link.exists() or link.is_symlink():
            try:
                link.unlink()
            except Exception:
                pass
        try:
            os.symlink(target, link)
            n_added += 1
        except Exception as e:
            log.warning("could not symlink %s: %s", link, e)

    log.info(
        "filtered/: parent symlinks removed=%d, component symlinks added=%d, skipped=%d", n_removed, n_added, n_skipped
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
