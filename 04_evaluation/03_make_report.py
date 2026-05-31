"""
Aggregate per-(object, view) metrics into paper-ready report tables.

Inputs:
    metrics CSV (from 02_run_metrics.py) with columns:
        source, model_id, view_id, class_shape,
        iou, chamfer_l1, normal_consistency,
        status, elapsed_s

Outputs (written next to the input CSV):
    report_aggregate.csv      Per-object primary: overall mean/std for the 3 metrics
    report_stratified.csv     Per-object, broken down by class_shape
    report_per_view.csv       Per-view secondary: overall + stratified raw rows
    report_failures.csv       Objects with any failed views (paper limitations section)
    report_summary.md         Markdown tables ready to paste into the paper

Per-object aggregation (primary, matches LRM-family benchmark conventions):
    Each object contributes one (iou, chamfer, nc) triple = mean over its
    successful views. Then we mean/std across objects.

Per-view aggregation (secondary, appendix):
    Treats each (object, view) as an independent sample. Larger N but
    conflates object-difficulty and view-difficulty variance.

Run from project root:
    python scripts/04_evaluation/03_make_report.py \\
        --metrics_csv data/eval/openlrm/metrics.csv \\
        --model_name OpenLRM
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger(__name__)


CLASS_DEFINITIONS = {
    "straight": "parallel sides — cylinders, simple boxes",
    "tapered": "narrows uniformly toward top — wine bottles, beer bottles",
    "contoured": "pronounced curves, pinched waist — hourglass, Coke bottle",
    "bulb": "wide round body + dramatically narrow neck — decanters, flasks",
    "other": "irregular silhouette — sculpted novelty, animal shapes",
}

CLASS_ORDER = ["straight", "tapered", "contoured", "bulb", "other"]

METRIC_COLS = ["iou", "chamfer_l1", "normal_consistency"]
METRIC_DIRECTION = {
    "iou": "↑",
    "chamfer_l1": "↓",
    "normal_consistency": "↑",
}


def _per_object(df_ok: pd.DataFrame) -> pd.DataFrame:
    """
    Collapse per-view rows to per-object rows by averaging successful views.
    Returns one row per (source, model_id) with the 3 averaged metrics + class.
    """
    grouped = df_ok.groupby(["source", "model_id"], as_index=False).agg(
        iou=("iou", "mean"),
        chamfer_l1=("chamfer_l1", "mean"),
        normal_consistency=("normal_consistency", "mean"),
        n_views=("view_id", "count"),
        class_shape=("class_shape", "first"),
    )
    return grouped


def _stats_block(df: pd.DataFrame, metric_cols: list[str]) -> pd.DataFrame:
    """
    Compute mean / std / median / min / max / N for a set of metrics.
    Returns a long-format DataFrame ready to concat / write.
    """
    out = {}
    for col in metric_cols:
        s = df[col].dropna()
        out[col] = {
            "mean": float(s.mean()) if len(s) else float("nan"),
            "std": float(s.std()) if len(s) else float("nan"),
            "median": float(s.median()) if len(s) else float("nan"),
            "min": float(s.min()) if len(s) else float("nan"),
            "max": float(s.max()) if len(s) else float("nan"),
            "n": int(len(s)),
        }
    return pd.DataFrame(out).T.reset_index().rename(columns={"index": "metric"})


def _fmt(v: float, ndigits: int = 4) -> str:
    if pd.isna(v):
        return "—"
    return f"{v:.{ndigits}f}"


def build_per_object_overall(per_obj: pd.DataFrame) -> pd.DataFrame:
    """One row per metric. Stats across all objects."""
    block = _stats_block(per_obj, METRIC_COLS)
    block.insert(0, "stratum", "overall")
    return block


def build_per_object_stratified(per_obj: pd.DataFrame) -> pd.DataFrame:
    """One row per (class_shape, metric). Stats within each class."""
    parts = []
    for cls in CLASS_ORDER:
        sub = per_obj[per_obj["class_shape"] == cls]
        if len(sub) == 0:
            continue
        block = _stats_block(sub, METRIC_COLS)
        block.insert(0, "class_shape", cls)
        parts.append(block)
    if not parts:
        return pd.DataFrame()
    return pd.concat(parts, ignore_index=True)


def build_per_view_overall(df_ok: pd.DataFrame) -> pd.DataFrame:
    block = _stats_block(df_ok, METRIC_COLS)
    block.insert(0, "stratum", "overall")
    return block


def build_per_view_stratified(df_ok: pd.DataFrame) -> pd.DataFrame:
    parts = []
    for cls in CLASS_ORDER:
        sub = df_ok[df_ok["class_shape"] == cls]
        if len(sub) == 0:
            continue
        block = _stats_block(sub, METRIC_COLS)
        block.insert(0, "class_shape", cls)
        parts.append(block)
    if not parts:
        return pd.DataFrame()
    return pd.concat(parts, ignore_index=True)


def build_failures_report(df: pd.DataFrame) -> pd.DataFrame:
    """
    One row per failed (object, view). Useful for the limitations section.
    """
    failed = df[df["status"] != "ok"].copy()
    if len(failed) == 0:
        return pd.DataFrame(columns=["source", "model_id", "view_id", "class_shape", "status"])
    # Group failure-reason summary
    return (
        failed[["source", "model_id", "view_id", "class_shape", "status"]]
        .sort_values(["source", "model_id", "view_id"])
        .reset_index(drop=True)
    )


def _md_table_overall(per_obj_overall: pd.DataFrame, per_view_overall: pd.DataFrame, model_name: str) -> str:
    """
    | Metric | Direction | Per-object mean ± std | Per-view mean ± std |
    """
    lines = [
        f"### {model_name} — Overall (test set)",
        "",
        "| Metric | Direction | Per-object mean ± std | Per-view mean ± std | N (obj) | N (view) |",
        "|---|---|---|---|---|---|",
    ]
    obj_n = int(per_obj_overall.iloc[0]["n"]) if not per_obj_overall.empty else 0
    view_n = int(per_view_overall.iloc[0]["n"]) if not per_view_overall.empty else 0
    for col in METRIC_COLS:
        obj_row = per_obj_overall[per_obj_overall["metric"] == col]
        view_row = per_view_overall[per_view_overall["metric"] == col]
        if obj_row.empty or view_row.empty:
            continue
        obj_m, obj_s = obj_row.iloc[0]["mean"], obj_row.iloc[0]["std"]
        view_m, view_s = view_row.iloc[0]["mean"], view_row.iloc[0]["std"]
        direction = METRIC_DIRECTION[col]
        lines.append(
            f"| {col} | {direction} | "
            f"{_fmt(obj_m)} ± {_fmt(obj_s)} | "
            f"{_fmt(view_m)} ± {_fmt(view_s)} | "
            f"{obj_n} | {view_n} |"
        )
    return "\n".join(lines)


def _md_table_stratified(per_obj_strat: pd.DataFrame, model_name: str) -> str:
    """
    | Class | N | IoU ↑ (mean±std) | Chamfer-L1 ↓ | NC ↑ |
    """
    if per_obj_strat.empty:
        return f"### {model_name} — Stratified by class\n\n(no data)"

    lines = [
        f"### {model_name} — Stratified by class (per-object aggregation)",
        "",
        "| Class | Definition | N | IoU ↑ (mean±std) | Chamfer-L1 ↓ (mean±std) | NC ↑ (mean±std) |",
        "|---|---|---|---|---|---|",
    ]
    for cls in CLASS_ORDER:
        cls_rows = per_obj_strat[per_obj_strat["class_shape"] == cls]
        if cls_rows.empty:
            continue
        defn = CLASS_DEFINITIONS.get(cls, "")
        iou_row = cls_rows[cls_rows["metric"] == "iou"].iloc[0]
        chm_row = cls_rows[cls_rows["metric"] == "chamfer_l1"].iloc[0]
        nc_row = cls_rows[cls_rows["metric"] == "normal_consistency"].iloc[0]
        n_obj = int(iou_row["n"])
        lines.append(
            f"| {cls} | {defn} | {n_obj} | "
            f"{_fmt(iou_row['mean'])} ± {_fmt(iou_row['std'])} | "
            f"{_fmt(chm_row['mean'])} ± {_fmt(chm_row['std'])} | "
            f"{_fmt(nc_row['mean'])} ± {_fmt(nc_row['std'])} |"
        )
    return "\n".join(lines)


def _md_failures_summary(failures: pd.DataFrame, total_rows: int) -> str:
    n_fail = len(failures)
    if n_fail == 0:
        return "### Failures\n\nAll evaluations succeeded."

    n_fail_objects = failures[["source", "model_id"]].drop_duplicates().shape[0]
    pct = 100 * n_fail / total_rows
    top_reasons = failures["status"].value_counts().head(5)
    reason_block = "\n".join(
        f"  - `{reason[:80]}{'...' if len(reason) > 80 else ''}`: {count} occurrences"
        for reason, count in top_reasons.items()
    )
    return (
        "### Failures\n\n"
        f"- Failed rows: **{n_fail} / {total_rows}** ({pct:.1f}%)\n"
        f"- Distinct objects affected: **{n_fail_objects}**\n"
        f"(same GT GLB unsupportable across all views).\n"
        f"- Top failure modes:\n{reason_block}\n"
    )


def build_markdown_report(
    per_obj_overall: pd.DataFrame,
    per_obj_strat: pd.DataFrame,
    per_view_overall: pd.DataFrame,
    per_view_strat: pd.DataFrame,
    failures: pd.DataFrame,
    total_rows: int,
    model_name: str,
) -> str:
    parts = [
        f"# Eval Report: {model_name}",
        "",
        "Single-view 3D reconstruction on the curated bottle test set.",
        "",
        "Metrics: **Volumetric IoU** (↑ better, primary), **Chamfer-L1** (↓ better), "
        "**Normal Consistency** (↑ better).",
        "",
        _md_table_overall(per_obj_overall, per_view_overall, model_name),
        "",
        _md_table_stratified(per_obj_strat, model_name),
        "",
        f"### {model_name} — Per-view secondary (overall)",
        "",
        "Per-view treats each (object, view) as an independent sample. "
        "Useful as appendix / supplementary; primary numbers above are per-object.",
        "",
    ]
    if not per_view_overall.empty:
        parts.append("| Metric | Direction | Mean ± std | Median | N |")
        parts.append("|---|---|---|---|---|")
        for col in METRIC_COLS:
            row = per_view_overall[per_view_overall["metric"] == col]
            if row.empty:
                continue
            r = row.iloc[0]
            parts.append(
                f"| {col} | {METRIC_DIRECTION[col]} | "
                f"{_fmt(r['mean'])} ± {_fmt(r['std'])} | {_fmt(r['median'])} | {int(r['n'])} |"
            )
        parts.append("")
    parts.append(_md_failures_summary(failures, total_rows))
    return "\n".join(parts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--metrics_csv", required=True, type=Path, help="Per-(object, view) metrics CSV from 02_run_metrics.py"
    )
    ap.add_argument("--model_name", default="OpenLRM", help="Used in markdown report headings.")
    ap.add_argument(
        "--out_dir", default=None, type=Path, help="Where to write reports. Default: same dir as metrics_csv."
    )
    args = ap.parse_args()

    out_dir = args.out_dir if args.out_dir is not None else args.metrics_csv.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.metrics_csv)
    log.info(f"Loaded {len(df)} rows from {args.metrics_csv}")
    df_ok = df[df["status"] == "ok"].copy()
    log.info(f"  ok rows: {len(df_ok)}")
    log.info(f"  failed rows: {len(df) - len(df_ok)}")

    n_unknown = (df_ok["class_shape"] == "unknown").sum()
    if n_unknown:
        log.warning(f"  {n_unknown} rows have class_shape=unknown — check classification CSV coverage")

    per_obj = _per_object(df_ok)
    log.info(f"  per-object rows: {len(per_obj)}")
    per_obj_overall = build_per_object_overall(per_obj)
    per_obj_strat = build_per_object_stratified(per_obj)

    per_view_overall = build_per_view_overall(df_ok)
    per_view_strat = build_per_view_stratified(df_ok)

    failures = build_failures_report(df)

    per_obj_overall.to_csv(out_dir / "report_aggregate.csv", index=False)
    per_obj_strat.to_csv(out_dir / "report_stratified.csv", index=False)

    per_view_combined = pd.concat(
        [
            per_view_overall.assign(class_shape="overall"),
            per_view_strat,
        ],
        ignore_index=True,
    )
    per_view_combined.to_csv(out_dir / "report_per_view.csv", index=False)

    failures.to_csv(out_dir / "report_failures.csv", index=False)

    md = build_markdown_report(
        per_obj_overall=per_obj_overall,
        per_obj_strat=per_obj_strat,
        per_view_overall=per_view_overall,
        per_view_strat=per_view_strat,
        failures=failures,
        total_rows=len(df),
        model_name=args.model_name,
    )
    with open(out_dir / "report_summary.md", "w") as f:
        f.write(md)

    log.info("Wrote:")
    for f in [
        "report_aggregate.csv",
        "report_stratified.csv",
        "report_per_view.csv",
        "report_failures.csv",
        "report_summary.md",
    ]:
        log.info(f"  {out_dir / f}")

    print()
    print("=" * 80)
    print(md)
    print("=" * 80)


if __name__ == "__main__":
    main()
