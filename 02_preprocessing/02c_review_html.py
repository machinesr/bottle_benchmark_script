"""
Step 2c — Generate review HTML for Step 2 decisions
====================================================

Produces a single self-contained HTML page that lets you visually inspect:
  1. ALL rejected models (is_bottle=False) — to verify nothing legit was dropped
  2. ALL borderline models — close to thresholds, worth a manual look
  3. A random sample of accepted models (configurable %) — sanity check

The page embeds all preview images as base64 (no relative-path issues — open
it from anywhere, including via Windows Explorer if your data lives in WSL).

Usage:
    python 02c_review_html.py \
        --manifest    metadata/02_category_verification.csv \
        --out_html    metadata/02_review_borderline.html \
        --sample_pct  5

Open the resulting HTML in your browser. Each model shows:
  - 4-view preview grid
  - source / model_id
  - score_pos, score_neg, margin
  - top matched positive prompt and top matched negative prompt
  - a button-y span you click if you disagree (manual override comes next)

(Manual overrides are not yet wired through — for now the review page is a
read-only sanity check. If you find systematic errors, you adjust thresholds
and re-run Step 2b.)
"""

from __future__ import annotations

import argparse
import base64
import logging
import sys
from pathlib import Path

import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("step2c")


def _img_data_uri(path: Path) -> str:
    """Encode a PNG as a base64 data URI for embedding."""
    if not path.is_file():
        return ""
    try:
        b = path.read_bytes()
        return f"data:image/png;base64,{base64.b64encode(b).decode('ascii')}"
    except Exception:
        return ""


def _model_card(row: pd.Series) -> str:
    """Render one model as a card div."""
    img_uri = _img_data_uri(Path(row["preview_path"])) if row.get("preview_path") else ""
    img_html = (
        f'<img src="{img_uri}" alt="preview" style="max-width:100%; height:auto;">'
        if img_uri
        else '<div style="background:#222;color:#888;height:120px;line-height:120px;text-align:center;">no preview</div>'
    )
    return f"""
    <div class="card">
      {img_html}
      <div class="meta">
        <div class="ids"><b>{row["source"]}</b> / {row["model_id"]}</div>
        <div>pos=<b>{row["score_pos"]:.3f}</b> neg=<b>{row["score_neg"]:.3f}</b> margin=<b>{row["margin"]:+.3f}</b></div>
        <div class="prompt">+ "{row["top_pos_prompt"]}"</div>
        <div class="prompt">– "{row["top_neg_prompt"]}"</div>
      </div>
    </div>
    """


def _section(title: str, rows: pd.DataFrame, max_show: int | None = None) -> str:
    if max_show is not None and len(rows) > max_show:
        rows = rows.head(max_show)
        truncated_note = f"<p>(showing first {max_show} of {len(rows)})</p>"
    else:
        truncated_note = ""
    if len(rows) == 0:
        return f"<h2>{title} (0)</h2><p>None.</p>"
    cards = "\n".join(_model_card(r) for _, r in rows.iterrows())
    return f"""
    <h2>{title} ({len(rows)})</h2>
    {truncated_note}
    <div class="grid">{cards}</div>
    """


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--manifest", required=True, type=Path, help="metadata/02_category_verification.csv (or .preview.csv)"
    )
    ap.add_argument("--out_html", required=True, type=Path, help="output HTML path (or template if --per_source)")
    ap.add_argument(
        "--sample_pct", type=float, default=2.0, help="random %% of accepted bottles to include for sanity-check"
    )
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--max_per_section", type=int, default=400, help="cap items per section (HTML size = ~50KB per item)"
    )
    ap.add_argument("--per_source", action="store_true", help="emit one HTML per source (smaller, easier to open)")
    ap.add_argument(
        "--source", default=None, help="filter to a single source (objaverse/sketchfab/shapenet/thingiverse)"
    )
    ap.add_argument(
        "--only_section", choices=["rejected", "borderline", "accepted"], default=None, help="render just one section"
    )
    ap.add_argument(
        "--reverse",
        action="store_true",
        help="for rejected: show the LEAST-rejected first (closest to threshold). Use this to find false rejects.",
    )
    args = ap.parse_args()

    df = pd.read_csv(args.manifest)
    valid = df["error_msg"].fillna("") == ""
    df = df[valid]
    log.info("Loaded manifest: %d valid rows (after dropping render/CLIP failures)", len(df))

    if args.source:
        df = df[df["source"] == args.source]
        log.info("Filtered to source=%s: %d rows", args.source, len(df))

    if args.per_source:
        sources = sorted(df["source"].unique())
        for src in sources:
            sub = df[df["source"] == src]
            out_path = args.out_html.with_name(args.out_html.stem + f"_{src}" + args.out_html.suffix)
            _write_html_for(sub, out_path, args)
        return 0
    else:
        _write_html_for(df, args.out_html, args)
        return 0


def _write_html_for(df: pd.DataFrame, out_path: Path, args) -> None:
    rejected = df[df["status"] == "rejected_not_bottle"].sort_values("margin", ascending=not args.reverse)
    borderline = df[(df.get("borderline", False) == True) & (df["status"] == "kept")].sort_values("margin")
    accepted = df[df["status"] == "kept"]

    n_sample = max(0, int(len(accepted) * args.sample_pct / 100))
    sample_acc = (
        accepted.sample(n=min(n_sample, len(accepted)), random_state=args.seed) if n_sample > 0 else accepted.iloc[0:0]
    )

    sections = {
        "rejected": ("Rejected (is_bottle=False) — sorted by margin (worst/strongest reject first)", rejected),
        "borderline": ("Borderline accepted — close to threshold, sorted by margin", borderline),
        "accepted": ("Random sample of accepted bottles — sanity check", sample_acc),
    }

    if args.only_section:
        sections = {k: v for k, v in sections.items() if k == args.only_section}

    log.info("Sections to render: %s", {k: len(v[1]) for k, v in sections.items()})

    style = """
    body { font-family: -apple-system, system-ui, sans-serif; background:
           margin:20px; }
    h1 { color:
    h2 { color:
    .summary { background:
               border:1px solid 
    .grid { display:grid; grid-template-columns:repeat(auto-fill, minmax(280px,1fr));
            gap:14px; }
    .card { background:
            font-size:12px; }
    .card .meta { padding:6px 4px 2px; line-height:1.5; }
    .card .ids { color:
    .card .prompt { color:
    .note { color:
    """

    summary_html = f"""
    <div class="summary">
      <div><b>Total valid:</b> {len(df)}</div>
      <div><b>Accepted as bottle:</b> {len(accepted)} ({100 * len(accepted) / max(1, len(df)):.1f}%)</div>
      <div><b>Rejected as not-bottle:</b> {len(rejected)} ({100 * len(rejected) / max(1, len(df)):.1f}%)</div>
      <div><b>Borderline (in review):</b> {len(borderline)}</div>
      <div><b>Random sample of accepted (in review):</b> {len(sample_acc)} ({args.sample_pct}%)</div>
      <div class="note">Sections capped at {args.max_per_section} items each.</div>
    </div>
    """

    section_html = ""
    for _, (title, rows) in sections.items():
        section_html += _section(title, rows, args.max_per_section)

    html = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>Step 2 review</title>
<style>{style}</style></head><body>
<h1>Step 2 — CLIP bottle classification review</h1>
{summary_html}
{section_html}
</body></html>
"""

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")
    log.info("Wrote review HTML: %s (%.1f MB)", out_path, out_path.stat().st_size / 1024**2)


if __name__ == "__main__":
    sys.exit(main())
