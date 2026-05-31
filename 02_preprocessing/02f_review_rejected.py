"""
Step 2f — Re-review N + U decisions
====================================

After 02d (initial manual review), this builds a single HTML showing all models
that were rejected (N) or marked unsure (U) across all sources.

Purpose: a final salvage pass. Sometimes during fast review (Y/N/U/Z at speed)
you reject a real bottle by mistake, or U something that's actually clearly a
bottle when seen a second time. This tool catches those.

Controls (single keys):
  Y = flip to bottle (overrides previous N or U)
  N = confirm not a bottle (keep as N)
  U = confirm unsure (keep as U)
  Z = undo last action

The interface is the same as 02d, but operates on the union of N and U decisions
from the per-source CSVs.

After this pass, run 02e_apply_manual.py with the FINAL CSVs.

Usage:
    python 02f_review_rejected.py \
        --manifest          metadata/02_category_verification.csv \
        --decisions_in      metadata/02_manual_*.csv \
        --out_html          metadata/02_rereview.html

When you Export CSV from this page, you get back a SINGLE combined CSV
(02_manual_combined.csv) that REPLACES the per-source CSVs as the input to 02e.
Only the rows that were N/U get touched; Y rows pass through unchanged.
"""

from __future__ import annotations

import argparse
import base64
import json
import logging
import sys
from pathlib import Path

import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("step2f")


def _img_data_uri(path: Path) -> str:
    if not path.is_file():
        return ""
    try:
        b = path.read_bytes()
        return f"data:image/png;base64,{base64.b64encode(b).decode('ascii')}"
    except Exception:
        return ""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--manifest", required=True, type=Path, help="metadata/02_category_verification.csv (with preview_path)"
    )
    ap.add_argument(
        "--decisions_in", required=True, nargs="+", type=Path, help="per-source 02_manual_<source>.csv files"
    )
    ap.add_argument("--out_html", required=True, type=Path)
    args = ap.parse_args()

    dec_frames = []
    for p in args.decisions_in:
        if not p.is_file():
            log.warning("missing: %s", p)
            continue
        d = pd.read_csv(p)
        dec_frames.append(d)
        log.info("Loaded %s: %d rows", p, len(d))
    if not dec_frames:
        log.error("No decision files found")
        return 2
    decisions = pd.concat(dec_frames, ignore_index=True)

    target = decisions[decisions["manual_decision"].isin(["N", "U"])]
    log.info("N+U combined: %d models to re-review", len(target))

    manif = pd.read_csv(args.manifest)

    cols = [
        "source",
        "model_id",
        "preview_path",
        "score_pos",
        "score_neg",
        "margin",
        "top_pos_prompt",
        "top_neg_prompt",
    ]
    have = [c for c in cols if c in manif.columns]
    target = target.merge(manif[have], on=["source", "model_id"], how="left")

    target["_decision_order"] = target["manual_decision"].map({"U": 0, "N": 1}).fillna(2)
    target = target.sort_values(["_decision_order", "margin"], ascending=[True, False]).reset_index(drop=True)

    queue = []
    missing = 0
    for r in target.itertuples():
        uri = (
            _img_data_uri(Path(r.preview_path)) if pd.notna(getattr(r, "preview_path", None)) and r.preview_path else ""
        )
        if not uri:
            missing += 1
        queue.append(
            {
                "source": r.source,
                "model_id": r.model_id,
                "img": uri,
                "score_pos": float(getattr(r, "score_pos", float("nan")))
                if pd.notna(getattr(r, "score_pos", None))
                else None,
                "score_neg": float(getattr(r, "score_neg", float("nan")))
                if pd.notna(getattr(r, "score_neg", None))
                else None,
                "margin": float(getattr(r, "margin", float("nan"))) if pd.notna(getattr(r, "margin", None)) else None,
                "top_pos": str(getattr(r, "top_pos_prompt", ""))
                if pd.notna(getattr(r, "top_pos_prompt", None))
                else "",
                "top_neg": str(getattr(r, "top_neg_prompt", ""))
                if pd.notna(getattr(r, "top_neg_prompt", None))
                else "",
                "prev": r.manual_decision,
            }
        )
    if missing:
        log.warning("%d entries had no preview image", missing)

    y_rows = decisions[decisions["manual_decision"] == "Y"][["source", "model_id"]].copy()
    y_rows["manual_decision"] = "Y"
    passthrough_y = y_rows.to_dict("records")

    storage_key = "bottle_rereview_v1"
    queue_json = json.dumps(queue)
    passthrough_json = json.dumps(passthrough_y)
    storage_key_js = json.dumps(storage_key)

    html = (
        r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>Re-review — N + U salvage pass</title>
<style>
  html, body { margin: 0; padding: 0; background: 
               font-family: -apple-system, system-ui, sans-serif;
               height: 100%; overflow: hidden; }
  
  header { padding: 10px 20px; border-bottom: 1px solid 
  header h1 { margin: 0; font-size: 16px; color: 
  header .stats { float: right; font-size: 13px; color: 
  header .stats b { color: 
  .progress-bar { height: 4px; background: 
  .progress-fill { height: 100%; background: linear-gradient(90deg, 
                   transition: width 200ms; }
  main { flex: 1; display: flex; align-items: center; justify-content: center;
         padding: 20px; min-height: 0; }
  .card { max-width: 1100px; width: 100%; background: 
          border-radius: 12px; padding: 20px; }
  .card .prev-tag { display: inline-block; padding: 2px 8px; border-radius: 4px;
                    font-size: 11px; font-weight: bold; margin-bottom: 8px; }
  .card .prev-tag.N { background: 
  .card .prev-tag.U { background: 
  .card img { width: 100%; max-height: 60vh; object-fit: contain;
              background: 
  .card .info { padding: 12px 4px 0; line-height: 1.6; font-size: 13px;
                display: grid; grid-template-columns: 1fr 1fr; gap: 6px 24px; }
  .card .info .label { color: 
  .card .info .value { color: 
  .card .info .prompt { color: 
  footer { padding: 14px 20px; border-top: 1px solid 
           text-align: center; }
  .keys { display: flex; justify-content: center; gap: 16px; }
  .key { padding: 8px 16px; border-radius: 6px; font-size: 13px;
         border: 1px solid 
  .key b { display: inline-block; width: 22px; height: 22px; line-height: 22px;
           text-align: center; background: 
           margin-right: 8px; font-family: monospace; }
  .key.y { border-color: 
  .key.n { border-color: 
  .key.u { border-color: 
  .key.z { border-color: 
  .toolbar { margin-top: 10px; }
  .toolbar button { padding: 6px 14px; margin: 0 4px; border: 1px solid 
                    border-radius: 4px; background: 
                    cursor: pointer; font-size: 12px; }
  .toolbar button:hover { background: 
  .toolbar button.danger { border-color: 
  .done-banner { text-align: center; padding: 60px 20px; color: 
  .last-action { display: inline-block; margin-left: 10px; font-size: 12px;
                 color: 
</style>
</head><body>
<div id="app">
  <header>
    <h1>Re-review — N + U salvage pass</h1>
    <div class="stats" id="stats"></div>
    <div class="progress-bar"><div class="progress-fill" id="bar" style="width:0%"></div></div>
  </header>
  <main id="main"></main>
  <footer>
    <div class="keys">
      <div class="key y"><b>Y</b>flip to bottle</div>
      <div class="key n"><b>N</b>keep rejected</div>
      <div class="key u"><b>U</b>keep unsure</div>
      <div class="key z"><b>Z</b>undo</div>
      <span class="last-action" id="last-action"></span>
    </div>
    <div class="toolbar">
      <button onclick="exportCSV()">Export CSV (final combined)</button>
      <button class="danger" onclick="confirmReset()">Reset</button>
    </div>
  </footer>
</div>

<script>
const QUEUE = """
        + queue_json
        + r""";
const PASSTHROUGH_Y = """
        + passthrough_json
        + r""";  // already-Y decisions, untouched
const STORAGE_KEY = """
        + storage_key_js
        + r""";

let decisions = {};
let history = [];
try {
  decisions = JSON.parse(localStorage.getItem(STORAGE_KEY) || '{}');
  history = JSON.parse(localStorage.getItem(STORAGE_KEY + '_history') || '[]');
} catch (e) {}

function key(m) { return m.source + '|' + m.model_id; }

function saveState() {
  localStorage.setItem(STORAGE_KEY, JSON.stringify(decisions));
  localStorage.setItem(STORAGE_KEY + '_history', JSON.stringify(history));
}

function findCurrentIndex() {
  for (let i = 0; i < QUEUE.length; i++) {
    if (!(key(QUEUE[i]) in decisions)) return i;
  }
  return QUEUE.length;
}

function updateStats() {
  const total = QUEUE.length;
  const done = Object.keys(decisions).length;
  const flipped = Object.values(decisions).filter(d => d === 'Y').length;
  const stillN = Object.values(decisions).filter(d => d === 'N').length;
  const stillU = Object.values(decisions).filter(d => d === 'U').length;
  document.getElementById('stats').innerHTML =
    `<b>${done}</b>/<b>${total}</b> done &middot; ` +
    `flipped to Y:<b>${flipped}</b> &middot; kept N:<b>${stillN}</b> &middot; kept U:<b>${stillU}</b>`;
  document.getElementById('bar').style.width = (total ? 100 * done / total : 0) + '%';
}

function render() {
  const main = document.getElementById('main');
  const idx = findCurrentIndex();
  if (idx >= QUEUE.length) {
    main.innerHTML = `
      <div class="done-banner">
        ✓ All ${QUEUE.length} reviewed.
        <div style="font-size:14px;color:
          Click "Export CSV" to save the combined final decisions.
        </div>
      </div>`;
    updateStats();
    return;
  }
  const m = QUEUE[idx];
  const imgEl = m.img
    ? `<img src="${m.img}" alt="preview">`
    : `<div style="height:60vh;background:
  const infoBits = [];
  if (m.margin !== null) {
    infoBits.push(`<span class="label">margin</span><span class="value">${m.margin >= 0 ? '+' : ''}${m.margin.toFixed(3)}</span>`);
    infoBits.push(`<span class="label">score_pos / neg</span><span class="value">${m.score_pos.toFixed(3)} / ${m.score_neg.toFixed(3)}</span>`);
    infoBits.push(`<span class="label">top + prompt</span><span class="prompt">"${m.top_pos}"</span>`);
    infoBits.push(`<span class="label">top – prompt</span><span class="prompt">"${m.top_neg}"</span>`);
  }
  main.innerHTML = `
    <div class="card">
      <div class="prev-tag ${m.prev}">prev: ${m.prev}</div>
      ${imgEl}
      <div class="info">
        <span class="label">source / model_id</span>
        <span class="value">${m.source} / ${m.model_id}</span>
        ${infoBits.join('')}
      </div>
    </div>`;
  updateStats();
}

function decide(d) {
  const idx = findCurrentIndex();
  if (idx >= QUEUE.length) return;
  const m = QUEUE[idx];
  const k = key(m);
  history.push({ k: k, prev: decisions[k] || null });
  if (history.length > 200) history.shift();
  decisions[k] = d;
  saveState();
  document.getElementById('last-action').textContent =
    `${d} (was ${m.prev}) on ${m.model_id.substring(0,24)}…`;
  render();
}

function undo() {
  if (history.length === 0) return;
  const h = history.pop();
  if (h.prev === null) delete decisions[h.k];
  else decisions[h.k] = h.prev;
  saveState();
  document.getElementById('last-action').textContent = 'undid';
  render();
}

function confirmReset() {
  if (!confirm('Wipe re-review decisions? Y-flips will be lost.')) return;
  decisions = {}; history = [];
  localStorage.removeItem(STORAGE_KEY);
  localStorage.removeItem(STORAGE_KEY + '_history');
  render();
}

function exportCSV() {
  // Combined final CSV: all Y rows passthrough, plus the re-review decisions
  // (which override the original N/U), plus any not-yet-decided N/U keep their
  // original value.
  const rows = ['source,model_id,manual_decision'];
  for (const r of PASSTHROUGH_Y) {
    rows.push(`${r.source},${r.model_id},Y`);
  }
  for (const m of QUEUE) {
    const k = key(m);
    const final = decisions[k] || m.prev;  // fallback to original if not re-decided
    rows.push(`${m.source},${m.model_id},${final}`);
  }
  const blob = new Blob([rows.join('\n')], { type: 'text/csv' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = '02_manual_combined.csv';
  a.click();
  URL.revokeObjectURL(url);
}

document.addEventListener('keydown', (e) => {
  if (e.ctrlKey || e.metaKey || e.altKey) return;
  const k = e.key.toLowerCase();
  if (k === 'y') { e.preventDefault(); decide('Y'); }
  else if (k === 'n') { e.preventDefault(); decide('N'); }
  else if (k === 'u') { e.preventDefault(); decide('U'); }
  else if (k === 'z') { e.preventDefault(); undo(); }
});

render();
</script>
</body></html>
"""
    )

    args.out_html.parent.mkdir(parents=True, exist_ok=True)
    args.out_html.write_text(html, encoding="utf-8")
    log.info("Wrote: %s (%.1f MB)", args.out_html, args.out_html.stat().st_size / 1024**2)
    log.info("Queue size: %d (N + U combined)", len(queue))
    log.info("Y passthrough: %d (already accepted, not re-shown)", len(passthrough_y))
    return 0


if __name__ == "__main__":
    sys.exit(main())
