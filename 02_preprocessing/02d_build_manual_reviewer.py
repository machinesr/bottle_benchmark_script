"""
Step 2d — Manual Review Tool Builder
=====================================

Generates a self-contained HTML file (one per source) that lets you manually
review the auto-accepted bottles from Step 2.

Controls (single keys):
  Y = is a bottle
  N = not a bottle
  U = unsure (defer for later look)
  Z = undo last decision and go back

Features:
  - Auto-saves to browser localStorage after every decision
  - Resume any time: close tab, reopen, picks up where you left off
  - Progress bar with % bottle running stat
  - Sorted by margin descending (easiest decisions first)
  - "Export CSV" button: downloads decisions to merge back into the manifest
  - "Reset" button (red, requires double-click) to wipe localStorage

The HTML embeds preview PNGs as base64 so it works opened directly from disk
(no need to host on a webserver, paths are not an issue).

Workflow:
  1. Run this script for each source you want to review:
       python 02d_build_manual_reviewer.py --source thingiverse ...
  2. Open the HTML in a browser
  3. Press Y/N/U/Z, work through the queue
  4. Click "Export CSV" → save to metadata/02_manual_thingiverse.csv
  5. Run 02e_apply_manual.py to merge decisions back into the Step 2 manifest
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
log = logging.getLogger("step2d")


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
    ap.add_argument("--manifest", required=True, type=Path, help="metadata/02_category_verification.csv")
    ap.add_argument("--source", required=True, choices=["objaverse", "sketchfab", "shapenet", "thingiverse"])
    ap.add_argument("--out_html", required=True, type=Path, help="output HTML path")
    ap.add_argument("--limit", type=int, default=0, help="if >0, build reviewer for only first N models (debug)")
    args = ap.parse_args()

    df = pd.read_csv(args.manifest)
    df = df[(df["source"] == args.source) & (df["status"] == "kept")].copy()
    df = df.sort_values("margin", ascending=False).reset_index(drop=True)
    if args.limit > 0:
        df = df.head(args.limit)
    log.info("Loaded %d kept %s models", len(df), args.source)

    queue = []
    missing_previews = 0
    for r in df.itertuples():
        uri = _img_data_uri(Path(r.preview_path)) if pd.notna(r.preview_path) and r.preview_path else ""
        if not uri:
            missing_previews += 1
        queue.append(
            {
                "model_id": r.model_id,
                "img": uri,
                "score_pos": float(r.score_pos),
                "score_neg": float(r.score_neg),
                "margin": float(r.margin),
                "top_pos": str(r.top_pos_prompt),
                "top_neg": str(r.top_neg_prompt),
            }
        )

    if missing_previews:
        log.warning("%d models had no preview image — they will appear blank in the reviewer", missing_previews)

    storage_key = f"bottle_review_{args.source}_v1"

    queue_json = json.dumps(queue)
    storage_key_js = json.dumps(storage_key)
    source_js = json.dumps(args.source)

    html = (
        r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>Manual review — """
        + args.source
        + r"""</title>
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
  .done-banner .sub { color: 
  .last-action { display: inline-block; margin-left: 10px; font-size: 12px;
                 color: 
</style>
</head><body>
<div id="app">
  <header>
    <h1>Manual review — """
        + args.source
        + r"""</h1>
    <div class="stats" id="stats"></div>
    <div class="progress-bar"><div class="progress-fill" id="bar" style="width:0%"></div></div>
  </header>
  <main id="main"></main>
  <footer>
    <div class="keys">
      <div class="key y"><b>Y</b>bottle</div>
      <div class="key n"><b>N</b>not bottle</div>
      <div class="key u"><b>U</b>unsure</div>
      <div class="key z"><b>Z</b>undo</div>
      <span class="last-action" id="last-action"></span>
    </div>
    <div class="toolbar">
      <button onclick="exportCSV()">Export CSV</button>
      <button onclick="exportJSON()">Export JSON</button>
      <button class="danger" onclick="confirmReset()">Reset all decisions</button>
    </div>
  </footer>
</div>

<script>
const QUEUE = """
        + queue_json
        + r""";
const SOURCE = """
        + source_js
        + r""";
const STORAGE_KEY = """
        + storage_key_js
        + r""";

// Load decisions from localStorage. Format: { model_id: 'Y'|'N'|'U' }
let decisions = {};
try {
  decisions = JSON.parse(localStorage.getItem(STORAGE_KEY) || '{}');
} catch (e) { decisions = {}; }

// History stack for undo: each entry is {model_id, prev_decision_or_null}
let history = [];
try {
  history = JSON.parse(localStorage.getItem(STORAGE_KEY + '_history') || '[]');
} catch (e) { history = []; }

function saveState() {
  localStorage.setItem(STORAGE_KEY, JSON.stringify(decisions));
  localStorage.setItem(STORAGE_KEY + '_history', JSON.stringify(history));
}

function findCurrentIndex() {
  // Return index of the first model not yet decided
  for (let i = 0; i < QUEUE.length; i++) {
    if (!(QUEUE[i].model_id in decisions)) return i;
  }
  return QUEUE.length; // all done
}

function updateStats() {
  const total = QUEUE.length;
  const decidedKeys = Object.keys(decisions);
  const decided = decidedKeys.length;
  const yes = decidedKeys.filter(k => decisions[k] === 'Y').length;
  const no  = decidedKeys.filter(k => decisions[k] === 'N').length;
  const unk = decidedKeys.filter(k => decisions[k] === 'U').length;
  const remaining = total - decided;
  const pctBottle = decided > 0 ? (100 * yes / decided).toFixed(1) : '—';
  document.getElementById('stats').innerHTML =
    `<b>${decided}</b>/<b>${total}</b> done &middot; ` +
    `Y:<b>${yes}</b> N:<b>${no}</b> U:<b>${unk}</b> &middot; ` +
    `${pctBottle}% bottle &middot; ${remaining} left`;
  const pct = total > 0 ? (100 * decided / total) : 0;
  document.getElementById('bar').style.width = pct + '%';
}

function render() {
  const main = document.getElementById('main');
  const idx = findCurrentIndex();
  if (idx >= QUEUE.length) {
    main.innerHTML = `
      <div class="done-banner">
        ✓ All ${QUEUE.length} models reviewed!
        <div class="sub">Click "Export CSV" to save decisions.</div>
      </div>`;
    updateStats();
    return;
  }
  const m = QUEUE[idx];
  const imgEl = m.img
    ? `<img src="${m.img}" alt="preview">`
    : `<div style="height:60vh;background:
  main.innerHTML = `
    <div class="card">
      ${imgEl}
      <div class="info">
        <span class="label">model_id</span>
        <span class="value">${m.model_id}</span>
        <span class="label">margin</span>
        <span class="value">${m.margin >= 0 ? '+' : ''}${m.margin.toFixed(3)}</span>
        <span class="label">score_pos</span>
        <span class="value">${m.score_pos.toFixed(3)}</span>
        <span class="label">score_neg</span>
        <span class="value">${m.score_neg.toFixed(3)}</span>
        <span class="label">top + prompt</span>
        <span class="prompt">"${m.top_pos}"</span>
        <span class="label">top – prompt</span>
        <span class="prompt">"${m.top_neg}"</span>
      </div>
    </div>`;
  updateStats();
}

function decide(d) {
  const idx = findCurrentIndex();
  if (idx >= QUEUE.length) return;
  const m = QUEUE[idx];
  const prev = decisions[m.model_id] || null;
  history.push({ model_id: m.model_id, prev: prev });
  if (history.length > 200) history.shift();  // cap
  decisions[m.model_id] = d;
  saveState();
  setLastAction(`${d} on ${m.model_id.substring(0, 24)}…`);
  render();
}

function undo() {
  if (history.length === 0) {
    setLastAction('nothing to undo');
    return;
  }
  const h = history.pop();
  if (h.prev === null) {
    delete decisions[h.model_id];
  } else {
    decisions[h.model_id] = h.prev;
  }
  saveState();
  setLastAction(`undid ${h.model_id.substring(0, 24)}…`);
  render();
}

function setLastAction(msg) {
  document.getElementById('last-action').textContent = msg;
}

function confirmReset() {
  if (!confirm('Wipe ALL decisions for ' + SOURCE + '? This cannot be undone.')) return;
  if (!confirm('Are you sure? Type-check: there are ' +
               Object.keys(decisions).length + ' decisions to delete.')) return;
  decisions = {};
  history = [];
  localStorage.removeItem(STORAGE_KEY);
  localStorage.removeItem(STORAGE_KEY + '_history');
  render();
  setLastAction('reset');
}

function exportCSV() {
  const rows = ['source,model_id,manual_decision'];
  for (const m of QUEUE) {
    const d = decisions[m.model_id] || '';
    rows.push(`${SOURCE},${m.model_id},${d}`);
  }
  const csv = rows.join('\n');
  const blob = new Blob([csv], { type: 'text/csv' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = `02_manual_${SOURCE}.csv`;
  a.click();
  URL.revokeObjectURL(url);
}

function exportJSON() {
  const blob = new Blob([JSON.stringify(decisions, null, 2)], { type: 'application/json' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = `02_manual_${SOURCE}.json`;
  a.click();
  URL.revokeObjectURL(url);
}

document.addEventListener('keydown', (e) => {
  // Ignore key presses when modifier held (so Cmd-R, Ctrl-W etc still work)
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
    size_mb = args.out_html.stat().st_size / 1024**2
    log.info("Wrote: %s (%.1f MB)", args.out_html, size_mb)
    log.info("Open in browser. Decisions auto-save to localStorage. Click 'Export CSV' when done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
