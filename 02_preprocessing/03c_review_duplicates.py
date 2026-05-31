"""
Step 3c — Manual review of confirmed duplicate pairs
=====================================================

Builds a self-contained HTML reviewer for the duplicate pairs that 03b confirmed.
Side-by-side preview comparison, Y/N/U/Z keys.

Sorted by dinov2_cosine ASCENDING — least-confident pairs first, since those
are most likely to be false positives (the ones where you'd want to override
the automatic decision).

Controls:
  Y = confirm: yes, this IS a duplicate (auto winner kept, loser stays rejected)
  N = override: NOT a duplicate, keep BOTH (loser is rescued back to status='kept')
  U = unsure (treated like Y by default — keeps the auto rejection — change with --treat_unsure)
  Z = undo

Workflow:
  1. Run this to build the HTML
  2. Open in browser, press keys, export CSV
  3. Run 03d_apply_dup_review.py to merge decisions into manifest

Usage:
    python 03c_review_duplicates.py \
        --pair_details metadata/03_duplicates_pairs.csv \
        --manifest     metadata/03_duplicates.csv \
        --preview_dir  /tmp/bottle_preview \
        --out_html     metadata/03_dup_review.html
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
log = logging.getLogger("step3c")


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
    ap.add_argument("--pair_details", required=True, type=Path, help="metadata/03_duplicates_pairs.csv from 03b")
    ap.add_argument(
        "--manifest",
        required=True,
        type=Path,
        help="metadata/03_duplicates.csv (used to know which side is winner/loser)",
    )
    ap.add_argument(
        "--preview_dir", required=True, type=Path, help="where the per-model preview PNGs live (from Step 2a)"
    )
    ap.add_argument("--out_html", required=True, type=Path)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    pairs = pd.read_csv(args.pair_details)
    pairs = pairs[pairs["confirmed"] == True].copy()
    log.info("Confirmed pairs: %d", len(pairs))

    manif = pd.read_csv(args.manifest)

    rejected = manif[manif["status"] == "rejected_duplicate"].copy()

    rej_set = {(r.source, r.model_id): r.dup_of for r in rejected.itertuples()}
    log.info("Rejected-as-dup models in manifest: %d", len(rej_set))

    queue = []
    for r in pairs.itertuples():
        a = (r.source_a, r.model_id_a)
        b = (r.source_b, r.model_id_b)
        a_rejected = a in rej_set
        b_rejected = b in rej_set

        if not (a_rejected ^ b_rejected):
            continue
        loser = a if a_rejected else b
        winner = b if a_rejected else a
        queue.append(
            {
                "loser_source": loser[0],
                "loser_id": loser[1],
                "winner_source": winner[0],
                "winner_id": winner[1],
                "d2": float(r.d2_cosine),
                "dino": float(r.dinov2_cosine),
                "hash_match": bool(r.hash_match),
            }
        )

    df_q = pd.DataFrame(queue)
    if len(df_q) > 0:
        df_q = df_q.sort_values("dino", ascending=False).drop_duplicates(
            subset=["loser_source", "loser_id"], keep="first"
        )
        df_q = df_q.sort_values("dino", ascending=True)
    queue = df_q.to_dict("records")

    if args.limit > 0:
        queue = queue[: args.limit]
    log.info("Pairs to review (deduped, sorted asc by dinov2): %d", len(queue))

    for q in queue:
        loser_png = args.preview_dir / q["loser_source"] / f"{q['loser_id']}.png"
        winner_png = args.preview_dir / q["winner_source"] / f"{q['winner_id']}.png"
        q["loser_img"] = _img_data_uri(loser_png)
        q["winner_img"] = _img_data_uri(winner_png)

    storage_key = "bottle_dupreview_v1"
    queue_json = json.dumps(queue)
    storage_key_js = json.dumps(storage_key)

    html = (
        r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>Duplicate review</title>
<style>
  html, body { margin:0; padding:0; background:
               font-family:-apple-system,system-ui,sans-serif;
               height:100%; overflow:hidden; }
  
  header { padding:10px 20px; border-bottom:1px solid 
  header h1 { margin:0; font-size:16px; color:
  header .stats { float:right; font-size:13px; color:
  header .stats b { color:
  .progress-bar { height:4px; background:
  .progress-fill { height:100%; background:linear-gradient(90deg,
                   transition:width 200ms; }
  main { flex:1; display:flex; align-items:center; justify-content:center;
         padding:20px; min-height:0; }
  .pair { display:flex; gap:14px; max-width:1400px; width:100%; align-items:stretch; }
  .pair-half { flex:1; background:
               padding:12px; display:flex; flex-direction:column; }
  .pair-half.winner { border-color:
  .pair-half.loser  { border-color:
  .pair-half h3 { margin:0 0 6px; font-size:12px; color:
  .pair-half h3 .tag { display:inline-block; padding:2px 8px; border-radius:3px;
                       font-weight:bold; margin-right:8px; }
  .pair-half.winner .tag { background:
  .pair-half.loser  .tag { background:
  .pair-half img { width:100%; height:auto; max-height:55vh; object-fit:contain;
                   background:
  .pair-half .info { margin-top:8px; font-size:12px; line-height:1.6; }
  .pair-meta { width:140px; background:
               border:1px solid 
  .pair-meta .big { font-size:22px; font-weight:bold; color:
  footer { padding:14px 20px; border-top:1px solid 
           text-align:center; }
  .keys { display:flex; justify-content:center; gap:14px; }
  .key { padding:8px 14px; border-radius:6px; font-size:13px;
         border:1px solid 
  .key b { display:inline-block; width:22px; height:22px; line-height:22px;
           text-align:center; background:
           margin-right:8px; font-family:monospace; }
  .key.y { border-color:
  .key.n { border-color:
  .key.u { border-color:
  .key.z { border-color:
  .toolbar { margin-top:8px; }
  .toolbar button { padding:6px 12px; margin:0 4px; border:1px solid 
                    border-radius:4px; background:
  .toolbar button.danger { border-color:
  .last-action { margin-left:10px; font-size:12px; color:
  .done-banner { text-align:center; padding:60px 20px; color:
</style>
</head><body>
<div id="app">
  <header>
    <h1>Duplicate pair review</h1>
    <div class="stats" id="stats"></div>
    <div class="progress-bar"><div class="progress-fill" id="bar" style="width:0%"></div></div>
  </header>
  <main id="main"></main>
  <footer>
    <div class="keys">
      <div class="key y"><b>Y</b>YES, duplicate (keep auto decision)</div>
      <div class="key n"><b>N</b>NOT duplicate (rescue loser)</div>
      <div class="key u"><b>U</b>unsure (treat as Y)</div>
      <div class="key z"><b>Z</b>undo</div>
      <span class="last-action" id="last-action"></span>
    </div>
    <div class="toolbar">
      <button onclick="exportCSV()">Export CSV</button>
      <button class="danger" onclick="confirmReset()">Reset</button>
    </div>
  </footer>
</div>

<script>
const QUEUE = """
        + queue_json
        + r""";
const STORAGE_KEY = """
        + storage_key_js
        + r""";

let decisions = {};
let history = [];
try {
  decisions = JSON.parse(localStorage.getItem(STORAGE_KEY) || '{}');
  history = JSON.parse(localStorage.getItem(STORAGE_KEY + '_history') || '[]');
} catch (e) {}

function key(q) { return q.loser_source + '|' + q.loser_id; }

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
  const yes = Object.values(decisions).filter(d => d==='Y').length;
  const no  = Object.values(decisions).filter(d => d==='N').length;
  const unk = Object.values(decisions).filter(d => d==='U').length;
  document.getElementById('stats').innerHTML =
    `<b>${done}</b>/<b>${total}</b> &middot; ` +
    `Y(dup):<b>${yes}</b> N(rescue):<b>${no}</b> U:<b>${unk}</b>`;
  document.getElementById('bar').style.width = (total ? 100*done/total : 0) + '%';
}

function imgEl(src) {
  return src ? `<img src="${src}" alt="">`
             : `<div style="background:
}

function render() {
  const main = document.getElementById('main');
  const idx = findCurrentIndex();
  if (idx >= QUEUE.length) {
    main.innerHTML = `<div class="done-banner">✓ All ${QUEUE.length} reviewed.<br>
      <span style="font-size:14px;color:
    updateStats();
    return;
  }
  const q = QUEUE[idx];
  main.innerHTML = `
    <div class="pair">
      <div class="pair-half loser">
        <h3><span class="tag">REJECTED</span> ${q.loser_source} / ${q.loser_id}</h3>
        ${imgEl(q.loser_img)}
        <div class="info">would be removed as duplicate of →</div>
      </div>
      <div class="pair-meta">
        <div>DINOv2</div>
        <div class="big">${q.dino.toFixed(3)}</div>
        <div>D2 ${q.d2.toFixed(3)}</div>
        ${q.hash_match ? '<div style="color:
      </div>
      <div class="pair-half winner">
        <h3><span class="tag">KEPT</span> ${q.winner_source} / ${q.winner_id}</h3>
        ${imgEl(q.winner_img)}
        <div class="info">winner by tiebreaker</div>
      </div>
    </div>`;
  updateStats();
}

function decide(d) {
  const idx = findCurrentIndex();
  if (idx >= QUEUE.length) return;
  const q = QUEUE[idx];
  const k = key(q);
  history.push({ k: k, prev: decisions[k] || null });
  if (history.length > 200) history.shift();
  decisions[k] = d;
  saveState();
  document.getElementById('last-action').textContent = `${d} on ${q.loser_id.substring(0,20)}…`;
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
  if (!confirm('Wipe all duplicate-review decisions?')) return;
  decisions = {}; history = [];
  localStorage.removeItem(STORAGE_KEY);
  localStorage.removeItem(STORAGE_KEY + '_history');
  render();
}

function exportCSV() {
  const rows = ['loser_source,loser_id,winner_source,winner_id,decision,dinov2_cosine,d2_cosine'];
  for (const q of QUEUE) {
    const d = decisions[key(q)] || '';
    rows.push(`${q.loser_source},${q.loser_id},${q.winner_source},${q.winner_id},${d},${q.dino},${q.d2}`);
  }
  const blob = new Blob([rows.join('\n')], { type:'text/csv' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url; a.download = '03_dup_review.csv'; a.click();
  URL.revokeObjectURL(url);
}

document.addEventListener('keydown', (e) => {
  if (e.ctrlKey || e.metaKey || e.altKey) return;
  const k = e.key.toLowerCase();
  if (k==='y') { e.preventDefault(); decide('Y'); }
  else if (k==='n') { e.preventDefault(); decide('N'); }
  else if (k==='u') { e.preventDefault(); decide('U'); }
  else if (k==='z') { e.preventDefault(); undo(); }
});

render();
</script>
</body></html>
"""
    )

    args.out_html.parent.mkdir(parents=True, exist_ok=True)
    args.out_html.write_text(html, encoding="utf-8")
    log.info("Wrote: %s (%.1f MB)", args.out_html, args.out_html.stat().st_size / 1024**2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
