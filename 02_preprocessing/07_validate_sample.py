"""
Step 7 (validate) — stratified random sampling for manual accuracy check
==========================================================================

Picks 20 random models per class from metadata/07_classification.csv, builds
a self-contained HTML reviewer showing each model's preview alongside its
assigned class label. You press Y if the label is correct, N if wrong.

Output CSV: per-row decisions (Y/N).

Usage:
    python 07_validate_sample.py \
        --classification metadata/07_classification.csv \
        --previews_dir   data/qc_previews \
        --out_html       metadata/07_validation.html \
        --per_class      20 \
        --seed           42
"""

from __future__ import annotations

import argparse
import base64
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("step7_val")

CATEGORIES = ["straight", "tapered", "contoured", "bulb", "other"]


def _img_data_uri(p: Path) -> str:
    if not p.is_file():
        return ""
    try:
        return f"data:image/png;base64,{base64.b64encode(p.read_bytes()).decode('ascii')}"
    except Exception:
        return ""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--classification", required=True, type=Path)
    ap.add_argument("--previews_dir", required=True, type=Path)
    ap.add_argument("--out_html", required=True, type=Path)
    ap.add_argument("--per_class", type=int, default=20)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    df = pd.read_csv(args.classification)
    df = df[df["error_msg"].fillna("") == ""].copy()
    log.info("Classified rows: %d", len(df))

    rng = np.random.default_rng(args.seed)
    samples: list[pd.DataFrame] = []
    for cat in CATEGORIES:
        cat_rows = df[df["class_shape"] == cat]
        n_avail = len(cat_rows)
        if n_avail == 0:
            log.warning("No rows for class '%s' — skipping", cat)
            continue
        n_take = min(args.per_class, n_avail)
        if n_take < args.per_class:
            log.warning("Only %d available for '%s' (wanted %d)", n_avail, cat, args.per_class)
        idx = rng.choice(n_avail, size=n_take, replace=False)
        samples.append(cat_rows.iloc[idx])

    sample_df = pd.concat(samples, ignore_index=True)

    sample_df = sample_df.sample(frac=1.0, random_state=args.seed).reset_index(drop=True)
    log.info("Sample size: %d (%d × %d classes max)", len(sample_df), args.per_class, len(CATEGORIES))

    queue = []
    for r in sample_df.itertuples():
        preview = args.previews_dir / r.source / f"{r.model_id}.png"
        queue.append(
            {
                "source": r.source,
                "model_id": r.model_id,
                "class_shape": r.class_shape,
                "class_confidence": float(r.class_confidence),
                "score_straight": float(r.score_straight),
                "score_tapered": float(r.score_tapered),
                "score_contoured": float(r.score_contoured),
                "score_bulb": float(r.score_bulb),
                "score_other": float(r.score_other),
                "img": _img_data_uri(preview),
            }
        )

    queue_json = json.dumps(queue)
    storage_key_js = json.dumps("bottle_classvalid_v1")

    html = (
        r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>Class validation</title>
<style>
  html,body{margin:0;padding:0;background:
    font-family:-apple-system,system-ui,sans-serif;height:100vh;overflow:hidden;}
  
  header{padding:10px 20px;border-bottom:1px solid 
  header h1{margin:0;font-size:16px;color:
  header .stats{float:right;font-size:13px;color:
  header .stats b{color:
  .progress-bar{height:4px;background:
  .progress-fill{height:100%;background:linear-gradient(90deg,
  main{flex:1;display:flex;align-items:center;justify-content:center;padding:14px;min-height:0;}
  .card{max-width:1200px;width:100%;background:
  .head-row{display:flex;align-items:center;gap:10px;margin-bottom:8px;}
  .src-tag{display:inline-block;padding:2px 8px;border-radius:4px;font-size:11px;font-weight:bold;background:
  .label-tag{display:inline-block;padding:4px 12px;border-radius:6px;font-size:14px;font-weight:bold;color:
  .label-tag.bulb{background:
  .label-tag.straight{background:
  .label-tag.tapered{background:
  .label-tag.contoured{background:
  .label-tag.other{background:
  .conf{font-size:11px;color:
  .pid{font-size:12px;color:
  img{width:100%;max-height:55vh;object-fit:contain;background:
  .placeholder{height:55vh;background:
  .scores{margin-top:10px;font-size:11px;font-family:monospace;color:
  .scores .s b{color:
  .scores .s.win b{color:
  footer{padding:12px 20px;border-top:1px solid 
  .keys{display:flex;justify-content:center;gap:14px;}
  .key{padding:6px 14px;border-radius:6px;font-size:12px;border:1px solid 
  .key b{display:inline-block;width:20px;height:20px;line-height:20px;text-align:center;background:
  .key.y{border-color:
  .toolbar{margin-top:8px;}
  .toolbar button{padding:6px 14px;margin:0 4px;border:1px solid 
  .toolbar button.danger{border-color:
  .toolbar button.primary{border-color:
  .last-action{margin-left:10px;font-size:11px;color:
  .done-banner{text-align:center;padding:60px 20px;color:
</style>
</head><body>
<div id="app">
  <header>
    <h1>Class validation <span style="font-size:12px;color:
    <div class="stats" id="stats"></div>
    <div class="progress-bar"><div class="progress-fill" id="bar" style="width:0%"></div></div>
  </header>
  <main id="main"></main>
  <footer>
    <div class="keys">
      <div class="key y"><b>Y</b>label correct</div>
      <div class="key n"><b>N</b>label wrong</div>
      <div class="key z"><b>Z</b>undo</div>
    </div>
    <div class="toolbar">
      <button class="primary" onclick="exportCSV()">Export CSV</button>
      <button class="danger" onclick="confirmReset()">Reset all</button>
      <span class="last-action" id="last-action"></span>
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
let decisions={}, history=[];
try{ decisions=JSON.parse(localStorage.getItem(STORAGE_KEY)||'{}');
     history=JSON.parse(localStorage.getItem(STORAGE_KEY+'_history')||'[]'); }catch(e){}
function key(q){ return q.source+'/'+q.model_id; }
function saveState(){
  localStorage.setItem(STORAGE_KEY,JSON.stringify(decisions));
  localStorage.setItem(STORAGE_KEY+'_history',JSON.stringify(history));
}
function findCurrentIndex(){
  for(let i=0;i<QUEUE.length;i++) if(!(key(QUEUE[i]) in decisions)) return i;
  return QUEUE.length;
}
function updateStats(){
  const total=QUEUE.length, dk=Object.keys(decisions);
  const y=dk.filter(k=>decisions[k]==='Y').length;
  const n=dk.filter(k=>decisions[k]==='N').length;
  const acc = (y+n) > 0 ? (100*y/(y+n)).toFixed(1) : '—';
  document.getElementById('stats').innerHTML =
    `<b>${dk.length}</b>/<b>${total}</b> &middot; Y:<b>${y}</b> N:<b>${n}</b> &middot; acc: <b>${acc}%</b>`;
  document.getElementById('bar').style.width = (total ? 100*dk.length/total : 0) + '%';
}
function fmt(n){ return Number(n).toFixed(3); }
function render(){
  const main=document.getElementById('main'); const idx=findCurrentIndex();
  if(idx>=QUEUE.length){
    main.innerHTML=`<div class="done-banner">✓ All ${QUEUE.length} reviewed.<br><span style="font-size:14px;color:
    updateStats(); return;
  }
  const q=QUEUE[idx];
  const img = q.img ? `<img src="${q.img}" alt="">` : `<div class="placeholder">no preview</div>`;
  const scores = ['straight','tapered','contoured','bulb','other'].map(c => {
    const v = q['score_'+c];
    const win = c === q.class_shape;
    return `<span class="s${win?' win':''}">${c}: <b>${fmt(v)}</b></span>`;
  }).join('');
  main.innerHTML = `<div class="card">
    <div class="head-row">
      <span class="src-tag">${q.source}</span>
      <span class="label-tag ${q.class_shape}">${q.class_shape.toUpperCase()}</span>
      <span class="conf">conf ${fmt(q.class_confidence)}</span>
      <span class="pid">${q.model_id}</span>
      <span style="font-size:12px;color:
    </div>
    ${img}
    <div class="scores">${scores}</div>
  </div>`;
  updateStats();
}
function decide(d){
  const idx=findCurrentIndex(); if(idx>=QUEUE.length) return;
  const q=QUEUE[idx]; const k=key(q);
  history.push({k:k, prev:decisions[k]||null});
  if(history.length>500) history.shift();
  decisions[k]=d; saveState();
  document.getElementById('last-action').textContent = `${d} on ${q.class_shape}`;
  render();
}
function undo(){
  if(history.length===0) return;
  const h=history.pop();
  if(h.prev===null) delete decisions[h.k]; else decisions[h.k]=h.prev;
  saveState(); render();
}
function confirmReset(){
  if(!confirm('Wipe all validation decisions?')) return;
  decisions={}; history=[];
  localStorage.removeItem(STORAGE_KEY); localStorage.removeItem(STORAGE_KEY+'_history');
  render();
}
function exportCSV(){
  const rows=['source,model_id,class_shape,class_confidence,manual_decision'];
  for(const q of QUEUE){
    const d = decisions[key(q)] || '';
    rows.push(`${q.source},${q.model_id},${q.class_shape},${q.class_confidence.toFixed(4)},${d}`);
  }
  const blob=new Blob([rows.join('\n')],{type:'text/csv'});
  const url=URL.createObjectURL(blob);
  const a=document.createElement('a'); a.href=url; a.download='07_validation.csv'; a.click();
  URL.revokeObjectURL(url);
}
document.addEventListener('keydown',(e)=>{
  if(e.ctrlKey||e.metaKey||e.altKey) return;
  const k=e.key.toLowerCase();
  if(k==='y'){e.preventDefault();decide('Y');}
  else if(k==='n'){e.preventDefault();decide('N');}
  else if(k==='z'){e.preventDefault();undo();}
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
