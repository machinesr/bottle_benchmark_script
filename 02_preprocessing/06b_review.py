"""
Step 6b — manual quality control HTML reviewer (paginated)
============================================================

Reads metadata/06a_qc_queue.csv (sorted by suspicion descending) and emits a
self-contained HTML reviewer with embedded preview PNGs.

Pagination: 3,318 models in one HTML = 500MB. We split into pages.

  --page N --page_size 500   -> reviews rows N*500 .. (N+1)*500
  --page 0  is rows 0..499  (most suspicious)
  --page 1  is rows 500..999
  ...

Decisions persist via localStorage across pages — same storage key, so
opening page 1 after reviewing page 0 keeps your old decisions visible
(they just don't appear in the queue).

Decisions:
  Y = perfect, ready for training
  U = bottle but has fixable issue (background, double bottle, mild defect)
  N = not a bottle / unrecoverable
  Z = undo

Usage:
    python 06b_review.py \
        --queue     metadata/06a_qc_queue.csv \
        --out_html  metadata/06b_qc_review_p2.html \
        --page      1
"""

from __future__ import annotations

import argparse
import base64
import json
import logging
import sys
from pathlib import Path

import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("step6b")


def _img_data_uri(path: Path) -> str:
    if not path.is_file():
        return ""
    try:
        return f"data:image/png;base64,{base64.b64encode(path.read_bytes()).decode('ascii')}"
    except Exception:
        return ""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--queue", required=True, type=Path, help="metadata/06a_qc_queue.csv")
    ap.add_argument("--out_html", required=True, type=Path)
    ap.add_argument("--page", type=int, default=0, help="0-indexed page number (default 0 = most suspicious 500)")
    ap.add_argument("--page_size", type=int, default=500)
    ap.add_argument("--limit", type=int, default=0, help="legacy: cap to top-N (overrides pagination)")
    args = ap.parse_args()

    df = pd.read_csv(args.queue)
    df = df[df["error_msg"].fillna("") == ""].copy()
    df = df.sort_values("suspicion_score", ascending=False, kind="mergesort").reset_index(drop=True)

    total = len(df)
    if args.limit > 0:
        df = df.head(args.limit)
        slice_label = f"top {args.limit}"
    else:
        start = args.page * args.page_size
        end = start + args.page_size
        df = df.iloc[start:end].reset_index(drop=True)
        slice_label = f"page {args.page} (rows {start}..{min(end, total) - 1} of {total})"

    log.info("Reviewable rows: %d  [%s]", len(df), slice_label)

    queue = []
    for r in df.itertuples():
        uri = _img_data_uri(Path(r.preview_path)) if pd.notna(r.preview_path) and r.preview_path else ""
        queue.append(
            {
                "source": r.source,
                "model_id": r.model_id,
                "img": uri,
                "n_faces": int(r.n_faces),
                "clip_margin": float(r.clip_margin) if pd.notna(r.clip_margin) else 0.0,
                "orient_conf": float(r.orientation_confidence) if pd.notna(r.orientation_confidence) else 1.0,
                "foot_ratio": float(r.foot_ratio) if pd.notna(r.foot_ratio) else float("nan"),
                "bottom_mass": float(r.bottom_mass) if pd.notna(r.bottom_mass) else float("nan"),
                "from_component": bool(r.from_component),
                "score": float(r.suspicion_score),
                "reasons": str(r.suspicion_reasons or ""),
            }
        )

    storage_key = "bottle_qc_v1"
    queue_json = json.dumps(queue)
    storage_key_js = json.dumps(storage_key)
    slice_label_js = json.dumps(slice_label)

    html = (
        r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>QC review</title>
<style>
  html,body{margin:0;padding:0;background:
    font-family:-apple-system,system-ui,sans-serif;height:100%;overflow:hidden;}
  
  header{padding:10px 20px;border-bottom:1px solid 
  header h1{margin:0;font-size:16px;color:
  header .stats{float:right;font-size:13px;color:
  header .stats b{color:
  .progress-bar{height:4px;background:
  .progress-fill{height:100%;background:linear-gradient(90deg,
  main{flex:1;display:flex;align-items:center;justify-content:center;padding:14px;min-height:0;}
  .card{max-width:1200px;width:100%;background:
  .card .src-tag{display:inline-block;padding:2px 8px;border-radius:4px;font-size:11px;font-weight:bold;margin-right:6px;background:
  .card .susp-tag{display:inline-block;padding:2px 8px;border-radius:4px;font-size:11px;font-weight:bold;margin-right:6px;color:
  .card .susp-tag.high{background:
  .card .susp-tag.mid{background:
  .card .susp-tag.low{background:
  .card img{width:100%;max-height:55vh;object-fit:contain;background:
  .card .placeholder{height:55vh;background:
  .info-row{display:grid;grid-template-columns:2fr 1fr;gap:14px;margin-top:10px;}
  .reasons{background:
  .reasons.empty{background:
  .reasons .head{color:
  .metrics{font-size:11px;line-height:1.4;color:
  .metrics .row{display:flex;justify-content:space-between;}
  .metrics .row .v{color:
  footer{padding:12px 20px;border-top:1px solid 
  .keys{display:flex;justify-content:center;gap:10px;flex-wrap:wrap;}
  .key{padding:6px 12px;border-radius:6px;font-size:12px;border:1px solid 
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
    <h1>QC review <span style="font-size:12px;color:
    <div class="stats" id="stats"></div>
    <div class="progress-bar"><div class="progress-fill" id="bar" style="width:0%"></div></div>
  </header>
  <main id="main"></main>
  <footer>
    <div class="keys">
      <div class="key y"><b>Y</b>perfect</div>
      <div class="key u"><b>U</b>fixable (bg/double)</div>
      <div class="key n"><b>N</b>not bottle</div>
      <div class="key z"><b>Z</b>undo</div>
    </div>
    <div class="toolbar">
      <button class="primary" onclick="exportCSV()">Export CSV (stop here)</button>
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
const SLICE_LABEL = """
        + slice_label_js
        + r""";
document.getElementById('slice-label').textContent = SLICE_LABEL;
let decisions={}, history=[];
try{
  decisions=JSON.parse(localStorage.getItem(STORAGE_KEY)||'{}');
  history=JSON.parse(localStorage.getItem(STORAGE_KEY+'_history')||'[]');
}catch(e){}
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
  // Filter dk to only this page's queue for the page-level counters
  const pageKeys = new Set(QUEUE.map(key));
  const pdec = dk.filter(k => pageKeys.has(k));
  const decided=pdec.length;
  const y=pdec.filter(k=>decisions[k]==='Y').length;
  const u=pdec.filter(k=>decisions[k]==='U').length;
  const n=pdec.filter(k=>decisions[k]==='N').length;
  document.getElementById('stats').innerHTML =
    `this page: <b>${decided}</b>/<b>${total}</b> &middot; Y:<b>${y}</b> U:<b>${u}</b> N:<b>${n}</b> &middot; total decided: <b>${dk.length}</b>`;
  document.getElementById('bar').style.width = (total ? 100*decided/total : 0) + '%';
}
function suspClass(s){ if(s>=0.5) return 'high'; if(s>=0.3) return 'mid'; return 'low'; }
function fmt(n){
  if(n===null||n===undefined||(typeof n==='number'&&isNaN(n))) return '—';
  return Number(n).toFixed(3);
}
function render(){
  const main=document.getElementById('main'); const idx=findCurrentIndex();
  if(idx>=QUEUE.length){
    main.innerHTML=`<div class="done-banner">✓ All ${QUEUE.length} on this page reviewed.<br><span style="font-size:14px;color:
    updateStats(); return;
  }
  const q=QUEUE[idx];
  const cClass = suspClass(q.score);
  const img = q.img ? `<img src="${q.img}" alt="">` : `<div class="placeholder">no preview</div>`;
  const reasonsHtml = q.reasons
    ? `<div class="reasons"><span class="head">⚠ Reasons flagged (${q.reasons.split(';').length}):</span>${q.reasons.split(';').map(r=>`<div>• ${r.trim()}</div>`).join('')}</div>`
    : `<div class="reasons empty"><span class="head">✓ No specific issues flagged</span><div>Surfaced because of moderate combined score across signals.</div></div>`;
  main.innerHTML = `<div class="card">
    <div>
      <span class="src-tag">${q.source}</span>
      <span class="susp-tag ${cClass}">susp ${q.score.toFixed(3)}</span>
      <span style="font-size:12px;color:
    </div>
    ${img}
    <div class="info-row">
      ${reasonsHtml}
      <div class="metrics">
        <div class="row"><span>n_faces</span><span class="v">${q.n_faces}</span></div>
        <div class="row"><span>clip margin</span><span class="v">${fmt(q.clip_margin)}</span></div>
        <div class="row"><span>orient conf</span><span class="v">${fmt(q.orient_conf)}</span></div>
        <div class="row"><span>foot ratio</span><span class="v">${fmt(q.foot_ratio)}</span></div>
        <div class="row"><span>bottom mass</span><span class="v">${fmt(q.bottom_mass)}</span></div>
        <div class="row"><span>from component</span><span class="v">${q.from_component?'yes':'no'}</span></div>
      </div>
    </div>
  </div>`;
  updateStats();
}
function decide(d){
  const idx=findCurrentIndex(); if(idx>=QUEUE.length) return;
  const q=QUEUE[idx]; const k=key(q);
  history.push({k:k, prev:decisions[k]||null});
  if(history.length>500) history.shift();
  decisions[k]=d; saveState();
  document.getElementById('last-action').textContent=`${d} on ${q.source}/${q.model_id.substring(0,28)}`;
  render();
}
function undo(){
  if(history.length===0) return;
  const h=history.pop();
  if(h.prev===null) delete decisions[h.k]; else decisions[h.k]=h.prev;
  saveState();
  document.getElementById('last-action').textContent='undid';
  render();
}
function confirmReset(){
  if(!confirm('Wipe ALL QC decisions across all pages?')) return;
  decisions={}; history=[];
  localStorage.removeItem(STORAGE_KEY); localStorage.removeItem(STORAGE_KEY+'_history');
  render();
}
function exportCSV(){
  // Export ALL decisions in localStorage, not just this page's queue.
  const rows=['source,model_id,suspicion_score,manual_decision'];
  for(const k of Object.keys(decisions)){
    const [src, mid] = k.split('/');
    // suspicion_score not always available for past-page rows; emit blank if so
    let s = '';
    for(const q of QUEUE){
      if(q.source===src && q.model_id===mid){ s = q.score.toFixed(4); break; }
    }
    rows.push(`${src},${mid},${s},${decisions[k]}`);
  }
  const blob=new Blob([rows.join('\n')],{type:'text/csv'});
  const url=URL.createObjectURL(blob);
  const a=document.createElement('a'); a.href=url; a.download='06b_qc_review.csv'; a.click();
  URL.revokeObjectURL(url);
}
document.addEventListener('keydown',(e)=>{
  if(e.ctrlKey||e.metaKey||e.altKey) return;
  const k=e.key.toLowerCase();
  if(k==='y'){e.preventDefault();decide('Y');}
  else if(k==='u'){e.preventDefault();decide('U');}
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
    log.info("Wrote: %s (%.1f MB)  -- %s", args.out_html, args.out_html.stat().st_size / 1024**2, slice_label)
    return 0


if __name__ == "__main__":
    sys.exit(main())
