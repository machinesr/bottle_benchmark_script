"""
Step 4c — Manual review HTML for split components
===================================================

Generates a single self-contained HTML reviewer for ALL components produced
by 04b. Same Y/N/U/Z mechanics as 02d/02f.

Sort order: parent_source then margin descending (best-bottle-looking first
within each source).

Decisions:
  Y = component is a bottle, keep it as a new model
  N = not a bottle, drop it
  U = unsure (treated as N by default in 04d)
  Z = undo

Usage:
    python 04c_review_components.py \
        --scores   metadata/04b_component_scores.csv \
        --out_html metadata/04c_component_review.html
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
log = logging.getLogger("step4c")


def _img_data_uri(path: Path) -> str:
    if not path.is_file():
        return ""
    try:
        return f"data:image/png;base64,{base64.b64encode(path.read_bytes()).decode('ascii')}"
    except Exception:
        return ""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", required=True, type=Path)
    ap.add_argument("--out_html", required=True, type=Path)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    df = pd.read_csv(args.scores)
    df = df[df["error_msg"].fillna("") == ""].copy()
    df = df.sort_values(["parent_source", "margin"], ascending=[True, False]).reset_index(drop=True)
    if args.limit > 0:
        df = df.head(args.limit)
    log.info("Components to review: %d", len(df))

    queue = []
    for r in df.itertuples():
        uri = _img_data_uri(Path(r.preview_path)) if pd.notna(r.preview_path) and r.preview_path else ""
        queue.append(
            {
                "parent_source": r.parent_source,
                "parent_model_id": r.parent_model_id,
                "component_id": r.component_id,
                "img": uri,
                "n_faces": int(r.n_faces),
                "face_fraction": float(r.face_fraction),
                "score_pos": float(r.score_pos),
                "score_neg": float(r.score_neg),
                "margin": float(r.margin),
                "top_pos": str(r.top_pos_prompt),
                "top_neg": str(r.top_neg_prompt),
            }
        )

    storage_key = "bottle_compreview_v1"
    queue_json = json.dumps(queue)
    storage_key_js = json.dumps(storage_key)

    html = (
        r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>Component review</title>
<style>
  html,body{margin:0;padding:0;background:
    font-family:-apple-system,system-ui,sans-serif;height:100%;overflow:hidden;}
  
  header{padding:10px 20px;border-bottom:1px solid 
  header h1{margin:0;font-size:16px;color:
  header .stats{float:right;font-size:13px;color:
  header .stats b{color:
  .progress-bar{height:4px;background:
  .progress-fill{height:100%;background:linear-gradient(90deg,
  main{flex:1;display:flex;align-items:center;justify-content:center;padding:20px;min-height:0;}
  .card{max-width:1100px;width:100%;background:
  .card .src-tag{display:inline-block;padding:2px 8px;border-radius:4px;font-size:11px;font-weight:bold;margin-bottom:8px;background:
  .card img{width:100%;max-height:60vh;object-fit:contain;background:
  .card .info{padding:12px 4px 0;line-height:1.6;font-size:13px;display:grid;grid-template-columns:1fr 1fr;gap:6px 24px;}
  .card .info .label{color:
  .card .info .value{color:
  .card .info .prompt{color:
  footer{padding:14px 20px;border-top:1px solid 
  .keys{display:flex;justify-content:center;gap:16px;}
  .key{padding:8px 16px;border-radius:6px;font-size:13px;border:1px solid 
  .key b{display:inline-block;width:22px;height:22px;line-height:22px;text-align:center;background:
  .key.y{border-color:
  .toolbar{margin-top:10px;}
  .toolbar button{padding:6px 14px;margin:0 4px;border:1px solid 
  .toolbar button.danger{border-color:
  .last-action{margin-left:10px;font-size:12px;color:
  .done-banner{text-align:center;padding:60px 20px;color:
</style>
</head><body>
<div id="app">
  <header>
    <h1>Component review</h1>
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
let decisions={}, history=[];
try{ decisions=JSON.parse(localStorage.getItem(STORAGE_KEY)||'{}');
     history=JSON.parse(localStorage.getItem(STORAGE_KEY+'_history')||'[]'); }catch(e){}
function key(q){ return q.component_id; }
function saveState(){ localStorage.setItem(STORAGE_KEY,JSON.stringify(decisions));
  localStorage.setItem(STORAGE_KEY+'_history',JSON.stringify(history)); }
function findCurrentIndex(){ for(let i=0;i<QUEUE.length;i++) if(!(key(QUEUE[i]) in decisions)) return i; return QUEUE.length; }
function updateStats(){
  const total=QUEUE.length, decidedKeys=Object.keys(decisions), decided=decidedKeys.length;
  const yes=decidedKeys.filter(k=>decisions[k]==='Y').length;
  const no=decidedKeys.filter(k=>decisions[k]==='N').length;
  const unk=decidedKeys.filter(k=>decisions[k]==='U').length;
  const pctBottle = decided>0 ? (100*yes/decided).toFixed(1) : '—';
  document.getElementById('stats').innerHTML = `<b>${decided}</b>/<b>${total}</b> &middot; Y:<b>${yes}</b> N:<b>${no}</b> U:<b>${unk}</b> &middot; ${pctBottle}% bottle`;
  document.getElementById('bar').style.width = (total ? 100*decided/total : 0) + '%';
}
function render(){
  const main=document.getElementById('main'); const idx=findCurrentIndex();
  if(idx>=QUEUE.length){
    main.innerHTML=`<div class="done-banner">✓ All ${QUEUE.length} reviewed.<br><span style="font-size:14px;color:
    updateStats(); return;
  }
  const q=QUEUE[idx];
  const img=q.img?`<img src="${q.img}" alt="">`:`<div style="height:60vh;background:
  main.innerHTML=`<div class="card">
    <div class="src-tag">${q.parent_source}</div>
    ${img}
    <div class="info">
      <span class="label">parent / cluster</span><span class="value">${q.parent_model_id} → ${q.component_id.split('__').pop()}</span>
      <span class="label">faces (frac)</span><span class="value">${q.n_faces} (${(q.face_fraction*100).toFixed(1)}%)</span>
      <span class="label">margin</span><span class="value">${q.margin>=0?'+':''}${q.margin.toFixed(3)}</span>
      <span class="label">pos / neg</span><span class="value">${q.score_pos.toFixed(3)} / ${q.score_neg.toFixed(3)}</span>
      <span class="label">top + prompt</span><span class="prompt">"${q.top_pos}"</span>
      <span class="label">top – prompt</span><span class="prompt">"${q.top_neg}"</span>
    </div></div>`;
  updateStats();
}
function decide(d){
  const idx=findCurrentIndex(); if(idx>=QUEUE.length) return;
  const q=QUEUE[idx]; const k=key(q);
  history.push({k:k,prev:decisions[k]||null});
  if(history.length>200) history.shift();
  decisions[k]=d; saveState();
  document.getElementById('last-action').textContent=`${d} on ${q.component_id.substring(0,28)}…`;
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
  if(!confirm('Wipe all component review decisions?')) return;
  decisions={}; history=[];
  localStorage.removeItem(STORAGE_KEY); localStorage.removeItem(STORAGE_KEY+'_history');
  render();
}
function exportCSV(){
  const rows=['component_id,parent_source,parent_model_id,manual_decision'];
  for(const q of QUEUE){
    const d=decisions[key(q)]||'';
    rows.push(`${q.component_id},${q.parent_source},${q.parent_model_id},${d}`);
  }
  const blob=new Blob([rows.join('\n')],{type:'text/csv'});
  const url=URL.createObjectURL(blob);
  const a=document.createElement('a'); a.href=url; a.download='04c_component_review.csv'; a.click();
  URL.revokeObjectURL(url);
}
document.addEventListener('keydown',(e)=>{
  if(e.ctrlKey||e.metaKey||e.altKey) return;
  const k=e.key.toLowerCase();
  if(k==='y'){e.preventDefault();decide('Y');}
  else if(k==='n'){e.preventDefault();decide('N');}
  else if(k==='u'){e.preventDefault();decide('U');}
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
