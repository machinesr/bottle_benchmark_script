"""
Step 5e (review) — side-by-side duplicate pair reviewer
=========================================================

Builds a self-contained HTML viewer for each pair found by 05e_redup.

For each pair, renders both models (4 views each, untextured gray, EGL) and
shows them side by side so you can confirm they really are duplicates.

Decisions:
  D = real duplicate, accept the rejection
  K = false positive, KEEP both models
  Z = undo

Sort: highest cosine similarity first (most confident dupes first), so once
you start seeing borderline cases you can stop reviewing.

Usage:
    python 05e_review_pairs.py \
        --pairs           metadata/05e_duplicate_pairs.csv \
        --normalized_dir  data/normalized \
        --out_html        metadata/05e_pairs_review.html \
        --preview_dir     /tmp/bottle_pair_preview \
        [--limit N] [--workers 4]
"""

from __future__ import annotations

import argparse
import base64
import json
import logging
import math
import os
import signal
import sys
from contextlib import contextmanager
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

import numpy as np
import pandas as pd
import trimesh
from PIL import Image
from tqdm import tqdm

import pyrender

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("step5e_review")


PREVIEW_SIZE = 224
ELEV_DEG = 20
AZIMUTHS = (0, 90, 180, 270)
YFOV_RAD = math.pi / 4
RENDER_RADIUS = 3.5


class TimeoutError_(Exception):
    pass


@contextmanager
def time_limit(seconds: int):
    def handler(signum, frame):
        raise TimeoutError_(f"timed out after {seconds}s")

    if seconds > 0 and hasattr(signal, "SIGALRM"):
        old = signal.signal(signal.SIGALRM, handler)
        signal.alarm(seconds)
        try:
            yield
        finally:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, old)
    else:
        yield


class Renderer:
    def __init__(self, size: int = PREVIEW_SIZE):
        self.size = size
        self.r = pyrender.OffscreenRenderer(viewport_width=size, viewport_height=size)
        self._gray_material = pyrender.MetallicRoughnessMaterial(
            baseColorFactor=[0.65, 0.65, 0.65, 1.0],
            metallicFactor=0.0,
            roughnessFactor=0.6,
            doubleSided=True,
        )

    def _camera_pose(self, az_deg: float, el_deg: float, radius: float = RENDER_RADIUS):
        az = math.radians(az_deg)
        el = math.radians(el_deg)
        eye = np.array(
            [
                radius * math.cos(el) * math.cos(az),
                radius * math.cos(el) * math.sin(az),
                radius * math.sin(el),
            ]
        )
        f = -eye / np.linalg.norm(eye)
        up = np.array([0.0, 0.0, 1.0])
        s = np.cross(f, up)
        s /= np.linalg.norm(s) + 1e-12
        u = np.cross(s, f)
        M = np.eye(4)
        M[:3, 0] = s
        M[:3, 1] = u
        M[:3, 2] = -f
        M[:3, 3] = eye
        return M

    def render_views(self, mesh: trimesh.Trimesh) -> list[np.ndarray]:
        scene = pyrender.Scene(bg_color=[1.0, 1.0, 1.0, 1.0], ambient_light=[0.45, 0.45, 0.45])
        pr_mesh = pyrender.Mesh.from_trimesh(mesh, material=self._gray_material, smooth=False)
        scene.add(pr_mesh)
        L = np.eye(4)
        L[:3, 3] = np.array([2.5, 2.5, 4.0])
        scene.add(pyrender.DirectionalLight(color=[1, 1, 1], intensity=4.5), pose=L)
        L2 = np.eye(4)
        L2[:3, 3] = np.array([-2.5, -2.0, 2.5])
        scene.add(pyrender.DirectionalLight(color=[1, 1, 1], intensity=2.0), pose=L2)
        cam = pyrender.PerspectiveCamera(yfov=YFOV_RAD, aspectRatio=1.0)
        cam_node = scene.add(cam, pose=np.eye(4))
        out = []
        for az in AZIMUTHS:
            scene.set_pose(cam_node, self._camera_pose(az, ELEV_DEG))
            color, _ = self.r.render(scene, flags=pyrender.RenderFlags.SKIP_CULL_FACES)
            out.append(color)
        return out

    def close(self):
        try:
            self.r.delete()
        except Exception:
            pass


def _compose_strip(views: list[np.ndarray]) -> np.ndarray:
    return np.concatenate(views, axis=1)


_RENDERER = None


def _render_one_model(args: tuple) -> tuple[str, str, str, str]:
    """Returns (source, model_id, base64_png_or_empty, error_msg)."""
    src, mid, glb_path, preview_path = args
    try:
        glb = Path(glb_path)
        if not glb.is_file():
            return src, mid, "", "glb_missing"
        with time_limit(60):
            mesh = trimesh.load(str(glb), force="mesh", process=False)
            if isinstance(mesh, trimesh.Scene):
                mesh = trimesh.util.concatenate(tuple(mesh.geometry.values()))
            if not isinstance(mesh, trimesh.Trimesh) or len(mesh.faces) == 0:
                return src, mid, "", "invalid_mesh"

            global _RENDERER
            if _RENDERER is None:
                _RENDERER = Renderer()
            views = _RENDERER.render_views(mesh)
            strip = _compose_strip(views)
            preview_path = Path(preview_path)
            preview_path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(strip).save(preview_path)
            b64 = base64.b64encode(preview_path.read_bytes()).decode("ascii")
            return src, mid, b64, ""
    except (Exception, TimeoutError_) as e:
        return src, mid, "", f"{type(e).__name__}: {e}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True, type=Path, help="metadata/05e_duplicate_pairs.csv")
    ap.add_argument("--normalized_dir", required=True, type=Path)
    ap.add_argument("--out_html", required=True, type=Path)
    ap.add_argument("--preview_dir", type=Path, default=Path("/tmp/bottle_pair_preview"))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    pairs = pd.read_csv(args.pairs)
    pairs = pairs.sort_values("dinov2_cosine", ascending=False).reset_index(drop=True)
    if args.limit > 0:
        pairs = pairs.head(args.limit)
    log.info("Pairs to review: %d", len(pairs))

    models: dict[tuple[str, str], str] = {}
    for r in pairs.itertuples():
        models[(r.source_a, r.model_id_a)] = str(args.normalized_dir / r.source_a / f"{r.model_id_a}.glb")
        models[(r.source_b, r.model_id_b)] = str(args.normalized_dir / r.source_b / f"{r.model_id_b}.glb")
    log.info("Unique models to render: %d", len(models))

    jobs = []
    for (src, mid), glb in models.items():
        preview = args.preview_dir / src / f"{mid}.png"
        jobs.append((src, mid, glb, str(preview)))

    args.preview_dir.mkdir(parents=True, exist_ok=True)
    cache: dict[tuple[str, str], str] = {}
    errors: dict[tuple[str, str], str] = {}

    if args.workers <= 1:
        for j in tqdm(jobs, desc="render", unit="model"):
            src, mid, b64, err = _render_one_model(j)
            if err:
                errors[(src, mid)] = err
            else:
                cache[(src, mid)] = b64
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(_render_one_model, j) for j in jobs]
            for f in tqdm(as_completed(futs), total=len(futs), desc="render", unit="model"):
                src, mid, b64, err = f.result()
                if err:
                    errors[(src, mid)] = err
                else:
                    cache[(src, mid)] = b64

    if errors:
        log.warning("Render errors for %d models", len(errors))
        for k, v in list(errors.items())[:5]:
            log.warning("  %s/%s: %s", k[0], k[1], v)

    queue = []
    for r in pairs.itertuples():
        a_key = (r.source_a, r.model_id_a)
        b_key = (r.source_b, r.model_id_b)
        queue.append(
            {
                "pair_id": f"{r.source_a}_{r.model_id_a}__VS__{r.source_b}_{r.model_id_b}",
                "source_a": r.source_a,
                "model_id_a": r.model_id_a,
                "source_b": r.source_b,
                "model_id_b": r.model_id_b,
                "n_faces_a": int(r.n_faces_a),
                "n_faces_b": int(r.n_faces_b),
                "sim": float(r.dinov2_cosine),
                "img_a": cache.get(a_key, ""),
                "img_b": cache.get(b_key, ""),
            }
        )

    storage_key = "bottle_pair_review_v1"
    queue_json = json.dumps(queue)
    storage_key_js = json.dumps(storage_key)

    html = (
        r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>Duplicate pair review</title>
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
  .card{max-width:1300px;width:100%;background:
  .card .sim-tag{display:inline-block;padding:2px 8px;border-radius:4px;font-size:11px;font-weight:bold;color:
  .card .sim-tag.mid{background:
  .card .sim-tag.low{background:
  .pair{display:grid;grid-template-columns:1fr 1fr;gap:12px;margin-top:12px;}
  .panel{background:
  .panel.winner{border-color:
  .panel.loser{border-color:
  .panel .head{font-size:12px;color:
  .panel .head .role{color:
  .panel .head .role.win{color:
  .panel .head .role.lose{color:
  .panel img{width:100%;display:block;background:
  .panel .placeholder{height:200px;background:
  .panel .meta{font-size:11px;color:
  footer{padding:12px 20px;border-top:1px solid 
  .keys{display:flex;justify-content:center;gap:14px;flex-wrap:wrap;}
  .key{padding:6px 14px;border-radius:6px;font-size:12px;border:1px solid 
  .key b{display:inline-block;width:20px;height:20px;line-height:20px;text-align:center;background:
  .key.d{border-color:
  .key.k{border-color:
  .key.z{border-color:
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
    <h1>Duplicate pair review <span style="font-size:12px;color:
    <div class="stats" id="stats"></div>
    <div class="progress-bar"><div class="progress-fill" id="bar" style="width:0%"></div></div>
  </header>
  <main id="main"></main>
  <footer>
    <div class="keys">
      <div class="key d"><b>D</b>real duplicate (drop loser)</div>
      <div class="key k"><b>K</b>keep both (false positive)</div>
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
let decisions={}, history=[];
try{
  decisions=JSON.parse(localStorage.getItem(STORAGE_KEY)||'{}');
  history=JSON.parse(localStorage.getItem(STORAGE_KEY+'_history')||'[]');
}catch(e){}
function key(q){ return q.pair_id; }
function saveState(){
  localStorage.setItem(STORAGE_KEY,JSON.stringify(decisions));
  localStorage.setItem(STORAGE_KEY+'_history',JSON.stringify(history));
}
function findCurrentIndex(){
  for(let i=0;i<QUEUE.length;i++) if(!(key(QUEUE[i]) in decisions)) return i;
  return QUEUE.length;
}
function updateStats(){
  const total=QUEUE.length;
  const dk=Object.keys(decisions);
  const decided=dk.length;
  const d=dk.filter(k=>decisions[k]==='D').length;
  const kk=dk.filter(k=>decisions[k]==='K').length;
  document.getElementById('stats').innerHTML =
    `<b>${decided}</b>/<b>${total}</b> &middot; D:<b>${d}</b> K:<b>${kk}</b>`;
  document.getElementById('bar').style.width = (total ? 100*decided/total : 0) + '%';
}
function simClass(s){
  if(s>=0.97) return '';
  if(s>=0.95) return 'mid';
  return 'low';
}
function panel(role, src, mid, faces, img, isWin){
  const inner = img
    ? `<img src="data:image/png;base64,${img}" alt="">`
    : `<div class="placeholder">no preview</div>`;
  const cls = isWin ? 'winner' : 'loser';
  const roleCls = isWin ? 'win' : 'lose';
  const roleLabel = isWin ? 'WINNER (kept)' : 'LOSER (would drop)';
  return `<div class="panel ${cls}">
    <div class="head">
      <span class="role ${roleCls}">${roleLabel}</span>
      <span>${src} &middot; ${faces.toLocaleString()} faces</span>
    </div>
    ${inner}
    <div class="meta">${mid}</div>
  </div>`;
}
function render(){
  const main=document.getElementById('main');
  const idx=findCurrentIndex();
  if(idx>=QUEUE.length){
    main.innerHTML=`<div class="done-banner">✓ All ${QUEUE.length} reviewed.<br><span style="font-size:14px;color:
    updateStats(); return;
  }
  const q=QUEUE[idx];
  // The "winner" is the higher face count; loser would be dropped if this pair stands.
  const aWins = q.n_faces_a >= q.n_faces_b;
  const left  = aWins
    ? panel('A', q.source_a, q.model_id_a, q.n_faces_a, q.img_a, true)
    : panel('A', q.source_a, q.model_id_a, q.n_faces_a, q.img_a, false);
  const right = aWins
    ? panel('B', q.source_b, q.model_id_b, q.n_faces_b, q.img_b, false)
    : panel('B', q.source_b, q.model_id_b, q.n_faces_b, q.img_b, true);
  main.innerHTML = `<div class="card">
    <div>
      <span class="sim-tag ${simClass(q.sim)}">cos sim ${q.sim.toFixed(4)}</span>
      <span style="font-size:12px;color:
    </div>
    <div class="pair">${left}${right}</div>
  </div>`;
  updateStats();
}
function decide(d){
  const idx=findCurrentIndex(); if(idx>=QUEUE.length) return;
  const q=QUEUE[idx]; const k=key(q);
  history.push({k:k, prev:decisions[k]||null});
  if(history.length>500) history.shift();
  decisions[k]=d; saveState();
  document.getElementById('last-action').textContent=`${d} on pair ${idx+1}`;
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
  if(!confirm('Wipe all pair decisions?')) return;
  decisions={}; history=[];
  localStorage.removeItem(STORAGE_KEY); localStorage.removeItem(STORAGE_KEY+'_history');
  render();
}
function exportCSV(){
  const rows=['source_a,model_id_a,source_b,model_id_b,dinov2_cosine,manual_decision'];
  for(const q of QUEUE){
    const d=decisions[key(q)]||'';
    rows.push(`${q.source_a},${q.model_id_a},${q.source_b},${q.model_id_b},${q.sim.toFixed(4)},${d}`);
  }
  const blob=new Blob([rows.join('\n')],{type:'text/csv'});
  const url=URL.createObjectURL(blob);
  const a=document.createElement('a'); a.href=url; a.download='05e_pairs_review.csv'; a.click();
  URL.revokeObjectURL(url);
}
document.addEventListener('keydown',(e)=>{
  if(e.ctrlKey||e.metaKey||e.altKey) return;
  const k=e.key.toLowerCase();
  if(k==='d'){e.preventDefault();decide('D');}
  else if(k==='k'){e.preventDefault();decide('K');}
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
