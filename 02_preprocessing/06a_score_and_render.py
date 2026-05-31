"""
Step 6a — composite suspicion scoring + 8-view rendering
==========================================================

For each kept model from 05_normalization.csv:
  1. Compute a composite suspicion score in [0, 1] from existing manifest
     fields and three new geometric signals (env-attached detection).
  2. Render 8 views (azimuth 0..315, elev +20°) at 256x256 untextured gray.
  3. Save previews to --preview_dir as <source>/<model_id>.png (one PNG with
     8 panels in a 2x4 grid).
  4. Write metadata/06a_qc_queue.csv with one row per model, including
     all per-component scores and a list of human-readable suspicion reasons.

Composite score (higher = more suspicious):
  0.25 * (1 - clip_margin_norm)            
  0.20 * (1 - orientation_confidence)      
  0.15 * low_face_penalty                  
  0.20 * bottom_footprint_penalty          
  0.10 * bottom_mass_penalty               
  0.10 * came_from_component_split         

Reviewer (06b) sorts DESCENDING (most suspicious first), stop-anywhere.

Usage:
    python 06a_score_and_render.py \
        --manifest_in    metadata/05_normalization.csv \
        --normalized_dir data/normalized \
        --step02_csv     metadata/02_category_verification_manual.csv \
        --step04_csv     metadata/04_components_applied.csv \
        --out_csv        metadata/06a_qc_queue.csv \
        --preview_dir    /tmp/bottle_qc_preview \
        [--limit N] [--workers 4] [--resume]
"""

from __future__ import annotations

import argparse
import logging
import math
import os
import signal
import sys
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import pandas as pd
import trimesh
from PIL import Image
from scipy.spatial import ConvexHull

try:
    from scipy.spatial import QhullError
except ImportError:
    from scipy.spatial.qhull import QhullError
from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("step6a")


PREVIEW_SIZE = 256
ELEV_DEG = 20
AZIMUTHS = (0, 45, 90, 135, 180, 225, 270, 315)
GRID_COLS = 4
GRID_ROWS = 2
RENDER_RADIUS = 3.5


_THIS_DIR = Path(__file__).parent
BLENDER_WORKER = _THIS_DIR / "render_blender.py"


LOW_FACE_THRESHOLD = 1000
LOW_FACE_FLOOR = 200
BOTTOM_FOOTPRINT_NORMAL = 1.2
BOTTOM_FOOTPRINT_BAD = 2.0
BOTTOM_MASS_NORMAL = 0.40
BOTTOM_MASS_BAD = 0.55
CLIP_MARGIN_NORMAL = 0.20
CLIP_MARGIN_BAD = 0.00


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


def _compose_grid(views: list[np.ndarray]) -> np.ndarray:
    """8 views into 2x4 grid."""
    rows = []
    for r in range(GRID_ROWS):
        rows.append(np.concatenate(views[r * GRID_COLS : (r + 1) * GRID_COLS], axis=1))
    return np.concatenate(rows, axis=0)


def _sample_points(mesh: trimesh.Trimesh, n: int = 10000) -> np.ndarray:
    try:
        pts, _ = trimesh.sample.sample_surface(mesh, n)
        if len(pts) >= 100:
            return np.asarray(pts)
    except Exception:
        pass
    v = np.asarray(mesh.vertices)
    if len(v) > n:
        idx = np.random.default_rng(0).choice(len(v), size=n, replace=False)
        return v[idx]
    return v


def _slab_footprint(points: np.ndarray, z_lo: float, z_hi: float) -> float:
    """Convex-hull XY area of points within [z_lo, z_hi]. Returns NaN if too sparse."""
    mask = (points[:, 2] >= z_lo) & (points[:, 2] <= z_hi)
    xy = points[mask][:, :2]
    if len(xy) < 4:
        return float("nan")
    try:
        return float(ConvexHull(xy).volume)
    except (QhullError, ValueError):
        return float("nan")


def _env_signals(mesh: trimesh.Trimesh) -> tuple[float, float]:
    """
    Returns (bottom_footprint_ratio, bottom_mass_fraction).
    Both are robust to the bottle's overall scale (computed from normalized mesh).

    bottom_footprint_ratio: footprint(bottom 5%) / median_footprint(middle 60%)
                            real bottle: 0.8 - 1.3
                            bottle on table: 2.0+
    bottom_mass_fraction:   fraction of points within bottom 30% of Z range
                            real bottle: 0.30 - 0.40
                            bottle on table: 0.50+
    """
    pts = _sample_points(mesh, 10000)
    z = pts[:, 2]
    z_min, z_max = float(z.min()), float(z.max())
    h = z_max - z_min
    if h < 1e-9:
        return float("nan"), float("nan")

    foot_bottom = _slab_footprint(pts, z_min, z_min + 0.05 * h)
    middles = []
    for i in range(6):
        lo = z_min + (0.20 + 0.10 * i) * h
        hi = lo + 0.10 * h
        f = _slab_footprint(pts, lo, hi)
        if not np.isnan(f):
            middles.append(f)
    if not middles or np.isnan(foot_bottom):
        foot_ratio = float("nan")
    else:
        foot_ratio = foot_bottom / max(np.median(middles), 1e-9)

    bottom_mass = float((z <= z_min + 0.30 * h).sum()) / len(z)
    return foot_ratio, bottom_mass


def _ramp(x: float, normal: float, bad: float) -> float:
    """Ramp from 0 (at `normal`) to 1 (at `bad`). Clamp at endpoints."""
    if math.isnan(x):
        return 0.5
    if normal < bad:
        if x <= normal:
            return 0.0
        if x >= bad:
            return 1.0
        return (x - normal) / (bad - normal)
    else:
        if x >= normal:
            return 0.0
        if x <= bad:
            return 1.0
        return (normal - x) / (normal - bad)


def _compute_score(
    clip_margin: float, orient_conf: float, n_faces: int, foot_ratio: float, bottom_mass: float, from_component: bool
) -> tuple[float, list[str]]:
    """Returns (score in [0,1], reason strings for ones that contributed)."""
    reasons: list[str] = []

    p_clip = _ramp(clip_margin, CLIP_MARGIN_NORMAL, CLIP_MARGIN_BAD)
    if p_clip > 0.3:
        reasons.append(f"low CLIP margin ({clip_margin:.3f})")

    p_orient = 1.0 - max(0.0, min(1.0, orient_conf))
    if p_orient > 0.3:
        reasons.append(f"low orientation confidence ({orient_conf:.2f})")

    if n_faces <= LOW_FACE_FLOOR:
        p_face = 1.0
        reasons.append(f"very low face count ({n_faces})")
    elif n_faces < LOW_FACE_THRESHOLD:
        p_face = (LOW_FACE_THRESHOLD - n_faces) / (LOW_FACE_THRESHOLD - LOW_FACE_FLOOR)
        reasons.append(f"low face count ({n_faces})")
    else:
        p_face = 0.0

    p_foot = _ramp(foot_ratio, BOTTOM_FOOTPRINT_NORMAL, BOTTOM_FOOTPRINT_BAD)
    if p_foot > 0.3 and not math.isnan(foot_ratio):
        reasons.append(f"wide bottom footprint ({foot_ratio:.2f}x body — possible attached base)")

    p_mass = _ramp(bottom_mass, BOTTOM_MASS_NORMAL, BOTTOM_MASS_BAD)
    if p_mass > 0.3 and not math.isnan(bottom_mass):
        reasons.append(f"bottom-heavy mass distribution ({bottom_mass * 100:.0f}% of points in lower third)")

    p_comp = 1.0 if from_component else 0.0
    if from_component:
        reasons.append("from component split (04d)")

    score = 0.25 * p_clip + 0.20 * p_orient + 0.15 * p_face + 0.20 * p_foot + 0.10 * p_mass + 0.10 * p_comp
    return float(min(1.0, score)), reasons


@dataclass
class QcRow:
    source: str
    model_id: str
    glb_path: str
    preview_path: str
    n_faces: int
    clip_margin: float
    orientation_confidence: float
    foot_ratio: float
    bottom_mass: float
    from_component: bool
    suspicion_score: float
    suspicion_reasons: str
    error_msg: str


def _process_one(args: tuple) -> dict:
    """
    Score-only worker: loads the mesh, computes geometric env signals, computes
    suspicion score. Does NOT render. Rendering happens in a separate Blender
    batch pass after all scoring is complete.

    The `preview_path` is the FINAL location where the 2x4 grid PNG will be
    saved. We pre-populate it on the record so downstream consumers know
    where to look once the Blender pass has run.
    """
    src, mid, glb_path, preview_path, n_faces, clip_margin, orient_conf, from_component = args
    rec = QcRow(
        source=src,
        model_id=mid,
        glb_path=str(glb_path),
        preview_path=str(preview_path),
        n_faces=int(n_faces),
        clip_margin=float(clip_margin),
        orientation_confidence=float(orient_conf),
        foot_ratio=float("nan"),
        bottom_mass=float("nan"),
        from_component=bool(from_component),
        suspicion_score=0.0,
        suspicion_reasons="",
        error_msg="",
    )
    try:
        glb_path = Path(glb_path)
        if not glb_path.is_file():
            rec.error_msg = "glb_missing"
            return asdict(rec)

        with time_limit(60):
            loaded = trimesh.load(str(glb_path), process=False)
            if isinstance(loaded, trimesh.Scene):
                geos = tuple(loaded.geometry.values())
                if not geos:
                    raise RuntimeError("empty scene")
                concat = trimesh.util.concatenate(geos)
                if not isinstance(concat, trimesh.Trimesh) or len(concat.faces) == 0:
                    raise RuntimeError("scene concatenate produced empty mesh")
                mesh_for_signals = concat
            elif isinstance(loaded, trimesh.Trimesh):
                if len(loaded.faces) == 0:
                    raise RuntimeError("zero faces")
                mesh_for_signals = loaded
            else:
                raise RuntimeError(f"unexpected load type: {type(loaded).__name__}")

            foot, mass = _env_signals(mesh_for_signals)
            rec.foot_ratio = foot
            rec.bottom_mass = mass
            rec.n_faces = int(len(mesh_for_signals.faces))

            score, reasons = _compute_score(
                clip_margin=clip_margin,
                orient_conf=orient_conf,
                n_faces=rec.n_faces,
                foot_ratio=foot,
                bottom_mass=mass,
                from_component=from_component,
            )
            rec.suspicion_score = score
            rec.suspicion_reasons = "; ".join(reasons)
        return asdict(rec)
    except (Exception, TimeoutError_) as e:
        rec.error_msg = (f"{type(e).__name__}: {e} | " + traceback.format_exc().splitlines()[-1])[:400]
        return asdict(rec)


def _blender_render_batch(jobs: list[dict], blender_bin: str, batch_size: int, quiet: bool = False) -> tuple[int, int]:
    """
    Run Blender as subprocess on chunks of `batch_size` jobs each.
    Each job is {"glb": ..., "out_dir": ..., "model_id": ...}.
    Returns (n_ok_subprocess, n_err_subprocess) — counts of subprocess invocations.
    Per-model success/failure is determined later by checking for view PNGs.
    """
    import json as _json
    import subprocess
    import tempfile

    if not BLENDER_WORKER.is_file():
        raise RuntimeError(f"Blender worker script not found: {BLENDER_WORKER}")

    n_chunks = (len(jobs) + batch_size - 1) // batch_size
    log.info("Blender: %d jobs across %d batches of up to %d", len(jobs), n_chunks, batch_size)

    n_ok = n_err = 0
    pbar = tqdm(total=len(jobs), desc="blender", unit="model")
    for ci in range(n_chunks):
        chunk = jobs[ci * batch_size : (ci + 1) * batch_size]

        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
            _json.dump(chunk, f)
            jobs_file = f.name
        try:
            cmd = [
                blender_bin,
                "--background",
                "--python",
                str(BLENDER_WORKER),
                "--",
                "--input",
                jobs_file,
                "--size",
                str(PREVIEW_SIZE),
            ]
            try:
                result = subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    timeout=60 * len(chunk) + 120,
                )
                if result.returncode == 0:
                    n_ok += 1
                else:
                    n_err += 1
                    if not quiet:
                        log.warning("Blender chunk %d/%d returned %d", ci + 1, n_chunks, result.returncode)

                        if result.stderr:
                            for line in result.stderr.strip().splitlines()[-5:]:
                                log.warning("  blender: %s", line)
            except subprocess.TimeoutExpired:
                n_err += 1
                log.warning("Blender chunk %d/%d TIMED OUT", ci + 1, n_chunks)
        finally:
            try:
                os.unlink(jobs_file)
            except Exception:
                pass
        pbar.update(len(chunk))
    pbar.close()
    return n_ok, n_err


def _stitch_views(view_dir: Path, out_path: Path) -> bool:
    """Read view_0.png ... view_7.png from view_dir, stitch to 2x4 grid PNG.
    RGBA renders (from film_transparent=True) are composited onto white
    so the QC reviewer's dark background doesn't bleed through.
    Returns True on success."""
    try:
        views = []
        for i in range(len(AZIMUTHS)):
            p = view_dir / f"view_{i}.png"
            if not p.is_file():
                return False
            im = Image.open(p)
            if im.mode == "RGBA":
                bg = Image.new("RGB", im.size, (255, 255, 255))
                bg.paste(im, mask=im.split()[-1])
                im = bg
            else:
                im = im.convert("RGB")
            views.append(np.asarray(im))
        grid = _compose_grid(views)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(grid).save(out_path)
        return True
    except Exception as e:
        log.warning("stitch failed for %s: %s", view_dir, e)
        return False


def _build_step2_lookup(step02_csv: Path | None) -> dict[tuple[str, str], float]:
    """Return (source, model_id) -> CLIP margin (positive=passed easily, 0=borderline)."""
    if step02_csv is None or not step02_csv.is_file():
        log.warning("Step 2 CSV not provided/found — clip_margin will be NaN for all rows")
        return {}
    df = pd.read_csv(step02_csv)

    margin_col = None
    for c in ("margin", "score_margin", "clip_margin"):
        if c in df.columns:
            margin_col = c
            break
    if margin_col is None:
        if "score_pos" in df.columns and "score_neg" in df.columns:
            df["_margin"] = df["score_pos"] - df["score_neg"]
            margin_col = "_margin"
    if margin_col is None:
        log.warning("Could not find margin column in %s — clip_margin set to 0 for all rows", step02_csv)
        return {}
    out: dict[tuple[str, str], float] = {}
    for r in df.itertuples():
        try:
            out[(r.source, r.model_id)] = float(getattr(r, margin_col))
        except Exception:
            pass
    return out


def _build_component_set(step04_csv: Path | None) -> set[tuple[str, str]]:
    """Return set of (source, model_id) for models that came from component split."""
    if step04_csv is None or not step04_csv.is_file():
        return set()
    df = pd.read_csv(step04_csv)
    if "manual_decision" in df.columns:
        mask = df["manual_decision"].astype(str).str.upper().isin(["Y", "U"])
        df = df[mask]
    out: set[tuple[str, str]] = set()
    for r in df.itertuples():
        if "__c" in str(r.model_id):
            out.add((r.source, r.model_id))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest_in", required=True, type=Path, help="metadata/05_normalization.csv")
    ap.add_argument("--normalized_dir", required=True, type=Path, help="data/normalized/")
    ap.add_argument(
        "--step02_csv", type=Path, default=None, help="metadata/02_category_verification_manual.csv (for clip_margin)"
    )
    ap.add_argument(
        "--step04_csv", type=Path, default=None, help="metadata/04_components_applied.csv (for from_component flag)"
    )
    ap.add_argument("--out_csv", required=True, type=Path)
    ap.add_argument("--preview_dir", required=True, type=Path)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4, help="parallel workers for the score-only pass (CPU)")
    ap.add_argument(
        "--blender_bin", type=str, default="blender", help="path to blender executable (default: 'blender' on PATH)"
    )
    ap.add_argument(
        "--render_batch_size",
        type=int,
        default=50,
        help="how many models to render per Blender subprocess (amortizes startup ~3-5s per process)",
    )
    ap.add_argument(
        "--skip_render",
        action="store_true",
        help="run only the scoring pass, skip Blender rendering (useful for tuning suspicion thresholds quickly)",
    )
    ap.add_argument(
        "--blender_views_dir",
        type=Path,
        default=None,
        help="where Blender writes per-model view PNGs (default: <preview_dir>/_views/<source>/<model_id>/)",
    )
    ap.add_argument(
        "--resume",
        action="store_true",
        help="skip rows already in --out_csv (and skip stitching models that already have a preview PNG)",
    )
    args = ap.parse_args()

    manif = pd.read_csv(args.manifest_in)
    kept = manif[manif["status"] == "kept"].copy()
    log.info("Kept rows in 05 manifest: %d", len(kept))

    clip_lookup = _build_step2_lookup(args.step02_csv)
    log.info("Step 2 CLIP margin lookup: %d entries", len(clip_lookup))

    component_set = _build_component_set(args.step04_csv)
    log.info("Component-split models (from 04d): %d", len(component_set))

    existing: list[dict] = []
    done_keys: set[tuple[str, str]] = set()
    if args.resume and args.out_csv.is_file():
        ex = pd.read_csv(args.out_csv)
        existing = ex.to_dict("records")
        for r in ex.itertuples():
            done_keys.add((r.source, r.model_id))
        log.info("Resume: %d rows already in output", len(done_keys))

    jobs = []
    for r in kept.itertuples(index=False):
        key = (r.source, r.model_id)
        if key in done_keys:
            continue
        glb = args.normalized_dir / r.source / f"{r.model_id}.glb"

        n_faces_hint = int(getattr(r, "n_faces", 0) or 0)
        clip_margin = clip_lookup.get(key, 0.0)
        orient_conf = float(getattr(r, "combined_confidence", 1.0) or 1.0)
        from_component = key in component_set
        preview = args.preview_dir / r.source / f"{r.model_id}.png"
        jobs.append(
            (r.source, r.model_id, str(glb), str(preview), n_faces_hint, clip_margin, orient_conf, from_component)
        )

    if args.limit > 0:
        jobs = jobs[: args.limit]
    log.info("Jobs to run: %d (workers=%d)", len(jobs), args.workers)

    args.preview_dir.mkdir(parents=True, exist_ok=True)
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)

    results: list[dict] = list(existing)
    if args.workers <= 1:
        for j in tqdm(jobs, desc="score", unit="model"):
            results.append(_process_one(j))
            if len(results) % 200 == 0:
                pd.DataFrame(results).to_csv(args.out_csv, index=False)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(_process_one, j) for j in jobs]
            done = 0
            for f in tqdm(as_completed(futs), total=len(futs), desc="score", unit="model"):
                results.append(f.result())
                done += 1
                if done % 200 == 0:
                    pd.DataFrame(results).to_csv(args.out_csv, index=False)

    df = pd.DataFrame(results)

    df = df.sort_values("suspicion_score", ascending=False, kind="mergesort").reset_index(drop=True)
    df.to_csv(args.out_csv, index=False)

    n_err = int((df["error_msg"].fillna("") != "").sum())
    log.info("Scoring done. rows=%d, errors=%d", len(df), n_err)
    if n_err > 0:
        log.info("Top scoring errors:")
        log.info("\n%s", df[df["error_msg"].fillna("") != ""]["error_msg"].head(5).to_string())

    if not args.skip_render:
        views_dir = args.blender_views_dir or (args.preview_dir / "_views")
        views_dir.mkdir(parents=True, exist_ok=True)

        valid_rows = df[df["error_msg"].fillna("") == ""]
        render_jobs = []
        for r in valid_rows.itertuples(index=False):
            preview = Path(r.preview_path)
            if args.resume and preview.is_file():
                continue
            if not Path(r.glb_path).is_file():
                continue
            per_model_dir = views_dir / r.source / r.model_id
            render_jobs.append(
                {
                    "glb": str(Path(r.glb_path).resolve()),
                    "out_dir": str(per_model_dir.resolve()),
                    "model_id": r.model_id,
                    "_preview_path": str(preview.resolve()),
                }
            )

        log.info(
            "Render jobs queued: %d (resume mode skipped %d already-rendered)",
            len(render_jobs),
            len(valid_rows) - len(render_jobs),
        )

        if render_jobs:
            n_chunk_ok, n_chunk_err = _blender_render_batch(
                [{k: v for k, v in j.items() if not k.startswith("_")} for j in render_jobs],
                blender_bin=args.blender_bin,
                batch_size=args.render_batch_size,
            )
            log.info("Blender batches: ok=%d, err=%d", n_chunk_ok, n_chunk_err)

            n_stitched = n_stitch_failed = 0
            for j in tqdm(render_jobs, desc="stitch", unit="model"):
                ok = _stitch_views(Path(j["out_dir"]), Path(j["_preview_path"]))
                if ok:
                    n_stitched += 1
                else:
                    n_stitch_failed += 1
            log.info("Stitching: ok=%d, failed=%d", n_stitched, n_stitch_failed)

            if n_stitch_failed > 0:
                missing = {Path(j["_preview_path"]) for j in render_jobs if not Path(j["_preview_path"]).is_file()}
                for i, row in df.iterrows():
                    if Path(row["preview_path"]) in missing and not row["error_msg"]:
                        df.at[i, "error_msg"] = "blender_render_failed"
                df.to_csv(args.out_csv, index=False)

    valid = df[df["error_msg"].fillna("") == ""]
    if len(valid):
        s = valid["suspicion_score"]
        log.info(
            "Suspicion: min=%.3f p10=%.3f median=%.3f p90=%.3f max=%.3f",
            s.min(),
            s.quantile(0.10),
            s.median(),
            s.quantile(0.90),
            s.max(),
        )
        log.info("Models with score > 0.50 (likely review-worthy): %d", int((s > 0.50).sum()))
        log.info("Models with score > 0.30: %d", int((s > 0.30).sum()))
    log.info("Final rows: %d (valid=%d, errors=%d)", len(df), len(valid), int((df["error_msg"].fillna("") != "").sum()))
    log.info("Wrote: %s", args.out_csv)
    return 0


if __name__ == "__main__":
    sys.exit(main())
