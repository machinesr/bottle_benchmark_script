"""
Step 8 — LRM-format multi-view rendering driver
==================================================

For every model in metadata/08_splits.csv, renders 32 views at 512x512 in
Objaverse / OpenLRM style, with NeRF-compatible camera metadata.

Output layout:
  data/lrm/
    {source}/
      {model_id}/
        000.png ... 031.png       
        cameras.json              
        meta.json                 

Behavior:
  1. Reads splits CSV.
  2. Resolves each row's GLB path (in data/cleaned/).
  3. Skips rows already rendered (resume mode).
  4. Spawns Blender subprocesses in batches of N models each.
     Each subprocess renders its batch and writes RGBA PNGs.
  5. After each batch, the driver composites RGBA->RGB-on-white in-place
     so downstream training code can consume RGB PNGs directly.

Local vs rented GPU is controlled by --device (GPU/CPU).

Usage:
    
    python 08_render_lrm.py \
        --splits         metadata/08_splits.csv \
        --cleaned_dir    data/cleaned \
        --out_dir        data/lrm \
        --batch_size     5 \
        --device         GPU \
        --limit          10

    
    python 08_render_lrm.py \
        --splits         metadata/08_splits.csv \
        --cleaned_dir    data/cleaned \
        --out_dir        data/lrm \
        --batch_size     20 \
        --device         GPU
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pandas as pd
from PIL import Image
from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("step8")

_THIS_DIR = Path(__file__).parent
BLENDER_WORKER = _THIS_DIR / "08_blender_lrm.py"

N_VIEWS = 32


def _is_model_done(out_dir: Path) -> bool:
    """A model is considered done if all 32 PNGs + cameras.json + meta.json exist."""
    if not (out_dir / "cameras.json").is_file():
        return False
    if not (out_dir / "meta.json").is_file():
        return False
    for i in range(N_VIEWS):
        if not (out_dir / f"{i:03d}.png").is_file():
            return False
    return True


def _composite_to_white(model_dir: Path) -> int:
    """Composite all RGBA PNGs in this model dir onto white (in place).
    Returns count converted. Idempotent: PNGs already in RGB mode are skipped."""
    n = 0
    for i in range(N_VIEWS):
        p = model_dir / f"{i:03d}.png"
        if not p.is_file():
            continue
        try:
            im = Image.open(p)
            if im.mode == "RGBA":
                bg = Image.new("RGB", im.size, (255, 255, 255))
                bg.paste(im, mask=im.split()[-1])
                bg.save(p)
                n += 1
        except Exception as e:
            log.warning("composite failed for %s: %s", p, e)
    return n


def _run_blender_chunk(
    blender_bin: str, jobs: list, device: str, chunk_label: str, timeout_per_model: int = 180
) -> bool:
    """Spawn one Blender subprocess for this chunk."""
    if not BLENDER_WORKER.is_file():
        log.error("Worker missing: %s", BLENDER_WORKER)
        return False

    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump(jobs, f)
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
            "--device",
            device,
            "--n_views",
            str(N_VIEWS),
        ]
        timeout = timeout_per_model * len(jobs) + 60
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
            if r.returncode != 0:
                log.warning("%s rc=%d", chunk_label, r.returncode)
                for line in (r.stderr or "").strip().splitlines()[-8:]:
                    log.warning("  %s", line)
                return False
            return True
        except subprocess.TimeoutExpired:
            log.warning("%s TIMEOUT", chunk_label)
            return False
    finally:
        try:
            os.unlink(jobs_file)
        except Exception:
            pass


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", required=True, type=Path, help="metadata/08_splits.csv")
    ap.add_argument("--cleaned_dir", required=True, type=Path, help="root dir containing {source}/{model_id}.glb")
    ap.add_argument("--out_dir", required=True, type=Path, help="data/lrm — per-model dirs are created here")
    ap.add_argument("--batch_size", type=int, default=20, help="models per Blender subprocess (amortizes startup)")
    ap.add_argument(
        "--device",
        choices=["GPU", "CPU"],
        default="GPU",
        help="Cycles compute device. Falls back to CPU if GPU init fails.",
    )
    ap.add_argument("--blender_bin", default="blender")
    ap.add_argument("--limit", type=int, default=0, help="cap to first N models (for trials)")
    ap.add_argument("--no_composite", action="store_true", help="skip the RGBA->RGB-on-white pass (keep RGBA outputs)")
    ap.add_argument(
        "--timeout_per_model", type=int, default=180, help="seconds per model before Blender chunk times out"
    )
    args = ap.parse_args()

    splits = pd.read_csv(args.splits)
    log.info("Splits: %d rows", len(splits))
    log.info("\n%s", splits["split"].value_counts().reindex(["train", "val", "test"]).to_string())

    args.out_dir.mkdir(parents=True, exist_ok=True)

    jobs = []
    n_skipped = n_missing_glb = 0
    for r in splits.itertuples(index=False):
        glb = args.cleaned_dir / r.source / f"{r.model_id}.glb"
        if not glb.is_file():
            n_missing_glb += 1
            continue
        out_dir = args.out_dir / r.source / r.model_id
        if _is_model_done(out_dir):
            n_skipped += 1
            continue
        jobs.append(
            {
                "glb": str(glb.resolve()),
                "out_dir": str(out_dir.resolve()),
                "model_id": r.model_id,
                "source": r.source,
                "split": r.split,
                "class_shape": r.class_shape,
            }
        )

    if args.limit > 0:
        jobs = jobs[: args.limit]
        log.info("Limited to first %d jobs", args.limit)

    log.info("Jobs to render: %d  (skipped=%d already-done, missing_glb=%d)", len(jobs), n_skipped, n_missing_glb)

    if not jobs:
        log.info("Nothing to render.")
        return 0

    n_chunks = (len(jobs) + args.batch_size - 1) // args.batch_size
    log.info(
        "Rendering %d models in %d chunks of <= %d  (device=%s)", len(jobs), n_chunks, args.batch_size, args.device
    )

    t0 = time.time()
    pbar = tqdm(total=len(jobs), desc="render", unit="model")
    n_chunk_ok = n_chunk_err = 0
    for ci in range(n_chunks):
        chunk = jobs[ci * args.batch_size : (ci + 1) * args.batch_size]
        ok = _run_blender_chunk(
            args.blender_bin, chunk, args.device, f"chunk {ci + 1}/{n_chunks}", timeout_per_model=args.timeout_per_model
        )
        if ok:
            n_chunk_ok += 1
        else:
            n_chunk_err += 1

        if not args.no_composite:
            for j in chunk:
                _composite_to_white(Path(j["out_dir"]))

        pbar.update(len(chunk))
    pbar.close()

    elapsed = time.time() - t0
    per_model = elapsed / max(1, len(jobs))
    log.info(
        "Done.  chunks: ok=%d err=%d  time=%.1fmin  (%.1fs/model)", n_chunk_ok, n_chunk_err, elapsed / 60.0, per_model
    )

    n_complete = n_partial = n_failed = 0
    for j in jobs:
        out_dir = Path(j["out_dir"])
        if _is_model_done(out_dir):
            n_complete += 1
        elif (out_dir / "ERROR.txt").is_file():
            n_failed += 1
        else:
            n_partial += 1
    log.info("Output verification: complete=%d, partial=%d, failed=%d", n_complete, n_partial, n_failed)

    if n_partial > 0:
        log.info("To finish partial models, re-run with same args (resume is automatic).")

    return 0 if (n_chunk_err == 0 and n_partial == 0 and n_failed == 0) else 1


if __name__ == "__main__":
    sys.exit(main())
