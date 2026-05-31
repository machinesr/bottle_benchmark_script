"""
Compute eval metrics (IoU, Chamfer-L1, Normal Consistency) for each
predicted mesh vs its GT GLB.

Inputs:
  --pred_root   data/eval/openlrm        per-(object, view) predicted .obj files
  --gt_root     data/cleaned             ground-truth GLBs from preprocessing
  --classification  metadata/07_classification.csv   shape labels per object
  --out_csv     data/eval/openlrm/metrics.csv

For each predicted mesh `data/eval/openlrm/{source}/{mid}__v{NNN}.obj`:
  1. Find matching GT at `data/cleaned/{source}/{mid}.glb`
  2. Watertight + normalize both (lib/mesh_utils.prepare_pair_for_metrics)
  3. Compute the 3 metrics (lib/metrics.compute_all_metrics)
  4. Append row to CSV

Resumability: CSV is appended row-by-row. Re-running skips rows already
present (matched by source, model_id, view_id).

Multiprocessing: pool of N workers, spawn-context. Each task is one
(pred, GT) pair. Workers are pure CPU, no GPU needed.

Per-task timeout: each worker installs SIGALRM with --task_timeout seconds.
Pathological meshes (non-manifold GLBs that send watertight pipelines into
long voxel-MC loops) get killed cleanly and recorded as failed:timeout.

Run from project root:
    python scripts/04_evaluation/02_run_metrics.py \\
        --pred_root data/eval/openlrm \\
        --gt_root data/cleaned \\
        --classification metadata/07_classification.csv \\
        --out_csv data/eval/openlrm/metrics.csv \\
        --workers 6 \\
        --task_timeout 120
"""

from __future__ import annotations

import argparse
import csv
import logging
import multiprocessing as mp
import re
import sys
import time
from dataclasses import dataclass, asdict
from pathlib import Path

import pandas as pd


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger(__name__)


CSV_FIELDS = [
    "source",
    "model_id",
    "view_id",
    "class_shape",
    "iou",
    "chamfer_l1",
    "normal_consistency",
    "status",
    "elapsed_s",
]


PRED_NAME_RE = re.compile(r"^(?P<mid>.+)__v(?P<view>\d{3})\.obj$")


@dataclass
class MetricRow:
    source: str
    model_id: str
    view_id: int
    class_shape: str
    iou: float
    chamfer_l1: float
    normal_consistency: float
    status: str
    elapsed_s: float


def _discover_tasks(pred_root: Path, gt_root: Path, class_map: dict[tuple[str, str], str]) -> list[dict]:
    tasks = []
    n_missing_gt = 0
    n_skipped_pattern = 0
    n_no_class = 0

    for pred_path in sorted(pred_root.rglob("*.obj")):
        source = pred_path.parent.name
        m = PRED_NAME_RE.match(pred_path.name)
        if not m:
            n_skipped_pattern += 1
            continue
        mid = m.group("mid")
        view_id = int(m.group("view"))

        gt_path = gt_root / source / f"{mid}.glb"
        if not gt_path.is_file():
            n_missing_gt += 1
            continue

        class_shape = class_map.get((source, mid), "unknown")
        if class_shape == "unknown":
            n_no_class += 1

        tasks.append(
            {
                "source": source,
                "model_id": mid,
                "view_id": view_id,
                "class_shape": class_shape,
                "pred_path": str(pred_path),
                "gt_path": str(gt_path),
            }
        )

    log.info(
        f"Discovered {len(tasks)} tasks "
        f"(skipped: pattern={n_skipped_pattern}, no_gt={n_missing_gt}, no_class={n_no_class})"
    )
    return tasks


class _TimeoutError(Exception):
    pass


def _process_one(task_with_timeout: tuple[dict, int]) -> dict:
    """
    Worker entry point. One (pred, GT) pair -> one MetricRow dict.

    Installs a SIGALRM that fires after `timeout` seconds. If watertighting or
    metrics block longer than that, the alarm raises _TimeoutError; we record
    the failure and return.

    NB: SIGALRM is process-local — each worker has its own. Safe under
    multiprocessing.spawn.
    """
    task, timeout = task_with_timeout

    import signal
    import sys as _sys
    from pathlib import Path as _Path

    here = _Path(__file__).resolve().parent
    _sys.path.insert(0, str(here / "lib"))

    def _alarm_handler(signum, frame):
        raise _TimeoutError(f"task exceeded {timeout}s")

    signal.signal(signal.SIGALRM, _alarm_handler)
    signal.alarm(timeout)

    from mesh_utils import prepare_pair_for_metrics
    from metrics import compute_all_metrics

    t0 = time.time()
    try:
        pred, gt = prepare_pair_for_metrics(
            pred_path=task["pred_path"],
            gt_path=task["gt_path"],
            pred_needs_y_to_z=True,
            verbose=False,
        )
        m = compute_all_metrics(pred, gt)
        signal.alarm(0)
        row = MetricRow(
            source=task["source"],
            model_id=task["model_id"],
            view_id=task["view_id"],
            class_shape=task["class_shape"],
            iou=m["iou"],
            chamfer_l1=m["chamfer_l1"],
            normal_consistency=m["normal_consistency"],
            status="ok",
            elapsed_s=time.time() - t0,
        )
        return asdict(row)
    except _TimeoutError:
        signal.alarm(0)
        return asdict(
            MetricRow(
                source=task["source"],
                model_id=task["model_id"],
                view_id=task["view_id"],
                class_shape=task["class_shape"],
                iou=float("nan"),
                chamfer_l1=float("nan"),
                normal_consistency=float("nan"),
                status=f"failed:timeout_{timeout}s",
                elapsed_s=time.time() - t0,
            )
        )
    except Exception as e:
        signal.alarm(0)
        reason = f"{type(e).__name__}: {str(e)[:100]}"
        return asdict(
            MetricRow(
                source=task["source"],
                model_id=task["model_id"],
                view_id=task["view_id"],
                class_shape=task["class_shape"],
                iou=float("nan"),
                chamfer_l1=float("nan"),
                normal_consistency=float("nan"),
                status=f"failed:{reason}",
                elapsed_s=time.time() - t0,
            )
        )


def _load_existing_csv(path: Path) -> set[tuple[str, str, int]]:
    if not path.is_file():
        return set()
    try:
        df = pd.read_csv(path)
        if df.empty:
            return set()
        return set(zip(df["source"], df["model_id"], df["view_id"]))
    except Exception as e:
        log.warning(f"Could not parse existing CSV {path}: {e}. Starting fresh.")
        return set()


def _append_row_to_csv(path: Path, row: dict, write_header: bool):
    mode = "w" if write_header else "a"
    with open(path, mode, newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred_root", required=True, type=Path)
    ap.add_argument("--gt_root", default=Path("data/cleaned"), type=Path)
    ap.add_argument("--classification", default=Path("metadata/07_classification.csv"), type=Path)
    ap.add_argument("--out_csv", required=True, type=Path)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument(
        "--task_timeout",
        type=int,
        default=120,
        help="Seconds. Tasks exceeding this are killed and marked failed:timeout.",
    )
    args = ap.parse_args()

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)

    cls_df = pd.read_csv(args.classification)
    needed = {"source", "model_id", "class_shape"}
    if not needed.issubset(cls_df.columns):
        raise SystemExit(f"Classification CSV must have columns {needed}, found {set(cls_df.columns)}")
    class_map = {(r.source, r.model_id): r.class_shape for r in cls_df.itertuples()}

    tasks = _discover_tasks(args.pred_root, args.gt_root, class_map)
    if not tasks:
        log.error("No tasks discovered.")
        sys.exit(1)

    done = _load_existing_csv(args.out_csv)
    pending = [t for t in tasks if (t["source"], t["model_id"], t["view_id"]) not in done]
    log.info(f"Tasks: {len(tasks)} total, {len(done)} already done, {len(pending)} pending")

    if args.limit is not None:
        pending = pending[: args.limit]
        log.info(f"Limiting to first {len(pending)} tasks")

    if not pending:
        log.info("Nothing to do. Exiting.")
        return

    pending_with_timeout = [(t, args.task_timeout) for t in pending]

    write_header = not args.out_csv.is_file()

    t_start = time.time()
    n_ok = 0
    n_failed = 0
    n_timeout = 0
    n_done = 0

    log.info(f"Spawning {args.workers} workers, per-task timeout={args.task_timeout}s")
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=args.workers) as pool:
        for result in pool.imap_unordered(_process_one, pending_with_timeout, chunksize=1):
            _append_row_to_csv(args.out_csv, result, write_header=write_header)
            write_header = False

            n_done += 1
            if result["status"] == "ok":
                n_ok += 1
            elif result["status"].startswith("failed:timeout"):
                n_timeout += 1
                log.warning(f"  timeout: {result['source']}/{result['model_id']} v{result['view_id']:03d}")
            else:
                n_failed += 1
                log.warning(
                    f"  failed: {result['source']}/{result['model_id']} v{result['view_id']:03d}: {result['status']}"
                )

            if n_done % 20 == 0 or n_done == len(pending):
                elapsed = time.time() - t_start
                rate = n_done / max(elapsed, 1e-6)
                eta = (len(pending) - n_done) / rate
                log.info(
                    f"  [{n_done}/{len(pending)}] ok={n_ok} timeout={n_timeout} fail={n_failed} "
                    f"rate={rate:.2f}/s eta={eta / 60:.1f} min"
                )

    log.info(f"Done. ok={n_ok} timeout={n_timeout} failed={n_failed} total_time={time.time() - t_start:.1f}s")
    log.info(f"Wrote results to {args.out_csv}")


if __name__ == "__main__":
    main()
