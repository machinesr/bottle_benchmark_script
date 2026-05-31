"""
Post-process pixel-nerf inference meshes so they pass the metrics pipeline.

PixelNeRF's marching-cubes output is mostly clean, but the density field
sometimes produces small disconnected blobs (interior crossings of the
threshold, background noise). The metrics' make_watertight step rejects
multi-component meshes. Fix: keep only the largest connected component.

This script is idempotent — re-running on already-cleaned meshes is a no-op
since the cleaned mesh has 1 component.

Strategy is deliberately conservative:
  1. Load with process=True (merges duplicate vertices, fixes obvious nits)
  2. Split into connected components
  3. Keep only the component with the most faces
  4. Run fix_normals() so outward normals are consistent
  5. Overwrite in place

By default the script BACKS UP each .obj to .obj.orig before overwriting,
so it's recoverable. Use --no_backup to skip backups (saves ~50% disk).

Run from project root:
    python scripts/04_evaluation/PixelNeRF/01b_clean_meshes.py \\
        --mesh_root data/eval/pixelnerf
"""

from __future__ import annotations

import argparse
import logging
import shutil
import time
from pathlib import Path

import trimesh


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger(__name__)


def clean_one(path: Path, backup: bool) -> dict:
    """
    Returns a dict summarizing the cleanup. Status:
      ok            -> cleaned successfully
      already_clean -> single component, no edit needed
      empty         -> mesh has no faces (shouldn't happen, log + skip)
      error         -> exception during load/clean
    """
    try:
        m = trimesh.load(path, process=True)
    except Exception as e:
        return {"path": str(path), "status": "error", "reason": f"load: {e}"}

    if len(m.faces) == 0:
        return {"path": str(path), "status": "empty"}

    comps = m.split(only_watertight=False)
    n_comps = len(comps)

    if n_comps <= 1:
        m.fix_normals()

        if backup and not path.with_suffix(path.suffix + ".orig").exists():
            shutil.copy2(path, path.with_suffix(path.suffix + ".orig"))
        m.export(str(path))
        return {
            "path": str(path),
            "status": "already_clean",
            "n_components": 1,
            "V_out": len(m.vertices),
            "F_out": len(m.faces),
        }

    comps_sorted = sorted(comps, key=lambda c: -len(c.faces))
    biggest = comps_sorted[0]
    biggest.fix_normals()

    if backup and not path.with_suffix(path.suffix + ".orig").exists():
        shutil.copy2(path, path.with_suffix(path.suffix + ".orig"))
    biggest.export(str(path))

    return {
        "path": str(path),
        "status": "ok",
        "n_components": n_comps,
        "kept_faces": len(biggest.faces),
        "dropped_faces": sum(len(c.faces) for c in comps_sorted[1:]),
        "V_out": len(biggest.vertices),
        "F_out": len(biggest.faces),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mesh_root", required=True, type=Path)
    ap.add_argument(
        "--no_backup", action="store_true", default=False, help="Skip .obj.orig backups (saves disk, less safe)."
    )
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--dry_run", action="store_true", default=False, help="Report what would change without writing.")
    args = ap.parse_args()

    if not args.mesh_root.is_dir():
        raise SystemExit(f"mesh_root not found: {args.mesh_root}")

    obj_paths = sorted(args.mesh_root.rglob("*.obj"))
    if args.limit is not None:
        obj_paths = obj_paths[: args.limit]
    log.info(f"Processing {len(obj_paths)} .obj files under {args.mesh_root}")

    if args.dry_run:
        log.warning("DRY RUN — no files will be modified.")

    t0 = time.time()
    counts = {"ok": 0, "already_clean": 0, "empty": 0, "error": 0}
    n_done = 0

    for path in obj_paths:
        if args.dry_run:
            try:
                m = trimesh.load(path, process=True)
                comps = m.split(only_watertight=False)
                status = "already_clean" if len(comps) <= 1 else "ok"
                result = {"path": str(path), "status": status, "n_components": len(comps)}
            except Exception as e:
                result = {"path": str(path), "status": "error", "reason": str(e)}
        else:
            result = clean_one(path, backup=not args.no_backup)

        counts[result["status"]] = counts.get(result["status"], 0) + 1
        if result["status"] == "ok":
            kept_msg = ""
            if "kept_faces" in result:
                kept_msg = f" (kept {result['kept_faces']} F, dropped {result['dropped_faces']} F)"
            log.info(f"  cleaned {path.name}: {result['n_components']} comps -> 1{kept_msg}")
        elif result["status"] == "error":
            log.warning(f"  error {path.name}: {result.get('reason')}")
        elif result["status"] == "empty":
            log.warning(f"  empty {path.name}")

        n_done += 1
        if n_done % 50 == 0:
            elapsed = time.time() - t0
            rate = n_done / max(elapsed, 1e-6)
            log.info(
                f"  progress: {n_done}/{len(obj_paths)}  rate={rate:.1f}/s "
                f"ok={counts['ok']} clean={counts['already_clean']} "
                f"empty={counts['empty']} err={counts['error']}"
            )

    log.info(f"Done. {counts}  total_time={time.time() - t0:.1f}s")
    if not args.dry_run and not args.no_backup:
        log.info("Originals backed up to *.obj.orig (rm them once you're confident).")


if __name__ == "__main__":
    main()
