"""
Step 1 — Format Standardization
================================

Converts every raw 3D model from /data/raw/{source}/... into a single canonical
format (.glb) at /data/standardized/{source}/{model_id}.glb.

Source-specific handling:
  - Objaverse:   raw is .glb            -> copy as-is
  - Sketchfab:   raw is .glb            -> copy as-is
  - ShapeNet:    raw is .obj + .mtl     -> load with textures, write .glb
  - Thingiverse: raw is .stl in folders -> if folder has multiple STLs that are
                 the SAME model (different mesh resolutions), keep highest face
                 count. If they're different models, keep all as separate IDs.

Outputs:
  - /data/standardized/{source}/{model_id}.glb
  - /data/reports/01_standardization.csv

Usage:
    python step1_standardize.py \
        --raw_dir   /data/raw \
        --out_dir   /data/standardized \
        --report    /data/reports/01_standardization.csv \
        --workers   8

To run on just one source (handy for debugging):
    python step1_standardize.py --raw_dir /data/raw --out_dir /data/standardized \
        --report /data/reports/01_standardization.csv --only thingiverse
"""

from __future__ import annotations

import argparse
import logging
import os
import shutil
import sys
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import trimesh


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("step1")


@dataclass
class ManifestRow:
    source: str
    model_id: str
    raw_path: str
    std_path: str
    raw_format: str
    n_vertices: int
    n_faces: int
    has_uv: bool
    has_texture: bool
    n_components: int
    raw_bbox_x: float
    raw_bbox_y: float
    raw_bbox_z: float
    raw_bbox_max_extent: float
    sibling_variants_discarded: int
    status: str
    error_msg: str


def _load_mesh(path: Path) -> trimesh.Trimesh:
    """
    Load any supported file as a single Trimesh. If the file is a Scene (multiple
    meshes), concatenate them. Raises on failure.
    """
    obj = trimesh.load(str(path), force="mesh", process=False)
    if obj is None:
        raise RuntimeError(f"trimesh.load returned None for {path}")
    if isinstance(obj, trimesh.Scene):
        if len(obj.geometry) == 0:
            raise RuntimeError("scene has no geometry")
        obj = trimesh.util.concatenate(tuple(obj.geometry.values()))
    if not isinstance(obj, trimesh.Trimesh):
        raise RuntimeError(f"loaded object is not a Trimesh: {type(obj).__name__}")
    if len(obj.faces) == 0:
        raise RuntimeError("mesh has zero faces")
    return obj


def _mesh_stats(mesh: trimesh.Trimesh) -> dict:
    """Compute the manifest stats for a loaded mesh."""
    bbox = mesh.bounds[1] - mesh.bounds[0]
    has_uv = hasattr(mesh, "visual") and getattr(mesh.visual, "uv", None) is not None and len(mesh.visual.uv) > 0
    has_tex = False
    try:
        if hasattr(mesh, "visual") and hasattr(mesh.visual, "material"):
            mat = mesh.visual.material
            if mat is not None:
                has_tex = getattr(mat, "baseColorTexture", None) is not None or getattr(mat, "image", None) is not None
    except Exception:
        has_tex = False

    n_components = -1
    return {
        "n_vertices": int(len(mesh.vertices)),
        "n_faces": int(len(mesh.faces)),
        "has_uv": bool(has_uv),
        "has_texture": bool(has_tex),
        "n_components": int(n_components),
        "raw_bbox_x": float(bbox[0]),
        "raw_bbox_y": float(bbox[1]),
        "raw_bbox_z": float(bbox[2]),
        "raw_bbox_max_extent": float(bbox.max()),
    }


def _atomic_write_glb(mesh_or_path: Path | trimesh.Trimesh, out_path: Path) -> None:
    """
    Write a .glb atomically: write to '.tmp', verify it opens, then os.replace
    into the final path. If anything fails, the partial file is removed and the
    final path is untouched.

    `mesh_or_path` is either:
      - a Path: raw file copy (preserves embedded textures byte-for-byte)
      - a Trimesh: re-export to GLB
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    try:
        if isinstance(mesh_or_path, Path):
            shutil.copyfile(mesh_or_path, tmp_path)
        else:
            data = mesh_or_path.export(file_type="glb")
            tmp_path.write_bytes(data)

        verify = trimesh.load(str(tmp_path), file_type="glb", force="mesh", process=False)
        if isinstance(verify, trimesh.Scene):
            verify = trimesh.util.concatenate(tuple(verify.geometry.values()))
        if not isinstance(verify, trimesh.Trimesh) or len(verify.faces) == 0:
            raise RuntimeError("verification re-load produced no mesh")

        os.replace(tmp_path, out_path)
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except Exception:
                pass
        raise


def _delete_raw_files(paths: list[Path]) -> list[str]:
    """Delete a list of raw files. Returns list of error messages (empty on full success)."""
    errors = []
    for p in paths:
        try:
            if p.is_file():
                p.unlink()
            elif p.is_dir():
                shutil.rmtree(p)
        except Exception as e:
            errors.append(f"{p}: {e}")
    return errors


def _rmdir_if_empty(directory: Path, stop_at: Path) -> None:
    """
    Delete `directory` if it is empty, then walk up and delete empty parents
    until reaching `stop_at` (exclusive). Stops at the first non-empty parent.
    """
    parent = directory
    while parent != stop_at and parent.exists() and parent.is_dir():
        try:
            parent.rmdir()
        except OSError:
            return
        parent = parent.parent


def _is_already_standardized(out_path: Path) -> bool:
    """Check whether out_path exists and opens as a valid mesh — for resume support."""
    if not out_path.is_file():
        return False
    try:
        m = trimesh.load(str(out_path), force="mesh", process=False)
        if isinstance(m, trimesh.Scene):
            m = trimesh.util.concatenate(tuple(m.geometry.values()))
        return isinstance(m, trimesh.Trimesh) and len(m.faces) > 0
    except Exception:
        return False


def _d2_descriptor(
    mesh: trimesh.Trimesh, n_pairs: int = 2048, n_bins: int = 32, rng: np.random.Generator | None = None
) -> np.ndarray:
    """
    D2 shape descriptor: histogram of pairwise distances between random surface
    points, after normalising by max bbox extent. Rotation/translation invariant.
    Used here only as a quick "are these two meshes the same shape?" check
    inside one Thingiverse folder.

    Memory note: we sample only 2*n_pairs points and never instantiate the full
    O(N^2) distance matrix; total sampling cost is bounded regardless of mesh size.
    n_pairs=2048 is enough to be stable even when comparing a 165k-face mesh
    against an 84-face decimated version of the same model.
    """
    if rng is None:
        rng = np.random.default_rng(0)
    bbox = mesh.bounds[1] - mesh.bounds[0]
    scale = float(bbox.max()) if bbox.max() > 0 else 1.0
    pts, _ = trimesh.sample.sample_surface(mesh, n_pairs * 2)
    pts = pts / scale
    a = pts[:n_pairs]
    b = pts[n_pairs:]
    d = np.linalg.norm(a - b, axis=1)
    hist, _ = np.histogram(d, bins=n_bins, range=(0.0, 1.5), density=True)
    n = np.linalg.norm(hist) + 1e-12
    return hist / n


def _emit_resumed_rows(source_name: str, out_root: Path) -> Iterable[ManifestRow]:
    """
    For resume support: scan the standardized output folder and emit one
    'kept' manifest row per existing valid .glb. Used when the raw input has
    been deleted (--delete_raw mode) but we still want a complete manifest
    after a partial run.
    """
    out_dir = out_root / source_name
    if not out_dir.exists():
        return
    for std_path in sorted(out_dir.glob("*.glb")):
        if not _is_already_standardized(std_path):
            continue
        model_id = std_path.stem
        try:
            m = _load_mesh(std_path)
            stats = _mesh_stats(m)
        except Exception:
            stats = {
                "n_vertices": 0,
                "n_faces": 0,
                "has_uv": False,
                "has_texture": False,
                "n_components": -1,
                "raw_bbox_x": 0,
                "raw_bbox_y": 0,
                "raw_bbox_z": 0,
                "raw_bbox_max_extent": 0,
            }

        raw_format = (
            "glb" if source_name in ("objaverse", "sketchfab") else "obj" if source_name == "shapenet" else "stl"
        )
        yield ManifestRow(
            source=source_name,
            model_id=model_id,
            raw_path="(deleted)",
            std_path=str(std_path),
            raw_format=raw_format,
            **stats,
            sibling_variants_discarded=0,
            status="kept",
            error_msg="resumed",
        )


def _handle_glb_source(source_name: str, raw_root: Path, out_root: Path, delete_raw: bool) -> Iterable[ManifestRow]:
    """Objaverse / Sketchfab: flat .glb files in the source folder."""
    src_dir = raw_root / source_name

    handled: set[str] = set()

    if src_dir.exists():
        for fp in sorted(src_dir.rglob("*.glb")):
            model_id = fp.stem
            std_path = out_root / source_name / f"{model_id}.glb"

            if _is_already_standardized(std_path):
                try:
                    mesh = _load_mesh(std_path)
                    stats = _mesh_stats(mesh)
                except Exception:
                    stats = {
                        "n_vertices": 0,
                        "n_faces": 0,
                        "has_uv": False,
                        "has_texture": False,
                        "n_components": -1,
                        "raw_bbox_x": 0,
                        "raw_bbox_y": 0,
                        "raw_bbox_z": 0,
                        "raw_bbox_max_extent": 0,
                    }
                del_errs = _delete_raw_files([fp]) if delete_raw and fp.exists() else []
                handled.add(model_id)
                yield ManifestRow(
                    source=source_name,
                    model_id=model_id,
                    raw_path=str(fp),
                    std_path=str(std_path),
                    raw_format="glb",
                    **stats,
                    sibling_variants_discarded=0,
                    status="kept",
                    error_msg=("delete_raw_failed: " + "; ".join(del_errs))[:300] if del_errs else "",
                )
                continue

            try:
                mesh = _load_mesh(fp)
            except Exception as e:
                handled.add(model_id)
                yield ManifestRow(
                    source=source_name,
                    model_id=model_id,
                    raw_path=str(fp),
                    std_path="",
                    raw_format="glb",
                    n_vertices=0,
                    n_faces=0,
                    has_uv=False,
                    has_texture=False,
                    n_components=-1,
                    raw_bbox_x=0,
                    raw_bbox_y=0,
                    raw_bbox_z=0,
                    raw_bbox_max_extent=0,
                    sibling_variants_discarded=0,
                    status="rejected_load_error",
                    error_msg=str(e)[:300],
                )
                continue
            stats = _mesh_stats(mesh)
            try:
                _atomic_write_glb(fp, std_path)
            except Exception as e:
                handled.add(model_id)
                yield ManifestRow(
                    source=source_name,
                    model_id=model_id,
                    raw_path=str(fp),
                    std_path="",
                    raw_format="glb",
                    **stats,
                    sibling_variants_discarded=0,
                    status="rejected_load_error",
                    error_msg=f"write failed: {e}"[:300],
                )
                continue
            del_errs = _delete_raw_files([fp]) if delete_raw else []
            handled.add(model_id)
            yield ManifestRow(
                source=source_name,
                model_id=model_id,
                raw_path=str(fp),
                std_path=str(std_path),
                raw_format="glb",
                **stats,
                sibling_variants_discarded=0,
                status="kept",
                error_msg=("delete_raw_failed: " + "; ".join(del_errs))[:300] if del_errs else "",
            )

    for row in _emit_resumed_rows(source_name, out_root):
        if row.model_id not in handled:
            yield row


def _handle_shapenet(raw_root: Path, out_root: Path, delete_raw: bool) -> Iterable[ManifestRow]:
    """ShapeNet: /shapenet/{id}/model_normalized.obj + .mtl + textures."""
    src_dir = raw_root / "shapenet"
    handled: set[str] = set()
    model_dirs = sorted(p for p in src_dir.iterdir() if p.is_dir()) if src_dir.exists() else []

    for model_dir in model_dirs:
        model_id = model_dir.name
        std_path = out_root / "shapenet" / f"{model_id}.glb"

        if _is_already_standardized(std_path):
            try:
                m = _load_mesh(std_path)
                stats = _mesh_stats(m)
            except Exception:
                stats = {
                    "n_vertices": 0,
                    "n_faces": 0,
                    "has_uv": False,
                    "has_texture": False,
                    "n_components": -1,
                    "raw_bbox_x": 0,
                    "raw_bbox_y": 0,
                    "raw_bbox_z": 0,
                    "raw_bbox_max_extent": 0,
                }
            del_errs = _delete_raw_files([model_dir]) if delete_raw and model_dir.exists() else []
            handled.add(model_id)
            yield ManifestRow(
                source="shapenet",
                model_id=model_id,
                raw_path=str(model_dir),
                std_path=str(std_path),
                raw_format="obj",
                **stats,
                sibling_variants_discarded=0,
                status="kept",
                error_msg=("delete_raw_failed: " + "; ".join(del_errs))[:300] if del_errs else "",
            )
            continue

        obj_files = sorted(p for p in model_dir.rglob("*.obj") if ":Zone.Identifier" not in p.name)
        if not obj_files:
            handled.add(model_id)
            yield ManifestRow(
                source="shapenet",
                model_id=model_id,
                raw_path=str(model_dir),
                std_path="",
                raw_format="obj",
                n_vertices=0,
                n_faces=0,
                has_uv=False,
                has_texture=False,
                n_components=-1,
                raw_bbox_x=0,
                raw_bbox_y=0,
                raw_bbox_z=0,
                raw_bbox_max_extent=0,
                sibling_variants_discarded=0,
                status="rejected_load_error",
                error_msg="no .obj file in folder",
            )
            continue
        obj_path = obj_files[0]
        try:
            mesh = _load_mesh(obj_path)
            stats = _mesh_stats(mesh)
            _atomic_write_glb(mesh, std_path)
        except Exception as e:
            handled.add(model_id)
            yield ManifestRow(
                source="shapenet",
                model_id=model_id,
                raw_path=str(obj_path),
                std_path="",
                raw_format="obj",
                n_vertices=0,
                n_faces=0,
                has_uv=False,
                has_texture=False,
                n_components=-1,
                raw_bbox_x=0,
                raw_bbox_y=0,
                raw_bbox_z=0,
                raw_bbox_max_extent=0,
                sibling_variants_discarded=0,
                status="rejected_load_error",
                error_msg=str(e)[:300],
            )
            continue
        del_errs = _delete_raw_files([model_dir]) if delete_raw else []
        handled.add(model_id)
        yield ManifestRow(
            source="shapenet",
            model_id=model_id,
            raw_path=str(obj_path),
            std_path=str(std_path),
            raw_format="obj",
            **stats,
            sibling_variants_discarded=0,
            status="kept",
            error_msg=("delete_raw_failed: " + "; ".join(del_errs))[:300] if del_errs else "",
        )

    for row in _emit_resumed_rows("shapenet", out_root):
        if row.model_id not in handled:
            yield row


def _handle_thingiverse(raw_root: Path, out_root: Path, delete_raw: bool) -> Iterable[ManifestRow]:
    """
    Thingiverse: /thingiverse/{id}/*.stl

    Within one folder there may be:
      (a) one STL                       -> keep it
      (b) multiple STLs of the SAME model at different resolutions
           (e.g. KleinBottle-Bone, KleinBottle-Skinned, KleinBottle-Simplest)
           -> keep highest face count, log the rest as discarded variants
      (c) multiple STLs of DIFFERENT models -> keep all as separate model_ids
           (id is '{folder}__{stl_stem}' to avoid collision)

    When delete_raw=True: after each STL is converted+verified, the source STL
    (and any same-model variants we discarded) are deleted. After the folder is
    fully processed, the now-empty folder is also removed.
    """
    src_dir = raw_root / "thingiverse"
    handled: set[str] = set()
    model_dirs = sorted(p for p in src_dir.iterdir() if p.is_dir()) if src_dir.exists() else []

    for model_dir in model_dirs:
        folder_id = model_dir.name
        stls = sorted(model_dir.glob("*.stl"))
        if not stls:
            if delete_raw:
                _delete_raw_files([model_dir])
            continue

        if len(stls) == 1:
            for row in _process_single_stl(
                stls[0],
                folder_id,
                out_root,
                model_id_override=folder_id,
                variants_discarded=0,
                delete_raw=delete_raw,
                extra_paths_to_delete=[],
            ):
                handled.add(row.model_id)
                yield row
            if delete_raw:
                _rmdir_if_empty(model_dir, stop_at=src_dir)
            continue

        descriptors: list[dict] = []
        load_errors: list[tuple[Path, str]] = []
        for stl in stls:
            try:
                m = _load_mesh(stl)
                bbox = m.bounds[1] - m.bounds[0]
                d2 = _d2_descriptor(m)
                descriptors.append(
                    {
                        "path": stl,
                        "n_faces": len(m.faces),
                        "bbox": bbox.copy(),
                        "d2": d2,
                    }
                )
                del m
            except Exception as e:
                load_errors.append((stl, str(e)))

        if not descriptors:
            for stl, err in load_errors:
                mid = f"{folder_id}__{stl.stem}"
                handled.add(mid)
                yield ManifestRow(
                    source="thingiverse",
                    model_id=mid,
                    raw_path=str(stl),
                    std_path="",
                    raw_format="stl",
                    n_vertices=0,
                    n_faces=0,
                    has_uv=False,
                    has_texture=False,
                    n_components=-1,
                    raw_bbox_x=0,
                    raw_bbox_y=0,
                    raw_bbox_z=0,
                    raw_bbox_max_extent=0,
                    sibling_variants_discarded=0,
                    status="rejected_load_error",
                    error_msg=err[:300],
                )
            continue

        descriptors.sort(key=lambda d: d["n_faces"], reverse=True)
        ref = descriptors[0]
        all_same = True
        for other in descriptors[1:]:
            ref_bb = ref["bbox"]
            ot_bb = other["bbox"]
            ref_max = float(ref_bb.max())
            ot_max = float(ot_bb.max())
            if ref_max == 0 or ot_max == 0:
                all_same = False
                break
            r1 = sorted(ref_bb / ref_max, reverse=True)
            r2 = sorted(ot_bb / ot_max, reverse=True)
            if not all(abs(a - b) < 0.10 for a, b in zip(r1, r2)):
                all_same = False
                break
            sim = float(np.dot(ref["d2"], other["d2"]))
            if sim < 0.95:
                all_same = False
                break

        if all_same:
            n_discarded = len(descriptors) - 1
            discarded_paths = [d["path"] for d in descriptors[1:]]
            log.info(
                "thingiverse/%s: %d STLs are the same model (D2 sim>=0.95), keeping %s (F=%d), discarding %d variants",
                folder_id,
                len(descriptors),
                ref["path"].name,
                ref["n_faces"],
                n_discarded,
            )
            for row in _process_single_stl(
                ref["path"],
                folder_id,
                out_root,
                model_id_override=folder_id,
                variants_discarded=n_discarded,
                delete_raw=delete_raw,
                extra_paths_to_delete=discarded_paths,
            ):
                handled.add(row.model_id)
                yield row
        else:
            log.info(
                "thingiverse/%s: %d STLs are DIFFERENT models, keeping all",
                folder_id,
                len(descriptors),
            )
            for d in descriptors:
                for row in _process_single_stl(
                    d["path"],
                    folder_id,
                    out_root,
                    model_id_override=f"{folder_id}__{d['path'].stem}",
                    variants_discarded=0,
                    delete_raw=delete_raw,
                    extra_paths_to_delete=[],
                ):
                    handled.add(row.model_id)
                    yield row

        for stl, err in load_errors:
            mid = f"{folder_id}__{stl.stem}"
            handled.add(mid)
            yield ManifestRow(
                source="thingiverse",
                model_id=mid,
                raw_path=str(stl),
                std_path="",
                raw_format="stl",
                n_vertices=0,
                n_faces=0,
                has_uv=False,
                has_texture=False,
                n_components=-1,
                raw_bbox_x=0,
                raw_bbox_y=0,
                raw_bbox_z=0,
                raw_bbox_max_extent=0,
                sibling_variants_discarded=0,
                status="rejected_load_error",
                error_msg=err[:300],
            )

        if delete_raw:
            _rmdir_if_empty(model_dir, stop_at=src_dir)

    for row in _emit_resumed_rows("thingiverse", out_root):
        if row.model_id not in handled:
            yield row


def _process_single_stl(
    stl_path: Path,
    folder_id: str,
    out_root: Path,
    model_id_override: str,
    variants_discarded: int,
    delete_raw: bool,
    extra_paths_to_delete: list[Path],
) -> Iterable[ManifestRow]:
    """
    Convert one STL to .glb and emit a manifest row. After the GLB is written
    and verified, optionally delete the STL plus any extra paths (i.e. discarded
    same-model variants from the same Thingiverse folder).
    """
    model_id = model_id_override
    std_path = out_root / "thingiverse" / f"{model_id}.glb"

    if _is_already_standardized(std_path):
        try:
            m = _load_mesh(std_path)
            stats = _mesh_stats(m)
        except Exception:
            stats = {
                "n_vertices": 0,
                "n_faces": 0,
                "has_uv": False,
                "has_texture": False,
                "n_components": -1,
                "raw_bbox_x": 0,
                "raw_bbox_y": 0,
                "raw_bbox_z": 0,
                "raw_bbox_max_extent": 0,
            }
        del_errs = []
        if delete_raw:
            paths_to_delete = ([stl_path] if stl_path.exists() else []) + [
                p for p in extra_paths_to_delete if p.exists()
            ]
            del_errs = _delete_raw_files(paths_to_delete)
        yield ManifestRow(
            source="thingiverse",
            model_id=model_id,
            raw_path=str(stl_path),
            std_path=str(std_path),
            raw_format="stl",
            **stats,
            sibling_variants_discarded=variants_discarded,
            status="kept",
            error_msg=("delete_raw_failed: " + "; ".join(del_errs))[:300] if del_errs else "",
        )
        return

    try:
        mesh = _load_mesh(stl_path)
    except Exception as e:
        yield ManifestRow(
            source="thingiverse",
            model_id=model_id,
            raw_path=str(stl_path),
            std_path="",
            raw_format="stl",
            n_vertices=0,
            n_faces=0,
            has_uv=False,
            has_texture=False,
            n_components=-1,
            raw_bbox_x=0,
            raw_bbox_y=0,
            raw_bbox_z=0,
            raw_bbox_max_extent=0,
            sibling_variants_discarded=variants_discarded,
            status="rejected_load_error",
            error_msg=str(e)[:300],
        )
        return
    stats = _mesh_stats(mesh)
    try:
        _atomic_write_glb(mesh, std_path)
    except Exception as e:
        yield ManifestRow(
            source="thingiverse",
            model_id=model_id,
            raw_path=str(stl_path),
            std_path="",
            raw_format="stl",
            **stats,
            sibling_variants_discarded=variants_discarded,
            status="rejected_load_error",
            error_msg=f"write failed: {e}"[:300],
        )
        return

    del_errs = []
    if delete_raw:
        paths_to_delete = [stl_path] + extra_paths_to_delete
        del_errs = _delete_raw_files(paths_to_delete)
    yield ManifestRow(
        source="thingiverse",
        model_id=model_id,
        raw_path=str(stl_path),
        std_path=str(std_path),
        raw_format="stl",
        **stats,
        sibling_variants_discarded=variants_discarded,
        status="kept",
        error_msg=("delete_raw_failed: " + "; ".join(del_errs))[:300] if del_errs else "",
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--raw_dir",
        required=True,
        type=Path,
        help="root of raw dataset; expects subfolders objaverse/sketchfab/shapenet/thingiverse",
    )
    ap.add_argument("--out_dir", required=True, type=Path, help="output root; will write {source}/{model_id}.glb")
    ap.add_argument("--report", required=True, type=Path, help="output CSV manifest path")
    ap.add_argument(
        "--only",
        default=None,
        choices=["objaverse", "sketchfab", "shapenet", "thingiverse"],
        help="only process one source (debugging)",
    )
    ap.add_argument(
        "--delete_raw",
        action="store_true",
        help="DESTRUCTIVE: after each model is converted+verified, "
        "delete the original raw file(s). Saves disk but is "
        "irreversible — make sure /data/checkpoint backup exists "
        "before using this flag.",
    )
    ap.add_argument("--yes_i_have_backup", action="store_true", help="required confirmation when --delete_raw is set")
    args = ap.parse_args()

    if args.delete_raw and not args.yes_i_have_backup:
        log.error("--delete_raw is destructive. Pass --yes_i_have_backup to confirm.")
        return 2

    if args.delete_raw:
        log.warning("DELETE_RAW MODE ENABLED — raw files will be removed after each successful conversion.")

    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    ALL_SOURCES = ["objaverse", "sketchfab", "shapenet", "thingiverse"]
    sources_to_run = [args.only] if args.only else ALL_SOURCES

    sources_to_resume_only = [s for s in ALL_SOURCES if s not in sources_to_run]

    all_rows: list[ManifestRow] = []
    for source in sources_to_run:
        log.info("=== Processing source: %s ===", source)
        if source in ("objaverse", "sketchfab"):
            rows = list(_handle_glb_source(source, args.raw_dir, args.out_dir, delete_raw=args.delete_raw))
        elif source == "shapenet":
            rows = list(_handle_shapenet(args.raw_dir, args.out_dir, delete_raw=args.delete_raw))
        elif source == "thingiverse":
            rows = list(_handle_thingiverse(args.raw_dir, args.out_dir, delete_raw=args.delete_raw))
        else:
            continue

        kept = sum(1 for r in rows if r.status == "kept")
        rejected = len(rows) - kept
        log.info("  %s: %d kept, %d rejected", source, kept, rejected)
        all_rows.extend(rows)

    for source in sources_to_resume_only:
        log.info("=== Scanning standardized output for: %s (resume only) ===", source)
        rows = list(_emit_resumed_rows(source, args.out_dir))
        if rows:
            log.info("  %s: %d resumed rows", source, len(rows))
        all_rows.extend(rows)

    df = pd.DataFrame([asdict(r) for r in all_rows])
    df.to_csv(args.report, index=False)
    log.info("Wrote manifest: %s (%d rows)", args.report, len(df))

    if not df.empty:
        summary = df.groupby(["source", "status"]).size().unstack(fill_value=0)
        log.info("\nSummary:\n%s", summary.to_string())

    return 0


if __name__ == "__main__":
    sys.exit(main())
