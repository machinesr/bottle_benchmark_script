"""
Step 4a — Multi-object detection
=================================

For each model that survived Step 3, decide whether it contains multiple
distinct objects floating in 3D space (e.g., a bottle + a glass + a label).

Algorithm:
  1. Find connected components via vertex-edge adjacency (memory-efficient,
     uses scipy.sparse.csgraph.connected_components — trimesh.split() OOMs
     on naturally fragmented GLBs).
  2. Cluster components SPATIALLY by bbox overlap. Two components in the same
     cluster if their AABBs overlap (with a small tolerance). This means a
     bottle whose cap, body, and label arrive as separate components but live
     in the same physical region all collapse into one cluster.
  3. A model is multi-object iff:
       - >= 2 spatial clusters
       - >= 2 of those clusters each contain >= face_frac of total faces
       - At least one pair of "large" clusters has NON-OVERLAPPING bboxes
         (i.e., they're physically separated, not just nested)

This step does NOT touch any files. It only writes detection results.
Step 4b will perform the actual splitting on flagged models.

Usage:
    python 04a_detect_multiobject.py \
        --manifest_in   metadata/03_duplicates_final.csv \
        --filtered_dir  data/filtered \
        --out_manifest  metadata/04a_multi_object_detection.csv
"""

from __future__ import annotations

import argparse
import logging
import signal
import sys
from contextlib import contextmanager
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import pandas as pd
import trimesh
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from tqdm import tqdm

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("step4a")



MAX_VERTICES = 20_000_000       
MAX_FACES = 10_000_000
MIN_COMPONENT_FRAC = 0.005      
MAX_LARGE_COMPONENTS = 5_000    
                                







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


@dataclass
class DetectionRow:
    source: str
    model_id: str
    std_path: str
    n_components_raw: int
    n_clusters: int
    n_large_clusters: int
    is_multi_object: bool
    has_separated_pair: bool
    total_faces: int
    cluster_face_fractions: str
    error_msg: str


def _connected_components_vertex_graph(mesh: trimesh.Trimesh) -> tuple[int, np.ndarray]:
    faces = mesh.faces
    n_v = len(mesh.vertices)
    edges = np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [0, 2]]])
    data = np.ones(len(edges), dtype=np.uint8)
    adj = coo_matrix((data, (edges[:, 0], edges[:, 1])), shape=(n_v, n_v))
    adj = adj + adj.T
    n_comp, labels = connected_components(adj, directed=False)
    return n_comp, labels


def _component_bboxes_and_faces(mesh: trimesh.Trimesh,
                                vertex_labels: np.ndarray):
    """
    Vectorized per-component stats. O(V + F + C) — handles hundreds of
    thousands of components without slowdown.
    """
    faces = mesh.faces
    verts = mesh.vertices

    
    
    face_labels = vertex_labels[faces[:, 0]]
    unique_face_labels, face_inverse = np.unique(face_labels, return_inverse=True)
    n = len(unique_face_labels)
    face_counts = np.bincount(face_inverse, minlength=n).astype(np.int64)

    
    
    pos = np.searchsorted(unique_face_labels, vertex_labels)
    pos_clipped = np.clip(pos, 0, n - 1)
    is_real = (pos < n) & (unique_face_labels[pos_clipped] == vertex_labels)
    v_dense = np.where(is_real, pos_clipped, -1)

    bbox_min = np.full((n, 3), np.inf)
    bbox_max = np.full((n, 3), -np.inf)
    valid = v_dense >= 0
    np.minimum.at(bbox_min, v_dense[valid], verts[valid])
    np.maximum.at(bbox_max, v_dense[valid], verts[valid])

    
    
    inf_mask = ~np.isfinite(bbox_min).all(axis=1)
    bbox_min[inf_mask] = 0; bbox_max[inf_mask] = 0

    return bbox_min, bbox_max, face_counts


def _bboxes_overlap(b1_min, b1_max, b2_min, b2_max, tol=0.0) -> bool:
    return all(b1_min[i] - tol <= b2_max[i] and b2_min[i] <= b1_max[i] + tol
               for i in range(3))


def _spatially_cluster_components(bbox_min, bbox_max, tol_factor=0.05):
    n = len(bbox_min)
    if n <= 1:
        return np.zeros(n, dtype=np.int64)
    all_min = bbox_min.min(axis=0)
    all_max = bbox_max.max(axis=0)
    tol = float((all_max - all_min).max()) * tol_factor

    parent = list(range(n))
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb: parent[ra] = rb

    for i in range(n):
        for j in range(i + 1, n):
            if _bboxes_overlap(bbox_min[i], bbox_max[i],
                               bbox_min[j], bbox_max[j], tol):
                union(i, j)

    cluster_ids = np.array([find(i) for i in range(n)])
    _, inverse = np.unique(cluster_ids, return_inverse=True)
    return inverse


def _cluster_stats(comp_bbox_min, comp_bbox_max, comp_faces, cluster_ids):
    n_clusters = int(cluster_ids.max()) + 1 if len(cluster_ids) > 0 else 0
    cl_min = np.zeros((n_clusters, 3))
    cl_max = np.zeros((n_clusters, 3))
    cl_faces = np.zeros(n_clusters, dtype=np.int64)
    for k in range(n_clusters):
        mask = cluster_ids == k
        cl_min[k] = comp_bbox_min[mask].min(axis=0)
        cl_max[k] = comp_bbox_max[mask].max(axis=0)
        cl_faces[k] = int(comp_faces[mask].sum())
    return cl_min, cl_max, cl_faces


def _load_mesh(path: Path) -> trimesh.Trimesh:
    obj = trimesh.load(str(path), force="mesh", process=False)
    if isinstance(obj, trimesh.Scene):
        obj = trimesh.util.concatenate(tuple(obj.geometry.values()))
    if not isinstance(obj, trimesh.Trimesh):
        raise RuntimeError(f"not a Trimesh: {type(obj).__name__}")
    if len(obj.faces) == 0:
        raise RuntimeError("zero faces")
    if len(obj.vertices) > MAX_VERTICES:
        raise RuntimeError(
            f"mesh too large: {len(obj.vertices)} vertices > cap {MAX_VERTICES}"
        )
    if len(obj.faces) > MAX_FACES:
        raise RuntimeError(
            f"mesh too large: {len(obj.faces)} faces > cap {MAX_FACES}"
        )
    obj.merge_vertices()
    return obj


def _resolve_path(stored: str, filtered_dir: Path) -> Path:
    p = Path(stored)
    if p.is_file(): return p.resolve()
    if len(p.parts) >= 2:
        alt = filtered_dir / Path(*p.parts[-2:])
        if alt.is_file(): return alt.resolve()
    raise FileNotFoundError(f"could not resolve: {stored}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest_in", required=True, type=Path)
    ap.add_argument("--filtered_dir", required=True, type=Path)
    ap.add_argument("--out_manifest", required=True, type=Path)
    ap.add_argument("--face_frac", type=float, default=0.10)
    ap.add_argument("--bbox_tol", type=float, default=0.05)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--resume", action="store_true",
                    help="if out_manifest exists, skip already-processed (source, model_id)")
    ap.add_argument("--checkpoint_every", type=int, default=200,
                    help="flush partial manifest to disk every N models")
    ap.add_argument("--timeout", type=int, default=60,
                    help="per-model timeout in seconds (Linux SIGALRM). "
                         "Set to 0 to disable. Default 60s.")
    args = ap.parse_args()

    manif = pd.read_csv(args.manifest_in)
    kept = manif[manif["status"] == "kept"].copy().reset_index(drop=True)
    log.info("Loaded manifest: %d total, %d kept", len(manif), len(kept))
    if args.limit > 0:
        kept = kept.head(args.limit)

    
    existing_rows: list[dict] = []
    already: set[tuple[str, str]] = set()
    if args.resume and args.out_manifest.is_file():
        existing = pd.read_csv(args.out_manifest)
        existing_rows = existing.to_dict("records")
        
        ok_mask = existing["error_msg"].fillna("").astype(str).str.len() == 0
        already = {(r.source, r.model_id) for r in existing[ok_mask].itertuples()}
        log.info("Resume: %d already-processed (skipping); %d failed (will retry)",
                 len(already), int((~ok_mask).sum()))
        
        existing_rows = existing[ok_mask].to_dict("records")

    todo = [r for r in kept.itertuples() if (r.source, r.model_id) not in already]
    log.info("To process: %d", len(todo))

    rows = []
    for i, r in enumerate(tqdm(todo, desc="detect", unit="model")):
        try:
            with time_limit(args.timeout):
                path = _resolve_path(r.std_path, args.filtered_dir)
                mesh = _load_mesh(path)
                n_comp, vlabels = _connected_components_vertex_graph(mesh)
                
                
                
                comp_min, comp_max, comp_faces = _component_bboxes_and_faces(mesh, vlabels)

                
                
                
                total_faces_before = int(comp_faces.sum())
                if total_faces_before == 0:
                    raise RuntimeError("zero total faces")
                min_face_count = max(1, int(total_faces_before * MIN_COMPONENT_FRAC))
                large_mask = comp_faces >= min_face_count
                n_large = int(large_mask.sum())
                if n_large > MAX_LARGE_COMPONENTS:
                    raise RuntimeError(
                        f"too many large components after filter: {n_large} > {MAX_LARGE_COMPONENTS}"
                    )

                
                if n_large == 0:
                    cluster_ids = np.zeros(len(comp_faces), dtype=np.int64)
                    cl_min = mesh.bounds[0:1]; cl_max = mesh.bounds[1:2]
                    cl_faces = np.array([int(comp_faces.sum())])
                else:
                    
                    sub_min = comp_min[large_mask]
                    sub_max = comp_max[large_mask]
                    sub_faces = comp_faces[large_mask]
                    sub_cluster_ids = _spatially_cluster_components(
                        sub_min, sub_max, tol_factor=args.bbox_tol
                    )
                    cl_min, cl_max, cl_faces = _cluster_stats(
                        sub_min, sub_max, sub_faces, sub_cluster_ids
                    )
                    
                    
                    cluster_ids = sub_cluster_ids

                total_faces = int(cl_faces.sum())
                fracs = cl_faces / max(1, total_faces)

                large_idx = np.where(fracs >= args.face_frac)[0]
                has_sep = False
                for ai in large_idx:
                    for bi in large_idx:
                        if ai >= bi: continue
                        if not _bboxes_overlap(cl_min[ai], cl_max[ai],
                                               cl_min[bi], cl_max[bi]):
                            has_sep = True; break
                    if has_sep: break

                is_multi = (len(large_idx) >= 2) and has_sep
                top_fracs = sorted(fracs, reverse=True)[:5]
                rows.append(DetectionRow(
                    source=r.source, model_id=r.model_id, std_path=str(path),
                    n_components_raw=int(n_comp),
                    n_clusters=int(len(cl_faces)),
                    n_large_clusters=int(len(large_idx)),
                    is_multi_object=bool(is_multi),
                    has_separated_pair=bool(has_sep),
                    total_faces=total_faces,
                    cluster_face_fractions=",".join(f"{f:.3f}" for f in top_fracs),
                    error_msg="",
                ))
        except (Exception, TimeoutError_) as e:
            rows.append(DetectionRow(
                source=r.source, model_id=r.model_id,
                std_path=str(getattr(r, "std_path", "")),
                n_components_raw=0, n_clusters=0, n_large_clusters=0,
                is_multi_object=False, has_separated_pair=False,
                total_faces=0, cluster_face_fractions="",
                error_msg=str(e)[:300],
            ))

        
        if (i + 1) % args.checkpoint_every == 0:
            partial = existing_rows + [asdict(x) for x in rows]
            pd.DataFrame(partial).to_csv(args.out_manifest, index=False)

    
    final = existing_rows + [asdict(x) for x in rows]
    df = pd.DataFrame(final)
    args.out_manifest.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out_manifest, index=False)
    log.info("Wrote: %s", args.out_manifest)

    
    err_mask = df["error_msg"].fillna("").astype(str).str.len() > 0
    n_multi = int(df["is_multi_object"].sum())
    n_err = int(err_mask.sum())
    log.info("\nResults:")
    log.info("  total:         %d", len(df))
    log.info("  multi-object:  %d (%.1f%%)", n_multi, 100*n_multi/max(1,len(df)))
    log.info("  single-object: %d", len(df) - n_multi - n_err)
    log.info("  errors:        %d", n_err)

    if n_multi > 0:
        log.info("\nMulti-object by source:")
        log.info("\n%s",
                 df[df["is_multi_object"]].groupby("source").size().to_string())

    return 0


if __name__ == "__main__":
    sys.exit(main())