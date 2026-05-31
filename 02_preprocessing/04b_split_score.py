"""
Step 4b — Split multi-object models, render previews, CLIP score components
============================================================================

For each model marked is_multi_object=True in 04a:
  1. Load mesh, run the same component+spatial-cluster pipeline as 04a
  2. Each spatial cluster = one candidate object
  3. Export each cluster as its own GLB to data/components/{source}/{id}__c{N}.glb
  4. Render 4 preview views (256x256 untextured gray) per component
  5. Score with OpenCLIP ViT-L/14 against bottle pos/neg prompts (same as 02a)
  6. Write metadata/04b_component_scores.csv

Resume support: if a component GLB already exists AND is in the manifest,
skip it. Re-run is safe.

Usage:
    python 04b_split_score.py \
        --detection      metadata/04a_multi_object_detection.csv \
        --components_dir data/components \
        --preview_dir    /tmp/bottle_component_preview \
        --out_scores     metadata/04b_component_scores.csv \
        --resume
"""

from __future__ import annotations

import argparse
import logging
import math
import os
import signal
import sys
from contextlib import contextmanager
from dataclasses import dataclass, asdict
from pathlib import Path

os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

import numpy as np
import pandas as pd
import torch
import trimesh
from PIL import Image
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from tqdm import tqdm

import open_clip
import pyrender

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("step4b")


POS_PROMPTS = [
    "a photo of a bottle",
    "a 3D model of a bottle",
    "a glass bottle",
    "a plastic bottle",
    "a wine bottle",
    "a water bottle",
]
NEG_PROMPTS = [
    "a vase",
    "a cup or mug",
    "a jar",
    "a can",
    "a box or container",
    "a Klein bottle, a mathematical surface",
    "an abstract sculpture",
    "a generic 3D object",
    "a vessel that is not a bottle",
]


MAX_VERTICES = 20_000_000
MAX_FACES = 10_000_000
MIN_COMPONENT_FRAC = 0.005
MAX_LARGE_COMPONENTS = 5_000


YFOV_RAD = math.pi / 4
PREVIEW_SIZE = 256
ELEV_DEG = 20
AZIMUTHS = (0, 90, 180, 270)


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


def _load_mesh(path: Path) -> trimesh.Trimesh:
    obj = trimesh.load(str(path), force="mesh", process=False)
    if isinstance(obj, trimesh.Scene):
        obj = trimesh.util.concatenate(tuple(obj.geometry.values()))
    if not isinstance(obj, trimesh.Trimesh):
        raise RuntimeError(f"not a Trimesh: {type(obj).__name__}")
    if len(obj.faces) == 0:
        raise RuntimeError("zero faces")
    if len(obj.vertices) > MAX_VERTICES:
        raise RuntimeError(f"too large: {len(obj.vertices)} verts")
    if len(obj.faces) > MAX_FACES:
        raise RuntimeError(f"too large: {len(obj.faces)} faces")
    obj.merge_vertices()
    return obj


def _connected_components_vertex_graph(mesh):
    faces = mesh.faces
    n_v = len(mesh.vertices)
    edges = np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [0, 2]]])
    data = np.ones(len(edges), dtype=np.uint8)
    adj = coo_matrix((data, (edges[:, 0], edges[:, 1])), shape=(n_v, n_v))
    adj = adj + adj.T
    n_comp, labels = connected_components(adj, directed=False)
    return n_comp, labels


def _component_bboxes_and_faces(mesh, vertex_labels):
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
    bbox_min[inf_mask] = 0
    bbox_max[inf_mask] = 0
    return bbox_min, bbox_max, face_counts


def _bboxes_overlap(b1_min, b1_max, b2_min, b2_max, tol=0.0):
    return all(b1_min[i] - tol <= b2_max[i] and b2_min[i] <= b1_max[i] + tol for i in range(3))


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
        if ra != rb:
            parent[ra] = rb

    for i in range(n):
        for j in range(i + 1, n):
            if _bboxes_overlap(bbox_min[i], bbox_max[i], bbox_min[j], bbox_max[j], tol):
                union(i, j)

    cluster_ids = np.array([find(i) for i in range(n)])
    _, inverse = np.unique(cluster_ids, return_inverse=True)
    return inverse


def _extract_cluster_mesh(
    mesh: trimesh.Trimesh,
    vertex_labels: np.ndarray,
    cluster_ids_for_real: np.ndarray,
    real_component_labels: np.ndarray,
    target_cluster: int,
) -> trimesh.Trimesh:
    """
    Return a sub-mesh containing only the faces whose component is in
    `target_cluster`. Re-indexes vertices.

    cluster_ids_for_real: (n_real,) cluster id for each "real" component
                          (after MIN_COMPONENT_FRAC filter)
    real_component_labels: the actual component-label values for the real components
                           (a subset of unique component labels in vertex_labels)
    target_cluster: which spatial cluster to extract
    """

    comp_in_cluster = real_component_labels[cluster_ids_for_real == target_cluster]
    if len(comp_in_cluster) == 0:
        raise RuntimeError(f"no components in cluster {target_cluster}")

    face_labels = vertex_labels[mesh.faces[:, 0]]
    face_mask = np.isin(face_labels, comp_in_cluster)
    sub_faces = mesh.faces[face_mask]
    if len(sub_faces) == 0:
        raise RuntimeError(f"no faces in cluster {target_cluster}")

    used = np.unique(sub_faces.flatten())
    remap = -np.ones(len(mesh.vertices), dtype=np.int64)
    remap[used] = np.arange(len(used))
    sub_v = mesh.vertices[used]
    sub_f = remap[sub_faces]
    return trimesh.Trimesh(vertices=sub_v, faces=sub_f, process=False)


def _normalize_for_render(mesh):
    bbox = mesh.bounds[1] - mesh.bounds[0]
    center = (mesh.bounds[1] + mesh.bounds[0]) / 2
    radius = float(np.linalg.norm(bbox / 2)) or 1.0
    verts = (mesh.vertices - center) / radius
    out = trimesh.Trimesh(vertices=verts, faces=mesh.faces, process=False)
    out.visual.face_colors = [180, 180, 180, 255]
    return out


def _camera_pose(azim_deg, elev_deg=ELEV_DEG):
    cam_dist = (1.0 / math.tan(YFOV_RAD / 2)) * 1.15
    elev = math.radians(elev_deg)
    azim = math.radians(azim_deg)
    eye = np.array(
        [
            cam_dist * math.cos(elev) * math.sin(azim),
            cam_dist * math.sin(elev),
            cam_dist * math.cos(elev) * math.cos(azim),
        ]
    )
    forward = -eye / np.linalg.norm(eye)
    right = np.cross(forward, [0, 1, 0])
    right /= np.linalg.norm(right) + 1e-12
    up = np.cross(right, forward)
    pose = np.eye(4)
    pose[:3, 0] = right
    pose[:3, 1] = up
    pose[:3, 2] = -forward
    pose[:3, 3] = eye
    return pose


class Renderer:
    def __init__(self, size=PREVIEW_SIZE):
        self.r = pyrender.OffscreenRenderer(viewport_width=size, viewport_height=size)

    def render_views(self, mesh):
        m = _normalize_for_render(mesh)
        py_mesh = pyrender.Mesh.from_trimesh(m, smooth=False)
        images = []
        for azim in AZIMUTHS:
            scene = pyrender.Scene(bg_color=[1, 1, 1], ambient_light=[0.4, 0.4, 0.4])
            scene.add(py_mesh)
            pose = _camera_pose(azim)
            scene.add(pyrender.PerspectiveCamera(yfov=YFOV_RAD), pose=pose)
            scene.add(pyrender.DirectionalLight(color=np.ones(3), intensity=3.0), pose=pose)
            color, _ = self.r.render(scene)
            images.append(color)
        return images

    def close(self):
        try:
            self.r.delete()
        except Exception:
            pass


class CLIPScorer:
    def __init__(self, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        log.info("Loading OpenCLIP ViT-L-14 on %s ...", self.device)
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            "ViT-L-14", pretrained="laion2b_s32b_b82k"
        )
        self.tokenizer = open_clip.get_tokenizer("ViT-L-14")
        self.model.eval().to(self.device).requires_grad_(False)
        with torch.no_grad():
            self.text_pos = self.model.encode_text(self.tokenizer(POS_PROMPTS).to(self.device))
            self.text_pos /= self.text_pos.norm(dim=-1, keepdim=True)
            self.text_neg = self.model.encode_text(self.tokenizer(NEG_PROMPTS).to(self.device))
            self.text_neg /= self.text_neg.norm(dim=-1, keepdim=True)

    @torch.no_grad()
    def score(self, views_per_model):
        if not views_per_model:
            return []
        all_imgs = [im for vs in views_per_model for im in vs]
        imgs_t = torch.stack([self.preprocess(Image.fromarray(v)) for v in all_imgs]).to(self.device)
        feats = self.model.encode_image(imgs_t)
        feats /= feats.norm(dim=-1, keepdim=True)
        sim_pos = feats @ self.text_pos.T
        sim_neg = feats @ self.text_neg.T
        n = len(views_per_model)
        sim_pos = sim_pos.view(n, 4, -1).cpu().numpy()
        sim_neg = sim_neg.view(n, 4, -1).cpu().numpy()
        out = []
        for i in range(n):
            sp = sim_pos[i]
            sn = sim_neg[i]
            score_pos = float(sp.max(axis=1).mean())
            score_neg = float(sn.max(axis=1).mean())
            out.append(
                {
                    "score_pos": score_pos,
                    "score_neg": score_neg,
                    "margin": score_pos - score_neg,
                    "top_pos_prompt": POS_PROMPTS[int(sp.mean(axis=0).argmax())],
                    "top_neg_prompt": NEG_PROMPTS[int(sn.mean(axis=0).argmax())],
                }
            )
        return out


@dataclass
class CompRow:
    parent_source: str
    parent_model_id: str
    cluster_idx: int
    component_id: str
    component_path: str
    n_faces: int
    face_fraction: float
    score_pos: float
    score_neg: float
    margin: float
    top_pos_prompt: str
    top_neg_prompt: str
    preview_path: str
    error_msg: str


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--detection", required=True, type=Path, help="metadata/04a_multi_object_detection.csv")
    ap.add_argument("--components_dir", required=True, type=Path, help="output dir for split component GLBs")
    ap.add_argument("--preview_dir", required=True, type=Path)
    ap.add_argument("--out_scores", required=True, type=Path)
    ap.add_argument("--bbox_tol", type=float, default=0.05)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--timeout", type=int, default=120)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--checkpoint_every", type=int, default=50, help="flush manifest every N parent models processed")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    args.components_dir.mkdir(parents=True, exist_ok=True)
    args.preview_dir.mkdir(parents=True, exist_ok=True)
    args.out_scores.parent.mkdir(parents=True, exist_ok=True)

    det = pd.read_csv(args.detection)
    multi = det[det["is_multi_object"] == True].copy().reset_index(drop=True)
    log.info("Multi-object models: %d", len(multi))
    if args.limit > 0:
        multi = multi.head(args.limit)

    existing_rows: list[dict] = []
    done_parents: set[tuple[str, str]] = set()
    if args.resume and args.out_scores.is_file():
        existing = pd.read_csv(args.out_scores)
        ok_mask = existing["error_msg"].fillna("").astype(str).str.len() == 0
        existing_rows = existing[ok_mask].to_dict("records")
        for r in existing[ok_mask].itertuples():
            done_parents.add((r.parent_source, r.parent_model_id))
        log.info("Resume: %d parents already processed", len(done_parents))

    todo = [r for r in multi.itertuples() if (r.source, r.model_id) not in done_parents]
    log.info("To process: %d parents", len(todo))

    if not todo:
        log.info("Nothing to do.")
        return 0

    renderer = Renderer()
    scorer = CLIPScorer()

    new_rows: list[CompRow] = []
    pending_meta: list[dict] = []
    pending_views: list[list] = []

    def flush():
        if not pending_meta:
            return
        try:
            scores = scorer.score(pending_views)
        except Exception as e:
            log.error("CLIP batch failed: %s", e)
            for meta in pending_meta:
                new_rows.append(
                    CompRow(
                        parent_source=meta["parent_source"],
                        parent_model_id=meta["parent_model_id"],
                        cluster_idx=meta["cluster_idx"],
                        component_id=meta["component_id"],
                        component_path=meta["component_path"],
                        n_faces=meta["n_faces"],
                        face_fraction=meta["face_fraction"],
                        score_pos=float("nan"),
                        score_neg=float("nan"),
                        margin=float("nan"),
                        top_pos_prompt="",
                        top_neg_prompt="",
                        preview_path="",
                        error_msg=f"clip_batch_failed: {e}"[:300],
                    )
                )
            pending_meta.clear()
            pending_views.clear()
            return
        for meta, s, views in zip(pending_meta, scores, pending_views):
            grid = np.concatenate(views, axis=1)
            preview_path = args.preview_dir / meta["parent_source"] / f"{meta['component_id']}.png"
            preview_path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(grid).save(preview_path)
            new_rows.append(
                CompRow(
                    parent_source=meta["parent_source"],
                    parent_model_id=meta["parent_model_id"],
                    cluster_idx=meta["cluster_idx"],
                    component_id=meta["component_id"],
                    component_path=meta["component_path"],
                    n_faces=meta["n_faces"],
                    face_fraction=meta["face_fraction"],
                    score_pos=s["score_pos"],
                    score_neg=s["score_neg"],
                    margin=s["margin"],
                    top_pos_prompt=s["top_pos_prompt"],
                    top_neg_prompt=s["top_neg_prompt"],
                    preview_path=str(preview_path),
                    error_msg="",
                )
            )
        pending_meta.clear()
        pending_views.clear()

    def checkpoint():
        partial = existing_rows + [asdict(x) for x in new_rows]
        pd.DataFrame(partial).to_csv(args.out_scores, index=False)

    n_checkpoint = 0
    for r in tqdm(todo, desc="split+score", unit="parent"):
        try:
            with time_limit(args.timeout):
                path = Path(r.std_path)
                mesh = _load_mesh(path)
                n_comp, vlabels = _connected_components_vertex_graph(mesh)
                comp_min, comp_max, comp_faces = _component_bboxes_and_faces(mesh, vlabels)
                total_faces = int(comp_faces.sum())
                min_face_count = max(1, int(total_faces * MIN_COMPONENT_FRAC))
                large_mask = comp_faces >= min_face_count
                if large_mask.sum() == 0:
                    raise RuntimeError("no components above MIN_COMPONENT_FRAC")
                if large_mask.sum() > MAX_LARGE_COMPONENTS:
                    raise RuntimeError(f"too many large components: {large_mask.sum()}")

                face_labels = vlabels[mesh.faces[:, 0]]
                unique_face_labels = np.unique(face_labels)

                real_comp_labels = unique_face_labels[large_mask]

                sub_min = comp_min[large_mask]
                sub_max = comp_max[large_mask]
                sub_faces = comp_faces[large_mask]
                sub_clusters = _spatially_cluster_components(sub_min, sub_max, args.bbox_tol)
                n_clusters = int(sub_clusters.max()) + 1 if len(sub_clusters) > 0 else 0

                cl_faces = np.zeros(n_clusters, dtype=np.int64)
                for k in range(n_clusters):
                    cl_faces[k] = int(sub_faces[sub_clusters == k].sum())
                cl_fracs = cl_faces / max(1, total_faces)

                for k in range(n_clusters):
                    if cl_fracs[k] < 0.01:
                        continue
                    try:
                        sub_mesh = _extract_cluster_mesh(mesh, vlabels, sub_clusters, real_comp_labels, k)
                    except Exception as e:
                        log.warning("[%s/%s] cluster %d extract failed: %s", r.source, r.model_id, k, e)
                        continue
                    component_id = f"{r.model_id}__c{k}"
                    out_path = args.components_dir / r.source / f"{component_id}.glb"
                    out_path.parent.mkdir(parents=True, exist_ok=True)
                    sub_mesh.export(str(out_path), file_type="glb")

                    try:
                        views = renderer.render_views(sub_mesh)
                    except Exception as e:
                        new_rows.append(
                            CompRow(
                                parent_source=r.source,
                                parent_model_id=r.model_id,
                                cluster_idx=k,
                                component_id=component_id,
                                component_path=str(out_path),
                                n_faces=int(cl_faces[k]),
                                face_fraction=float(cl_fracs[k]),
                                score_pos=float("nan"),
                                score_neg=float("nan"),
                                margin=float("nan"),
                                top_pos_prompt="",
                                top_neg_prompt="",
                                preview_path="",
                                error_msg=f"render_failed: {e}"[:300],
                            )
                        )
                        continue
                    pending_meta.append(
                        {
                            "parent_source": r.source,
                            "parent_model_id": r.model_id,
                            "cluster_idx": k,
                            "component_id": component_id,
                            "component_path": str(out_path),
                            "n_faces": int(cl_faces[k]),
                            "face_fraction": float(cl_fracs[k]),
                        }
                    )
                    pending_views.append(views)
                    if len(pending_meta) >= args.batch_size:
                        flush()
        except (Exception, TimeoutError_) as e:
            new_rows.append(
                CompRow(
                    parent_source=r.source,
                    parent_model_id=r.model_id,
                    cluster_idx=-1,
                    component_id="",
                    component_path="",
                    n_faces=0,
                    face_fraction=0.0,
                    score_pos=float("nan"),
                    score_neg=float("nan"),
                    margin=float("nan"),
                    top_pos_prompt="",
                    top_neg_prompt="",
                    preview_path="",
                    error_msg=f"parent_failed: {e}"[:300],
                )
            )

        n_checkpoint += 1
        if n_checkpoint >= args.checkpoint_every:
            flush()
            checkpoint()
            n_checkpoint = 0

    flush()
    renderer.close()

    final = existing_rows + [asdict(x) for x in new_rows]
    df = pd.DataFrame(final)
    df.to_csv(args.out_scores, index=False)
    log.info("Wrote: %s (%d rows)", args.out_scores, len(df))

    valid = df["error_msg"].fillna("") == ""
    n_valid = int(valid.sum())
    log.info("Valid components: %d / %d", n_valid, len(df))
    if n_valid > 0:
        v = df[valid]
        log.info("Component count by parent source:")
        log.info("\n%s", v.groupby("parent_source").size().to_string())
        log.info(
            "\nMargin distribution: median=%.3f, q25=%.3f, q75=%.3f",
            v["margin"].median(),
            v["margin"].quantile(0.25),
            v["margin"].quantile(0.75),
        )

    return 0


if __name__ == "__main__":
    sys.exit(main())
