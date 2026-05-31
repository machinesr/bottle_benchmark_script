"""
Step 3b — DINOv2 visual confirmation + duplicate decision
=========================================================

Inputs:
  - metadata/03_candidate_pairs.csv (from 03a)
  - metadata/03_fingerprints.csv (model_id and file paths)
  - data/filtered/{source}/{model_id}.glb

For each candidate pair:
  1. Render 8 quick views per model (with caching, so each model is only
     rendered once even if it appears in many pairs)
  2. Encode views with DINOv2 ViT-B/14 (averaged embedding per model)
  3. Cosine similarity between the two model embeddings
  4. If sim >= dino_thresh → confirmed duplicate

For each connected-component group of confirmed duplicates:
  - Pick a "winner" using tiebreaker:
      1. Source priority: shapenet > objaverse > sketchfab > thingiverse
      2. Face count (higher wins)
      3. Vertex count (higher wins)
      4. Lexicographic model_id (deterministic)
  - All others marked rejected_duplicate_of_<winner_id>

Output:
  - metadata/03_duplicates.csv — the master Step 3 manifest (status per model)
  - data/filtered/ updated: rejected duplicates have their symlinks removed

Usage:
    python 03b_confirm_duplicates.py \
        --pairs        metadata/03_candidate_pairs.csv \
        --fingerprints metadata/03_fingerprints.csv \
        --manifest_in  metadata/02_category_verification_manual.csv \
        --filtered_dir data/filtered \
        --out_manifest metadata/03_duplicates.csv \
        --dino_thresh  0.95
"""

from __future__ import annotations

import argparse
import logging
import math
import os
import sys
from pathlib import Path


os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

import numpy as np
import pandas as pd
import torch
import trimesh
from PIL import Image
from tqdm import tqdm

import pyrender

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("step3b")


SOURCE_PRIORITY = {
    "shapenet": 0,
    "objaverse": 1,
    "sketchfab": 2,
    "thingiverse": 3,
}

YFOV_RAD = math.pi / 4
PREVIEW_SIZE = 224
N_VIEWS = 8


def _normalize_for_render(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    bbox = mesh.bounds[1] - mesh.bounds[0]
    center = (mesh.bounds[1] + mesh.bounds[0]) / 2
    radius = float(np.linalg.norm(bbox / 2)) or 1.0
    verts = (mesh.vertices - center) / radius
    out = trimesh.Trimesh(vertices=verts, faces=mesh.faces, process=False)
    out.visual.face_colors = [180, 180, 180, 255]
    return out


def _camera_pose(azim_deg: float, elev_deg: float = 20.0):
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
    def __init__(self, size: int = PREVIEW_SIZE):
        self.size = size
        self.r = pyrender.OffscreenRenderer(viewport_width=size, viewport_height=size)

    def render_views(self, mesh: trimesh.Trimesh, n_views: int = N_VIEWS) -> list[np.ndarray]:
        m = _normalize_for_render(mesh)
        py_mesh = pyrender.Mesh.from_trimesh(m, smooth=False)

        images = []
        for k in range(n_views):
            azim = 360 * k / n_views
            elev = 20 if k % 2 == 0 else 35
            scene = pyrender.Scene(bg_color=[1, 1, 1], ambient_light=[0.4, 0.4, 0.4])
            scene.add(py_mesh)
            pose = _camera_pose(azim, elev)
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


def _load_mesh_concat(path: Path) -> trimesh.Trimesh:
    obj = trimesh.load(str(path), force="mesh", process=False)
    if isinstance(obj, trimesh.Scene):
        obj = trimesh.util.concatenate(tuple(obj.geometry.values()))
    if not isinstance(obj, trimesh.Trimesh) or len(obj.faces) == 0:
        raise RuntimeError("invalid mesh")
    return obj


class DINOv2Encoder:
    def __init__(self, device: str = "cuda" if torch.cuda.is_available() else "cpu"):
        self.device = device
        log.info("Loading DINOv2 ViT-B/14 on %s ...", device)
        self.model = torch.hub.load("facebookresearch/dinov2", "dinov2_vitb14")
        self.model.eval().to(device)

        self.mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    @torch.no_grad()
    def encode(self, imgs: list[np.ndarray]) -> np.ndarray:
        """Return (N, D) embeddings, L2-normalized along D."""
        x = (
            np.stack([np.asarray(Image.fromarray(im).resize((PREVIEW_SIZE, PREVIEW_SIZE))) for im in imgs]).astype(
                np.float32
            )
            / 255.0
        )
        x = torch.from_numpy(x).permute(0, 3, 1, 2).to(self.device)
        x = (x - self.mean) / self.std
        feats = self.model(x)
        feats = feats / feats.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        return feats.cpu().numpy()


def _winner(rows: list[dict]) -> dict:
    """rows is a list of fp dicts (with source, model_id, n_faces, n_vertices)."""

    def key(r):
        return (
            SOURCE_PRIORITY.get(r["source"], 99),
            -int(r["n_faces"]),
            -int(r["n_vertices"]),
            r["model_id"],
        )

    return sorted(rows, key=key)[0]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True, type=Path)
    ap.add_argument("--fingerprints", required=True, type=Path, help="metadata/03_fingerprints.csv from 03a")
    ap.add_argument("--manifest_in", required=True, type=Path, help="metadata/02_category_verification_manual.csv")
    ap.add_argument("--filtered_dir", required=True, type=Path)
    ap.add_argument("--out_manifest", required=True, type=Path, help="metadata/03_duplicates.csv")
    ap.add_argument("--dino_thresh", type=float, default=0.95)
    ap.add_argument(
        "--apply", action="store_true", help="if set, remove rejected duplicates' symlinks from filtered_dir"
    )
    args = ap.parse_args()

    pairs = pd.read_csv(args.pairs)
    fp = pd.read_csv(args.fingerprints)
    manif = pd.read_csv(args.manifest_in)
    log.info(
        "Pairs: %d, fingerprints: %d, manifest kept: %d", len(pairs), len(fp), int((manif["status"] == "kept").sum())
    )

    if len(pairs) == 0:
        log.info("No candidate pairs — nothing to do.")

        out = manif.copy()
        out["dup_of"] = ""
        out.to_csv(args.out_manifest, index=False)
        return 0

    fp_lookup = {
        (r.source, r.model_id): {
            "source": r.source,
            "model_id": r.model_id,
            "std_path": r.std_path,
            "n_faces": int(r.n_faces),
            "n_vertices": int(r.n_vertices),
        }
        for r in fp.itertuples()
    }

    involved: set[tuple[str, str]] = set()
    for r in pairs.itertuples():
        involved.add((r.source_a, r.model_id_a))
        involved.add((r.source_b, r.model_id_b))
    log.info("Models involved in candidate pairs: %d", len(involved))

    renderer = Renderer()
    encoder = DINOv2Encoder()
    embeddings: dict[tuple[str, str], np.ndarray] = {}

    log.info("Rendering + DINOv2 encoding (%d models)...", len(involved))
    for key in tqdm(sorted(involved), desc="dinov2", unit="model"):
        info = fp_lookup.get(key)
        if info is None:
            log.warning("no fingerprint entry for %s/%s", *key)
            continue
        path = Path(info["std_path"])
        if not path.is_file():
            alt = args.filtered_dir / key[0] / f"{key[1]}.glb"
            if alt.is_file():
                path = alt
            else:
                log.warning("file missing for %s/%s: %s", *key, info["std_path"])
                continue
        try:
            mesh = _load_mesh_concat(path)
            views = renderer.render_views(mesh, n_views=N_VIEWS)
            feats = encoder.encode(views)
            emb = feats.mean(axis=0)
            emb = emb / (np.linalg.norm(emb) + 1e-12)
            embeddings[key] = emb
        except Exception as e:
            log.warning("dinov2 failed for %s/%s: %s", *key, e)
    renderer.close()
    log.info("Encoded %d / %d models", len(embeddings), len(involved))

    pair_records = []
    for r in tqdm(pairs.itertuples(), total=len(pairs), desc="confirming", unit="pair"):
        a = (r.source_a, r.model_id_a)
        b = (r.source_b, r.model_id_b)
        ea = embeddings.get(a)
        eb = embeddings.get(b)
        if ea is None or eb is None:
            sim = float("nan")
            confirmed = False
        else:
            sim = float(np.dot(ea, eb))
            confirmed = (sim >= args.dino_thresh) or bool(getattr(r, "hash_match", False))
        pair_records.append(
            {
                "source_a": r.source_a,
                "model_id_a": r.model_id_a,
                "source_b": r.source_b,
                "model_id_b": r.model_id_b,
                "n_faces_a": r.n_faces_a,
                "n_faces_b": r.n_faces_b,
                "hash_match": bool(getattr(r, "hash_match", False)),
                "d2_cosine": float(r.d2_cosine),
                "dinov2_cosine": sim,
                "confirmed": confirmed,
            }
        )
    pair_df = pd.DataFrame(pair_records)
    confirmed_n = int(pair_df["confirmed"].sum())
    log.info("Confirmed duplicate pairs: %d / %d", confirmed_n, len(pair_df))

    parents: dict[tuple[str, str], tuple[str, str]] = {}

    def find(x):
        while parents.get(x, x) != x:
            parents[x] = parents.get(parents[x], parents[x])
            x = parents[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parents[ra] = rb

    for r in pair_df[pair_df["confirmed"]].itertuples():
        a = (r.source_a, r.model_id_a)
        b = (r.source_b, r.model_id_b)
        parents.setdefault(a, a)
        parents.setdefault(b, b)
        union(a, b)

    groups: dict[tuple[str, str], list[tuple[str, str]]] = {}
    for k in parents.keys():
        root = find(k)
        groups.setdefault(root, []).append(k)
    log.info("Duplicate groups: %d (covering %d models)", len(groups), sum(len(v) for v in groups.values()))

    rejection_map: dict[tuple[str, str], tuple[str, str]] = {}
    for root, members in groups.items():
        infos = [fp_lookup[m] for m in members if m in fp_lookup]
        if len(infos) < 2:
            continue
        win = _winner(infos)
        win_key = (win["source"], win["model_id"])
        for m in members:
            if m != win_key:
                rejection_map[m] = win_key

    log.info("Models to reject as duplicates: %d", len(rejection_map))

    out = manif.copy()
    out["dup_of"] = ""
    for (src, mid), (wsrc, wmid) in rejection_map.items():
        mask = (out["source"] == src) & (out["model_id"] == mid)
        out.loc[mask, "status"] = "rejected_duplicate"
        out.loc[mask, "dup_of"] = f"{wsrc}/{wmid}"

    args.out_manifest.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out_manifest, index=False)
    log.info("Wrote: %s", args.out_manifest)

    summary = out.groupby(["source", "status"]).size().unstack(fill_value=0)
    log.info("\nFinal status summary:\n%s", summary.to_string())

    pair_out = args.out_manifest.with_name(args.out_manifest.stem + "_pairs.csv")
    pair_df.to_csv(pair_out, index=False)
    log.info("Pair details: %s", pair_out)

    if args.apply and rejection_map:
        n_removed = 0
        for (src, mid), _ in rejection_map.items():
            link = args.filtered_dir / src / f"{mid}.glb"
            if link.exists() or link.is_symlink():
                try:
                    link.unlink()
                    n_removed += 1
                except Exception as e:
                    log.warning("could not remove %s: %s", link, e)
        log.info("Removed %d symlinks from %s", n_removed, args.filtered_dir)

    return 0


if __name__ == "__main__":
    sys.exit(main())
