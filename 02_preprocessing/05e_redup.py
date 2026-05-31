"""
Step 5e — Re-deduplication after Steps 4 and 5
================================================

Step 3 deduplicated the original models, but new models entered the manifest
after Step 4 (component splits — same bottle could appear as a component of
multiple parents) and Step 5 normalized poses (which can reveal duplicates
that didn't match before because of orientation differences).

This script:
  1. Loads all kept rows from 05_normalization.csv.
  2. Renders 4 views per model (untextured gray, 224x224) via pyrender+EGL.
  3. Computes a DINOv2 ViT-B/14 embedding per view, averages to get a
     per-model embedding.
  4. Pairwise cosine similarity. Pairs with sim >= --threshold (default 0.95)
     form duplicate links. Connected components of the link graph form
     duplicate clusters.
  5. Within each cluster, keep the model with the highest face count
     (matches Step 3's tiebreaker). Mark the rest as
     `rejected_duplicate_post_step5`.
  6. Write metadata/05e_redup.csv (final dedup manifest, drop-in input for
     Step 6).

Usage:
    python 05e_redup.py \
        --manifest_in    metadata/05_normalization.csv \
        --normalized_dir data/normalized \
        --out_manifest   metadata/05e_redup.csv \
        --out_pairs      metadata/05e_duplicate_pairs.csv \
        --threshold      0.95 \
        --workers        4 \
        [--resume]

Resume: --resume re-uses cached embeddings from --cache_dir if present.
"""

from __future__ import annotations

import argparse
import logging
import math
import os
import signal
import sys
from contextlib import contextmanager
from pathlib import Path

os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

import numpy as np
import pandas as pd
import torch
import trimesh
from PIL import Image
from tqdm import tqdm

import pyrender

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("step5e")


PREVIEW_SIZE = 224
ELEV_DEG = 20
AZIMUTHS = (0, 90, 180, 270)
YFOV_RAD = math.pi / 4
RENDER_RADIUS = 2.6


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
        self._material = pyrender.MetallicRoughnessMaterial(
            baseColorFactor=[0.75, 0.75, 0.75, 1.0],
            metallicFactor=0.0,
            roughnessFactor=0.7,
            doubleSided=True,
        )

    def _camera_pose(self, az_deg: float, el_deg: float, radius: float = RENDER_RADIUS) -> np.ndarray:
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
        scene = pyrender.Scene(bg_color=[1.0, 1.0, 1.0, 1.0], ambient_light=[0.3, 0.3, 0.3])
        pr_mesh = pyrender.Mesh.from_trimesh(mesh, material=self._material, smooth=False)
        scene.add(pr_mesh)
        L = np.eye(4)
        L[:3, 3] = np.array([2.0, 2.0, 3.0])
        scene.add(pyrender.DirectionalLight(color=[1, 1, 1], intensity=3.0), pose=L)
        L2 = np.eye(4)
        L2[:3, 3] = np.array([-2.0, -2.0, 3.0])
        scene.add(pyrender.DirectionalLight(color=[1, 1, 1], intensity=1.5), pose=L2)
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


class DinoEmbedder:
    """
    Loads facebookresearch/dinov2 ViT-B/14 from torch.hub.
    Embeds a list of PIL images, returns (N, 768) float32 unit-normalized.
    """

    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        log.info("Loading DINOv2 ViT-B/14 on %s", self.device)
        self.model = torch.hub.load("facebookresearch/dinov2", "dinov2_vitb14")
        self.model = self.model.to(self.device).eval()

        from torchvision import transforms

        self.tfm = transforms.Compose(
            [
                transforms.Resize(224, interpolation=transforms.InterpolationMode.BICUBIC),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ]
        )

    @torch.no_grad()
    def embed(self, pil_images: list[Image.Image], batch: int = 32) -> np.ndarray:
        feats: list[torch.Tensor] = []
        for i in range(0, len(pil_images), batch):
            chunk = pil_images[i : i + batch]
            x = torch.stack([self.tfm(im.convert("RGB")) for im in chunk]).to(self.device)
            f = self.model(x).float()
            f = f / f.norm(dim=-1, keepdim=True).clamp(min=1e-12)
            feats.append(f.cpu())
        return torch.cat(feats, 0).numpy() if feats else np.zeros((0, 768), dtype=np.float32)


class DSU:
    def __init__(self, n: int):
        self.p = list(range(n))
        self.r = [0] * n

    def find(self, x: int) -> int:
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a: int, b: int) -> bool:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        if self.r[ra] < self.r[rb]:
            ra, rb = rb, ra
        self.p[rb] = ra
        if self.r[ra] == self.r[rb]:
            self.r[ra] += 1
        return True


def _load_mesh(path: Path) -> trimesh.Trimesh:
    obj = trimesh.load(str(path), force="mesh", process=False)
    if isinstance(obj, trimesh.Scene):
        obj = trimesh.util.concatenate(tuple(obj.geometry.values()))
    if not isinstance(obj, trimesh.Trimesh):
        raise RuntimeError(f"not a Trimesh: {type(obj).__name__}")
    if len(obj.faces) == 0:
        raise RuntimeError("zero faces")
    return obj


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest_in", required=True, type=Path, help="metadata/05_normalization.csv")
    ap.add_argument("--normalized_dir", required=True, type=Path)
    ap.add_argument("--out_manifest", required=True, type=Path)
    ap.add_argument("--out_pairs", required=True, type=Path, help="CSV of duplicate pairs found")
    ap.add_argument(
        "--cache_dir",
        type=Path,
        default=Path("/tmp/bottle_redup_embeds"),
        help="where per-model .npy embeddings are cached",
    )
    ap.add_argument("--threshold", type=float, default=0.95)
    ap.add_argument("--timeout", type=int, default=60)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--resume", action="store_true", help="reuse cached embeddings if present")
    ap.add_argument("--checkpoint_every", type=int, default=200)
    args = ap.parse_args()

    manif = pd.read_csv(args.manifest_in)
    kept = manif[manif["status"] == "kept"].copy().reset_index(drop=True)
    if args.limit > 0:
        kept = kept.head(args.limit)
    log.info("Kept rows to dedup: %d", len(kept))

    args.cache_dir.mkdir(parents=True, exist_ok=True)
    args.out_manifest.parent.mkdir(parents=True, exist_ok=True)
    args.out_pairs.parent.mkdir(parents=True, exist_ok=True)

    renderer = None
    embedder = None

    n_cached = 0
    for r in kept.itertuples():
        cache_path = args.cache_dir / r.source / f"{r.model_id}.npy"
        if args.resume and cache_path.is_file():
            n_cached += 1
    log.info("Cached embeddings present: %d / %d", n_cached, len(kept))

    todo_idx = [
        i
        for i, r in enumerate(kept.itertuples())
        if not (args.resume and (args.cache_dir / r.source / f"{r.model_id}.npy").is_file())
    ]
    log.info("Embeddings to compute: %d", len(todo_idx))

    if todo_idx:
        renderer = Renderer()
        embedder = DinoEmbedder()

        for i in tqdm(todo_idx, desc="render+embed", unit="model"):
            r = kept.iloc[i]
            src, mid = r["source"], r["model_id"]
            cache_path = args.cache_dir / src / f"{mid}.npy"
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            try:
                with time_limit(args.timeout):
                    glb = args.normalized_dir / src / f"{mid}.glb"
                    if not glb.is_file():
                        np.save(cache_path, np.full(768, np.nan, dtype=np.float32))
                        continue
                    mesh = _load_mesh(glb)
                    views = renderer.render_views(mesh)
                    pil = [Image.fromarray(v) for v in views]
                    feats = embedder.embed(pil)
                    emb = feats.mean(axis=0)
                    emb = emb / max(np.linalg.norm(emb), 1e-12)
                    np.save(cache_path, emb.astype(np.float32))
            except (Exception, TimeoutError_) as e:
                log.warning("[%s/%s] embed failed: %s", src, mid, e)
                np.save(cache_path, np.full(768, np.nan, dtype=np.float32))
        if renderer:
            renderer.close()

    log.info("Gathering embeddings...")
    embs = np.zeros((len(kept), 768), dtype=np.float32)
    valid = np.zeros(len(kept), dtype=bool)
    for i, r in enumerate(kept.itertuples()):
        cache_path = args.cache_dir / r.source / f"{r.model_id}.npy"
        if cache_path.is_file():
            v = np.load(cache_path)
            if v.shape == (768,) and not np.isnan(v).any():
                embs[i] = v
                valid[i] = True
    log.info("Valid embeddings: %d / %d", int(valid.sum()), len(kept))

    if int(valid.sum()) < 2:
        log.error("Not enough valid embeddings to dedup. Aborting.")
        return 1

    log.info("Computing pairwise similarity (threshold=%.3f)...", args.threshold)
    valid_idx = np.where(valid)[0]
    E = torch.from_numpy(embs[valid_idx])
    if torch.cuda.is_available():
        E = E.cuda()

    N = E.shape[0]
    BLOCK = 1024
    pairs: list[tuple[int, int, float]] = []
    for i0 in tqdm(range(0, N, BLOCK), desc="pairwise", unit="block"):
        i1 = min(N, i0 + BLOCK)
        sim_block = (E[i0:i1] @ E.T).cpu().numpy()

        for a_local in range(i1 - i0):
            a_global = i0 + a_local
            sims = sim_block[a_local]

            sims[a_global] = -1.0

            hits = np.where(sims >= args.threshold)[0]
            for b in hits:
                if b > a_global:
                    pairs.append((a_global, int(b), float(sims[b])))

    log.info("Pairs above threshold: %d", len(pairs))

    dsu = DSU(N)
    for a, b, _ in pairs:
        dsu.union(a, b)

    from collections import defaultdict

    clusters: dict[int, list[int]] = defaultdict(list)
    for i in range(N):
        clusters[dsu.find(i)].append(i)
    n_singleton = sum(1 for c in clusters.values() if len(c) == 1)
    n_multi = sum(1 for c in clusters.values() if len(c) > 1)
    log.info("Clusters: %d singletons + %d multi-clusters", n_singleton, n_multi)

    nf = (
        kept["n_faces"].fillna(0).astype(int).to_numpy()
        if "n_faces" in kept.columns
        else np.zeros(len(kept), dtype=int)
    )

    keep_local = set()
    rejected_local: list[int] = []
    drop_to_winner: dict[int, int] = {}

    for cid, members in clusters.items():
        if len(members) == 1:
            keep_local.add(members[0])
            continue

        member_kept_idx = [valid_idx[m] for m in members]
        member_faces = [int(nf[k]) for k in member_kept_idx]
        winner_local = members[int(np.argmax(member_faces))]
        keep_local.add(winner_local)
        for m in members:
            if m != winner_local:
                rejected_local.append(m)
                drop_to_winner[m] = winner_local

    log.info("Duplicates rejected: %d", len(rejected_local))

    n_kept_invalid = int(len(kept) - valid.sum())
    log.info("Models with invalid embeddings (kept by default): %d", n_kept_invalid)

    out = manif.copy()
    out["status_pre_5e"] = out["status"]
    out["redup_winner_id"] = ""

    rejected_keys = set()
    for m_local in rejected_local:
        ki = valid_idx[m_local]
        rejected_keys.add((kept.iloc[ki]["source"], kept.iloc[ki]["model_id"]))

    winner_lookup: dict[tuple[str, str], str] = {}
    for m_local, w_local in drop_to_winner.items():
        loser_ki = valid_idx[m_local]
        winner_ki = valid_idx[w_local]
        loser_key = (kept.iloc[loser_ki]["source"], kept.iloc[loser_ki]["model_id"])
        winner_lookup[loser_key] = kept.iloc[winner_ki]["model_id"]

    n_marked = 0
    for i, row in out.iterrows():
        key = (row["source"], row["model_id"])
        if key in rejected_keys and row["status"] == "kept":
            out.at[i, "status"] = "rejected_duplicate_post_step5"
            out.at[i, "redup_winner_id"] = winner_lookup.get(key, "")
            n_marked += 1

    log.info("Marked %d rows as rejected_duplicate_post_step5", n_marked)

    log.info("\nFinal status × source breakdown:")
    log.info("\n%s", out.groupby(["source", "status"]).size().unstack(fill_value=0).to_string())
    log.info("Final kept: %d", int((out["status"] == "kept").sum()))

    out.to_csv(args.out_manifest, index=False)
    log.info("Wrote: %s", args.out_manifest)

    pairs_rows = []
    for a, b, sim in pairs:
        ki_a = valid_idx[a] if a < len(valid_idx) else a
        ki_b = valid_idx[b] if b < len(valid_idx) else b
        pairs_rows.append(
            {
                "source_a": kept.iloc[ki_a]["source"],
                "model_id_a": kept.iloc[ki_a]["model_id"],
                "n_faces_a": int(nf[ki_a]),
                "source_b": kept.iloc[ki_b]["source"],
                "model_id_b": kept.iloc[ki_b]["model_id"],
                "n_faces_b": int(nf[ki_b]),
                "dinov2_cosine": sim,
            }
        )
    if pairs_rows:
        pd.DataFrame(pairs_rows).sort_values("dinov2_cosine", ascending=False).to_csv(args.out_pairs, index=False)
        log.info("Wrote: %s (%d pairs)", args.out_pairs, len(pairs_rows))

    return 0


if __name__ == "__main__":
    sys.exit(main())
