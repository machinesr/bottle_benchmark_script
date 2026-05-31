"""
Step 2a — CLIP Category Verification (scoring pass)
====================================================

For each model in metadata/01_standardization.csv with status=kept, this script:
  1. Loads the standardized .glb
  2. Centers + scales it to fit a unit-radius sphere
  3. Renders 4 views (azimuths 0/90/180/270 at 20° elevation) at 256x256
     using pyrender + EGL (headless GPU OpenGL) — UNTEXTURED gray geometry
     to (a) sidestep a known pyrender EGL texture-upload bug, (b) keep
     cross-source consistency (Thingiverse has no textures anyway).
  4. Encodes views with OpenCLIP ViT-L/14 (laion2b_s32b_b82k)
  5. Scores against bottle-positive and bottle-negative prompt sets
  6. Writes raw scores to metadata/02_clip_scores.csv

The decision (is_bottle yes/no) is NOT made here — that's Step 2b. This
separation lets you re-tune thresholds without re-running CLIP, which is the
expensive part.

GPU usage: about 1.3 GB VRAM for the model, plus ~1 GB during batched encoding.
Time estimate: ~10-15 minutes for 11k models on a 12 GB GPU. Most of the time
is in rendering, not CLIP itself (CLIP is ~milliseconds per image batched).

Usage:
    python 02a_clip_score.py \
        --manifest    metadata/01_standardization.csv \
        --std_dir     data/standardized \
        --out_scores  metadata/02_clip_scores.csv \
        --preview_dir /tmp/bottle_preview \
        --batch_size  64

Notes on rendering backend:
    Sets PYOPENGL_PLATFORM=egl by default, which works on most modern Linux
    incl. WSL2 with Mesa drivers. If you see "no EGL display" errors, install:
        sudo apt install libegl1 libgl1-mesa-glx
    Or fall back to OSMesa (slower CPU rendering):
        sudo apt install libosmesa6 libosmesa6-dev
        export PYOPENGL_PLATFORM=osmesa
"""

from __future__ import annotations

import argparse
import logging
import math
import os
import sys
from dataclasses import dataclass, asdict
from pathlib import Path


os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

import numpy as np
import pandas as pd
import torch
import trimesh
from PIL import Image
from tqdm import tqdm

import open_clip
import pyrender

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("step2a")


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


YFOV_RAD = math.pi / 4
PREVIEW_SIZE = 256
ELEV_DEG = 20
AZIMUTHS = (0, 90, 180, 270)


def _normalize_for_render(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """
    Center the mesh at origin and scale so it fits in a unit-radius sphere.
    Apply a uniform gray color (sidesteps pyrender EGL texture bug, gives
    cross-source consistency with the untextured Thingiverse models).
    """
    bbox = mesh.bounds[1] - mesh.bounds[0]
    center = (mesh.bounds[1] + mesh.bounds[0]) / 2
    radius = float(np.linalg.norm(bbox / 2))
    if radius <= 0:
        radius = 1.0
    verts = (mesh.vertices - center) / radius
    out = trimesh.Trimesh(vertices=verts, faces=mesh.faces, process=False)
    out.visual.face_colors = [180, 180, 180, 255]
    return out


def _camera_pose(azim_deg: float, elev_deg: float = ELEV_DEG) -> tuple[np.ndarray, float]:
    """
    Compute (camera_pose_matrix, distance) for a camera looking at origin
    from given azimuth/elevation. Distance is chosen so a unit-radius sphere
    fully fits the frame with 15% margin.
    """
    cam_dist = (1.0 / math.tan(YFOV_RAD / 2)) * 1.15
    elev = math.radians(elev_deg)
    azim = math.radians(azim_deg)
    eye = np.array(
        [
            cam_dist * math.cos(elev) * math.sin(azim),
            cam_dist * math.sin(elev),
            cam_dist * math.cos(elev) * math.cos(azim),
        ],
        dtype=np.float64,
    )
    forward = -eye / np.linalg.norm(eye)
    up_world = np.array([0.0, 1.0, 0.0])
    right = np.cross(forward, up_world)
    right /= np.linalg.norm(right) + 1e-12
    up = np.cross(right, forward)
    pose = np.eye(4)
    pose[:3, 0] = right
    pose[:3, 1] = up
    pose[:3, 2] = -forward
    pose[:3, 3] = eye
    return pose, cam_dist


class Renderer:
    """Reusable offscreen renderer (we keep one OpenGL context for all models)."""

    def __init__(self, size: int = PREVIEW_SIZE):
        self.size = size
        self.r = pyrender.OffscreenRenderer(viewport_width=size, viewport_height=size)

    def render_views(self, mesh: trimesh.Trimesh) -> list[np.ndarray]:
        m = _normalize_for_render(mesh)
        py_mesh = pyrender.Mesh.from_trimesh(m, smooth=False)
        images = []
        for azim in AZIMUTHS:
            scene = pyrender.Scene(
                bg_color=[1.0, 1.0, 1.0],
                ambient_light=[0.4, 0.4, 0.4],
            )
            scene.add(py_mesh)
            pose, _ = _camera_pose(azim)
            scene.add(pyrender.PerspectiveCamera(yfov=YFOV_RAD), pose=pose)
            scene.add(
                pyrender.DirectionalLight(color=np.ones(3), intensity=3.0),
                pose=pose,
            )
            color, _ = self.r.render(scene)
            images.append(color)
        return images

    def close(self):
        try:
            self.r.delete()
        except Exception:
            pass


def _resolve_std_path(std_path_str: str, std_dir: Path) -> Path:
    """
    Resolve a manifest std_path into an actual filesystem path.
    The manifest may store it as:
      - absolute (use as-is)
      - relative to project root, e.g. 'data/standardized/foo/bar.glb'
        (use as-is — assumes the script runs from project root)
      - just '{source}/{model_id}.glb' relative to std_dir
    Try each in turn.
    """
    p = Path(std_path_str)
    if p.is_absolute() and p.is_file():
        return p

    if p.is_file():
        return p.resolve()

    p2 = std_dir / std_path_str
    if p2.is_file():
        return p2.resolve()

    if len(p.parts) >= 2:
        p3 = std_dir / Path(*p.parts[-2:])
        if p3.is_file():
            return p3.resolve()
    raise FileNotFoundError(f"could not resolve std_path: {std_path_str}")


def _load_mesh_concat(path: Path) -> trimesh.Trimesh:
    """Load a .glb as a single concatenated mesh."""
    obj = trimesh.load(str(path), force="mesh", process=False)
    if isinstance(obj, trimesh.Scene):
        obj = trimesh.util.concatenate(tuple(obj.geometry.values()))
    if not isinstance(obj, trimesh.Trimesh):
        raise RuntimeError(f"not a Trimesh: {type(obj).__name__}")
    if len(obj.faces) == 0:
        raise RuntimeError("zero faces")
    return obj


class CLIPScorer:
    def __init__(self, device: str = "cuda" if torch.cuda.is_available() else "cpu"):
        self.device = device
        log.info("Loading OpenCLIP ViT-L-14 (laion2b_s32b_b82k) on %s ...", device)
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            "ViT-L-14", pretrained="laion2b_s32b_b82k"
        )
        self.tokenizer = open_clip.get_tokenizer("ViT-L-14")
        self.model.eval().to(device)
        self.model.requires_grad_(False)

        with torch.no_grad():
            tp = self.tokenizer(POS_PROMPTS).to(device)
            tn = self.tokenizer(NEG_PROMPTS).to(device)
            self.text_pos = self.model.encode_text(tp)
            self.text_pos /= self.text_pos.norm(dim=-1, keepdim=True)
            self.text_neg = self.model.encode_text(tn)
            self.text_neg /= self.text_neg.norm(dim=-1, keepdim=True)
        log.info("CLIP loaded; pos prompts: %d, neg prompts: %d", len(POS_PROMPTS), len(NEG_PROMPTS))

    @torch.no_grad()
    def score_views(self, views_per_model: list[list[np.ndarray]]) -> list[dict]:
        """
        views_per_model: a batch of per-model view lists. Each inner list has
        4 numpy uint8 RGB images (HxWx3). Returns one dict per model with the
        scores. Internally we batch all (n_models * 4) views through CLIP at
        once for throughput.
        """
        if not views_per_model:
            return []
        all_imgs = []
        for views in views_per_model:
            all_imgs.extend(views)
        imgs_t = torch.stack([self.preprocess(Image.fromarray(v)) for v in all_imgs]).to(self.device)

        feats = self.model.encode_image(imgs_t)
        feats = feats / feats.norm(dim=-1, keepdim=True)
        sim_pos = feats @ self.text_pos.T
        sim_neg = feats @ self.text_neg.T

        results = []
        n = len(views_per_model)
        sim_pos = sim_pos.view(n, 4, -1).cpu().numpy()
        sim_neg = sim_neg.view(n, 4, -1).cpu().numpy()
        for i in range(n):
            sp = sim_pos[i]
            sn = sim_neg[i]

            score_pos = float(sp.max(axis=1).mean())
            score_neg = float(sn.max(axis=1).mean())
            top_pos = int(sp.mean(axis=0).argmax())
            top_neg = int(sn.mean(axis=0).argmax())
            results.append(
                {
                    "score_pos": score_pos,
                    "score_neg": score_neg,
                    "margin": score_pos - score_neg,
                    "top_pos_prompt": POS_PROMPTS[top_pos],
                    "top_neg_prompt": NEG_PROMPTS[top_neg],
                }
            )
        return results


@dataclass
class ScoreRow:
    source: str
    model_id: str
    std_path: str
    score_pos: float
    score_neg: float
    margin: float
    top_pos_prompt: str
    top_neg_prompt: str
    preview_path: str
    error_msg: str


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--manifest", required=True, type=Path, help="Step 1 manifest CSV (metadata/01_standardization.csv)"
    )
    ap.add_argument("--std_dir", required=True, type=Path, help="root of standardized .glb files (data/standardized)")
    ap.add_argument("--out_scores", required=True, type=Path, help="output CSV with raw CLIP scores")
    ap.add_argument(
        "--preview_dir", required=True, type=Path, help="dir to save 4-view preview grids (used by review HTML)"
    )
    ap.add_argument("--batch_size", type=int, default=64, help="how many models per CLIP batch (encodes 4*B images)")
    ap.add_argument("--limit", type=int, default=0, help="if >0, only score the first N models (debugging)")
    ap.add_argument("--resume", action="store_true", help="if out_scores exists, skip models already scored")
    args = ap.parse_args()

    args.out_scores.parent.mkdir(parents=True, exist_ok=True)
    args.preview_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.manifest)
    kept = df[df["status"] == "kept"].copy()
    log.info("Loaded manifest: %d total rows, %d kept", len(df), len(kept))

    already_done: set[tuple[str, str]] = set()
    existing_rows: list[dict] = []
    if args.resume and args.out_scores.exists():
        existing = pd.read_csv(args.out_scores)

        err = existing["error_msg"].fillna("").astype(str)
        success_mask = err.str.len() == 0
        already_done = {(r.source, r.model_id) for r in existing[success_mask].itertuples()}

        existing_rows = existing[success_mask].to_dict("records")
        n_retry = (~success_mask).sum()
        log.info("Resume: %d successful rows kept; %d failed rows will be retried", len(already_done), int(n_retry))

    todo = [r for r in kept.itertuples() if (r.source, r.model_id) not in already_done]
    if args.limit > 0:
        todo = todo[: args.limit]
        log.info("--limit %d set; processing only first %d", args.limit, len(todo))
    log.info("Models to score: %d", len(todo))
    if not todo:
        log.info("Nothing to do.")
        return 0

    renderer = Renderer(size=PREVIEW_SIZE)
    scorer = CLIPScorer()

    new_rows: list[ScoreRow] = []
    pending_models: list[dict] = []
    pending_views: list[list[np.ndarray]] = []

    def flush():
        if not pending_models:
            return
        try:
            scores = scorer.score_views(pending_views)
        except Exception as e:
            log.error("CLIP batch failed: %s", e)
            for meta in pending_models:
                new_rows.append(
                    ScoreRow(
                        source=meta["source"],
                        model_id=meta["model_id"],
                        std_path=meta["std_path"],
                        score_pos=float("nan"),
                        score_neg=float("nan"),
                        margin=float("nan"),
                        top_pos_prompt="",
                        top_neg_prompt="",
                        preview_path="",
                        error_msg=f"clip_batch_failed: {e}"[:300],
                    )
                )
            pending_models.clear()
            pending_views.clear()
            return
        for meta, s, views in zip(pending_models, scores, pending_views):
            grid = np.concatenate(views, axis=1)
            preview_subdir = args.preview_dir / meta["source"]
            preview_subdir.mkdir(parents=True, exist_ok=True)
            preview_path = preview_subdir / f"{meta['model_id']}.png"
            Image.fromarray(grid).save(preview_path)
            new_rows.append(
                ScoreRow(
                    source=meta["source"],
                    model_id=meta["model_id"],
                    std_path=meta["std_path"],
                    score_pos=s["score_pos"],
                    score_neg=s["score_neg"],
                    margin=s["margin"],
                    top_pos_prompt=s["top_pos_prompt"],
                    top_neg_prompt=s["top_neg_prompt"],
                    preview_path=str(preview_path),
                    error_msg="",
                )
            )
        pending_models.clear()
        pending_views.clear()

    pbar = tqdm(todo, desc="render+score", unit="model")
    save_every = max(args.batch_size * 8, 256)
    save_counter = 0

    for r in pbar:
        try:
            std_path = _resolve_std_path(r.std_path, args.std_dir)
            mesh = _load_mesh_concat(std_path)
            views = renderer.render_views(mesh)
        except Exception as e:
            new_rows.append(
                ScoreRow(
                    source=r.source,
                    model_id=r.model_id,
                    std_path=str(r.std_path),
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
        pending_models.append(
            {
                "source": r.source,
                "model_id": r.model_id,
                "std_path": str(std_path),
            }
        )
        pending_views.append(views)
        if len(pending_models) >= args.batch_size:
            flush()
        save_counter += 1
        if save_counter >= save_every:
            partial = existing_rows + [asdict(x) for x in new_rows]
            pd.DataFrame(partial).to_csv(args.out_scores, index=False)
            save_counter = 0

    flush()
    renderer.close()

    out_df = pd.DataFrame(existing_rows + [asdict(x) for x in new_rows])
    out_df.to_csv(args.out_scores, index=False)
    log.info("Wrote scores: %s (%d rows)", args.out_scores, len(out_df))

    valid = out_df[out_df["error_msg"] == ""]
    if len(valid) > 0:
        log.info("Score summary (margin = pos - neg):")
        log.info(
            "  margin  mean=%.3f  median=%.3f  min=%.3f  max=%.3f",
            valid["margin"].mean(),
            valid["margin"].median(),
            valid["margin"].min(),
            valid["margin"].max(),
        )
        log.info("  score_pos mean=%.3f", valid["score_pos"].mean())

    return 0


if __name__ == "__main__":
    sys.exit(main())
