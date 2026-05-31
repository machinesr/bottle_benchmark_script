"""
Step 7 — Shape classification (single-axis silhouette, fully automatic)
========================================================================

Tags every kept bottle with one of these mutually-exclusive silhouette types:
  - straight   (parallel sides — cylinders, simple boxes)
  - tapered    (narrows uniformly toward top — wine bottles, beer bottles)
  - contoured  (pronounced curves, pinched waist — hourglass, Coke bottle)
  - bulb       (wide round body + dramatically narrow neck — decanters, flasks)
  - other      (irregular silhouette — sculpted novelty, animal shapes)

The taxonomy is defined along ONE visual axis (front-view silhouette), so
each model belongs to exactly one category. Surface detail, cross-section
shape, and cap style do NOT influence the call — only the outline of the
silhouette matters.

Method (unchanged from earlier draft): two-pass CLIP + DINOv2 ensemble.
  Pass 1: CLIP scores image vs multi-prompt text embeddings per category.
  Build DINOv2 centroids from top-K CLIP-confident picks per category.
  Pass 2: DINOv2 scores image vs centroids.
  Combine via softmax-averaged ensemble; apply priority weights; argmax.

Tiebreaker priority weights (Option B):
  bulb 1.05, tapered 1.00, contoured 1.00, straight 1.00, other 0.92.

Confidence:
  margin between top-1 and top-2 weighted scores.

Inputs:
  --manifest_in    metadata/06_quality_control_final.csv
  --previews_dir   data/qc_previews
  --out_csv        metadata/07_classification.csv

Usage:
    python 07_classify_shape.py \
        --manifest_in   metadata/06_quality_control_final.csv \
        --previews_dir  data/qc_previews \
        --out_csv       metadata/07_classification.csv \
        --batch_size    32 \
        [--limit N] [--resume] [--no_dino]
"""

from __future__ import annotations

import argparse
import logging
import sys
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from tqdm import tqdm

import open_clip

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("step7")


CATEGORIES = ["straight", "tapered", "contoured", "bulb", "other"]

PROMPTS: dict[str, list[str]] = {
    "straight": [
        "a bottle with straight parallel sides from top to bottom",
        "a cylinder-shaped bottle with no taper",
        "a bottle whose silhouette is a simple rectangle",
        "a bottle with a uniform width along its full height",
        "a soda can",
        "a tall straight container with vertical walls",
        "a bottle with no narrowing toward the top",
    ],
    "tapered": [
        "a bottle that narrows gradually toward the top",
        "a wine bottle with shoulders that taper into a neck",
        "a beer bottle silhouette, wide at base, narrow at top",
        "a bottle with a smoothly tapering profile",
        "a champagne bottle shape",
        "a bottle wider at the bottom than at the top",
        "a bottle with a sloped shoulder leading to a neck",
    ],
    "contoured": [
        "a bottle with a pinched waist in the middle",
        "an hourglass-shaped bottle",
        "a Coca-Cola bottle silhouette",
        "a bottle that bulges, narrows, and bulges again",
        "a perfume bottle with sweeping curves",
        "a bottle with a contoured non-monotonic profile",
        "a bottle whose width changes back and forth along its height",
    ],
    "bulb": [
        "a bottle with a wide round body and a very thin neck",
        "a glass decanter with a bulbous base",
        "a laboratory flask with a spherical body and tall narrow neck",
        "a round-bottom flask",
        "an Erlenmeyer flask shape",
        "a bottle that looks like a sphere with a thin tube on top",
        "a genie lamp shaped bottle",
    ],
    "other": [
        "a bottle with an unusual or irregular silhouette",
        "an animal-shaped novelty bottle",
        "an abstractly shaped container",
        "a bottle that does not look like a typical bottle",
        "a uniquely sculpted vessel",
    ],
}

PRIORITY_WEIGHTS = {
    "bulb": 1.05,
    "tapered": 1.00,
    "contoured": 1.00,
    "straight": 1.00,
    "other": 0.92,
}


def _split_grid_to_views(preview_path: Path, n_rows: int = 2, n_cols: int = 4) -> list[Image.Image]:
    """Take a 2x4 grid PNG, return the 8 individual view tiles as PIL.Image."""
    img = Image.open(preview_path).convert("RGB")
    w, h = img.size
    tile_w, tile_h = w // n_cols, h // n_rows
    out = []
    for r in range(n_rows):
        for c in range(n_cols):
            box = (c * tile_w, r * tile_h, (c + 1) * tile_w, (r + 1) * tile_h)
            out.append(img.crop(box))
    return out


class CLIPScorer:
    def __init__(self, model_name: str = "ViT-L-14", pretrained: str = "openai"):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        log.info("Loading CLIP %s/%s on %s", model_name, pretrained, self.device)
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(model_name, pretrained=pretrained)
        self.model = self.model.to(self.device).eval()
        self.tokenizer = open_clip.get_tokenizer(model_name)

        self.cat_text_embeds: dict[str, torch.Tensor] = {}
        with torch.no_grad():
            for cat in CATEGORIES:
                tok = self.tokenizer(PROMPTS[cat]).to(self.device)
                feats = self.model.encode_text(tok).float()
                feats = feats / feats.norm(dim=-1, keepdim=True).clamp(min=1e-12)

                self.cat_text_embeds[cat] = feats.mean(dim=0, keepdim=True)
                self.cat_text_embeds[cat] /= self.cat_text_embeds[cat].norm(dim=-1, keepdim=True).clamp(min=1e-12)

    @torch.no_grad()
    def score_views(self, pil_views: list[Image.Image]) -> dict[str, float]:
        """Score a list of view PIL.Images, return {cat: avg cosine sim}."""
        if not pil_views:
            return {c: 0.0 for c in CATEGORIES}
        batch = torch.stack([self.preprocess(im) for im in pil_views]).to(self.device)
        feats = self.model.encode_image(batch).float()
        feats = feats / feats.norm(dim=-1, keepdim=True).clamp(min=1e-12)

        mean_feat = feats.mean(dim=0, keepdim=True)
        mean_feat = mean_feat / mean_feat.norm(dim=-1, keepdim=True).clamp(min=1e-12)
        out: dict[str, float] = {}
        for cat, txt in self.cat_text_embeds.items():
            sim = (mean_feat @ txt.T).item()
            out[cat] = float(sim)
        return out

    @torch.no_grad()
    def encode_views_mean(self, pil_views: list[Image.Image]) -> np.ndarray:
        """Return the mean L2-normalized image embedding (768-dim for ViT-L/14)."""
        if not pil_views:
            return np.zeros(768, dtype=np.float32)
        batch = torch.stack([self.preprocess(im) for im in pil_views]).to(self.device)
        feats = self.model.encode_image(batch).float()
        feats = feats / feats.norm(dim=-1, keepdim=True).clamp(min=1e-12)
        m = feats.mean(dim=0)
        m = m / m.norm().clamp(min=1e-12)
        return m.cpu().numpy().astype(np.float32)


class DinoScorer:
    """
    DINOv2 ViT-B/14 embeddings. Used to score against per-category exemplar
    centroids. The centroids are derived from the dataset itself: we take
    the top-K CLIP-most-confident models per category as exemplars and mean
    their DINOv2 embeddings.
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
    def encode_views_mean(self, pil_views: list[Image.Image]) -> np.ndarray:
        """Mean L2-normalized DINOv2 embedding across views (768-dim)."""
        if not pil_views:
            return np.zeros(768, dtype=np.float32)
        batch = torch.stack([self.tfm(im.convert("RGB")) for im in pil_views]).to(self.device)
        feats = self.model(batch).float()
        feats = feats / feats.norm(dim=-1, keepdim=True).clamp(min=1e-12)
        m = feats.mean(dim=0)
        m = m / m.norm().clamp(min=1e-12)
        return m.cpu().numpy().astype(np.float32)


def _normalize_softmax(scores: dict[str, float], temperature: float = 30.0) -> dict[str, float]:
    """Convert raw cosine sims into a comparable distribution via softmax.
    Cosines are clipped to [-1,1]; multiply by `temperature` before exp."""
    keys = list(scores.keys())
    vals = np.array([scores[k] for k in keys], dtype=np.float64)
    vals = np.clip(vals, -1.0, 1.0) * temperature
    vals -= vals.max()
    e = np.exp(vals)
    p = e / e.sum()
    return {k: float(p[i]) for i, k in enumerate(keys)}


def _ensemble(
    clip_scores: dict[str, float], dino_scores: dict[str, float] | None, weights: dict[str, float]
) -> tuple[str, float, dict[str, float]]:
    """Combine encoder scores with priority weights. Returns (top_cat, margin, all_scores)."""
    p_clip = _normalize_softmax(clip_scores, temperature=30.0)
    if dino_scores is not None:
        p_dino = _normalize_softmax(dino_scores, temperature=30.0)
        combined = {c: 0.5 * p_clip[c] + 0.5 * p_dino[c] for c in CATEGORIES}
    else:
        combined = p_clip

    weighted = {c: combined[c] * weights[c] for c in CATEGORIES}
    sorted_cats = sorted(weighted.items(), key=lambda kv: -kv[1])
    top_cat = sorted_cats[0][0]
    margin = sorted_cats[0][1] - sorted_cats[1][1]
    return top_cat, float(margin), combined


@dataclass
class ClassRow:
    source: str
    model_id: str
    class_shape: str
    class_confidence: float
    score_straight: float
    score_tapered: float
    score_contoured: float
    score_bulb: float
    score_other: float
    error_msg: str


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest_in", required=True, type=Path)
    ap.add_argument(
        "--previews_dir", required=True, type=Path, help="data/qc_previews (the 2x4-grid PNGs from Step 6a)"
    )
    ap.add_argument("--out_csv", required=True, type=Path)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--resume", action="store_true", help="reuse cached embeddings (CLIP + DINOv2) from --cache_dir")
    ap.add_argument(
        "--cache_dir", type=Path, default=Path("data/step7_cache"), help="where per-model encoder embeddings are cached"
    )
    ap.add_argument("--no_dino", action="store_true", help="skip DINOv2 (CLIP-only mode, faster but less accurate)")
    ap.add_argument(
        "--exemplars_per_cat",
        type=int,
        default=30,
        help="top-K CLIP-confident picks per category to use as DINOv2 exemplars",
    )
    args = ap.parse_args()

    manif = pd.read_csv(args.manifest_in)
    kept = manif[manif["status"] == "kept"].copy().reset_index(drop=True)
    log.info("Kept rows: %d", len(kept))
    if args.limit > 0:
        kept = kept.head(args.limit)

    args.cache_dir.mkdir(parents=True, exist_ok=True)
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)

    log.info("Loading encoders...")
    clip_scorer = CLIPScorer()
    dino_scorer = None if args.no_dino else DinoScorer()

    rows: list[dict] = []
    n_missing = 0
    for r in kept.itertuples(index=False):
        preview = args.previews_dir / r.source / f"{r.model_id}.png"
        if not preview.is_file():
            n_missing += 1
            continue
        rows.append({"source": r.source, "model_id": r.model_id, "preview": preview})
    if n_missing:
        log.warning("Missing preview PNGs for %d rows (skipped)", n_missing)
    log.info("Models to encode: %d", len(rows))

    clip_embs = np.zeros((len(rows), 768), dtype=np.float32)
    dino_embs = np.zeros((len(rows), 768), dtype=np.float32) if dino_scorer else None
    valid_mask = np.zeros(len(rows), dtype=bool)

    for i, row in enumerate(tqdm(rows, desc="encode", unit="model")):
        cache_clip = args.cache_dir / "clip" / row["source"] / f"{row['model_id']}.npy"
        cache_dino = (args.cache_dir / "dino" / row["source"] / f"{row['model_id']}.npy") if dino_scorer else None
        try:
            if args.resume and cache_clip.is_file():
                clip_embs[i] = np.load(cache_clip)
            else:
                views = _split_grid_to_views(row["preview"], 2, 4)
                clip_embs[i] = clip_scorer.encode_views_mean(views)
                cache_clip.parent.mkdir(parents=True, exist_ok=True)
                np.save(cache_clip, clip_embs[i])

            if dino_scorer is not None:
                if args.resume and cache_dino.is_file():
                    dino_embs[i] = np.load(cache_dino)
                else:
                    views = _split_grid_to_views(row["preview"], 2, 4)
                    dino_embs[i] = dino_scorer.encode_views_mean(views)
                    cache_dino.parent.mkdir(parents=True, exist_ok=True)
                    np.save(cache_dino, dino_embs[i])
            valid_mask[i] = True
        except Exception as e:
            log.warning("encode failed [%s/%s]: %s", row["source"], row["model_id"], e)

    log.info("Valid embeddings: %d / %d", int(valid_mask.sum()), len(rows))

    cat_text = torch.cat([clip_scorer.cat_text_embeds[c] for c in CATEGORIES], dim=0)
    cat_text = cat_text.cpu().numpy().astype(np.float32)

    clip_sims = clip_embs @ cat_text.T
    log.info("Pass 1 CLIP scoring done.")

    dino_sims = None
    if dino_scorer is not None and int(valid_mask.sum()) > args.exemplars_per_cat * 5:
        cat_centroids = np.zeros((len(CATEGORIES), 768), dtype=np.float32)
        for ci, cat in enumerate(CATEGORIES):
            this_sim = clip_sims[:, ci]
            others = clip_sims.copy()
            others[:, ci] = -np.inf
            other_max = others.max(axis=1)
            margins = this_sim - other_max

            margins[~valid_mask] = -np.inf
            top_idx = np.argsort(-margins)[: args.exemplars_per_cat]
            top_dino = dino_embs[top_idx]
            centroid = top_dino.mean(axis=0)
            centroid = centroid / max(np.linalg.norm(centroid), 1e-12)
            cat_centroids[ci] = centroid
            log.info(
                "  '%s' centroid built from top-%d CLIP picks (best margin=%.3f)",
                cat,
                args.exemplars_per_cat,
                float(margins[top_idx[0]]),
            )

        dino_sims = dino_embs @ cat_centroids.T
        log.info("Pass 2 DINOv2 scoring done.")
    elif dino_scorer is not None:
        log.warning(
            "Not enough valid embeddings for DINOv2 exemplars (need %d, have %d). Falling back to CLIP-only.",
            args.exemplars_per_cat * 5,
            int(valid_mask.sum()),
        )

    new_rows: list[dict] = []
    for i, row in enumerate(rows):
        rec = ClassRow(
            source=row["source"],
            model_id=row["model_id"],
            class_shape="",
            class_confidence=0.0,
            score_straight=0.0,
            score_tapered=0.0,
            score_contoured=0.0,
            score_bulb=0.0,
            score_other=0.0,
            error_msg="",
        )
        if not valid_mask[i]:
            rec.error_msg = "encode_failed"
            new_rows.append(asdict(rec))
            continue

        clip_scores = {c: float(clip_sims[i, ci]) for ci, c in enumerate(CATEGORIES)}
        dino_scores = None
        if dino_sims is not None:
            dino_scores = {c: float(dino_sims[i, ci]) for ci, c in enumerate(CATEGORIES)}

        top_cat, margin, combined = _ensemble(clip_scores, dino_scores, PRIORITY_WEIGHTS)
        rec.class_shape = top_cat
        rec.class_confidence = float(margin)
        rec.score_straight = float(combined["straight"])
        rec.score_tapered = float(combined["tapered"])
        rec.score_contoured = float(combined["contoured"])
        rec.score_bulb = float(combined["bulb"])
        rec.score_other = float(combined["other"])
        new_rows.append(asdict(rec))

    df = pd.DataFrame(new_rows)
    df.to_csv(args.out_csv, index=False)

    valid = df[df["error_msg"].fillna("") == ""]
    log.info("Classified: %d (errors: %d)", len(valid), int((df["error_msg"].fillna("") != "").sum()))
    if len(valid):
        log.info("\nClass distribution:")
        log.info("\n%s", valid["class_shape"].value_counts().to_string())
        log.info("\nClass × source breakdown:")
        log.info(
            "\n%s",
            valid.merge(manif[["source", "model_id"]], on=["source", "model_id"])
            .groupby(["source", "class_shape"])
            .size()
            .unstack(fill_value=0)
            .to_string(),
        )
        log.info("\nConfidence (margin) distribution:")
        c = valid["class_confidence"]
        log.info(
            "  min=%.4f p10=%.4f median=%.4f p90=%.4f max=%.4f",
            c.min(),
            c.quantile(0.10),
            c.median(),
            c.quantile(0.90),
            c.max(),
        )
        log.info(
            "Models with confidence < 0.05 (very ambiguous): %d  (%.1f%%)",
            int((c < 0.05).sum()),
            100 * (c < 0.05).mean(),
        )
        log.info(
            "Models with confidence < 0.02 (extremely ambiguous): %d  (%.1f%%)",
            int((c < 0.02).sum()),
            100 * (c < 0.02).mean(),
        )
    log.info("Wrote: %s", args.out_csv)
    return 0


if __name__ == "__main__":
    sys.exit(main())
