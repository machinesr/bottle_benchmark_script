"""
Run inference with the fine-tuned OpenLRM checkpoint on the bottle test set.

For each test object (447 total) we:
  1. Pick 4 input views via seed=42 from the 32 available rendered views.
  2. Run OpenLRM forward to produce a triplane density field.
  3. Probe the field at 384^3 -> marching cubes -> mesh.
  4. Save mesh to data/eval/openlrm/{source}/{model_id}__v{view_idx}.obj.

Mesh extraction is done exactly like OpenLRM's own infer_mesh:
    grid_out = synthesizer.forward_grid(planes, grid_size=384)
    sigma = grid_out['sigma'].squeeze(0).squeeze(-1).cpu().numpy()
    vtx, faces = mcubes.marching_cubes(sigma, mesh_thres=3.0)
    vtx = vtx / (mesh_size - 1) * 2 - 1   

Loading the fine-tuned checkpoint:
We build the model architecturally via ModelLRM(...) with config matching the
training yaml, then load weights from the accelerate checkpoint dir via
safetensors. This avoids round-tripping through HF wrap_model_hub.

Run from project root:
    python scripts/04_evaluation/01_infer_openlrm.py \\
        --checkpoint models/OpenLRM/exps/checkpoints/lrm-bottle/small-ft/<step>/ \\
        --test_splits metadata/openlrm/test_uids.json \\
        --classification metadata/07_classification.csv \\
        --renders_root data/lrm_openlrm \\
        --output_root data/eval/openlrm \\
        --n_views 4 \\
        --seed 42 \\
        --grid_size 384 \\
        --mesh_thres 3.0
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import torch
import trimesh
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[3]
OPENLRM_DIR = PROJECT_ROOT / "models" / "OpenLRM"
sys.path.insert(0, str(OPENLRM_DIR))

import mcubes


from accelerate import PartialState

_ = PartialState()


from openlrm.models import model_dict
from openlrm.datasets.cam_utils import (
    build_camera_principle,
    create_intrinsics,
)


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger(__name__)


MODEL_KWARGS_SMALL = dict(
    camera_embed_dim=1024,
    rendering_samples_per_ray=96,
    transformer_dim=512,
    transformer_layers=12,
    transformer_heads=8,
    triplane_low_res=32,
    triplane_high_res=64,
    triplane_dim=32,
    encoder_type="dinov2",
    encoder_model_name="dinov2_vits14_reg",
    encoder_feat_dim=384,
    encoder_freeze=False,
)

SOURCE_IMAGE_RES = 224
SOURCE_CAM_DIST = 2.0


def build_model(checkpoint_dir: Path, device: torch.device) -> torch.nn.Module:
    """
    Build OpenLRM-small architecture and load fine-tuned weights from
    an accelerate-saved checkpoint directory.

    Accelerate saves checkpoints with either:
      - model.safetensors at the top level
      - or pytorch_model.bin
      - or sharded model.safetensors.index.json + model-00001-of-N.safetensors

    We try them in that order.
    """
    log.info("Building OpenLRM-small architecture...")
    cls = model_dict["lrm"]
    model = cls(**MODEL_KWARGS_SMALL)
    model = model.to(device)

    candidates = [
        checkpoint_dir / "model.safetensors",
        checkpoint_dir / "pytorch_model.bin",
        checkpoint_dir / "model.pth",
    ]
    weights_path = next((p for p in candidates if p.is_file()), None)
    if weights_path is None:
        raise FileNotFoundError(
            f"No weights found in {checkpoint_dir}. "
            f"Looked for: {[p.name for p in candidates]}. "
            f"Contents: {list(checkpoint_dir.iterdir())}"
        )

    log.info(f"Loading weights from {weights_path}")
    if weights_path.suffix == ".safetensors":
        from safetensors.torch import load_model

        missing, unexpected = load_model(model, str(weights_path), strict=False)
        if missing:
            log.warning(f"  Missing keys: {len(missing)} (first 3: {missing[:3]})")
        if unexpected:
            log.warning(f"  Unexpected keys: {len(unexpected)} (first 3: {unexpected[:3]})")
    else:
        sd = torch.load(weights_path, map_location=device)
        if "model" in sd:
            sd = sd["model"]
        missing, unexpected = model.load_state_dict(sd, strict=False)
        if missing:
            log.warning(f"  Missing keys: {len(missing)}")
        if unexpected:
            log.warning(f"  Unexpected keys: {len(unexpected)}")

    model.eval()
    return model


def load_test_uids(test_splits_json: Path) -> list[str]:
    """Returns list like ['objaverse/abc123', 'sketchfab/def456', ...]."""
    with open(test_splits_json) as f:
        return json.load(f)


def default_source_camera(device: torch.device, batch_size: int = 1) -> torch.Tensor:
    """
    Canonical source camera used by OpenLRM at inference: looks down -Z axis
    at distance SOURCE_CAM_DIST. Matches LRMInferrer._default_source_camera.
    """
    extrinsics = torch.tensor(
        [
            [
                [1, 0, 0, 0],
                [0, 0, -1, -SOURCE_CAM_DIST],
                [0, 1, 0, 0],
            ]
        ],
        dtype=torch.float32,
        device=device,
    )
    intrinsics = create_intrinsics(f=0.75, c=0.5, device=device).unsqueeze(0)
    cam = build_camera_principle(extrinsics, intrinsics)
    return cam.repeat(batch_size, 1)


def load_input_image(png_path: Path, source_size: int, device: torch.device) -> torch.Tensor:
    """
    Load a rendered PNG, prep exactly like LRMInferrer.infer_single:
      - to torch, [1, C, H, W], 0-1
      - if RGBA, composite onto white
      - bicubic resize to source_size
    """
    arr = np.array(Image.open(png_path))
    img = torch.from_numpy(arr).to(device).permute(2, 0, 1).unsqueeze(0).float() / 255.0
    if img.shape[1] == 4:
        img = img[:, :3] * img[:, 3:] + (1 - img[:, 3:])
    elif img.shape[1] == 3:
        pass
    img = torch.nn.functional.interpolate(img, size=(source_size, source_size), mode="bicubic", align_corners=True)
    return torch.clamp(img, 0, 1)


def extract_mesh_from_planes(
    model: torch.nn.Module,
    planes: torch.Tensor,
    grid_size: int,
    mesh_thres: float,
) -> trimesh.Trimesh:
    """
    Replicate OpenLRM's infer_mesh exactly.

    Returns a trimesh.Trimesh in [-1, 1]^3 cube frame. NO vertex colours
    (we skip the forward_points colour pass — eval doesn't need colour).
    """
    with torch.no_grad():
        grid_out = model.synthesizer.forward_grid(planes=planes, grid_size=grid_size)
    sigma = grid_out["sigma"].squeeze(0).squeeze(-1).cpu().numpy()
    verts, faces = mcubes.marching_cubes(sigma, mesh_thres)

    verts = verts / (grid_size - 1) * 2.0 - 1.0
    return trimesh.Trimesh(vertices=verts.astype(np.float32), faces=faces, process=True)


def sample_view_indices(n_total: int, n_pick: int, seed: int) -> list[int]:
    """
    Deterministic per-object view selection. Same seed across runs = same views.
    """
    rng = np.random.default_rng(seed)
    return sorted(rng.choice(n_total, size=n_pick, replace=False).tolist())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--checkpoint",
        required=True,
        type=Path,
        help="Accelerate-saved checkpoint dir, e.g. models/OpenLRM/exps/checkpoints/lrm-bottle/small-ft/20500/",
    )
    ap.add_argument("--test_splits", default=Path("metadata/openlrm/test_uids.json"), type=Path)
    ap.add_argument("--renders_root", default=Path("data/lrm_openlrm"), type=Path)
    ap.add_argument("--output_root", default=Path("data/eval/openlrm"), type=Path)
    ap.add_argument("--n_views", type=int, default=4, help="Number of input views to evaluate per test object.")
    ap.add_argument(
        "--n_total_views", type=int, default=32, help="Total views rendered per object (32 in our pipeline)."
    )
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--grid_size", type=int, default=384, help="Marching cubes grid resolution.")
    ap.add_argument(
        "--mesh_thres", type=float, default=3.0, help="Density threshold for marching cubes. OpenLRM default is 3.0."
    )
    ap.add_argument("--limit", type=int, default=None, help="Optional: only process first N test objects (for debug).")
    ap.add_argument("--source_cam_dist", type=float, default=SOURCE_CAM_DIST)
    ap.add_argument("--device", default="cuda")
    ap.add_argument(
        "--skip_existing", action="store_true", default=True, help="Skip per-object outputs that already exist."
    )
    args = ap.parse_args()

    device = torch.device(args.device)
    args.output_root.mkdir(parents=True, exist_ok=True)

    model = build_model(args.checkpoint, device=device)
    log.info("Model loaded.")

    test_uids = load_test_uids(args.test_splits)
    if args.limit is not None:
        test_uids = test_uids[: args.limit]
    log.info(
        f"Evaluating {len(test_uids)} test objects, "
        f"{args.n_views} views each "
        f"-> {len(test_uids) * args.n_views} inferences total"
    )

    object_view_indices: dict[str, list[int]] = {}
    for i, uid in enumerate(test_uids):
        if args.n_views == 1:
            object_view_indices[uid] = [0]
        else:
            per_obj_seed = args.seed + i
            object_view_indices[uid] = sample_view_indices(args.n_total_views, args.n_views, seed=per_obj_seed)

    source_cam = default_source_camera(device, batch_size=1)

    n_ok = 0
    n_skipped = 0
    n_failed = 0
    t_start = time.time()

    for obj_idx, uid in enumerate(test_uids):
        source, model_id = uid.split("/", 1)
        obj_dir = args.renders_root / source / model_id
        out_dir = args.output_root / source
        out_dir.mkdir(parents=True, exist_ok=True)

        view_ids = object_view_indices[uid]

        for view_id in view_ids:
            out_path = out_dir / f"{model_id}__v{view_id:03d}.obj"

            if args.skip_existing and out_path.is_file():
                n_skipped += 1
                continue

            png_path = obj_dir / "rgba" / f"{view_id:03d}.png"
            if not png_path.is_file():
                log.warning(f"  missing input: {png_path}")
                n_failed += 1
                continue

            try:
                img = load_input_image(png_path, SOURCE_IMAGE_RES, device)
                with torch.no_grad():
                    planes = model.forward_planes(img, source_cam)
                mesh = extract_mesh_from_planes(
                    model=model,
                    planes=planes,
                    grid_size=args.grid_size,
                    mesh_thres=args.mesh_thres,
                )

                if len(mesh.faces) == 0:
                    log.warning(f"  empty mesh: {uid} v{view_id}")
                    n_failed += 1
                    continue

                mesh.export(str(out_path))
                n_ok += 1

            except Exception as e:
                log.exception(f"  failed: {uid} v{view_id}: {e}")
                n_failed += 1

        if (obj_idx + 1) % 10 == 0 or obj_idx == len(test_uids) - 1:
            elapsed = time.time() - t_start
            rate = (obj_idx + 1) / max(elapsed, 1e-6)
            eta = (len(test_uids) - obj_idx - 1) / rate
            log.info(
                f"  [{obj_idx + 1}/{len(test_uids)}] "
                f"ok={n_ok} skip={n_skipped} fail={n_failed} "
                f"rate={rate:.2f} obj/s "
                f"eta={eta / 60:.1f} min"
            )

    log.info(f"Done. ok={n_ok} skipped={n_skipped} failed={n_failed} total_time={time.time() - t_start:.1f}s")

    manifest = {
        "seed": args.seed,
        "n_views_per_object": args.n_views,
        "grid_size": args.grid_size,
        "mesh_thres": args.mesh_thres,
        "object_views": object_view_indices,
    }
    with open(args.output_root / "infer_manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)
    log.info(f"Wrote manifest to {args.output_root / 'infer_manifest.json'}")


if __name__ == "__main__":
    main()
