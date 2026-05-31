"""
Run inference with the fine-tuned PixelNeRF checkpoint on the bottle test set.

For each test object we:
  1. Load view 0 (image + pose + intrinsics) from data/srn_bottle/.../bottle_test/{mid}/
  2. Call net.encode(...) to set the encoder + input pose
  3. Sample density sigma on a 256^3 grid in [-bound, bound]^3 world space
  4. Marching cubes -> mesh, pymeshfix -> watertight
  5. Save to data/eval/pixelnerf/{source}/{model_id}__v000.obj

The 256^3 grid is queried in chunks (default 32k points per forward) to keep
under 12GB VRAM. Sigma is averaged across two opposing dummy viewdirs to be
safe against the (weak) viewdir->density coupling in pixel-nerf's joint MLP.

Per project convention this script:
  - Skips outputs that already exist (resumable)
  - Has --limit and --trial for short runs
  - Uses seed=42 for any stochastic choice (none in this script)
  - Logs via stdlib logging
  - Writes a JSON manifest of params used

Run from project root:
    python scripts/04_evaluation/PixelNeRF/01_infer_pixelnerf.py \\
        --checkpoint models/PixelNeRF/checkpoints/srn_bottle/pixel_nerf_latest \\
        --conf models/PixelNeRF/conf/exp/srn_bottle.conf \\
        --srn_test_root data/srn_bottle/srn_bottle/bottle_test \\
        --test_uids metadata/openlrm/test_uids.json \\
        --splits_csv metadata/08_splits.csv \\
        --output_root data/eval/pixelnerf \\
        --grid_size 256 \\
        --density_thres 10.0
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import trimesh
from PIL import Image


try:
    import pymeshfix

    HAVE_PYMESHFIX = True
except ImportError:
    HAVE_PYMESHFIX = False

import mcubes
from pyhocon import ConfigFactory


PROJECT_ROOT = Path(__file__).resolve().parents[3]
PIXELNERF_DIR = PROJECT_ROOT / "models" / "PixelNeRF"
sys.path.insert(0, str(PIXELNERF_DIR / "src"))

from model import make_model


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger(__name__)


INPUT_RES = 128
INPUT_RES_RAW = 512


@dataclass
class InferConfig:
    grid_size: int
    bound: float
    density_thres: float
    chunk_size: int
    input_res: int
    average_viewdirs: bool
    seed: int


def load_image_for_encoding(png_path: Path, target_res: int, device: torch.device) -> torch.Tensor:
    """
    Mirror SRNDataset.__getitem__: load PNG, normalize via `get_image_to_tensor_balanced`,
    resize to target_res with area interpolation.

    Returns (1, 3, H, W) on device. Already in the [-1, 1] range balanced format used by
    pixel-nerf's encoder.
    """
    img = np.array(Image.open(png_path).convert("RGB"))

    t = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
    t = (t - 0.5) / 0.5
    t = t.unsqueeze(0)

    if t.shape[-1] != target_res:
        t = torch.nn.functional.interpolate(t, size=(target_res, target_res), mode="area")

    return t.to(device)


def load_pose(pose_path: Path) -> torch.Tensor:
    """Load 4x4 pose. Apply the SRNDataset coord transform diag(1,-1,-1,1)."""
    pose = torch.from_numpy(np.loadtxt(pose_path, dtype=np.float32).reshape(4, 4))
    coord_trans = torch.diag(torch.tensor([1, -1, -1, 1], dtype=torch.float32))
    return pose @ coord_trans


def load_intrinsics(intrin_path: Path, raw_res: int, target_res: int):
    """
    Returns (focal, cx, cy) rescaled from raw_res -> target_res.
    """
    with open(intrin_path) as f:
        lines = f.readlines()
    focal, cx, cy, _ = map(float, lines[0].split())
    height, width = map(int, lines[-1].split())
    assert width == raw_res, f"intrinsics width={width}, expected {raw_res}"
    scale = target_res / raw_res
    return focal * scale, cx * scale, cy * scale


def build_grid_xyz(grid_size: int, bound: float, device: torch.device) -> torch.Tensor:
    """
    Build a regular xyz grid in [-bound, bound]^3.
    Returns (grid_size^3, 3) tensor on device.
    """
    s = torch.linspace(-bound, bound, grid_size, device=device)

    gx, gy, gz = torch.meshgrid(s, s, s, indexing="ij")
    xyz = torch.stack([gx, gy, gz], dim=-1).reshape(-1, 3)
    return xyz


def query_density_grid(
    net,
    grid_size: int,
    bound: float,
    chunk_size: int,
    average_viewdirs: bool,
    device: torch.device,
) -> np.ndarray:
    """
    Returns sigma as a (grid_size, grid_size, grid_size) numpy float32 array.

    Important: caller must have called net.encode(...) first.

    PixelNeRF's MLP takes viewdirs as input (concatenated). For density extraction
    we want a viewdir-invariant sigma. In practice the network doesn't learn a
    strong viewdir->density coupling because each xyz only sees one viewdir during
    training, but to hedge we can average sigma across two opposing dummy viewdirs.
    """
    xyz_full = build_grid_xyz(grid_size, bound, device)
    N3 = xyz_full.shape[0]

    if average_viewdirs:
        viewdir_set = [
            torch.tensor([0.0, 0.0, 1.0], device=device),
            torch.tensor([0.0, 0.0, -1.0], device=device),
        ]
    else:
        viewdir_set = [torch.tensor([0.0, 0.0, 1.0], device=device)]

    sigma_total = torch.zeros(N3, device=device)

    for vd in viewdir_set:
        for start in range(0, N3, chunk_size):
            end = min(start + chunk_size, N3)
            xyz_chunk = xyz_full[start:end]
            B = xyz_chunk.shape[0]

            xyz_in = xyz_chunk.unsqueeze(0)
            vd_in = vd.unsqueeze(0).unsqueeze(0).expand(1, B, 3).contiguous()

            with torch.no_grad():
                out = net(xyz_in, coarse=False, viewdirs=vd_in, far=False)

            sigma_chunk = out[0, :, 3]
            sigma_total[start:end] += sigma_chunk

    sigma_avg = (sigma_total / len(viewdir_set)).cpu().numpy().astype(np.float32)
    return sigma_avg.reshape(grid_size, grid_size, grid_size)


def voxel_to_world(verts: np.ndarray, grid_size: int, bound: float) -> np.ndarray:
    """
    Marching cubes returns vertices in voxel-index space [0, grid_size-1].
    Map them to world coordinates in [-bound, bound].
    """
    return verts / (grid_size - 1) * (2.0 * bound) - bound


def repair_mesh(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """Optional pymeshfix pass for watertightness + manifold cleanup."""
    if not HAVE_PYMESHFIX:
        return mesh
    if len(mesh.vertices) == 0 or len(mesh.faces) == 0:
        return mesh
    fix = pymeshfix.MeshFix(mesh.vertices, mesh.faces)
    fix.repair(verbose=False, joincomp=True, remove_smallest_components=True)
    return trimesh.Trimesh(vertices=fix.v, faces=fix.f, process=True)


def load_net_from_checkpoint(
    conf_path: Path,
    ckpt_path: Path,
    device: torch.device,
):
    """Build the PixelNeRFNet, load weights, return in eval mode."""
    conf = ConfigFactory.parse_file(str(conf_path))
    net = make_model(conf["model"]).to(device=device)

    log.info(f"Loading weights from {ckpt_path}")
    sd = torch.load(str(ckpt_path), map_location=device)
    net.load_state_dict(sd, strict=True)
    net.eval()
    return net


def build_source_map(splits_csv: Path) -> dict[str, str]:
    """
    Map model_id -> source from the splits CSV.
    """
    df = pd.read_csv(splits_csv)
    needed = {"source", "model_id"}
    if not needed.issubset(df.columns):
        raise SystemExit(f"splits CSV must have columns {needed}, got {set(df.columns)}")
    return dict(zip(df["model_id"], df["source"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True, type=Path)
    ap.add_argument("--conf", required=True, type=Path, help="HOCON conf used to build the model architecture")
    ap.add_argument("--srn_test_root", required=True, type=Path, help="data/srn_bottle/srn_bottle/bottle_test")
    ap.add_argument(
        "--test_uids", required=True, type=Path, help="JSON list of 'source/model_id' UIDs (same as OpenLRM eval)"
    )
    ap.add_argument(
        "--splits_csv", required=True, type=Path, help="metadata/08_splits.csv — used for model_id -> source mapping"
    )
    ap.add_argument("--output_root", required=True, type=Path)
    ap.add_argument("--grid_size", type=int, default=256)
    ap.add_argument("--bound", type=float, default=0.6, help="World-space half-extent of the marching cubes grid.")
    ap.add_argument(
        "--density_thres",
        type=float,
        default=10.0,
        help="Sigma threshold for marching cubes. Tune if meshes are over/under.",
    )
    ap.add_argument("--chunk_size", type=int, default=32768, help="Number of grid points per network forward pass.")
    ap.add_argument(
        "--input_view", type=int, default=0, help="Which rendered view (000-031) to use as input. 0 = canonical front."
    )
    ap.add_argument(
        "--average_viewdirs",
        action="store_true",
        default=False,
        help="Average sigma across two opposing viewdirs (safer; 2x slower).",
    )
    ap.add_argument(
        "--no_pymeshfix",
        action="store_true",
        default=False,
        help="Skip pymeshfix repair (faster, may leave non-manifold meshes).",
    )
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument(
        "--trial", action="store_true", default=False, help="Equivalent to --limit 5; for quick smoke testing."
    )
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    if args.trial:
        args.limit = 5

    device = torch.device(args.device)
    args.output_root.mkdir(parents=True, exist_ok=True)

    net = load_net_from_checkpoint(args.conf, args.checkpoint, device=device)
    log.info("Model ready.")

    if not HAVE_PYMESHFIX and not args.no_pymeshfix:
        log.warning(
            "pymeshfix not installed — meshes won't be repaired. "
            "Install it or pass --no_pymeshfix to silence this warning."
        )

    with open(args.test_uids) as f:
        test_uids = json.load(f)
    log.info(f"Loaded {len(test_uids)} test UIDs from {args.test_uids}")

    source_map = build_source_map(args.splits_csv)
    log.info(f"Loaded {len(source_map)} model_id -> source mappings from splits")

    n_consistent = 0
    n_mismatch = 0
    for uid in test_uids:
        src, mid = uid.split("/", 1)
        if source_map.get(mid) == src:
            n_consistent += 1
        else:
            n_mismatch += 1
    log.info(f"UID consistency: {n_consistent} consistent, {n_mismatch} mismatched")

    if args.limit is not None:
        test_uids = test_uids[: args.limit]
        log.info(f"Limiting to {len(test_uids)} UIDs")

    cfg = InferConfig(
        grid_size=args.grid_size,
        bound=args.bound,
        density_thres=args.density_thres,
        chunk_size=args.chunk_size,
        input_res=INPUT_RES,
        average_viewdirs=args.average_viewdirs,
        seed=42,
    )

    n_ok = 0
    n_skip = 0
    n_fail = 0
    n_empty = 0
    t_start = time.time()

    for i, uid in enumerate(test_uids):
        source, model_id = uid.split("/", 1)
        obj_dir = args.srn_test_root / model_id
        out_dir = args.output_root / source
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"{model_id}__v{args.input_view:03d}.obj"

        if out_path.is_file():
            n_skip += 1
            continue

        if not obj_dir.is_dir():
            log.warning(f"  missing obj dir: {obj_dir}")
            n_fail += 1
            continue

        png_path = obj_dir / "rgb" / f"{args.input_view:06d}.png"
        pose_path = obj_dir / "pose" / f"{args.input_view:06d}.txt"
        intrin_path = obj_dir / "intrinsics.txt"

        if not (png_path.is_file() and pose_path.is_file() and intrin_path.is_file()):
            log.warning(f"  missing input files for {uid}")
            n_fail += 1
            continue

        try:
            t0 = time.time()

            img = load_image_for_encoding(png_path, INPUT_RES, device)
            pose = load_pose(pose_path).to(device).unsqueeze(0)
            focal, cx, cy = load_intrinsics(intrin_path, INPUT_RES_RAW, INPUT_RES)

            focal_t = torch.tensor(focal, dtype=torch.float32, device=device).unsqueeze(0)
            c_t = torch.tensor([cx, cy], dtype=torch.float32, device=device).unsqueeze(0)

            with torch.no_grad():
                net.encode(img, pose, focal_t, c=c_t)

            sigma = query_density_grid(
                net,
                grid_size=args.grid_size,
                bound=args.bound,
                chunk_size=args.chunk_size,
                average_viewdirs=args.average_viewdirs,
                device=device,
            )

            verts, faces = mcubes.marching_cubes(sigma, args.density_thres)
            if len(verts) == 0 or len(faces) == 0:
                log.warning(f"  empty mesh: {uid}  (sigma max={sigma.max():.2f}, try lower --density_thres)")
                n_empty += 1
                continue

            verts = voxel_to_world(verts, args.grid_size, args.bound)
            mesh = trimesh.Trimesh(vertices=verts.astype(np.float32), faces=faces, process=True)

            if not args.no_pymeshfix:
                mesh = repair_mesh(mesh)

            if len(mesh.faces) == 0:
                log.warning(f"  empty after repair: {uid}")
                n_empty += 1
                continue

            mesh.export(str(out_path))
            n_ok += 1

            if (i + 1) % 10 == 0 or i == len(test_uids) - 1:
                elapsed = time.time() - t_start
                rate = (i + 1) / max(elapsed, 1e-6)
                eta = (len(test_uids) - i - 1) / rate
                log.info(
                    f"  [{i + 1}/{len(test_uids)}] "
                    f"ok={n_ok} skip={n_skip} empty={n_empty} fail={n_fail} "
                    f"rate={rate:.2f} obj/s eta={eta / 60:.1f} min  "
                    f"(last took {time.time() - t0:.1f}s)"
                )

        except Exception as e:
            log.exception(f"  failed: {uid}: {e}")
            n_fail += 1

    log.info(
        f"Done. ok={n_ok} skipped={n_skip} empty={n_empty} failed={n_fail} total_time={time.time() - t_start:.1f}s"
    )

    manifest = {
        "checkpoint": str(args.checkpoint),
        "conf": str(args.conf),
        "input_view": args.input_view,
        "config": asdict(cfg),
        "pymeshfix": (not args.no_pymeshfix) and HAVE_PYMESHFIX,
        "counts": {"ok": n_ok, "skipped": n_skip, "empty": n_empty, "failed": n_fail, "total": len(test_uids)},
    }
    manifest_path = args.output_root / "infer_manifest.json"
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
    log.info(f"Wrote manifest to {manifest_path}")


if __name__ == "__main__":
    main()
