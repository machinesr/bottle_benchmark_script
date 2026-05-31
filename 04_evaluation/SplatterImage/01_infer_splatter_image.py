"""
Run Splatter Image inference on the bottle test split and extract meshes
via TSDF fusion of rendered depth maps.

This script piggybacks on Splatter Image's own SRNDataset + DataLoader to
guarantee that camera matrices, relative-pose normalization, and quaternion
conversion are all done identically to how the model was trained. We add
only two new things:

  1. A depth-returning rasterizer wrapper (the upstream render_predicted
     throws away the depth channel that the patched rasterizer produces).
  2. Open3D TSDF fusion of the rendered depth maps + an un-rotation step
     to land the mesh in world frame.

Output layout matches OpenLRM's so scripts/04_evaluation/02_run_metrics.py
runs against it unchanged:

    {pred_root}/{source}/{model_id}__v000.obj

Per object:
  1. Load batch from DataLoader (gives correct relative-frame cameras for
     all 32 views and the quat for view 0).
  2. Forward pass on view 0 -> dict of Gaussians (in canonical/view-0 frame).
  3. Render depth + alpha at all 32 relative-frame cameras.
  4. TSDF-fuse depth maps to a mesh.
  5. Load the *absolute* view-0 c2w from disk and apply it to mesh vertices
     so the mesh sits in world frame, matching the GT GLB.

Run from project root:
    python scripts/04_evaluation/SplatterImage/01_infer_splatter_image.py \
        --run_dir models/SplatterImage/experiments_out/2026-05-13/07-34-52 \
        --splatter_repo models/SplatterImage \
        --srn_root data/srn_bottle/srn_bottle \
        --splits_csv metadata/08_splits.csv \
        --out_root data/eval/splatter \
        --limit 2

Note: SPLATTER_SRN_ROOT and SPLATTER_FOV_X_DEG env vars must be set the same
as during training, since the patched SRNDataset reads them at import.
"""

from __future__ import annotations

import argparse
import logging
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf

import open3d as o3d
from PIL import UnidentifiedImageError as PIL_UnidentifiedImageError


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger(__name__)


def _ensure_splatter_on_path(splatter_repo: Path) -> None:
    if str(splatter_repo) not in sys.path:
        sys.path.insert(0, str(splatter_repo))


def _render_with_depth(pc: dict, world_view_transform, full_proj_transform, camera_center, bg_color, cfg):
    """
    Mirror of upstream render_predicted but exposes the depth + alpha
    channels that the patched diff_gaussian_rasterization returns.

    Takes the exact same tensors that render_predicted does, so the
    caller can pass DataLoader outputs directly.
    """
    from diff_gaussian_rasterization import (
        GaussianRasterizationSettings,
        GaussianRasterizer,
    )

    screenspace_points = torch.zeros_like(pc["xyz"], dtype=pc["xyz"].dtype, device=pc["xyz"].device)

    tanfovx = math.tan(cfg.data.fov * np.pi / 360)
    tanfovy = math.tan(cfg.data.fov * np.pi / 360)

    raster_settings = GaussianRasterizationSettings(
        image_height=int(cfg.data.training_resolution),
        image_width=int(cfg.data.training_resolution),
        tanfovx=tanfovx,
        tanfovy=tanfovy,
        bg=bg_color,
        scale_modifier=1.0,
        viewmatrix=world_view_transform,
        projmatrix=full_proj_transform,
        sh_degree=cfg.model.max_sh_degree,
        campos=camera_center,
        prefiltered=False,
        debug=False,
    )
    rasterizer = GaussianRasterizer(raster_settings=raster_settings)

    shs = (
        torch.cat([pc["features_dc"], pc["features_rest"]], dim=1).contiguous()
        if "features_rest" in pc
        else pc["features_dc"]
    )

    rendered_image, radii, depth, alpha = rasterizer(
        means3D=pc["xyz"],
        means2D=screenspace_points,
        shs=shs,
        colors_precomp=None,
        opacities=pc["opacity"],
        scales=pc["scaling"],
        rotations=pc["rotation"],
        cov3D_precomp=None,
    )
    return rendered_image, depth, alpha


def _wvt_to_c2w(wvt: torch.Tensor) -> np.ndarray:
    """
    The DataLoader's world_view_transform is in Splatter Image's transposed
    convention (column-major glm). To get a normal-convention c2w (for TSDF),
    un-transpose, then invert.
    """
    w2c = wvt.cpu().numpy().T
    return np.linalg.inv(w2c).astype(np.float64)


def _tsdf_fuse(
    depths: list[np.ndarray],
    alphas: list[np.ndarray],
    c2ws: list[np.ndarray],
    fov_deg: float,
    image_size: int,
    voxel_length: float = 0.01,
    sdf_trunc: float = 0.04,
    alpha_thresh: float = 0.5,
    depth_clip: tuple[float, float] = (0.5, 5.5),
) -> o3d.geometry.TriangleMesh:
    """
    Open3D scalable TSDF. We only care about geometry; pass a dummy RGB image
    because the integrator API requires one but we set color_type=NoColor.

    c2ws must be OpenCV (x-right, y-down, z-fwd into scene). Open3D wants
    extrinsics as w2c, so we invert here.
    """
    fov_rad = fov_deg * math.pi / 180
    focal = (image_size / 2) / math.tan(fov_rad / 2)
    intrinsic = o3d.camera.PinholeCameraIntrinsic(
        width=image_size,
        height=image_size,
        fx=focal,
        fy=focal,
        cx=image_size / 2 - 0.5,
        cy=image_size / 2 - 0.5,
    )

    volume = o3d.pipelines.integration.ScalableTSDFVolume(
        voxel_length=voxel_length,
        sdf_trunc=sdf_trunc,
        color_type=o3d.pipelines.integration.TSDFVolumeColorType.NoColor,
    )

    n_integrated = 0
    for depth, alpha, c2w in zip(depths, alphas, c2ws):
        valid = (alpha > alpha_thresh) & (depth > depth_clip[0]) & (depth < depth_clip[1])
        d = np.where(valid, depth, 0.0).astype(np.float32)
        if (d > 0).sum() < 100:
            continue

        rgb_dummy = np.zeros((image_size, image_size, 3), dtype=np.uint8)
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            o3d.geometry.Image(rgb_dummy),
            o3d.geometry.Image(d),
            depth_scale=1.0,
            depth_trunc=depth_clip[1],
            convert_rgb_to_intensity=False,
        )

        extrinsic = np.linalg.inv(c2w).astype(np.float64)
        volume.integrate(rgbd, intrinsic, extrinsic)
        n_integrated += 1

    if n_integrated == 0:
        raise RuntimeError("TSDF fusion: no views had valid depth.")

    mesh = volume.extract_triangle_mesh()
    mesh.compute_vertex_normals()
    return mesh


def _load_original_view0_c2w(srn_root: Path, model_id: str) -> np.ndarray:
    """
    The DataLoader gives us cameras already normalized to be view-0-relative
    (view 0 at origin in canonical frame). To put the mesh back in world
    frame for fair comparison with the GT GLB, we need the original view-0
    c2w from disk.
    """
    pose_path = srn_root / "bottle_test" / model_id / "pose" / "000000.txt"
    return np.loadtxt(pose_path, dtype=np.float32).reshape(4, 4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--run_dir", required=True, type=Path, help="Hydra run dir with .hydra/config.yaml and model_latest.pth"
    )
    ap.add_argument("--splatter_repo", required=True, type=Path, help="Path to SplatterImage repo (added to sys.path)")
    ap.add_argument(
        "--srn_root", required=True, type=Path, help="Path to .../srn_bottle/srn_bottle (parent of bottle_test/)"
    )
    ap.add_argument("--splits_csv", required=True, type=Path, help="metadata/08_splits.csv (for source lookup)")
    ap.add_argument(
        "--out_root", required=True, type=Path, help="Predictions root: {source}/{mid}__v000.obj written here"
    )
    ap.add_argument("--ckpt_name", default="model_latest.pth")
    ap.add_argument("--limit", type=int, default=None, help="Process only the first N test objects (for trial runs)")
    ap.add_argument("--device", default="cuda")

    ap.add_argument("--voxel_length", type=float, default=0.01)
    ap.add_argument("--sdf_trunc", type=float, default=0.04)
    ap.add_argument("--alpha_thresh", type=float, default=0.5)
    args = ap.parse_args()

    _ensure_splatter_on_path(args.splatter_repo.resolve())
    from scene.gaussian_predictor import GaussianSplatPredictor
    from datasets.dataset_factory import get_dataset

    cfg_path = args.run_dir / ".hydra" / "config.yaml"
    cfg = OmegaConf.load(cfg_path)
    log.info(f"Loaded config from {cfg_path}")
    log.info(
        f"  fov={cfg.data.fov}, znear={cfg.data.znear}, zfar={cfg.data.zfar}, "
        f"res={cfg.data.training_resolution}, input_images={cfg.data.input_images}"
    )

    device = torch.device(args.device)
    model = GaussianSplatPredictor(cfg).to(device)
    ckpt_path = args.run_dir / args.ckpt_name
    log.info(f"Loading checkpoint: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location=device)
    try:
        model.load_state_dict(ckpt["model_state_dict"])
    except RuntimeError as e:
        log.warning(f"strict load failed ({e}); retrying non-strict")
        model.load_state_dict(ckpt["model_state_dict"], strict=False)
    model.eval()
    log.info(f"Loaded model (iter={ckpt.get('iteration')}, best_PSNR={ckpt.get('best_PSNR'):.3f})")

    dataset = get_dataset(cfg, "test")
    log.info(f"SRN test dataset: {len(dataset)} objects")

    splits_df = pd.read_csv(args.splits_csv)
    splits_lookup = {r.model_id: r.source for r in splits_df.itertuples()}
    log.info(f"Loaded splits CSV with {len(splits_lookup)} entries")

    bg = [1, 1, 1] if cfg.data.white_background else [0, 0, 0]
    bg_color = torch.tensor(bg, dtype=torch.float32, device=device)
    args.out_root.mkdir(parents=True, exist_ok=True)

    n_ok = n_skip = n_fail = 0
    t_start = time.time()
    total = args.limit if args.limit is not None else len(dataset)

    for d_idx in range(len(dataset)):
        if args.limit is not None and d_idx >= args.limit:
            break

        try:
            example_id = dataset.get_example_id(d_idx)
        except Exception as e:
            log.warning(f"  d_idx={d_idx}: get_example_id failed: {e}")
            n_fail += 1
            continue

        if example_id not in splits_lookup:
            log.warning(f"  [{d_idx + 1}/{total}] {example_id} -> fail:no_source_in_splits")
            n_fail += 1
            continue
        source = splits_lookup[example_id]
        out_path = args.out_root / source / f"{example_id}__v000.obj"

        if out_path.exists():
            n_skip += 1
            continue

        out_path.parent.mkdir(parents=True, exist_ok=True)
        t0 = time.time()

        try:
            sample = dataset[d_idx]
        except (PIL_UnidentifiedImageError, OSError) as e:
            n_fail += 1
            log.warning(f"  [{d_idx + 1}/{total}] {example_id} -> fail:bad_image ({type(e).__name__}: {str(e)[:80]})")
            continue
        except Exception as e:
            n_fail += 1
            log.warning(
                f"  [{d_idx + 1}/{total}] {example_id} -> fail:dataset_load ({type(e).__name__}: {str(e)[:80]})"
            )
            continue

        data = {k: v.unsqueeze(0) for k, v in sample.items()}

        try:
            data = {k: v.to(device) for k, v in data.items()}

            n_input = int(cfg.data.input_images)
            rot_transform_quats = data["source_cv2wT_quat"][:, :n_input]
            if cfg.data.origin_distances:
                input_images = torch.cat(
                    [data["gt_images"][:, :n_input, ...], data["origin_distances"][:, :n_input, ...]], dim=2
                )
            else:
                input_images = data["gt_images"][:, :n_input, ...]

            with torch.no_grad():
                reconstruction = model(
                    input_images,
                    data["view_to_world_transforms"][:, :n_input, ...],
                    rot_transform_quats,
                    None,
                )
            pc = {k: v[0].contiguous() for k, v in reconstruction.items()}

            n_views = data["gt_images"].shape[1]
            depths, alphas, c2ws_relative = [], [], []
            with torch.no_grad():
                for r in range(n_views):
                    _rgb, d, a = _render_with_depth(
                        pc,
                        data["world_view_transforms"][0, r],
                        data["full_proj_transforms"][0, r],
                        data["camera_centers"][0, r],
                        bg_color,
                        cfg,
                    )
                    depths.append(d.squeeze(0).cpu().numpy())
                    alphas.append(a.squeeze(0).cpu().numpy())
                    c2ws_relative.append(_wvt_to_c2w(data["world_view_transforms"][0, r]))

            mesh = _tsdf_fuse(
                depths,
                alphas,
                c2ws_relative,
                fov_deg=float(cfg.data.fov),
                image_size=int(cfg.data.training_resolution),
                voxel_length=args.voxel_length,
                sdf_trunc=args.sdf_trunc,
                alpha_thresh=args.alpha_thresh,
                depth_clip=(float(cfg.data.znear), float(cfg.data.zfar)),
            )

            if len(mesh.vertices) == 0:
                raise RuntimeError("empty mesh after TSDF")

            orig_v0_c2w = _load_original_view0_c2w(args.srn_root, example_id)
            verts = np.asarray(mesh.vertices)
            verts_h = np.concatenate([verts, np.ones((verts.shape[0], 1))], axis=1)
            verts_world = (orig_v0_c2w @ verts_h.T).T[:, :3]
            mesh.vertices = o3d.utility.Vector3dVector(verts_world)
            mesh.compute_vertex_normals()

            o3d.io.write_triangle_mesh(str(out_path), mesh, write_ascii=False)

            n_ok += 1
            status = f"ok (v={len(mesh.vertices)}, f={len(mesh.triangles)})"
            log.info(f"  [{d_idx + 1}/{total}] {example_id} -> {status}")
        except Exception as e:
            n_fail += 1
            status = f"fail:{type(e).__name__}: {str(e)[:120]}"
            log.warning(f"  [{d_idx + 1}/{total}] {example_id} -> {status}")

        elapsed = time.time() - t0
        if (d_idx + 1) % 10 == 0 or (d_idx + 1) == total:
            total_elapsed = time.time() - t_start
            rate = (d_idx + 1) / max(total_elapsed, 1e-6)
            eta = (total - (d_idx + 1)) / max(rate, 1e-6)
            log.info(
                f"  [{d_idx + 1}/{total}] ok={n_ok} skip={n_skip} fail={n_fail} "
                f"last={elapsed:.1f}s rate={rate:.2f}/s eta={eta / 60:.1f}min"
            )

    log.info(f"Done. ok={n_ok} skip={n_skip} fail={n_fail} total_time={(time.time() - t_start) / 60:.1f}min")
    log.info(f"Outputs in {args.out_root}")


if __name__ == "__main__":
    main()
