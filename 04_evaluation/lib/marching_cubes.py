"""
Marching cubes mesh extraction for model outputs.

This module is the bridge between a model's continuous 3D representation
(triplane density field, occupancy network, etc.) and a discrete mesh
suitable for evaluation.

384^3 grid resolution chosen for the bottle benchmark. At this size:
- ~57M voxels, fits comfortably in RTX 4080 Laptop VRAM with chunking
- ~1-2 sec per object on GPU, batched
- Surface detail captures bottle neck taper, label region, base curvature

The actual density-field evaluation is model-specific and is supplied as a
callable `density_fn(query_points: [N, 3]) -> [N]`. This module owns the
grid, the marching cubes call, and the trimesh assembly.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import torch
import trimesh

try:
    import mcubes

    _BACKEND = "mcubes"
except ImportError:
    from skimage import measure

    _BACKEND = "skimage"


DEFAULT_GRID_RES = 384
DEFAULT_BBOX_HALF = 0.5


def extract_mesh_from_density(
    density_fn: Callable[[torch.Tensor], torch.Tensor],
    grid_res: int = DEFAULT_GRID_RES,
    bbox_half: float = DEFAULT_BBOX_HALF,
    threshold: float = 0.0,
    chunk_size: int = 1_048_576,
    device: str = "cuda",
) -> trimesh.Trimesh:
    """
    Run marching cubes on a regular grid sampled from `density_fn`.

    Args:
        density_fn: Callable taking [N, 3] query points (torch tensor on `device`)
            and returning [N] density / occupancy logits. Model-specific.
            Convention: positive = inside, negative = outside.
        grid_res: Grid resolution along each axis. 384 is standard.
        bbox_half: Query volume extends to [-bbox_half, bbox_half] per axis.
        threshold: Iso-surface threshold. 0.0 for SDF-style; tune per model
            (OpenLRM's triplane returns alpha ~ density; need to find right
             threshold empirically on val set).
        chunk_size: Number of query points per chunk. Tune for VRAM (a 384^3
            grid is 56.6M points; chunking is essential).
        device: torch device for density_fn.

    Returns:
        trimesh.Trimesh in the bbox-normalized frame.
    """

    coords_1d = np.linspace(-bbox_half, bbox_half, grid_res, dtype=np.float32)

    xs, ys, zs = np.meshgrid(coords_1d, coords_1d, coords_1d, indexing="ij")
    points_np = np.stack([xs, ys, zs], axis=-1).reshape(-1, 3)

    densities = np.empty(points_np.shape[0], dtype=np.float32)
    with torch.no_grad():
        for start in range(0, points_np.shape[0], chunk_size):
            chunk = torch.from_numpy(points_np[start : start + chunk_size]).to(device)
            d = density_fn(chunk)
            densities[start : start + chunk_size] = d.detach().cpu().numpy().astype(np.float32)

    volume = densities.reshape(grid_res, grid_res, grid_res)

    if _BACKEND == "mcubes":
        verts, faces = mcubes.marching_cubes(volume, threshold)
    else:
        verts, faces, _, _ = measure.marching_cubes(volume, level=threshold)

    verts_world = (verts / (grid_res - 1)) * (2.0 * bbox_half) - bbox_half
    verts_world = verts_world.astype(np.float32)

    mesh = trimesh.Trimesh(vertices=verts_world, faces=faces, process=True)
    return mesh


def extract_mesh_from_occupancy(
    occupancy_fn: Callable[[torch.Tensor], torch.Tensor],
    grid_res: int = DEFAULT_GRID_RES,
    bbox_half: float = DEFAULT_BBOX_HALF,
    threshold: float = 0.5,
    **kwargs,
) -> trimesh.Trimesh:
    """
    Convenience wrapper for occupancy networks. Same as extract_mesh_from_density
    but with threshold=0.5 default (occupancy is [0, 1]).
    """
    return extract_mesh_from_density(
        density_fn=occupancy_fn,
        grid_res=grid_res,
        bbox_half=bbox_half,
        threshold=threshold,
        **kwargs,
    )
