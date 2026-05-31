"""
Shared evaluation metrics for single-view 3D reconstruction.

Three metrics, all assuming watertight predicted + GT meshes in the same
normalized frame ([-0.5, 0.5]^3 by convention here):

1. Volumetric IoU (primary) — 100k samples in [-0.5, 0.5]^3, occupancy
   tested against both meshes. IoU = |inside_both| / |inside_either|.

2. Chamfer-L1 — symmetric. 10k points sampled on each surface, sum of
   mean nearest-neighbour distances in both directions.

3. Normal Consistency — for each sampled point, find nearest neighbour on
   the other mesh, take |dot(normal_pred, normal_gt)|, average.

Higher is better for IoU + NC; lower is better for Chamfer.

All functions take trimesh.Trimesh objects already aligned in the same frame.
"""

from __future__ import annotations

import numpy as np
import trimesh
from scipy.spatial import cKDTree


DEFAULT_IOU_POINTS = 100_000
DEFAULT_SURFACE_POINTS = 10_000


def _occupancy(mesh: trimesh.Trimesh, points: np.ndarray) -> np.ndarray:
    """
    Boolean inside/outside test via generalized winding number (libigl).

    Returns True if a point is inside the mesh. Winding number = 1 for points
    inside a watertight closed surface, 0 outside. We threshold at 0.5 to be
    robust to near-watertight meshes (small holes give intermediate values).

    Memory-bounded and fast vs trimesh's contains() / signed_distance().
    """
    import igl

    V = np.asarray(mesh.vertices, dtype=np.float64)
    F = np.asarray(mesh.faces, dtype=np.int32)
    Q = np.asarray(points, dtype=np.float64)
    w = igl.winding_number(V, F, Q)
    return w > 0.5


def volumetric_iou(
    pred: trimesh.Trimesh,
    gt: trimesh.Trimesh,
    n_points: int = DEFAULT_IOU_POINTS,
    bbox_half: float = 0.5,
    seed: int = 42,
) -> float:
    """
    Uniform-sample n_points in [-bbox_half, bbox_half]^3. Test occupancy
    against both meshes. Both meshes must already be normalized to fit
    inside this bbox (or extend beyond at the cost of biased estimates).

    Returns IoU in [0, 1]. Returns 0.0 if union is empty (degenerate case).
    """
    rng = np.random.default_rng(seed)
    points = rng.uniform(-bbox_half, bbox_half, size=(n_points, 3)).astype(np.float32)

    in_pred = _occupancy(pred, points)
    in_gt = _occupancy(gt, points)

    intersection = np.logical_and(in_pred, in_gt).sum()
    union = np.logical_or(in_pred, in_gt).sum()
    if union == 0:
        return 0.0
    return float(intersection) / float(union)


def _sample_surface(
    mesh: trimesh.Trimesh,
    n_points: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Returns (points [N,3], normals [N,3]) sampled uniformly by area."""

    rng = np.random.default_rng(seed)

    face_weights = mesh.area_faces / mesh.area_faces.sum()
    face_ids = rng.choice(len(face_weights), size=n_points, p=face_weights)

    u = rng.random(n_points)
    v = rng.random(n_points)
    bad = (u + v) > 1.0
    u[bad] = 1.0 - u[bad]
    v[bad] = 1.0 - v[bad]
    w = 1.0 - u - v

    tris = mesh.triangles[face_ids]
    points = (tris[:, 0] * u[:, None] + tris[:, 1] * v[:, None] + tris[:, 2] * w[:, None]).astype(np.float32)
    normals = mesh.face_normals[face_ids].astype(np.float32)
    return points, normals


def chamfer_l1(
    pred: trimesh.Trimesh,
    gt: trimesh.Trimesh,
    n_points: int = DEFAULT_SURFACE_POINTS,
    seed: int = 42,
) -> float:
    """
    Symmetric Chamfer-L1. Lower is better.
    """
    p_pts, _ = _sample_surface(pred, n_points, seed=seed)
    g_pts, _ = _sample_surface(gt, n_points, seed=seed + 1)

    tree_g = cKDTree(g_pts)
    tree_p = cKDTree(p_pts)

    d_pg, _ = tree_g.query(p_pts, k=1)
    d_gp, _ = tree_p.query(g_pts, k=1)

    return float(d_pg.mean() + d_gp.mean())


def normal_consistency(
    pred: trimesh.Trimesh,
    gt: trimesh.Trimesh,
    n_points: int = DEFAULT_SURFACE_POINTS,
    seed: int = 42,
) -> float:
    """
    Symmetric normal consistency. For each surface point on pred, find its
    nearest neighbour on gt and take |cos(theta)| between their normals.
    Symmetrized by also doing gt -> pred. Returns mean of both directions.

    Range [0, 1], higher is better.
    """
    p_pts, p_n = _sample_surface(pred, n_points, seed=seed)
    g_pts, g_n = _sample_surface(gt, n_points, seed=seed + 1)

    p_n = _safe_normalize(p_n)
    g_n = _safe_normalize(g_n)

    tree_g = cKDTree(g_pts)
    tree_p = cKDTree(p_pts)

    _, idx_pg = tree_g.query(p_pts, k=1)
    _, idx_gp = tree_p.query(g_pts, k=1)

    nc_pg = np.abs(np.sum(p_n * g_n[idx_pg], axis=1)).mean()
    nc_gp = np.abs(np.sum(g_n * p_n[idx_gp], axis=1)).mean()

    return float((nc_pg + nc_gp) / 2.0)


def _safe_normalize(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v, axis=1, keepdims=True)
    n[n < 1e-10] = 1.0
    return v / n


def compute_all_metrics(
    pred: trimesh.Trimesh,
    gt: trimesh.Trimesh,
    iou_points: int = DEFAULT_IOU_POINTS,
    surface_points: int = DEFAULT_SURFACE_POINTS,
    seed: int = 42,
) -> dict:
    """One-shot helper that returns all three metrics as a dict."""
    return {
        "iou": volumetric_iou(pred, gt, n_points=iou_points, seed=seed),
        "chamfer_l1": chamfer_l1(pred, gt, n_points=surface_points, seed=seed),
        "normal_consistency": normal_consistency(pred, gt, n_points=surface_points, seed=seed),
    }
