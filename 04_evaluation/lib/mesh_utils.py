"""
Shared mesh utilities for evaluation.

Handles:
- Loading GLB / OBJ / PLY meshes (any of our outputs + GT GLBs)
- Normalizing meshes to a unit bounding box centered at origin
- Watertighting (pymeshlab close-holes pipeline, voxel MC fallback)
- Bounding-box alignment between predicted and GT meshes (frame-consistent)

NOTE on frames:
We expect predicted meshes from each model to be in the model's output frame
(typically Y-up, +Z forward, ~unit bbox). GT meshes are pre-normalized GLBs
from the bottle pipeline — also in a unit bbox, oriented with Z-up by our
preprocessing. The orientation flip is handled in `align_to_gt_frame`.

NOTE on watertight mesh size:
The voxel-MC fallback can produce meshes with hundreds of thousands of faces.
Downstream `mesh.contains()` and surface sampling scale poorly with face count
(memory + time). Decimation after watertighting keeps face count bounded
(~30k by default) with negligible metric impact.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import trimesh


TARGET_BBOX_HALF = 0.5


WATERTIGHT_TARGET_FACES = 30_000


def load_mesh(path: str | Path, force_scene_to_mesh: bool = True) -> trimesh.Trimesh:
    """
    Load a mesh from disk. Handles GLB (often a Scene), OBJ, PLY.

    If the file loads as a trimesh.Scene (multiple meshes in a GLB), we merge
    all geometries into one Trimesh. This is the standard treatment for GLBs
    that contain multiple parts (caps, bodies, labels).
    """
    obj = trimesh.load(str(path), force="mesh" if force_scene_to_mesh else None, process=False)
    if isinstance(obj, trimesh.Scene):
        if len(obj.geometry) == 0:
            raise ValueError(f"Empty scene in {path}")
        merged = trimesh.util.concatenate(list(obj.geometry.values()))
        return merged
    if not isinstance(obj, trimesh.Trimesh):
        raise ValueError(f"Unexpected type {type(obj)} from {path}")
    return obj


def normalize_to_unit_bbox(
    mesh: trimesh.Trimesh,
    bbox_half: float = TARGET_BBOX_HALF,
    center: bool = True,
) -> trimesh.Trimesh:
    """
    Center mesh at origin and uniformly scale so its bounding box's longest
    axis fits in [-bbox_half, bbox_half]. Returns a copy.

    Why uniform: non-uniform stretching changes shape, would invalidate IoU.
    Why longest-axis: it keeps the whole mesh inside the bbox.
    """
    out = mesh.copy()
    if center:
        out.apply_translation(-out.bounding_box.centroid)
    extents = out.extents
    max_extent = extents.max()
    if max_extent < 1e-8:
        return out
    scale = (2.0 * bbox_half) / max_extent
    out.apply_scale(scale)
    return out


def align_to_gt_frame(
    pred: trimesh.Trimesh,
    gt_z_up: bool = True,
    pred_y_up: bool = True,
) -> trimesh.Trimesh:
    """
    Rotate `pred` from its native frame into the GT frame.

    OpenLRM (and most LRM-style models) output meshes in OpenGL/Blender Y-up
    convention. Our preprocessing aligned GT GLBs to Z-up. So we apply a
    90deg rotation about X to convert Y-up -> Z-up.

    Adjust flags per model. LGM and Splatter Image may differ.
    """
    if pred_y_up and gt_z_up:
        rot = trimesh.transformations.rotation_matrix(np.pi / 2.0, [1, 0, 0])
        out = pred.copy()
        out.apply_transform(rot)
        return out
    return pred.copy()


def _decimate(mesh: trimesh.Trimesh, target_faces: int, verbose: bool = False) -> trimesh.Trimesh:
    """
    Reduce face count via quadric decimation. Uses fast-simplification directly
    (trimesh 4.1.7's simplify_quadric_decimation hard-requires open3d).
    Returns the original mesh on failure.
    """
    if len(mesh.faces) <= target_faces:
        return mesh
    try:
        import fast_simplification as fs

        reduction = 1.0 - (target_faces / len(mesh.faces))
        new_verts, new_faces = fs.simplify(
            mesh.vertices.astype(np.float32),
            mesh.faces.astype(np.int32),
            target_reduction=reduction,
        )
        out = trimesh.Trimesh(vertices=new_verts, faces=new_faces, process=False)
        if len(out.faces) == 0:
            if verbose:
                print("  [decimate] produced empty mesh; keeping original")
            return mesh
        return out
    except ImportError:
        if verbose:
            print("  [decimate] fast_simplification not installed; keeping original")
        return mesh
    except Exception as e:
        if verbose:
            print(f"  [decimate] failed ({e}); keeping original")
        return mesh


PRE_WATERTIGHT_MAX_FACES = 100_000


def make_watertight(
    mesh: trimesh.Trimesh,
    verbose: bool = False,
    target_faces: int = WATERTIGHT_TARGET_FACES,
    pre_max_faces: int = PRE_WATERTIGHT_MAX_FACES,
) -> trimesh.Trimesh:
    """
    Best-effort watertighting. Required before IoU (which needs closed surfaces
    for inside/outside testing).

    Pipeline:
    0. Pre-decimate if input is enormous (keeps voxel-MC tractable).
    1. If already watertight, return as-is (zero cost).
    2. Otherwise, try trimesh's basic repair (fill small holes, fix winding).
    3. If still not watertight, use pymeshlab's close-holes filter.
    4. Last resort: voxelize and reconstruct via marching cubes.

    Output is post-decimated to `target_faces` for downstream tractability.
    Returns watertight mesh, or raises RuntimeError if all strategies failed.
    """

    if len(mesh.faces) > pre_max_faces:
        if verbose:
            print(f"  [watertight] pre-decimating from F={len(mesh.faces)} -> {pre_max_faces}")
        mesh = _decimate(mesh, pre_max_faces, verbose=verbose)

    if mesh.is_watertight:
        return _decimate(mesh, target_faces, verbose=verbose)

    out = mesh.copy()
    out.fill_holes()
    trimesh.repair.fix_inversion(out)
    trimesh.repair.fix_normals(out)
    if out.is_watertight:
        if verbose:
            print("  [watertight] fixed via trimesh.fill_holes")
        return _decimate(out, target_faces, verbose=verbose)

    try:
        import pymeshlab as pml

        ms = pml.MeshSet()
        ms.add_mesh(pml.Mesh(vertex_matrix=out.vertices, face_matrix=out.faces))
        ms.apply_filter("meshing_close_holes", maxholesize=100)
        ms.apply_filter("meshing_remove_unreferenced_vertices")
        out_pml = ms.current_mesh()
        out = trimesh.Trimesh(
            vertices=out_pml.vertex_matrix(),
            faces=out_pml.face_matrix(),
            process=False,
        )
        if out.is_watertight:
            if verbose:
                print("  [watertight] fixed via pymeshlab.close_holes")
            return _decimate(out, target_faces, verbose=verbose)
    except ImportError:
        if verbose:
            print("  [watertight] pymeshlab not available, skipping")
    except Exception as e:
        if verbose:
            print(f"  [watertight] pymeshlab failed: {e}")

    try:
        pitch = mesh.bounding_box.extents.max() / 256.0
        voxels = mesh.voxelized(pitch=pitch).fill()
        out = voxels.marching_cubes
        out = trimesh.Trimesh(vertices=out.vertices, faces=out.faces, process=True)
        if not out.is_watertight:
            if verbose:
                print(
                    f"  [watertight] voxel MC produced non-watertight mesh (V={len(out.vertices)}, F={len(out.faces)})"
                )
        else:
            out = _decimate(out, target_faces, verbose=verbose)
            if verbose:
                print(f"  [watertight] reconstructed via voxel MC + decimation (pitch={pitch:.4f}, F={len(out.faces)})")
            return out
    except Exception as e:
        if verbose:
            print(f"  [watertight] voxel reconstruction failed: {type(e).__name__}: {e}")

    raise RuntimeError(f"Could not watertight mesh (V={len(mesh.vertices)}, F={len(mesh.faces)})")


def prepare_pair_for_metrics(
    pred_path: str | Path,
    gt_path: str | Path,
    pred_needs_y_to_z: bool = True,
    bbox_half: float = TARGET_BBOX_HALF,
    verbose: bool = False,
) -> tuple[trimesh.Trimesh, trimesh.Trimesh]:
    """
    One-shot helper: load both meshes, align frame, watertight, normalize.
    Returns (pred, gt) ready to feed into metrics.compute_all_metrics.

    Order matters:
    1. Load
    2. Frame-align (rotation only; doesn't affect IoU but keeps NC honest)
    3. Watertight (BEFORE normalize so voxel pitch is meaningful)
    4. Normalize to same bbox
    """
    pred = load_mesh(pred_path)
    gt = load_mesh(gt_path)

    if pred_needs_y_to_z:
        pred = align_to_gt_frame(pred, gt_z_up=True, pred_y_up=True)

    pred = make_watertight(pred, verbose=verbose)
    gt = make_watertight(gt, verbose=verbose)

    pred = normalize_to_unit_bbox(pred, bbox_half=bbox_half)
    gt = normalize_to_unit_bbox(gt, bbox_half=bbox_half)

    return pred, gt
