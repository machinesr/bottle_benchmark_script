"""
render_blender.py — Blender-side QC renderer
==============================================

Run inside Blender (Blender 5.x). Reads a JSON job list from a file given by
--input, produces 8 textured PNG views per model into the per-model out_dir.

Job list format (JSON array):
  [
    {
      "glb": "/abs/path/to/model.glb",
      "out_dir": "/abs/path/to/preview_dir/source/model_id",
      "model_id": "model_id"
    },
    ...
  ]

Each per-model out_dir is created and filled with view_0.png ... view_7.png.

Render config (matches pyrender setup we replaced):
  - 8 azimuths: 0, 45, 90, 135, 180, 225, 270, 315 degrees
  - elevation +20°
  - camera distance 3.5 (Z-up world, looking at origin)
  - viewport 256x256, Eevee (EEVEE_NEXT in Blender 5)
  - white background, transparent disabled

Invocation (from the parent Python):
  blender --background --python render_blender.py -- \
    --input /tmp/jobs.json [--size 256]

The "--" separator is required so Blender doesn't try to interpret our args.
"""

import argparse
import json
import math
import sys
import traceback
from pathlib import Path

import bpy
from mathutils import Vector


SIZE = 256
ELEV_DEG = 20.0
AZIMUTHS = [0, 45, 90, 135, 180, 225, 270, 315]
RADIUS = 3.5
ENGINE = "CYCLES"


def parse_args():
    """Parse CLI args after the '--' separator."""
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = []
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True, type=Path)
    p.add_argument("--size", type=int, default=SIZE)
    return p.parse_args(argv)


def reset_scene():
    """Wipe everything (objects, meshes, materials, images) for a clean slate."""

    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)

    for collection in (
        bpy.data.meshes,
        bpy.data.materials,
        bpy.data.textures,
        bpy.data.images,
        bpy.data.cameras,
        bpy.data.lights,
        bpy.data.armatures,
        bpy.data.actions,
        bpy.data.curves,
    ):
        for block in list(collection):
            try:
                collection.remove(block)
            except Exception:
                pass


def setup_world(size):
    """Configure the world: transparent film (we composite onto white at save
    time), render engine, output, color management."""
    scene = bpy.context.scene
    scene.render.engine = ENGINE
    scene.render.resolution_x = size
    scene.render.resolution_y = size
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.film_transparent = True

    eevee = scene.eevee
    if hasattr(eevee, "taa_render_samples"):
        eevee.taa_render_samples = 16

    if scene.render.engine == "CYCLES":
        scene.cycles.device = "CPU"
        scene.cycles.samples = 16
        scene.cycles.use_denoising = True
        scene.cycles.use_adaptive_sampling = True
        scene.cycles.adaptive_threshold = 0.05
        scene.cycles.tile_size = 256
        scene.cycles.max_bounces = 4
        scene.cycles.diffuse_bounces = 2
        scene.cycles.glossy_bounces = 2
        scene.cycles.transmission_bounces = 2
        scene.cycles.transparent_max_bounces = 4

    world = scene.world
    if world is None:
        world = bpy.data.worlds.new("World")
        scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg is not None:
        bg.inputs[0].default_value = (0.0, 0.0, 0.0, 1.0)
        bg.inputs[1].default_value = 0.3

    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = -0.5
    scene.view_settings.gamma = 1.0


def setup_lights():
    """Three sun lights matching the pyrender setup, but with Cycles-appropriate
    energies. Cycles is photometric (real units) while Eevee was approximate;
    Cycles needs ~10x lower energies for similar visible brightness."""
    light_specs = [
        ("KeyLight", (2.5, 2.5, 4.0), 1.5),
        ("FillLight", (-2.5, -2.0, 2.5), 0.6),
        ("RimLight", (0.0, -3.0, 0.5), 0.3),
    ]
    for name, loc, energy in light_specs:
        light_data = bpy.data.lights.new(name=name, type="SUN")
        light_data.energy = energy
        light_data.angle = math.radians(5.0)
        light_obj = bpy.data.objects.new(name=name, object_data=light_data)
        bpy.context.collection.objects.link(light_obj)
        light_obj.location = loc

        direction = Vector((0, 0, 0)) - Vector(loc)
        direction.normalize()
        light_obj.rotation_mode = "QUATERNION"
        light_obj.rotation_quaternion = direction.to_track_quat("-Z", "Y")


def add_camera():
    cam_data = bpy.data.cameras.new(name="Camera")
    cam_data.lens_unit = "FOV"
    cam_data.angle = math.radians(45.0)
    cam_obj = bpy.data.objects.new("Camera", cam_data)
    bpy.context.collection.objects.link(cam_obj)
    bpy.context.scene.camera = cam_obj
    return cam_obj


def position_camera(cam_obj, az_deg, el_deg, radius):
    az = math.radians(az_deg)
    el = math.radians(el_deg)
    eye = Vector(
        (
            radius * math.cos(el) * math.cos(az),
            radius * math.cos(el) * math.sin(az),
            radius * math.sin(el),
        )
    )
    cam_obj.location = eye
    direction = Vector((0, 0, 0)) - eye
    direction.normalize()
    cam_obj.rotation_mode = "QUATERNION"
    cam_obj.rotation_quaternion = direction.to_track_quat("-Z", "Y")


def import_glb(glb_path):
    """Import a GLB. Returns the list of imported objects. After import, all
    materials, UVs, and textures should be live in Blender's data."""
    bpy.ops.import_scene.gltf(filepath=str(glb_path))
    imported = [o for o in bpy.context.selected_objects]
    return imported


def render_one_model(glb_path, out_dir, size):
    """Render 8 views of glb_path, save view_<i>.png into out_dir."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    reset_scene()
    setup_world(size)
    setup_lights()
    cam_obj = add_camera()

    import_glb(glb_path)

    for mat in bpy.data.materials:
        if mat is None:
            continue
        try:
            mat.use_backface_culling = False
        except Exception:
            pass

    for i, az in enumerate(AZIMUTHS):
        position_camera(cam_obj, az, ELEV_DEG, RADIUS)
        bpy.context.scene.render.filepath = str(out_dir / f"view_{i}.png")
        bpy.ops.render.render(write_still=True)


def main():
    args = parse_args()
    jobs = json.loads(args.input.read_text())
    print(f"[render_blender] Loaded {len(jobs)} jobs from {args.input}")

    n_ok = n_err = 0
    for j_idx, job in enumerate(jobs):
        glb = job["glb"]
        out_dir = job["out_dir"]
        mid = job.get("model_id", Path(glb).stem)
        try:
            render_one_model(glb, out_dir, args.size)
            n_ok += 1
            if (j_idx + 1) % 5 == 0 or (j_idx + 1) == len(jobs):
                print(f"[render_blender] {j_idx + 1}/{len(jobs)} ok={n_ok} err={n_err}")
        except Exception as e:
            n_err += 1
            err_msg = f"{type(e).__name__}: {e}"
            print(f"[render_blender] ERROR on {mid}: {err_msg}", file=sys.stderr)
            traceback.print_exc()

            try:
                Path(out_dir).mkdir(parents=True, exist_ok=True)
                Path(out_dir, "ERROR.txt").write_text(err_msg)
            except Exception:
                pass

    print(f"[render_blender] DONE ok={n_ok} err={n_err}")


if __name__ == "__main__":
    main()
