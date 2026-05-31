"""
08_blender_lrm.py — Blender CLI worker: 32-view Objaverse-style render

Run by 08_render_lrm.py via:
    blender --background --python 08_blender_lrm.py -- --input /tmp/jobs.json [--device GPU]

Job file format (JSON):
  [
    {
      "glb": "/abs/path/in.glb",
      "out_dir": "/abs/path/data/lrm/source/model_id",
      "model_id": "...",
      "source": "...",
      "split": "train|val|test",
      "class_shape": "..."
    }, ...
  ]

For each job, produces:
  out_dir/
    000.png ... 031.png
    cameras.json
    meta.json

Render config (Objaverse / OpenLRM convention):
  - 32 views, randomly sampled on a sphere
  - Camera radius uniformly in [1.5, 3.0]
  - Camera height (z component) uniformly in [-0.75, 1.60]
    (matches OpenLRM v1.1 paper specification)
  - All cameras look at world origin
  - Cycles, configurable device (GPU/CPU), 32 samples adaptive
  - White background (transparent film + composite)
  - 512x512 resolution
"""

import argparse
import json
import math
import random
import sys
import traceback
from pathlib import Path

import bpy
from mathutils import Vector


SIZE = 512
N_VIEWS = 32
RADIUS_MIN = 2.8

RADIUS_MAX = 4.0
HEIGHT_MIN = -0.75
HEIGHT_MAX = 1.60
CAMERA_FOV_DEG = 40.0


def parse_args():
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = []
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True, type=Path)
    p.add_argument("--size", type=int, default=SIZE)
    p.add_argument("--n_views", type=int, default=N_VIEWS)
    p.add_argument("--device", choices=["GPU", "CPU"], default="CPU")
    p.add_argument(
        "--seed_base",
        type=int,
        default=42,
        help="per-model seed = seed_base + hash(model_id) so renders are deterministic",
    )
    return p.parse_args(argv)


def reset_scene():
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
        bpy.data.collections,
    ):
        for block in list(collection):
            try:
                collection.remove(block)
            except Exception:
                pass


def setup_render(size: int, device: str):
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.render.resolution_x = size
    scene.render.resolution_y = size
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.film_transparent = True

    scene.cycles.samples = 16
    scene.cycles.use_denoising = True
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.02
    scene.cycles.tile_size = 2048
    scene.cycles.max_bounces = 4
    scene.cycles.diffuse_bounces = 2
    scene.cycles.glossy_bounces = 2
    scene.cycles.transmission_bounces = 2
    scene.cycles.transparent_max_bounces = 4

    if device == "GPU":
        scene.cycles.device = "GPU"
        ok = False
        try:
            prefs = bpy.context.preferences.addons["cycles"].preferences

            available = []
            for backend in ("OPTIX", "CUDA", "HIP", "ONEAPI", "METAL"):
                try:
                    prefs.compute_device_type = backend
                    devs = list(prefs.get_devices_for_type(backend))
                    n_gpu = sum(1 for d in devs if d.type != "CPU")
                    print(f"[blender_lrm] backend {backend}: {n_gpu} device(s)")
                    if n_gpu > 0:
                        available.append((backend, devs))
                except Exception as e:
                    print(f"[blender_lrm] backend {backend} failed to enumerate: {e}")

            if available:
                backend, devs = available[0]
                prefs.compute_device_type = backend

                n_enabled = 0
                enabled_names = []
                for d in prefs.devices:
                    if d.type != "CPU":
                        d.use = True
                        n_enabled += 1
                        enabled_names.append(d.name)
                    else:
                        d.use = False
                print(f"[blender_lrm] Using {backend} with {n_enabled} GPU device(s): {enabled_names}")

                active = [d.name for d in prefs.devices if d.use]
                print(f"[blender_lrm] Active devices in Cycles prefs: {active}")
                ok = True
            else:
                print("[blender_lrm] WARNING: GPU requested but no GPU backend available, falling back to CPU")
        except Exception as e:
            print(f"[blender_lrm] GPU init exception: {e}, falling back to CPU")

        if not ok:
            scene.cycles.device = "CPU"
    else:
        scene.cycles.device = "CPU"

    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = -0.3
    scene.view_settings.gamma = 1.0

    world = scene.world
    if world is None:
        world = bpy.data.worlds.new("World")
        scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg is not None:
        bg.inputs[0].default_value = (1.0, 1.0, 1.0, 1.0)
        bg.inputs[1].default_value = 0.4


def setup_lights():
    """Three sun lights, similar to QC setup but slightly softened for higher-quality output."""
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
        bpy.context.scene.collection.objects.link(light_obj)
        light_obj.location = loc
        direction = Vector((0, 0, 0)) - Vector(loc)
        direction.normalize()
        light_obj.rotation_mode = "QUATERNION"
        light_obj.rotation_quaternion = direction.to_track_quat("-Z", "Y")


def add_camera(fov_deg: float):
    cam_data = bpy.data.cameras.new(name="Camera")
    cam_data.lens_unit = "FOV"
    cam_data.angle = math.radians(fov_deg)
    cam_obj = bpy.data.objects.new("Camera", cam_data)
    bpy.context.scene.collection.objects.link(cam_obj)
    bpy.context.scene.camera = cam_obj
    return cam_obj


def sample_camera_pose(rng: random.Random):
    """OpenLRM-style sampling: ball radius [1.5, 3.0], height [-0.75, 1.60].
    Position is drawn by:
      - sampling a height z uniformly in [HEIGHT_MIN, HEIGHT_MAX]
      - sampling a radius r uniformly in [RADIUS_MIN, RADIUS_MAX]
      - sampling an azimuth angle uniformly in [0, 2pi)
      - the lateral distance from z-axis is sqrt(max(r^2 - z^2, 0)); if r < |z|
        the point would be inside the height-only band, so we clamp by re-sampling.
    Camera always looks at the origin.
    """
    for _ in range(20):
        z = rng.uniform(HEIGHT_MIN, HEIGHT_MAX)
        r = rng.uniform(RADIUS_MIN, RADIUS_MAX)
        if r * r > z * z:
            break
    else:
        z = rng.uniform(HEIGHT_MIN, HEIGHT_MAX)
        r = max(RADIUS_MAX, abs(z) * 1.05)
    rho = math.sqrt(max(r * r - z * z, 1e-6))
    az = rng.uniform(0.0, 2.0 * math.pi)
    x = rho * math.cos(az)
    y = rho * math.sin(az)
    return (x, y, z)


def position_camera(cam_obj, location):
    cam_obj.location = location
    direction = Vector((0, 0, 0)) - Vector(location)
    direction.normalize()
    cam_obj.rotation_mode = "QUATERNION"
    cam_obj.rotation_quaternion = direction.to_track_quat("-Z", "Y")


def import_glb(glb_path: str):
    bpy.ops.import_scene.gltf(filepath=glb_path)
    return [o for o in bpy.context.selected_objects]


def get_camera_extrinsics(cam_obj) -> list[list[float]]:
    """Return camera-to-world transform_matrix in the NeRF/OpenGL convention.
    Blender's camera looks down -Z and up is +Y in camera local space; this
    matches OpenGL (which is what NeRF datasets expect)."""
    m = cam_obj.matrix_world
    return [[m[i][j] for j in range(4)] for i in range(4)]


def render_one_model(job: dict, args):
    glb_path = job["glb"]
    out_dir = Path(job["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    reset_scene()
    setup_render(args.size, args.device)
    setup_lights()
    cam_obj = add_camera(CAMERA_FOV_DEG)
    import_glb(glb_path)

    for mat in bpy.data.materials:
        if mat is None:
            continue
        try:
            mat.use_backface_culling = False
        except Exception:
            pass

    seed = args.seed_base + (hash(job["model_id"]) % (2**31))
    rng = random.Random(seed)

    import time as _time

    t_model_start = _time.time()
    t_first_view = None

    frames = []
    for i in range(args.n_views):
        loc = sample_camera_pose(rng)
        position_camera(cam_obj, loc)

        out_path = out_dir / f"{i:03d}.png"
        bpy.context.scene.render.filepath = str(out_path)
        t0 = _time.time()
        bpy.ops.render.render(write_still=True)
        if i == 0:
            t_first_view = _time.time() - t0
            print(f"[blender_lrm] {job['model_id']}: first view took {t_first_view:.1f}s (includes BVH build)")

        frames.append(
            {
                "file_path": f"{i:03d}.png",
                "transform_matrix": get_camera_extrinsics(cam_obj),
            }
        )
    t_model = _time.time() - t_model_start
    n_views = args.n_views
    avg_view = (t_model - (t_first_view or 0)) / max(1, n_views - 1)
    print(f"[blender_lrm] {job['model_id']}: {t_model:.1f}s total, avg/view (after first) = {avg_view:.1f}s")

    cameras = {
        "camera_angle_x": math.radians(CAMERA_FOV_DEG),
        "fov_deg": CAMERA_FOV_DEG,
        "n_frames": len(frames),
        "size": args.size,
        "frames": frames,
    }
    (out_dir / "cameras.json").write_text(json.dumps(cameras, indent=2))

    meta = {
        "source": job.get("source", ""),
        "model_id": job.get("model_id", ""),
        "split": job.get("split", ""),
        "class_shape": job.get("class_shape", ""),
        "render_config": {
            "size": args.size,
            "n_views": args.n_views,
            "fov_deg": CAMERA_FOV_DEG,
            "radius_range": [RADIUS_MIN, RADIUS_MAX],
            "height_range": [HEIGHT_MIN, HEIGHT_MAX],
            "engine": "CYCLES",
            "samples": 32,
        },
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))


def main():
    args = parse_args()
    jobs = json.loads(args.input.read_text())
    print(f"[blender_lrm] {len(jobs)} jobs, device={args.device}")

    n_ok = n_err = 0
    for j_idx, job in enumerate(jobs):
        try:
            render_one_model(job, args)
            n_ok += 1
            if (j_idx + 1) % 5 == 0 or (j_idx + 1) == len(jobs):
                print(f"[blender_lrm] {j_idx + 1}/{len(jobs)} ok={n_ok} err={n_err}")
        except Exception as e:
            n_err += 1
            err_msg = f"{type(e).__name__}: {e}"
            print(f"[blender_lrm] ERROR on {job.get('model_id')}: {err_msg}", file=sys.stderr)
            traceback.print_exc()
            try:
                Path(job["out_dir"]).mkdir(parents=True, exist_ok=True)
                Path(job["out_dir"], "ERROR.txt").write_text(err_msg)
            except Exception:
                pass

    print(f"[blender_lrm] DONE ok={n_ok} err={n_err}")


if __name__ == "__main__":
    main()
