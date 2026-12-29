# -*- coding: utf-8 -*-
"""Render 6 fixed views of one STL with Blender 2.79 (headless).

Blender 2.79 ships Python 3.5, so no f-strings here.

Parameters come from environment variables (robust against Blender's argv
handling):

    RENDER_STL      input .stl
    RENDER_OUT      output directory
    RENDER_PREFIX   output file prefix
    RENDER_SIZE     image size (default 256)
    RENDER_LOG      log file (default <out>/<prefix>.log)

Views: elevation 60 deg, azimuth every 60 deg, Phong-like shading, black bg.
"""
import math
import os
import traceback

import bpy
from mathutils import Vector

stl_path = os.environ["RENDER_STL"]
out_dir = os.environ["RENDER_OUT"]
prefix = os.environ["RENDER_PREFIX"]
size = int(os.environ.get("RENDER_SIZE", "256"))
log_path = os.environ.get("RENDER_LOG",
                          os.path.join(out_dir, prefix + ".log"))

os.makedirs(out_dir, exist_ok=True)
log = open(log_path, "w", encoding="utf-8")


def say(msg):
    log.write(str(msg) + "\n")
    log.flush()


try:
    say("stl={} out={} prefix={} size={}".format(stl_path, out_dir, prefix, size))
    say("bpy {}".format(bpy.app.version_string))

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene

    bpy.ops.import_mesh.stl(filepath=stl_path)
    meshes = [o for o in scene.objects if o.type == "MESH"]
    say("objects: {}".format([o.name for o in meshes]))
    obj = meshes[0]

    scene.update()
    coords = [obj.matrix_world * v.co for v in obj.data.vertices]
    lo = Vector((min(c.x for c in coords), min(c.y for c in coords),
                 min(c.z for c in coords)))
    hi = Vector((max(c.x for c in coords), max(c.y for c in coords),
                 max(c.z for c in coords)))
    center = (lo + hi) / 2
    radius = max((hi - lo).length / 2, 1e-6)
    scale = 1.0 / radius
    obj.location = (obj.location - center) * scale
    obj.scale = (scale, scale, scale)
    scene.update()
    say("normalized radius={:.4f}".format(radius))

    mat = bpy.data.materials.new("mat")
    mat.diffuse_color = (0.65, 0.65, 0.70)
    mat.specular_intensity = 0.35
    mat.specular_hardness = 20
    obj.data.materials.append(mat)

    for name, energy, loc, rot in (
            ("key", 1.0, (3, -4, 5), (45, 0, 30)),
            ("fill", 0.45, (-4, -2, 2), (70, 0, -60))):
        ld = bpy.data.lamps.new(name, type="SUN")
        ld.energy = energy
        lamp = bpy.data.objects.new(name, ld)
        scene.objects.link(lamp)
        lamp.location = loc
        lamp.rotation_euler = tuple(math.radians(a) for a in rot)

    world = bpy.data.worlds.new("World")
    world.horizon_color = (0.0, 0.0, 0.0)
    world.zenith_color = (0.0, 0.0, 0.0)
    scene.world = world

    target = bpy.data.objects.new("target", None)
    scene.objects.link(target)
    target.location = (0, 0, 0)

    cam_data = bpy.data.cameras.new("cam")
    cam_data.lens = 50
    cam = bpy.data.objects.new("cam", cam_data)
    scene.objects.link(cam)
    con = cam.constraints.new("TRACK_TO")
    con.target = target
    con.track_axis = "TRACK_NEGATIVE_Z"
    con.up_axis = "UP_Y"
    scene.camera = cam

    scene.render.engine = "BLENDER_RENDER"
    scene.render.resolution_x = size
    scene.render.resolution_y = size
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"

    elev = math.radians(60.0)
    dist = 3.0
    for i in range(6):
        az = math.radians(60.0 * i)
        cam.location = (dist * math.cos(elev) * math.cos(az),
                        dist * math.cos(elev) * math.sin(az),
                        dist * math.sin(elev))
        scene.update()
        scene.render.filepath = os.path.join(out_dir,
                                             "{}.{}.png".format(prefix, i))
        bpy.ops.render.render(write_still=True)
        say("view {}: exists={}".format(
            i, os.path.exists(scene.render.filepath)))

    say("OK")
except Exception:
    say("FAILED\n" + traceback.format_exc())
finally:
    log.close()
