"""Rough coastal road, sea and car, rendered with Cycles. Runs inside Blender: blender -b -P blender_scene.py -- plan.json

The plan holds every position; nothing about the motion is decided here. Colours and light only need to be close to the
first frame, because the video model repaints all surfaces.
"""
import json
import math
import sys

import bpy
import mathutils as mu
import numpy as np

plan = json.load(open(sys.argv[sys.argv.index("--") + 1]))
S, ROAD, RIGHT = (np.array(plan[k]) for k in ("station", "road", "right"))
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene


def link(o):
    scene.collection.objects.link(o)
    return o


def material(name, colour, rough=0.5, metal=0.0, specular=0.5, coat=0.0, emit=None):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"].inputs
    b["Base Color"].default_value = (*colour, 1)
    b["Roughness"].default_value, b["Metallic"].default_value = rough, metal
    b["Specular IOR Level"].default_value, b["Coat Weight"].default_value = specular, coat
    if emit:
        b["Emission Color"].default_value, b["Emission Strength"].default_value = (*emit[0], 1), emit[1]
    return m


def node(m, kind, inputs=None, **attributes):
    n = m.node_tree.nodes.new("ShaderNode" + kind)
    for k, v in attributes.items():
        setattr(n, k, v)
    for k, v in (inputs or {}).items():
        if isinstance(v, bpy.types.NodeSocket):
            m.node_tree.links.new(v, n.inputs[k])
        else:
            n.inputs[k].default_value = v
    return n


def set_input(m, name, socket):
    m.node_tree.links.new(socket, m.node_tree.nodes["Principled BSDF"].inputs[name])


def mesh(name, verts, faces, materials, shade_smooth=True):
    me = bpy.data.meshes.new(name)
    me.from_pydata([tuple(map(float, v)) for v in verts], [], faces)
    for m in materials if isinstance(materials, list) else [materials]:
        me.materials.append(m)
    me.polygons.foreach_set("use_smooth", [shade_smooth] * len(me.polygons))
    return link(bpy.data.objects.new(name, me))


def road_point(s, offset):
    at = lambda a: np.stack([np.interp(s, S, a[:, i]) for i in (0, 1)], 1)
    return at(ROAD) + offset * at(RIGHT)


def ribbon(name, s, left, right, z, m):
    n = len(s)
    v = np.concatenate([np.c_[road_point(s, o), np.full(n, z)] for o in (left, right)])
    return mesh(name, v, [(i, i + n, i + n + 1, i + 1) for i in range(n - 1)], m)


def smoothstep(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


# ---------------------------------------------------------------- road and wall
asphalt, white = material("asphalt", (0.032, 0.034, 0.038), 0.62), material("white", (0.62, 0.60, 0.56), 0.6)
grain = node(asphalt, "TexNoise", {"Scale": 60})
set_input(asphalt, "Normal", node(asphalt, "Bump", {"Strength": 0.25, "Height": grain.outputs[0]}).outputs[0])
ribbon("road", S, -4.1, 4.1, 0, asphalt)
for side in (-1, 1):
    ribbon("edge", S, *sorted((side * 3.27, side * 3.42)), 0.012, white)
for k in np.arange(-15, 145, 3.6):
    ribbon("dash", np.linspace(k, k + 2.5, 5), -0.06, 0.06, 0.012, white)
rng, n = np.random.default_rng(0), len(S)
top = 0.85 + 0.05 * rng.standard_normal(n)
wall = [np.c_[road_point(S, o), z] for o, z in ((4.35, 0 * S), (4.35, top), (4.85, top), (4.85, 0 * S - 1))]
quads = [(j * n + i, (j + 1) * n + i, (j + 1) * n + i + 1, j * n + i + 1) for j in range(3) for i in range(n - 1)]
mesh("wall", np.concatenate(wall), quads, material("wall", (0.045, 0.036, 0.028), 0.9), False)

# ---------------------------------------------------------------- terrain: rock wall on the left, slope to the sea on the right
gx, gy = np.meshgrid(np.linspace(-90, 75, 420), np.linspace(-25, 190, 520))
G = np.c_[gx.ravel(), gy.ravel()]
near, side, station = np.full(len(G), 1e9), np.zeros(len(G)), np.zeros(len(G))
for s in np.arange(-18, 149, 1.0):
    p, right = road_point([s], 0)[0], road_point([s], 1)[0] - road_point([s], 0)[0]
    d = G - p
    r = np.hypot(*d.T)
    m = r < near
    near[m], side[m], station[m] = r[m], np.sign(d[m] @ right) * r[m], s
angle, freq = rng.uniform(0, 6.28, 26), np.geomspace(0.12, 3.2, 26)
bumps = 0.35 * sum(np.sin(G @ np.array([math.cos(a), math.sin(a)]) * f + a * 7) / f for a, f in zip(angle, freq))
rise = np.clip((-side - 5) * 1.7, 0, None)
rock_z = 12 * (1 - np.exp(-rise / 13)) + bumps * smoothstep((-side - 4.8) / 2) * 1.1
shoulder = np.where(station > 42, 17 * smoothstep((station - 42) / 14), 0) + 5.6
fall_z = -np.clip(side - 5, 0, None) * 0.22 - np.clip(side - shoulder, 0, None) * 2.2 + bumps * 0.35 * smoothstep((side - 5) / 3)
z = np.maximum(np.where(np.abs(side) < 4.9, -0.05, np.where(side < 0, rock_z, fall_z)), -45)
rows, cols = gx.shape
idx = np.arange(rows * cols).reshape(rows, cols)
faces = np.stack([idx[:-1, :-1], idx[:-1, 1:], idx[1:, 1:], idx[1:, :-1]], -1).reshape(-1, 4).tolist()
rock = material("rock", (0.1, 0.06, 0.03), 0.95)
terrain = mesh("terrain", np.c_[G, z], faces, rock)
grass = (smoothstep(bumps + 0.3) * np.where(side > 0, 0.9, 0.25))[:, None]
colour = np.array([0.15, 0.085, 0.045]) * (1 - grass) + np.array([0.085, 0.078, 0.016]) * grass
colour *= (0.75 + 0.35 * np.clip(bumps, -1, 1))[:, None]
layer = terrain.data.color_attributes.new("c", "FLOAT_COLOR", "POINT")
layer.data.foreach_set("color", np.c_[colour, np.ones(len(colour))].ravel().astype(np.float32))

coord = node(rock, "TexCoord").outputs["Object"]
tilt = node(rock, "Mapping", {"Vector": coord, "Scale": (1, 1, 2.2), "Rotation": (0.35, 0.2, 0)}).outputs[0]
strata = node(rock, "TexNoise", {"Vector": tilt, "Scale": 0.8, "Detail": 12, "Roughness": 0.72}).outputs[0]
cracks = node(rock, "TexVoronoi", {"Vector": tilt, "Scale": 1.1}).outputs[0]
ramp = node(rock, "ValToRGB", {"Fac": strata})
ramp.color_ramp.elements[0].position, ramp.color_ramp.elements[0].color = 0.36, (0.10, 0.09, 0.09, 1)
ramp.color_ramp.elements[1].position, ramp.color_ramp.elements[1].color = 0.66, (1.15, 1.1, 1.05, 1)
mix = node(rock, "Mix", {0: 0.85, 6: node(rock, "VertexColor", layer_name="c").outputs[0], 7: ramp.outputs[0]}, data_type="RGBA", blend_type="MULTIPLY")
set_input(rock, "Base Color", mix.outputs[2])
relief = node(rock, "Math", {0: strata, 1: cracks}).outputs[0]
set_input(rock, "Normal", node(rock, "Bump", {"Strength": 1.0, "Distance": 0.8, "Height": relief}).outputs[0])

# ---------------------------------------------------------------- sea, sky, sun
water = material("water", (0.10, 0.085, 0.07), 0.22, 0, 0.8)
sea = mesh("sea", [(-4000, -200, 0), (4000, -200, 0), (4000, 9000, 0), (-4000, 9000, 0)], [(0, 1, 2, 3)], water)
sea.location.z, sea.rotation_euler.x = -32, math.radians(4.2)
flat = node(water, "Mapping", {"Vector": node(water, "TexCoord").outputs["Object"], "Scale": (0.05, 0.16, 1)}).outputs[0]
waves = node(water, "TexNoise", {"Vector": flat, "Scale": 1.0, "Detail": 6}).outputs[0]
set_input(water, "Normal", node(water, "Bump", {"Strength": 0.8, "Distance": 3, "Height": waves}).outputs[0])

world = scene.world = bpy.data.worlds.new("sky")
world.use_nodes = True
up = node(world, "SeparateXYZ", {0: node(world, "TexCoord").outputs["Generated"]}).outputs[2]
ramp = node(world, "ValToRGB", {"Fac": up})
e = ramp.color_ramp.elements
e[0].position, e[0].color, e[1].position, e[1].color = 0.0, (0.75, 0.42, 0.20, 1), 0.8, (0.10, 0.13, 0.22, 1)
e.new(0.12).color, e.new(0.35).color = (0.85, 0.52, 0.27, 1), (0.38, 0.30, 0.30, 1)
back = world.node_tree.nodes["Background"].inputs
world.node_tree.links.new(ramp.outputs[0], back[0])
back[1].default_value = 1.5
sun = bpy.data.lights.new("sun", "SUN")
sun.energy, sun.color, sun.angle = 5.0, (1, 0.62, 0.30), 0.02
lamp = link(bpy.data.objects.new("sun", sun))
lamp.rotation_euler = (-mu.Vector((0.62, 0.76, 0.24))).to_track_quat("-Z", "Y").to_euler()

# ---------------------------------------------------------------- car: x forward, y left, origin on the ground
paint = material("paint", (0.62, 0.13, 0.022), 0.22, 0.55, 0.6, 1.0)
glass, dark = material("glass", (0.012, 0.014, 0.018), 0.06, 0, 0.9, 1.0), material("dark", (0.01, 0.01, 0.011))
tyre, rim = material("tyre", (0.012, 0.012, 0.012), 0.75), material("rim", (0.06, 0.06, 0.065), 0.3, 0.9)
red, lamp_ = material("red", (0.3, 0, 0), 0.3, emit=((1, 0.03, 0.01), 9)), material("lamp", (1, 1, 1), 0.3, emit=((1, 0.95, 0.85), 6))
car = link(bpy.data.objects.new("car", None))

# x, roof, half width, shoulder, roof half width, floor
SECTIONS = [(-2.24, 0.86, 0.86, 0.78, 0.62, 0.36), (-2.05, 0.93, 0.95, 0.83, 0.62, 0.20), (-1.5, 1.00, 0.99, 0.86, 0.60, 0.15),
            (-0.8, 1.10, 0.95, 0.78, 0.56, 0.13), (-0.1, 1.17, 0.91, 0.72, 0.55, 0.13), (0.55, 1.08, 0.92, 0.71, 0.56, 0.13),
            (1.15, 0.82, 0.95, 0.73, 0.62, 0.13), (1.75, 0.68, 0.95, 0.66, 0.62, 0.14), (2.15, 0.55, 0.86, 0.52, 0.55, 0.20),
            (2.3, 0.46, 0.66, 0.44, 0.42, 0.30)]  # fmt: skip
verts = []
for x, roof, half, shoulder, roof_half, floor in SECTIONS:
    right = [(0, floor), (half * 0.86, floor), (half * 0.97, floor + 0.16), (half, (floor + shoulder) / 2 + 0.05), (half * 0.98, shoulder - 0.03),
             (half * 0.90, shoulder), (roof_half, roof - 0.05), (roof_half * 0.6, roof - 0.01), (0, roof)]  # fmt: skip
    verts += [(x, y, z) for y, z in right + [(-y, z) for y, z in right[-2:0:-1]]]
m, k = 16, len(SECTIONS)
faces = [(i * m + j, i * m + (j + 1) % m, (i + 1) * m + (j + 1) % m, (i + 1) * m + j) for i in range(k - 1) for j in range(m)]
body = mesh("body", verts, faces + [tuple(range(m))[::-1], tuple((k - 1) * m + j for j in range(m))], [paint, glass, dark])
for i, p in enumerate(body.data.polygons):
    st, j = divmod(i, m)
    if i >= len(faces):
        p.material_index = 2 if i == len(faces) else 0
        continue
    j, x = min(j, m - 1 - j), (SECTIONS[st][0] + SECTIONS[st + 1][0]) / 2
    window = (j == 5 and -1.3 < x < 1.1) or (j in (6, 7) and (-2.0 < x < 0.2 or 0.5 < x < 1.1))
    p.material_index = 1 if window else 2 if j in (0, 1) else 0
round_ = body.modifiers.new("round", "SUBSURF")
round_.levels = round_.render_levels = 3
body.parent = car


def part(add, m, parent, scale=None, **kw):
    add(**kw)
    o = bpy.context.object
    o.data.materials.append(m)
    o.parent = parent
    if scale:
        o.scale = scale
    return o


cube, cylinder = bpy.ops.mesh.primitive_cube_add, bpy.ops.mesh.primitive_cylinder_add
for at, size, m in (((-2.225, 0, 0.73), (0.05, 1.62, 0.045), red), ((-2.17, 0, 0.56), (0.10, 1.55, 0.22), dark), ((-2.12, 0, 0.30), (0.2, 1.5, 0.16), dark),
                    ((2.12, 0.62, 0.56), (0.12, 0.3, 0.04), lamp_), ((2.12, -0.62, 0.56), (0.12, 0.3, 0.04), lamp_)):  # fmt: skip
    part(cube, m, car, size, size=1, location=at)
wheels = []
for x, y in ((-1.32, 0.84), (-1.32, -0.84), (1.36, 0.83), (1.36, -0.83)):
    pivot, hub = (link(bpy.data.objects.new(n, None)) for n in ("pivot", "hub"))
    pivot.parent, pivot.location, hub.parent = car, (x, y, 0.35), pivot
    lying = dict(rotation=(math.pi / 2, 0, 0), vertices=64)
    part(cylinder, tyre, hub, radius=0.35, depth=0.30, **lying).modifiers.new("b", "BEVEL").width = 0.03
    part(cylinder, dark, hub, radius=0.265, depth=0.305, **lying)
    for a in np.arange(10) * math.pi / 5:
        part(cube, rim, hub, (0.25, 0.32, 0.028), size=1, location=(0.13 * math.cos(a), 0, 0.13 * math.sin(a)), rotation=(0, -a, 0))
    wheels.append((pivot, hub, x > 0))

# ---------------------------------------------------------------- motion
lens = bpy.data.cameras.new("camera")
lens.sensor_width, lens.lens, lens.clip_end = 36, plan["focal"] / plan["width"] * 36, 20000
camera = scene.camera = link(bpy.data.objects.new("camera", lens))
camera.rotation_mode, last = "QUATERNION", None


def key(o, name, value, frame):
    setattr(o, name, value)
    o.keyframe_insert(name, frame=frame)


for i in range(len(plan["xy"])):
    f = i - 1
    key(car, "location", (*plan["xy"][i], 0), f)
    key(car, "rotation_euler", (0, 0, plan["yaw"][i]), f)
    for pivot, hub, front in wheels:
        key(pivot, "rotation_euler", (0, 0, plan["steer"][i] if front else 0), f)
        key(hub, "rotation_euler", (0, plan["spin"][i], 0), f)
    q = mu.Matrix(plan["axes"][i]).to_quaternion()
    q = -q if last is not None and q.dot(last) < 0 else q
    last = q
    key(camera, "location", plan["cam"][i], f)
    key(camera, "rotation_quaternion", q, f)
for action in bpy.data.actions:
    for curve in action.fcurves:
        for p in curve.keyframe_points:
            p.interpolation = "LINEAR"

# ---------------------------------------------------------------- render
r, c = scene.render, scene.cycles
r.engine, c.samples, c.use_denoising, c.denoiser, c.max_bounces, c.sample_clamp_indirect = "CYCLES", plan["samples"], True, "OPENIMAGEDENOISE", 5, 4
prefs = bpy.context.preferences.addons["cycles"].preferences
for kind in ("CUDA", "METAL", "HIP"):
    try:
        prefs.compute_device_type = kind
    except TypeError:
        continue
    prefs.get_devices()
    if any(d.type == kind for d in prefs.devices):
        c.device = "GPU"
        for d in prefs.devices:
            d.use = d.type == kind
        break
r.use_persistent_data, r.use_motion_blur, r.motion_blur_shutter = True, True, 0.4
scene.view_settings.view_transform, scene.view_settings.look, scene.view_settings.exposure = "AgX", "AgX - Medium High Contrast", 0.15
r.resolution_x, r.resolution_y, r.resolution_percentage, r.fps = plan["width"], plan["height"], 100, 24
r.image_settings.file_format, r.filepath = "PNG", plan["out"] + "/####"
scene.frame_start, scene.frame_end = 0, plan["frames"] - 1
bpy.ops.render.render(animation=True)
