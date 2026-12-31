"""Chess board, carved pieces, table, candles and the playing hand, rendered with Cycles over a transparent background.
Runs inside Blender: blender -b -P blender_scene.py -- plan.json

The pieces keep much of this look in the final clip (their noise is low), so wood, wear and light are worth some care here.
"""
import json
import math
import sys

import bmesh
import bpy
import numpy as np
from mathutils import Euler, Matrix, Vector

plan = json.load(open(sys.argv[sys.argv.index("--") + 1]))
shapes = np.load(plan["shapes"])
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
TABLE = plan["table"]
PIECE, BOARD, TABLETOP, CANDLE, SLEEVE, HAND = 1, 100, 102, 103, 111, 110  # object numbers, read back by program.py


# ---------------------------------------------------------------- materials
class Nodes:
    """A Principled material and short names for the few nodes used here."""

    def __init__(self, name, **inputs):
        self.mat = bpy.data.materials.new(name)
        self.mat.use_nodes = True
        self.tree = self.mat.node_tree
        self.shader = next(n for n in self.tree.nodes if n.type == "BSDF_PRINCIPLED").inputs
        for k, v in inputs.items():
            self.shader[k.replace("_", " ")].default_value = v
        shift = self.new("ShaderNodeVectorMath")
        shift.operation = "ADD"
        rand = self.math("MULTIPLY", self.new("ShaderNodeObjectInfo").outputs["Random"], 37)
        self.link(self.new("ShaderNodeTexCoord").outputs["Object"], shift.inputs[0])
        self.link(rand, shift.inputs[1])
        self.coords = shift.outputs[0]

    def new(self, kind):
        return self.tree.nodes.new(kind)

    def link(self, a, b):
        self.tree.links.new(a, b)

    def math(self, op, a, b):
        n = self.new("ShaderNodeMath")
        n.operation = op
        for i, v in enumerate((a, b)):
            if isinstance(v, (int, float)):
                n.inputs[i].default_value = v
            else:
                self.link(v, n.inputs[i])
        return n.outputs[0]

    def noise(self, scale, stretch=(1, 1, 1), detail=6, distortion=0.0):
        m, t = self.new("ShaderNodeMapping"), self.new("ShaderNodeTexNoise")
        m.inputs["Scale"].default_value = stretch
        t.inputs["Scale"].default_value, t.inputs["Detail"].default_value, t.inputs["Distortion"].default_value = scale, detail, distortion
        self.link(self.coords, m.inputs[0])
        self.link(m.outputs[0], t.inputs["Vector"])
        return t.outputs[0]

    def ramp(self, x, lo, hi, c0=(0, 0, 0), c1=(1, 1, 1)):
        n = self.new("ShaderNodeValToRGB")
        e = n.color_ramp.elements
        e[0].position, e[1].position, e[0].color, e[1].color = lo, hi, (*c0, 1), (*c1, 1)
        self.link(x, n.inputs[0])
        return n.outputs[0]

    def mix(self, amount, a, b):
        n = self.new("ShaderNodeMix")
        n.data_type = "RGBA"
        for i, v in ((0, amount), (6, a), (7, b)):
            if isinstance(v, tuple):
                n.inputs[i].default_value = (*v, 1)
            else:
                self.link(v, n.inputs[i])
        return n.outputs[2]

    def bump(self, height, strength):
        n = self.new("ShaderNodeBump")
        n.inputs["Strength"].default_value, n.inputs["Distance"].default_value = strength, 0.02
        self.link(height, n.inputs["Height"])
        self.link(n.outputs[0], self.shader["Normal"])


def worn(name, lo, hi, vein, worn_edge, grain, rough, bump, coat, specular):
    """Old wood or stone: grain, veins, dirt in the grooves, rubbed edges, scratches, uneven polish."""
    m = Nodes(name, Coat_Weight=coat, Coat_Roughness=0.12, Specular_IOR_Level=specular)
    colour = m.ramp(m.noise(2.2, grain, 8, 0.6), 0.32, 0.68, lo, hi)
    colour = m.mix(m.ramp(m.noise(5, (1, 1, 0.35), 9, 2.2), 0.60, 0.66), colour, vein)
    ao = m.new("ShaderNodeAmbientOcclusion")
    ao.inputs["Distance"].default_value, ao.samples = 0.10, 6
    colour = m.mix(m.ramp(ao.outputs["AO"], 0.35, 0.85), tuple(0.3 * v for v in lo), colour)
    edge = m.ramp(m.new("ShaderNodeNewGeometry").outputs["Pointiness"], 0.515, 0.56)
    colour = m.mix(m.math("MULTIPLY", edge, m.ramp(m.noise(9), 0.42, 0.60)), colour, worn_edge)
    m.link(colour, m.shader["Base Color"])
    m.link(m.ramp(m.noise(3.5, detail=7), 0.30, 0.72, (rough[0],) * 3, (rough[1],) * 3), m.shader["Roughness"])
    scratches = m.ramp(m.noise(14, (6, 0.5, 1), 3, 0.3), 0.62, 0.66)
    m.bump(m.math("ADD", m.noise(26, grain, 6), scratches), bump)
    return m.mat


def cloth(name, lo, hi, scale, bump, sheen, **inputs):
    m = Nodes(name, Roughness=0.85, Specular_IOR_Level=0.15, Sheen_Weight=sheen)
    for k, v in inputs.items():
        m.shader[k.replace("_", " ")].default_value = v
    t = m.noise(scale, detail=8)
    m.link(m.ramp(t, 0.35, 0.65, lo, hi), m.shader["Base Color"])
    m.bump(t, bump)
    return m.mat


def skin(name, lo, hi):
    return cloth(name, lo, hi, 6, 0.12, 0, Roughness=0.48, Specular_IOR_Level=0.4, Subsurface_Weight=0.25, Subsurface_Radius=(0.12, 0.04, 0.02))


LONG = (5, 5, 0.55)
PALE = worn("boxwood", (0.50, 0.33, 0.15), (0.74, 0.56, 0.31), (0.27, 0.14, 0.05), (0.86, 0.72, 0.48), LONG, (0.20, 0.48), 0.22, 0.30, 0.5)
DARK = worn("ebony", (0.012, 0.008, 0.006), (0.040, 0.021, 0.013), (0.075, 0.034, 0.016), (0.23, 0.11, 0.05), LONG, (0.12, 0.40), 0.20, 0.55, 0.5)
MAPLE = worn("maple", (0.60, 0.41, 0.21), (0.74, 0.54, 0.31), (0.44, 0.27, 0.13), (0.66, 0.46, 0.24), (0.6, 9, 1), (0.58, 0.78), 0.10, 0, 0.10)
WALNUT = worn("walnut", (0.034, 0.013, 0.006), (0.066, 0.027, 0.012), (0.022, 0.010, 0.005), (0.066, 0.027, 0.012), (0.6, 9, 1), (0.58, 0.78), 0.10, 0, 0.10)
FRAME = worn("frame", (0.034, 0.013, 0.007), (0.066, 0.027, 0.013), (0.022, 0.009, 0.005), (0.10, 0.045, 0.02), (0.35, 8, 1), (0.28, 0.50), 0.12, 0.16, 0.22)
STONE = worn("stone", (0.07, 0.058, 0.05), (0.17, 0.14, 0.118), (0.03, 0.026, 0.024), (0.24, 0.20, 0.17), (1, 1, 1), (0.35, 0.80), 0.60, 0, 0.22)
WAX = Nodes("wax", Base_Color=(0.50, 0.30, 0.15, 1), Roughness=0.45).mat
FLAME = Nodes("flame", Base_Color=(0, 0, 0, 1), Emission_Color=(1, 0.50, 0.13, 1), Emission_Strength=28).mat
CLOTHES = dict(
    white=dict(
        hand=skin("old skin", (0.46, 0.22, 0.135), (0.60, 0.32, 0.21)),
        cuff=cloth("linen", (0.62, 0.56, 0.46), (0.78, 0.72, 0.62), 30, 0.2, 0.1),
        sleeve=cloth("wool", (0.115, 0.030, 0.016), (0.19, 0.055, 0.028), 38, 0.5, 0.6),
    ),
    black=dict(
        hand=skin("young skin", (0.50, 0.29, 0.20), (0.64, 0.40, 0.29)),
        cuff=cloth("satin", (0.10, 0.10, 0.12), (0.17, 0.17, 0.20), 20, 0.1, 0.3),
        sleeve=cloth("velvet", (0.016, 0.022, 0.070), (0.030, 0.042, 0.125), 2.5, 0.15, 0.12),
    ),
)


# ---------------------------------------------------------------- meshes
def curve(points, n=7):
    """Catmull-Rom curve through (radius, height) points."""
    p, out = np.array([points[0], *points, points[-1]], float), []
    for i in range(1, len(p) - 2):
        a, b, c, d = p[i - 1 : i + 3]
        for t in np.linspace(0, 1, n, endpoint=False):
            out.append(0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t * t + (3 * b - a - 3 * c + d) * t**3))
    return [tuple(q) for q in out] + [tuple(points[-1])]


def ball(r, z, start=-60):
    return [(max(0, r * math.cos(a)), z + r * math.sin(a)) for a in np.radians(np.linspace(start, 90, 16))]


def disc(r, z, t=0.036):
    round_edge = [(r - t / 2 + t / 2 * math.cos(a), z + t / 2 * math.sin(a)) for a in np.linspace(-1.4, 1.4, 7)]
    return [(r - 0.03, z - t / 2), *round_edge, (r - 0.03, z + t / 2)]


def foot(r):
    return [
        (0, 0), (r * 0.97, 0), (r, 0.015), *curve([(r, 0.055), (r * 0.985, 0.085), (r * 0.90, 0.10)]),
        *curve([(r * 0.90, 0.115), (r * 0.87, 0.155), (r * 0.74, 0.19), (r * 0.66, 0.20)]), (r * 0.66, 0.215),
    ]  # fmt: skip


PROFILE = dict(
    pawn=[*foot(0.255), *curve([(0.165, 0.215), (0.115, 0.29), (0.088, 0.38), (0.083, 0.47)]), *disc(0.150, 0.495), (0.085, 0.525),
          *ball(0.135, 0.655, -52)],
    rook=[*foot(0.295), *curve([(0.195, 0.215), (0.168, 0.33), (0.152, 0.48), (0.150, 0.60)]), *disc(0.205, 0.63),
          *curve([(0.158, 0.655), (0.165, 0.70), (0.205, 0.735)]), (0.215, 0.75), (0.215, 0.93), (0.205, 0.94), (0.150, 0.94),
          (0.145, 0.93), (0.145, 0.83), (0, 0.83)],
    bishop=[*foot(0.285), *curve([(0.185, 0.215), (0.128, 0.33), (0.092, 0.50), (0.085, 0.68)]), *disc(0.168, 0.71), *disc(0.130, 0.752),
            *curve([(0.082, 0.775), (0.118, 0.82), (0.142, 0.89), (0.130, 0.97), (0.088, 1.06), (0.030, 1.125)]), *ball(0.040, 1.155, -50)],
    queen=[*foot(0.335), *curve([(0.215, 0.215), (0.150, 0.36), (0.108, 0.60), (0.098, 0.90)]), *disc(0.195, 0.935), *disc(0.150, 0.980),
           *curve([(0.100, 1.005), (0.112, 1.10), (0.150, 1.22), (0.212, 1.335)]), (0.205, 1.35),
           *curve([(0.165, 1.325), (0.135, 1.375), (0.060, 1.405), (0.030, 1.41)]), *ball(0.050, 1.45, -50)],
    king=[*foot(0.350), *curve([(0.228, 0.215), (0.165, 0.36), (0.122, 0.62), (0.112, 0.97)]), *disc(0.208, 1.005), *disc(0.162, 1.052),
          *curve([(0.112, 1.08), (0.125, 1.17), (0.158, 1.29), (0.198, 1.385)]), (0.198, 1.41),
          *curve([(0.18, 1.42), (0.13, 1.46), (0.05, 1.485), (0.030, 1.49), (0, 1.49)])],
    knight=[*foot(0.300), (0.21, 0.225), (0, 0.232)],
)  # fmt: skip


def mesh(bm):
    me = bpy.data.meshes.new("m")
    bm.to_mesh(me)
    bm.free()
    return me


def lathe(profile, n=72):
    bm, rings = bmesh.new(), []
    for r, z in profile:
        angles = [2 * math.pi * k / n for k in range(n)] if r > 1e-5 else [0]
        rings.append([bm.verts.new((r * math.cos(a), r * math.sin(a), z)) for a in angles])
    for a, b in zip(rings, rings[1:]):
        for k in range(n):
            q = list(dict.fromkeys([a[k % len(a)], a[(k + 1) % len(a)], b[(k + 1) % len(b)], b[k % len(b)]]))
            if len(q) > 2 and not bm.faces.get(q):
                bm.faces.new(q)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return mesh(bm)


def box(size, at, rot=(0, 0, 0)):
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1)
    bm.transform(Matrix.Translation(at) @ Euler(rot).to_matrix().to_4x4() @ Matrix.Diagonal((*size, 1)))
    return mesh(bm)


def cut(me, tools, how="DIFFERENCE"):
    objs = [bpy.data.objects.new("t", m) for m in (me, *tools)]
    for o in objs:
        scene.collection.objects.link(o)
    for t in objs[1:]:
        m = objs[0].modifiers.new("cut", "BOOLEAN")
        m.object, m.operation, m.solver = t, how, "EXACT"
    bpy.context.view_layer.update()
    out = bpy.data.meshes.new_from_object(objs[0].evaluated_get(bpy.context.evaluated_depsgraph_get()))
    for o in objs:
        bpy.data.objects.remove(o)
    return out


def join(*meshes):
    bm = bmesh.new()
    for m in meshes:
        bm.from_mesh(m)
    return mesh(bm)


def from_arrays(v, f):
    me = bpy.data.meshes.new("m")
    me.from_pydata(v.tolist(), [], f.tolist())
    me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
    return me


def smooth(me, degrees):
    me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
    me.set_sharp_from_angle(angle=math.radians(degrees))
    return me


def add(name, me, materials, number, at=(0, 0, 0)):
    o = bpy.data.objects.new(name, me)
    scene.collection.objects.link(o)
    me.materials.clear()
    for m in materials:
        me.materials.append(m)
    o.pass_index, o.location = number, at
    return o


shape = {k: lathe(p) for k, p in PROFILE.items()}
shape["rook"] = cut(shape["rook"], [box((0.6, 0.062, 0.2), (0, 0, 0.955), (0, 0, k * math.pi / 3)) for k in range(3)])
shape["bishop"] = cut(shape["bishop"], [box((0.20, 0.30, 0.024), (0.105, 0, 0.985), (0, math.radians(-52), 0))])
notch = lambda a: box((0.09, 0.052, 0.09), (0.205 * math.cos(a), 0.205 * math.sin(a), 1.352), (0, 0, a))
shape["queen"] = cut(shape["queen"], [notch(2 * math.pi * k / 9) for k in range(9)])
cross = cut(box((0.050, 0.046, 0.20), (0, 0, 1.58)), [box((0.150, 0.046, 0.050), (0, 0, 1.605))], "UNION")
shape["king"] = join(shape["king"], cross)
shape["knight"] = join(shape["knight"], from_arrays(shapes["knight_v"], shapes["knight_f"]))

bm = bmesh.new()
for x in range(8):
    for y in range(8):
        bm.faces.new([bm.verts.new((x + a, y + b, 0)) for a, b in ((0, 0), (1, 0), (1, 1), (0, 1))])
squares = add("squares", mesh(bm), [MAPLE, WALNUT], BOARD)
for i, f in enumerate(squares.data.polygons):
    f.material_index = 1 - (i // 8 + i % 8) % 2  # a1 is dark


def slab(name, lo, hi, material, number, bevel):
    lo, hi = np.array(lo), np.array(hi)
    b = add(name, box(hi - lo, (hi + lo) / 2), [material], number).modifiers.new("bevel", "BEVEL")
    b.width, b.segments = bevel, 3


R = 0.55
slab("core", (0, 0, -0.3), (8, 8, -0.002), FRAME, BOARD, 0.001)
for i, (a, b) in enumerate([((-R, -R), (8 + R, 0)), ((-R, 8), (8 + R, 8 + R)), ((-R, 0), (0, 8)), ((8, 0), (8 + R, 8))]):
    slab(f"rim{i}", (*a, TABLE), (*b, 0.03), FRAME, BOARD, 0.02)
slab("table", (-2, -2, -1.5), (10, 10, TABLE), STONE, TABLETOP, 0.06)

pieces = {}
for i, name in enumerate(plan["names"]):
    colour, kind, _ = name.split("_")
    me = smooth(shape[kind].copy(), 60 if kind == "knight" else 38)
    pieces[name] = add(name, me, [PALE if colour == "white" else DARK], PIECE + i)
    pieces[name].rotation_euler[2] = math.radians(dict(knight=160, bishop=-99).get(kind, 51))
clothes = CLOTHES[plan["side"]]
player = {k: add(k, bpy.data.meshes.new(k), [clothes[k]], HAND if k == "hand" else SLEEVE) for k in ("hand", "cuff", "sleeve")}

# ---------------------------------------------------------------- light
candles = []
for i, (x, y, h, r) in enumerate([(9.55, 1.1, 0.95, 0.26), (9.75, 0.25, 0.55, 0.30), (9.6, 2.1, 0.5, 0.22), (9.55, 9.55, 0.75, 0.27), (8.95, 9.7, 0.42, 0.24)]):
    wax = [(0, 0), (r * 1.5, 0), (r * 1.4, 0.05), (r * 1.05, 0.10), (r, 0.2), (r * 0.97, h - 0.05), (r * 0.85, h), (r * 0.5, h - 0.04), (0, h - 0.05)]
    add(f"candle{i}", smooth(lathe(wax, 40), 38), [WAX], CANDLE, (x, y, TABLE))
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=20, v_segments=14, radius=1)
    flame = add(f"flame{i}", mesh(bm), [FLAME], CANDLE)
    light = bpy.data.lights.new(f"candle light{i}", "POINT")
    light.color, light.shadow_soft_size = (1, 0.50, 0.18), 0.10
    o = bpy.data.objects.new(light.name, light)
    scene.collection.objects.link(o)
    o.location = (x, y, TABLE + h + 0.25)
    candles.append((flame, light, Vector((x, y, TABLE + h - 0.05))))


def lamp(name, kind, direction, at=(0, 0, 0), **settings):
    light = bpy.data.lights.new(name, kind)
    for k, v in settings.items():
        setattr(light, k, v)
    o = bpy.data.objects.new(name, light)
    scene.collection.objects.link(o)
    o.location, o.rotation_euler = at, Vector(direction).to_track_quat("Z", "Y").to_euler()


az, el = math.radians(47), math.radians(16)
lamp("sun", "SUN", (math.cos(az) * math.cos(el), math.sin(az) * math.cos(el), math.sin(el)), energy=5, angle=math.radians(1.2), color=(1, 0.55, 0.24))
lamp("sky", "AREA", (-13, -3, 7), (-9, 1, 7), size=9, energy=1150, color=(0.66, 0.66, 0.95))
lamp("side", "AREA", (-2, 12, 5), (2, 16, 5), size=6, energy=500, color=(1, 0.62, 0.38))
scene.world = bpy.data.worlds.new("world")
scene.world.use_nodes = True
nodes, links = scene.world.node_tree.nodes, scene.world.node_tree.links
split, sky = nodes.new("ShaderNodeSeparateXYZ"), nodes.new("ShaderNodeValToRGB")
links.new(nodes.new("ShaderNodeTexCoord").outputs["Generated"], split.inputs[0])
links.new(split.outputs[2], sky.inputs[0])
links.new(sky.outputs[0], nodes["Background"].inputs[0])
nodes["Background"].inputs[1].default_value = 0.95
e = sky.color_ramp.elements
e[0].position, e[0].color, e[1].position, e[1].color = 0, (0.9, 0.36, 0.12, 1), 0.75, (0.05, 0.045, 0.12, 1)
e.new(0.25).color = (0.42, 0.17, 0.16, 1)

# ---------------------------------------------------------------- camera and render
camera = bpy.data.objects.new("camera", bpy.data.cameras.new("camera"))
scene.collection.objects.link(camera)
scene.camera = camera
lens = camera.data
lens.sensor_width, lens.lens, lens.clip_end = 36, plan["lens"], 400
lens.dof.use_dof, lens.dof.aperture_fstop, lens.dof.aperture_blades = True, 0.55, 9

r, c = scene.render, scene.cycles
r.engine, c.samples, c.seed, c.use_adaptive_sampling, c.adaptive_threshold = "CYCLES", plan["samples"], 7, True, 0.02
c.use_denoising, c.denoiser, c.max_bounces, c.diffuse_bounces, c.glossy_bounces = True, "OPENIMAGEDENOISE", 5, 3, 3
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
r.film_transparent, r.use_persistent_data = True, True
r.resolution_x, r.resolution_y, r.resolution_percentage = plan["width"], plan["height"], 100
scene.view_settings.view_transform, scene.view_settings.look, scene.view_settings.exposure = "AgX", "AgX - Medium High Contrast", 0.35
r.image_settings.file_format, r.image_settings.color_mode = "PNG", "RGBA"

# The object number of every pixel goes to numbers.npy.
scene.view_layers[0].use_pass_object_index = True
scene.use_nodes = True
tree = scene.node_tree
tree.nodes.clear()
layers, final, numbers = (tree.nodes.new(f"CompositorNode{k}") for k in ("RLayers", "Composite", "OutputFile"))
tree.links.new(layers.outputs["Image"], final.inputs["Image"])
tree.links.new(layers.outputs["IndexOB"], numbers.inputs[0])
numbers.base_path, numbers.file_slots[0].path = plan["out"], "id_"
numbers.format.file_format, numbers.format.color_mode, numbers.format.color_depth = "OPEN_EXR", "RGB", "16"
found = np.zeros((len(plan["frames"]), plan["height"], plan["width"]), np.uint8)

for f, row in enumerate(plan["frames"]):
    for name, at in row["pieces"].items():
        pieces[name].location = at
    for k, o in player.items():
        o.hide_render = f"{k}_v_{f}" not in shapes
        if not o.hide_render:
            old, o.data = o.data, from_arrays(shapes[f"{k}_v_{f}"], shapes[f"{k}_f_{f}"])
            o.data.materials.append(clothes[k])
            bpy.data.meshes.remove(old)
    camera.location = row["camera"]
    camera.rotation_euler = Vector(plan["view"]).to_track_quat("-Z", "Y").to_euler()
    lens.dof.focus_distance = row["focus"]
    t = plan["clock"] + f
    for i, (flame, light, at) in enumerate(candles):
        k = 1 + 0.16 * math.sin(0.55 * t + 2.1 * i) + 0.11 * math.sin(1.27 * t + 4.4 * i) + 0.07 * math.sin(2.3 * t + i)
        flame.scale = (0.055 * (2 - k), 0.055 * (2 - k), 0.17 * k)
        flame.location = at + Vector((0.025 * math.sin(0.43 * t + 1.7 * i), 0.02 * math.sin(0.61 * t + i), 0.16 * k))
        light.energy = 26 * k
    scene.frame_current = f
    r.filepath = f"{plan['out']}/{f:04d}.png"
    bpy.ops.render.render(write_still=True)
    exr = bpy.data.images.load(f"{plan['out']}/id_{f:04d}.exr")
    found[f] = np.array(exr.pixels, np.float32).reshape(plan["height"], plan["width"], -1)[::-1, :, 0].round()
    bpy.data.images.remove(exr)
np.save(f"{plan['out']}/numbers.npy", found)
