"""Overgrown ruins, a gate and the valley behind it, all made of boxes, tubes and leaf cards. Runs inside Blender:
blender -b -P blender_scene.py -- plan.json

The plan holds the camera and the vertices of the walker for every frame. Sizes and places of the big stones matter,
because the camera moves between them; their surfaces do not, the video model paints those again.
"""
import json
import math
import sys

import bpy
import numpy as np
from mathutils import Matrix, Vector

plan = json.load(open(sys.argv[sys.argv.index("--") + 1]))
walker = np.load(plan["walker"])
camera_at, path = np.array(plan["camera"]), np.array(plan["path"])
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
rng = np.random.default_rng(5)
TAU = 2 * math.pi


# ---------------------------------------------------------------- materials
def material(name, colour, rough=0.8, vary=0.3, scale=6.0, bump=0.0, moss=0.0, cracks=0.0, wet=False, see_through=0.0):
    """One colour with noise in it; `moss` grows on what faces up, `cracks` is the size of flagstones."""
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    tree = m.node_tree
    surface = tree.nodes["Principled BSDF"]

    def node(kind, **values):
        """Values are properties of the node, inputs by name ("_" for a space), or inputs by number (i0, i1, ...)."""
        n = tree.nodes.new("ShaderNode" + kind)
        for k, v in values.items():
            socket = n.inputs[int(k[1:])] if k[0] == "i" and k[1:].isdigit() else n.inputs.get(k.replace("_", " "))
            if socket is None:
                setattr(n, k, v)
            elif isinstance(v, bpy.types.NodeSocket):
                tree.links.new(v, socket)
            else:
                socket.default_value = v
        return n

    def ramp(value, a, b, low=0.0, high=1.0):
        n = tree.nodes.new("ShaderNodeMapRange")
        n.interpolation_type = "SMOOTHSTEP"
        tree.links.new(value, n.inputs[0])
        for i, x in enumerate((a, b, low, high), 1):
            n.inputs[i].default_value = x
        return n.outputs[0]

    def mixed(factor, a, b, blend="MIX"):
        n = tree.nodes.new("ShaderNodeMix")
        n.data_type, n.blend_type = "RGBA", blend
        for i, x in ((0, factor), (6, a), (7, b)):
            if isinstance(x, bpy.types.NodeSocket):
                tree.links.new(x, n.inputs[i])
            else:
                n.inputs[i].default_value = x
        return n.outputs[2]

    where = node("NewGeometry")
    noise = lambda s, detail=9.0: node("TexNoise", Vector=where.outputs["Position"], Scale=s, Detail=detail, Roughness=0.65).outputs[0]
    rgb = lambda c, k=1.0: (*[x * k for x in c], 1)
    fine, height = noise(scale), noise(scale * 2.5)
    tone = mixed(ramp(fine, 0.32, 0.68), rgb(colour, 1 - vary), rgb(colour, 1 + vary))
    tone = mixed(ramp(noise(0.5), 0.40, 0.62), tone, mixed(1.0, tone, (0.72, 0.68, 0.62, 1), "MULTIPLY")) if bump else tone
    if cracks:
        bent = node("TexNoise", Vector=where.outputs["Position"], Scale=0.7, Detail=3.0).outputs["Color"]
        at = node("VectorMath", operation="MULTIPLY_ADD", i0=bent, i1=(0.9, 0.9, 0), i2=where.outputs["Position"]).outputs[0]
        slabs = node("TexBrick", Vector=at, Scale=1.0, Mortar_Size=0.022, Mortar_Smooth=0.6, Brick_Width=1.5 * cracks, Row_Height=cracks, offset=0.37, squash=1.35, squash_frequency=3)
        gap = ramp(slabs.outputs["Fac"], 0.75, 0.1)
        tone, height = mixed(gap, (0.012, 0.014, 0.008, 1), tone), node("Math", operation="MULTIPLY", i0=height, i1=gap).outputs[0]
    if moss:
        up = node("SeparateXYZ", Vector=where.outputs["Normal"]).outputs[2]
        grown = node("Math", operation="ADD", i0=node("Math", operation="MULTIPLY", i0=up, i1=0.3).outputs[0], i1=noise(1.6)).outputs[0]
        tone = mixed(ramp(grown, 0.88 - 0.4 * moss, 1.02 - 0.4 * moss), tone, (0.040, 0.050, 0.012, 1))
    tree.links.new(tone, surface.inputs["Base Color"])
    surface.inputs["Roughness"].default_value = rough
    if wet:
        damp = noise(0.55, 5.0)
        tree.links.new(ramp(damp, 0.50, 0.58, rough, 0.12), surface.inputs["Roughness"])
    if bump:
        b = node("Bump", Height=height, Strength=bump, Distance=0.05)
        tree.links.new(b.outputs[0], surface.inputs["Normal"])
    if see_through:
        light = node("BsdfTranslucent", Color=tone)
        both = node("MixShader", i0=see_through, i1=surface.outputs[0], i2=light.outputs[0])
        tree.links.new(both.outputs[0], tree.nodes["Material Output"].inputs[0])
    return m


def glowing(name, colour, strength, opaque=None):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    n, link = m.node_tree.nodes, m.node_tree.links
    n.clear()
    out, light = n.new("ShaderNodeOutputMaterial"), n.new("ShaderNodeEmission")
    light.inputs[0].default_value, light.inputs[1].default_value = (*colour, 1), strength
    link.new(light.outputs[0], out.inputs[0])
    if opaque is not None:
        mix = n.new("ShaderNodeMixShader")
        mix.inputs[0].default_value = opaque
        link.new(n.new("ShaderNodeBsdfTransparent").outputs[0], mix.inputs[1])
        link.new(light.outputs[0], mix.inputs[2])
        link.new(mix.outputs[0], out.inputs[0])
    return m


STONE = material("stone", (0.215, 0.185, 0.140), 0.85, 0.35, 5, 0.55, moss=0.55)
PAVING = material("paving", (0.165, 0.145, 0.115), 0.55, 0.35, 4, 0.5, moss=0.18, cracks=1.15, wet=True)
FAR = material("far stone", (0.23, 0.195, 0.14), 0.9, 0.35, 0.4, 0.7, moss=0.75)
EARTH = material("earth", (0.060, 0.072, 0.024), 0.95, 0.5, 0.25, 0.8)
IVY = material("ivy", (0.030, 0.068, 0.015), 0.5, 0.6, 9, see_through=0.22)
FERN = material("fern", (0.070, 0.115, 0.020), 0.55, 0.5, 5, see_through=0.35)
WOOD = material("wood", (0.055, 0.038, 0.024), 0.9, 0.4, 7, 0.6)
WATER = material("water", (0.026, 0.024, 0.020), 0.03, 0.0)
CLOTHES = dict(
    trousers=material("trousers", (0.022, 0.026, 0.034), 0.85, 0.25, 40), boot=material("boot", (0.034, 0.018, 0.011), 0.6, 0.4, 30, 0.15),
    shoe=material("shoe", (0.028, 0.015, 0.009), 0.6, 0.4, 30, 0.15), sleeve=material("sleeve", (0.045, 0.034, 0.026), 0.9, 0.25, 40),
    shirt=material("shirt", (0.10, 0.08, 0.06), 0.9, 0.25, 40), hand=material("skin", (0.40, 0.23, 0.15), 0.5, 0.08), cloak=material("cloak", (0.110, 0.012, 0.012), 0.92, 0.3, 26, 0.2),
    hair=material("hair", (0.034, 0.017, 0.010), 0.5, 0.5, 60, 0.4), collar=material("collar", (0.100, 0.012, 0.012), 0.92, 0.3, 26, 0.2),
    pack=material("pack", (0.120, 0.060, 0.027), 0.55, 0.45, 22, 0.2), roll=material("roll", (0.150, 0.140, 0.120), 0.95, 0.3, 45, 0.3), strap=material("strap", (0.060, 0.030, 0.015), 0.5, 0.3, 30),
)  # fmt: skip
CLOTHES.update(face=CLOTHES["hand"], knot=CLOTHES["hair"], tail=CLOTHES["hair"], flap=CLOTHES["pack"], pocket=CLOTHES["pack"], buckle=CLOTHES["strap"])


# ---------------------------------------------------------------- building blocks
def add(name, vertices, faces, m, smooth_=False, bevel=0.0):
    me = bpy.data.meshes.new(name)
    me.from_pydata(np.asarray(vertices, float).tolist(), [], [tuple(map(int, f)) for f in faces])
    me.materials.append(m)
    me.polygons.foreach_set("use_smooth", [smooth_] * len(me.polygons))
    o = bpy.data.objects.new(name, me)
    scene.collection.objects.link(o)
    if bevel:
        b = o.modifiers.new("worn edges", "BEVEL")
        b.width, b.segments, b.limit_method = bevel, 2, "ANGLE"
    return o


def rotated(angle):
    return np.array([[math.cos(angle), -math.sin(angle), 0], [math.sin(angle), math.cos(angle), 0], [0, 0, 1]])


CORNERS = np.array([[x, y, z] for x in (-0.5, 0.5) for y in (-0.5, 0.5) for z in (-0.5, 0.5)])
SIDES = np.array([(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)])


class Blocks:
    """Many slightly uneven stone blocks in one object."""

    def __init__(self):
        self.shapes = []

    def block(self, centre, size, angle=0.0, uneven=0.02):
        shape = CORNERS * size + rng.normal(0, uneven, (8, 3)) * np.minimum(1, size)
        self.shapes.append(shape @ rotated(angle).T + centre)

    def wall(self, a, b, height, thick, course, top=None, doors=(), base=0.0, long=(1.0, 1.9)):
        """Courses of blocks from a to b. `top(u)` is the broken upper edge, doors are (from, to, height where the arch starts)."""
        a, b = np.array(a, float), np.array(b, float)
        length = np.hypot(*(b - a))
        along = (b - a) / length
        z, odd = 0.0, False
        while z < height:
            h, x = course * rng.uniform(0.88, 1.12), -rng.uniform(0, 0.8) if odd else 0.0
            while x < length:
                w = rng.uniform(*long)
                pieces, x = [(max(x, 0), min(x + w, length))], x + w
                for left, right, spring in doors:
                    r, rise = (right - left) / 2, z + h / 2 - spring
                    half = r if rise < 0 else math.sqrt(max(r * r - rise * rise, 0))
                    middle = (left + right) / 2
                    if half:
                        pieces = [q for p, e in pieces for q in ((p, min(e, middle - half)), (max(p, middle + half), e))]
                for p, e in pieces:
                    u = (p + e) / 2
                    if e - p > 0.1 and not (top and z + h / 2 > top(u / length)):
                        c = a + along * u + np.array([-along[1], along[0]]) * rng.normal(0, 0.028)
                        self.block((*c, base + z + h / 2), (e - p - 0.015, thick, h - 0.015), math.atan2(along[1], along[0]))
            z, odd = z + h, not odd

    def arch(self, centre, radius, thick, spring, wide, count=15):
        for a in (np.arange(count) + 0.5) * math.pi / count:
            r = radius + wide / 2
            s = CORNERS * (math.pi * r / count - 0.012, thick, wide)
            c, d = math.cos(a - math.pi / 2), math.sin(a - math.pi / 2)
            s = np.stack([s[:, 0] * c - s[:, 2] * d, s[:, 1], s[:, 0] * d + s[:, 2] * c], -1)
            self.shapes.append(s + [centre[0] + r * math.cos(a), centre[1], spring + r * math.sin(a)])

    def done(self, name, m, bevel=0.035):
        faces = (SIDES[None] + 8 * np.arange(len(self.shapes))[:, None, None]).reshape(-1, 4)
        return add(name, np.concatenate(self.shapes), faces, m, bevel=bevel)


def column(x, y, radius, height):
    """Fluted drums on a square foot, with a capital."""
    n, rings, faces, z, stones = 96, [], [], 0.52, Blocks()
    stones.block((x, y, 0.16), (3 * radius, 3 * radius, 0.32))
    stones.block((x, y, 0.42), (2.65 * radius, 2.65 * radius, 0.2))
    a = np.linspace(0, TAU, n, endpoint=False)
    while z < height:
        h, shift, spin = 1.15 * rng.uniform(0.85, 1.15), rng.normal(0, 0.02, 2), rng.uniform(0, 0.06)
        k = len(rings) * n
        for up, s in ((0, 0.975), (0.04, 1), (h - 0.04, 1), (h, 0.975)):
            r = radius * (1 - 0.07 * z / height) * s * (1 - 0.055 * np.abs(np.cos(8 * (a + spin))) ** 3)
            rings.append(np.stack([x + shift[0] + r * np.cos(a), y + shift[1] + r * np.sin(a), np.full(n, z + up)], -1))
        faces += [(k + i * n + j, k + i * n + (j + 1) % n, k + (i + 1) * n + (j + 1) % n, k + (i + 1) * n + j) for i in range(3) for j in range(n)]
        z += h
    stones.block((x, y, z + 0.14), (2.5 * radius, 2.5 * radius, 0.28))
    stones.block((x, y, z + 0.42), (3.1 * radius, 3.1 * radius, 0.3))
    add("column", np.concatenate(rings), faces, STONE)
    stones.done("column foot", STONE)


# ---------------------------------------------------------------- plants
LEAF = np.array([[0, 0, 0], [-0.42, -0.35, 0.10], [-0.30, -0.85, 0.05], [0, -1.15, -0.08], [0.30, -0.85, 0.05], [0.42, -0.35, 0.10]])
leaf_points = []


def leaves_at(points, size):
    n = len(points)
    s = size * rng.uniform(0.55, 1.25, n)[:, None, None] * LEAF
    tilt, spin = rng.uniform(0.1, 1.25, n)[:, None], rng.uniform(0, TAU, n)[:, None]
    y, z = s[..., 1] * np.cos(tilt) - s[..., 2] * np.sin(tilt), s[..., 1] * np.sin(tilt) + s[..., 2] * np.cos(tilt)
    return np.stack([s[..., 0] * np.cos(spin) - y * np.sin(spin), s[..., 0] * np.sin(spin) + y * np.cos(spin), z], -1) + points[:, None]


def leaf_mesh(name, leaves, m, link=True):
    b = 6 * np.arange(len(leaves))[:, None]
    faces = np.concatenate([b + [0, 1, 2, 3], b + [0, 3, 4, 5]])
    me = bpy.data.meshes.new(name)
    me.vertices.add(leaves.size // 3)
    me.vertices.foreach_set("co", leaves.astype(np.float32).ravel())
    me.loops.add(faces.size)
    me.loops.foreach_set("vertex_index", faces.astype(np.int32).ravel())
    me.polygons.add(len(faces))
    me.polygons.foreach_set("loop_start", np.arange(0, faces.size, 4, dtype=np.int32))
    me.update(calc_edges=True)
    me.materials.append(m)
    if link:
        scene.collection.objects.link(bpy.data.objects.new(name, me))
    return me


def curtain(a, b, top, strands, shortest, longest, out):
    """Ivy hanging down from an edge."""
    a, b = np.array(a, float), np.array(b, float)
    for _ in range(strands):
        length = rng.uniform(shortest, longest) * rng.uniform(0.5, 1)
        m = max(int(length * 38), 4)
        sway = np.cumsum(rng.normal(0, 0.012, (m, 2)), 0) + a + (b - a) * rng.uniform() + np.array(out) * 0.09
        p = np.c_[sway, top - length * np.linspace(0, 1, m)]
        leaf_points.append((np.repeat(p, 2, 0) + rng.normal(0, 0.06, (2 * m, 3)), 0.085))


def climbing(a, b, low, high, count, out, off=0.0):
    """Ivy on a wall, in clumps."""
    a, b = np.array(a, float), np.array(b, float)
    clumps = rng.uniform(0, 1, (count // 220, 2))
    q = clumps[rng.integers(0, len(clumps), count)] + rng.normal(0, 0.11, (count, 2)) * [min(1.6, 4.8 / np.hypot(*(b - a))), 1]
    q = np.clip(q, -0.02, 1.02)
    p = a + (b - a) * q[:, :1] + np.outer(rng.uniform(off, off + 0.1, count), out)
    leaf_points.append((np.c_[p, low + (high - low) * q[:, 1]], 0.09))


def fern_mesh(name):
    """A crown of arching fronds with two rows of narrow leaflets."""
    cards = []
    for a in np.linspace(0, TAU, 15, endpoint=False) + rng.normal(0, 0.15, 15):
        long, lift = rng.uniform(0.6, 1.0), rng.uniform(0.9, 1.35)
        s = np.linspace(0.12, 1, 26)
        stem = np.stack([long * s * math.cos(lift * 0.5), 0 * s, long * (lift * s - 0.95 * s**2)], -1)
        for side in (-1, 1):
            size = 0.24 * long * np.sin(np.pi * np.clip(s * 0.93 + 0.07, 0, 1)) ** 0.8
            card = np.zeros((26, 6, 3))
            for i, (u, v) in enumerate(((0, 0), (0.25, 0.10), (0.7, 0.07), (1, 0.03), (0.7, -0.05), (0.25, -0.08))):
                card[:, i] = stem + np.stack([size * (0.35 * u + 0.8 * v), side * size * u, -0.25 * size * u], -1)
            cards.append(card @ rotated(a).T)
    return leaf_mesh(name, np.concatenate(cards), FERN, link=False)


def bush_mesh(name, count, flat):
    p = rng.normal(0, 1, (count, 3))
    p *= (rng.uniform(0.75, 1, count) / np.linalg.norm(p, axis=1))[:, None]
    lumps = 1 + 0.25 * np.sin(4 * p[:, :1] + 1) * np.cos(5 * p[:, 1:2])
    return leaf_mesh(name, leaves_at(p * lumps * [1, 1, flat] + [0, 0, flat], 0.16), FERN if flat < 0.5 else IVY, link=False)


def rock_mesh(name):
    a, b = np.meshgrid(np.linspace(0, TAU, 40, endpoint=False), np.linspace(0.02, math.pi - 0.02, 24))
    d = np.stack([np.sin(b) * np.cos(a), np.sin(b) * np.sin(a), np.cos(b)], -1).reshape(-1, 3)
    cuts = rng.normal(0, 1, (16, 3))
    cuts /= np.linalg.norm(cuts, axis=1, keepdims=True)
    r = np.minimum((rng.uniform(0.62, 0.95, 16) / np.maximum(d @ cuts.T, 1e-3)).min(1), 1.05)
    i = np.arange(23 * 40).reshape(23, 40)
    faces = np.stack([i, i + 40, np.roll(i, -1, 1) + 40, np.roll(i, -1, 1)], -1).reshape(-1, 4)
    o = add(name, d * r[:, None] * [1, 0.8, 0.62], faces, STONE)
    scene.collection.objects.unlink(o)
    return o.data


def put(me, x, y, z, size, angle=0.0, stretch=1.0):
    o = bpy.data.objects.new(me.name, me)
    scene.collection.objects.link(o)
    o.matrix_world = Matrix.Translation((x, y, z)) @ Matrix.Rotation(angle, 4, "Z") @ Matrix.Diagonal((size, size, size * stretch, 1))


def tree(x, y, z, height, seed):
    """A bent trunk with flat crowns of leaves."""
    r = np.random.default_rng(seed)
    curve = bpy.data.curves.new("trunk", "CURVE")
    curve.dimensions, curve.bevel_depth, curve.bevel_resolution = "3D", 1, 3
    curve.materials.append(WOOD)
    s = np.linspace(0, 1, 9)
    lean, foot = r.normal(0, 0.12, 2), np.array([x, y, z])
    trunk = foot + height * np.stack([lean[0] * s + 0.04 * np.sin(5 * s), lean[1] * s, 0.72 * s], -1)
    limbs = [(trunk, 0.045)]
    for a in np.arange(6) * TAU / 6 + r.uniform(0, 1):
        end = trunk[-1] + height * r.uniform(0.22, 0.42) * np.array([math.cos(a), math.sin(a), r.uniform(0.3, 0.75)])
        limbs.append((trunk[6] + (end - trunk[6]) * np.linspace(0, 1, 5)[:, None] ** [[1, 1, 0.7]], 0.018))
        put(crown, *(end - [0, 0, 0.05 * height]), height * r.uniform(0.17, 0.27), r.uniform(0, 6))
    for p, thick in limbs:
        line = curve.splines.new("POLY")
        line.points.add(len(p) - 1)
        line.points.foreach_set("co", np.c_[p, np.ones(len(p))].ravel())
        line.points.foreach_set("radius", np.linspace(thick, thick * 0.4, len(p)) * height)
    scene.collection.objects.link(bpy.data.objects.new("trunk", curve))


ferns, rocks = [fern_mesh(f"fern{i}") for i in range(4)], [rock_mesh(f"rock{i}") for i in range(4)]
bush, crown = bush_mesh("bush", 2600, 0.7), bush_mesh("crown", 1700, 0.32)

# ---------------------------------------------------------------- floor and puddles
gx, gy = np.meshgrid(np.linspace(-46, 46, 231), np.linspace(-14, 60, 186))
drop = np.clip((gy - 25) / 12, 0, 1)
gz = -11 * drop**1.3 + 0.10 * np.clip(np.abs(gx + 1.5) - 5.5, 0, 6) * (1 + 0.5 * np.sin(0.9 * gx) * np.cos(0.7 * gy)) * (gy < 24)
i = np.arange(gx.size).reshape(gx.shape)
add("floor", np.stack([gx, gy, gz], -1).reshape(-1, 3), np.stack([i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1]], -1).reshape(-1, 4), PAVING, True)
add("valley floor", [(-400, 36, -11), (500, 36, -11), (500, 700, -11), (-400, 700, -11)], [(0, 1, 2, 3)], EARTH)
a = np.linspace(0, TAU, 72, endpoint=False)
for k, (x, y, rx, ry) in enumerate(((-2.05, 1.25, 1.35, 0.68), (-3.3, 4.6, 0.75, 0.5), (-1.6, 6.2, 0.9, 0.4), (-2.2, 15.2, 1.5, 0.8), (0.4, 18.5, 1.6, 0.9))):
    r = 1 + 0.13 * np.sin(2 * a + k + 1) + 0.10 * np.sin(3 * a + 2 * k + 2) + 0.06 * np.sin(7 * a + k)
    add("puddle", np.stack([x + rx * r * np.cos(a), y + ry * r * np.sin(a), np.full(72, 0.012)], -1), [range(72)], WATER)

# ---------------------------------------------------------------- the hall: right wall, gate, columns on the left
RIGHT, GATE = np.array([[2.95, -4.5], [2.85, 11.2]]), (-2.6, 11.8)
b = Blocks()
b.wall(*RIGHT, 10, 1.5, 0.66, lambda u: 8.2 + math.sin(9 * u + 1) + 0.7 * math.sin(23 * u))
for centre, size in (((1.75, 9.4, 3.6), (0.7, 1.1, 7.2)), ((1.7, 9.4, 0.35), (1.0, 1.4, 0.7)), ((2.35, 1.35, 0.30), (1.0, 1.1, 0.62))):
    b.block(centre, size)
b.done("right wall", STONE)
b = Blocks()
b.wall((-11, GATE[1]), (3.4, GATE[1]), 11, 1.6, 0.74, lambda u: 9 + 0.9 * math.sin(8 * u) + 0.6 * math.sin(21 * u), [(GATE[0] + 11 - 1.43, GATE[0] + 11 + 1.43, 3.42)], long=(1.1, 2.1))
b.arch(GATE, 1.43, 1.9, 3.42, 0.7)
b.wall((3.4, GATE[1]), (10, GATE[1] + 1.5), 8, 1.5, 0.74, lambda u: 6 - 3.5 * u + 0.6 * math.sin(19 * u))
b.done("gate", STONE, 0.05)
for x, y, r in ((-4.95, 4.7, 0.52), (-5.35, 7.3, 0.54), (-5.3, 9.7, 0.50), (-5.05, 1.1, 0.52), (-5.1, -2.6, 0.52)):
    column(x, y, r, 7.6)
b = Blocks()
for y in (-3.3, -1.35, 0.55, 2.45, 4.35, 6.25, 8.1, 9.9):
    b.block((-5.15, y, 8.7), (1.25, 1.85, 0.75))
b.wall((-11.5, -6), (-11.5, 11), 3.2, 1.4, 0.7, lambda u: 1.6 + 0.6 * math.sin(7 * u + 2) + 0.5 * math.sin(17 * u))
b.done("left ruin", STONE, 0.05)
for x, y, z, s in ((-7.4, 5.9, 0.1, 0.9), (-4.0, 9.9, 0.05, 0.5), (-4.7, 14.6, 0.1, 0.9), (2.6, 15.0, 0.1, 0.9), (4.4, 18.6, 0.2, 1.3), (-6.1, 17.2, 0.1, 0.9), (1.95, 1.3, 0.1, 0.42)):
    put(rocks[rng.integers(4)], x, y, z, s, rng.uniform(0, 6))

along = lambda u: RIGHT[0] + (RIGHT[1] - RIGHT[0]) * u - [0.78, 0]
for u0, u1, n, longest in ((0.18, 0.42, 90, 5.5), (0.44, 0.60, 50, 4.2), (0.70, 0.98, 70, 5.0)):
    curtain(along(u0), along(u1), 8.0, n, 1.5, longest, (-1, 0))
climbing(along(0.20), along(0.45), 0.2, 7, 13000, (-1, 0))
climbing(along(0.68), along(1.0), 0.2, 7, 12000, (-1, 0))
front = lambda x: (x, GATE[1] - 0.82)
for x0, x1, n, short, longest in ((-10, -4.3, 60, 2, 6), (-4.2, -1.0, 60, 1.2, 3), (-0.9, 2, 60, 2, 7)):
    curtain(front(x0), front(x1), 8.5, n, short, longest, (0, -1))
for x0, x1, low, n in ((-10, -4.4, 0.3, 7000), (-1.0, 2.0, 0.3, 9000), (-4.2, -1.0, 5.6, 3000)):
    climbing(front(x0), front(x1), low, 8, n, (0, -1), 0.12)
curtain((-4.6, -3.8), (-4.6, 2.4), 8.3, 60, 0.8, 3.5, (1, 0))
curtain((-5.05, 0.55), (-4.5, 1.2), 7.5, 40, 3, 7, (0.8, -0.6))
leaf_mesh("ivy", np.concatenate([leaves_at(p, s) for p, s in leaf_points]), IVY)
shade = add("shade", [(1.62, -3.2, -0.1), (1.62, 2.75, -0.1), (1.62, 2.75, 9.5), (1.62, -3.2, 9.5)], [(0, 1, 2, 3)], STONE)
shade.visible_camera = shade.visible_glossy = shade.visible_diffuse = False  # keeps the nearest ivy out of the sun


def scatter(me, count, xs, ys, sizes, clear):
    """Plants anywhere in an area, but not where the walker or the camera passes."""
    for _ in range(count):
        x, y, m = rng.uniform(*xs), rng.uniform(*ys), me[rng.integers(len(me))]
        free = min(np.hypot(*(path - [x, y]).T).min(), np.hypot(*(camera_at[:, :2] - [x, y]).T).min() * 1.15)
        if free > clear and not (x > 2 and y < 11.2) and not 10.7 < y < 12.9:
            put(m, x, y, 0, rng.uniform(*sizes), rng.uniform(0, 6))


scatter(ferns, 220, (-10.5, -4.4), (-4, 10.6), (0.5, 1.0), 1.2)
scatter(ferns, 60, (1.45, 1.95), (-1, 10), (0.35, 0.7), 0.9)
scatter([bush], 40, (-10.8, -6.2), (-5, 10.5), (0.4, 0.9), 1.6)
scatter(ferns, 120, (-13, 12), (13, 24.5), (0.5, 1.0), 1.9)
scatter([bush], 60, (-14, 14), (13.5, 25), (0.4, 0.9), 3.0)

# ---------------------------------------------------------------- the valley: cliff, waterfall, temple, forest
b, r = Blocks(), np.random.default_rng(5)
for _ in range(420):
    s = r.uniform(-1, 1)
    z, w = r.uniform(-11, 41 * (1 - 0.35 * abs(s))), r.uniform(4, 9)
    if abs(34 * s - 1) > 3.2:
        b.block((-23 + 34 * s, 150 + 7 * abs(s) + r.uniform(0, 5), z), (w, 8, w * r.uniform(0.8, 1.7)), r.uniform(-0.4, 0.4), 0.3)
b.block((-22, 158, 15), (10, 6, 52), 0, 0.3)
b.done("cliff", FAR, 0.3)
s, x = np.linspace(0, 1, 40), np.linspace(-2.6, 2.6, 12)
v = [(-22 + q * (1 + 0.5 * t) + 0.3 * math.sin(27 * t), 141 - 1.5 * math.sin(math.pi * min(3.3 * t, 0.5)), 39 - 50 * t) for t in s for q in x]
add("waterfall", v, [(12 * i + j, 12 * i + j + 1, 12 * i + j + 13, 12 * i + j + 12) for i in range(39) for j in range(11)], glowing("falling water", (1, 0.9, 0.76), 3.2), True)
turn = math.radians(27)
ahead, side = np.array([math.sin(turn), math.cos(turn)]), np.array([math.cos(turn), -math.sin(turn)])
place = lambda far, right: np.array([-2.5, 14.0]) + ahead * far + side * right
b = Blocks()
for k, (w, h) in enumerate(((58, 7), (48, 7), (38, 7), (28, 7), (18, 8))):
    z, n = -11 + 7 * k, int(w / 3.2)
    b.block((*place(105, 4), z + h / 2), (w - 1.5, w - 1.5, h), -turn, 0.1)
    for level in range(3):
        for j in range(n):
            b.block((*place(105 - w / 2, 4 + (j + 0.5 - n / 2) * w / n), z + h * (level + 0.5) / 3), (w / n - 0.12, 3, h / 3 - 0.1), -turn, 0.1)
for dx in (-6, -2, 2, 6):
    for dy in (-6, 6):
        b.block((*place(105 + dy, 4 + dx), 30.5), (2, 2, 11), -turn)
for z, w, h in ((37.4, 16, 2.2), (39.6, 11, 2.2), (42, 6, 3)):
    b.block((*place(105, 4), z), (w, w, h), -turn)
for k in range(24):
    b.block((*place(73 + 1.05 * k, 4), -11 + 0.75 * k), (9, 1.2, 1.5), -turn)
for far, right, w, h in ((64, 27, 6, 25), (170, -20, 10, 46), (165, 42, 15, 50), (230, 0, 26, 78)):
    for j in range(h // 3):
        s = w * (1 - 0.012 * j) + (j % 5 == 4)
        b.block((*place(far, right), -9.5 + 3 * j), (s, s, 2.94), -turn + rng.normal(0, 0.008), 0.12)
b.done("temple", FAR, 0.12)
for k in range(230):
    far, right = rng.uniform(26, 150), rng.uniform(-75, 75)
    if far < 72 or abs(right - 4) > 38:
        put(bush, *place(far, right), -13, rng.uniform(3, 7) * (1 + 0.4 * (far > 90)), rng.uniform(0, 6))
for x, y, z, h, seed in ((5.2, 24.5, -0.2, 7.5, 1), (9.5, 22.0, -0.2, 9, 2), (-15, 5.2, -1, 8, 3), (-24, -14, -1, 14, 4), (12, 7.5, -1, 11, 5), (18, 30, -5, 13, 6)):
    tree(x, y, z, h, seed)
haze = add("glow", [(-110, 136, -11), (40, 136, -11), (40, 136, 60), (-110, 136, 60)], [(0, 1, 2, 3)], glowing("glow", (1, 0.55, 0.20), 0.9, 0.3))
haze.visible_shadow = False


# ---------------------------------------------------------------- the walker
people = {}
for name in {k[2:] for k in walker.files if k.startswith("v_")}:
    kind = name.split(".")[0]
    o = add(name, walker[f"v_{name}"][0], [[i for i in f if i >= 0] for f in walker[f"f_{name}"]], CLOTHES[kind], True)
    o.pass_index = 2 if kind in ("trousers", "boot", "shoe") else 1
    if kind == "cloak":
        thick = o.modifiers.new("thick", "SOLIDIFY")
        thick.thickness = 0.008
    if kind in ("cloak", "hair", "shoe", "pack", "flap", "pocket"):
        o.modifiers.new("round", "SUBSURF").render_levels = 1
    people[name] = o

# ---------------------------------------------------------------- light and air
def sunlight(name, azimuth, elevation, energy, colour, soft):
    az, el = math.radians(azimuth), math.radians(elevation)
    light = bpy.data.lights.new(name, "SUN")
    light.energy, light.color, light.angle = energy, colour, math.radians(soft)
    o = bpy.data.objects.new(name, light)
    o.rotation_euler = Vector((math.sin(az) * math.cos(el), math.cos(az) * math.cos(el), math.sin(el))).to_track_quat("Z", "Y").to_euler()
    scene.collection.objects.link(o)
    return o


sunlight("sun", -63, 20, 34, (1, 0.56, 0.22), 0.55)
# A second light from behind falls on the walker only: against the bright gate the figure must not turn into a silhouette.
key = sunlight("on the walker", -118, 28, 1, (1, 0.66, 0.34), 3)
group = bpy.data.collections.new("walker")
for o in people.values():
    group.objects.link(o)
key.light_linking.receiver_collection = key.light_linking.blocker_collection = group

scene.world = bpy.data.worlds.new("sky")
scene.world.use_nodes = True
n, link = scene.world.node_tree.nodes, scene.world.node_tree.links
split, sky = n.new("ShaderNodeSeparateXYZ"), n.new("ShaderNodeValToRGB")
link.new(n.new("ShaderNodeTexCoord").outputs["Generated"], split.inputs[0])
link.new(split.outputs[2], sky.inputs[0])
link.new(sky.outputs[0], n["Background"].inputs[0])
n["Background"].inputs[1].default_value = 0.75
e = sky.color_ramp.elements
e[0].position, e[0].color, e[1].position, e[1].color = 0.02, (1.25, 0.82, 0.46, 1), 0.55, (0.13, 0.30, 0.56, 1)
e.new(0.16).color = (0.36, 0.46, 0.60, 1)
air = bpy.data.materials.new("mist")
air.use_nodes = True
air.node_tree.nodes.clear()
mist = air.node_tree.nodes.new("ShaderNodeVolumeScatter")
mist.inputs["Color"].default_value, mist.inputs["Anisotropy"].default_value = (0.95, 0.86, 0.74, 1), 0.55
air.node_tree.links.new(mist.outputs[0], air.node_tree.nodes.new("ShaderNodeOutputMaterial").inputs[1])
add("mist", CORNERS * (460, 460, 90) + [40, 60, 25], SIDES, air)

# ---------------------------------------------------------------- render
lens = bpy.data.cameras.new("camera")
lens.sensor_width, lens.lens, lens.clip_start, lens.clip_end = 36, 36 * plan["focal"] / plan["width"], 0.05, 900
camera = scene.camera = bpy.data.objects.new("camera", lens)
scene.collection.objects.link(camera)
r, c = scene.render, scene.cycles
r.engine, c.samples, c.use_adaptive_sampling, c.adaptive_threshold = "CYCLES", plan["samples"], True, 0.02
c.use_denoising, c.denoiser, c.max_bounces, c.diffuse_bounces, c.volume_bounces, c.transparent_max_bounces = True, "OPENIMAGEDENOISE", 5, 2, 0, 12
c.sample_clamp_indirect, c.sample_clamp_direct = 4, 12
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
r.use_persistent_data = True
r.resolution_x, r.resolution_y, r.resolution_percentage = plan["width"], plan["height"], plan["percent"]
scene.view_settings.view_transform, scene.view_settings.look = "AgX", "AgX - Medium High Contrast"
r.image_settings.file_format, r.image_settings.color_mode = "PNG", "RGB"
scene.view_layers[0].use_pass_object_index = True
scene.use_nodes = True
tree_ = scene.node_tree
tree_.nodes.clear()
layers, final, numbers = (tree_.nodes.new(f"CompositorNode{k}") for k in ("RLayers", "Composite", "OutputFile"))
tree_.links.new(layers.outputs["Image"], final.inputs["Image"])
tree_.links.new(layers.outputs["IndexOB"], numbers.inputs[0])
numbers.base_path, numbers.file_slots[0].path = plan["out"], "id_"
numbers.format.file_format, numbers.format.color_mode, numbers.format.color_depth = "OPEN_EXR", "RGB", "16"

labels = np.zeros((len(plan["frames"]), plan["height"] * plan["percent"] // 100, plan["width"] * plan["percent"] // 100), np.uint8)
ease = lambda x: (lambda t: t * t * (3 - 2 * t))(min(max(x, 0), 1))
for i, f in enumerate(plan["frames"]):
    for name, o in people.items():
        o.data.vertices.foreach_set("co", walker[f"v_{name}"][f].astype(np.float32).ravel())
        o.data.update()
    yaw, pitch, y = plan["yaw"][f], plan["pitch"][f], camera_at[f, 1]
    camera.location = camera_at[f]
    camera.rotation_euler = Vector((math.sin(yaw) * math.cos(pitch), math.cos(yaw) * math.cos(pitch), math.sin(pitch))).to_track_quat("-Z", "Y").to_euler()
    out = ease((y - 8.5) / 6)  # the camera leaves the gate: the air clears, the eye opens
    mist.inputs["Density"].default_value = 0.007 * (1 - 0.62 * out)
    key.data.energy = 9 * (0.12 + 0.88 * ease((path[f, 1] - 3.2) / 9.5))
    scene.view_settings.exposure = plan["exposure"] + 0.35 * out
    scene.frame_current = f
    r.filepath = f"{plan['out']}/{f:04d}.png"
    bpy.ops.render.render(write_still=True)
    exr = bpy.data.images.load(f"{plan['out']}/id_{f:04d}.exr")
    labels[i] = np.array(exr.pixels, np.float32).reshape(*labels.shape[1:], -1)[::-1, :, 0].round()
    bpy.data.images.remove(exr)
np.save(f"{plan['out']}/labels.npy", labels)
