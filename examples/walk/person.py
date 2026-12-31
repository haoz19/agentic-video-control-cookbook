"""A traveller seen from behind, built from tubes and rounded boxes and moved by the planned footsteps.

Nothing here is a scan or a downloaded model. The body stands in a rest pose (x right, y forward, z up, metres), each
vertex belongs to one or two bones, and the cloak is a small cloth simulation. Cloak, boots, trousers, pack and hair are
what the camera sees; the video model paints everything else.
"""
import numpy as np

from h3control.draft import FPS, smooth, smoothstep

SIDES = ((0, ".L", -1), (1, ".R", 1))
HIP, KNEE, ANKLE = np.array([0.088, 0.0, 0.925]), np.array([0.092, 0.012, 0.50]), np.array([0.095, -0.03, 0.088])
BALL, HEEL = np.array([0.10, 0.105, 0.0]), np.array([0.095, -0.085, 0.0])
SHOULDER, ELBOW, WRIST = np.array([0.185, -0.015, 1.40]), np.array([0.225, -0.03, 1.12]), np.array([0.235, 0.0, 0.87])
WAIST, CHEST, NECK, HEAD = (np.array([0, y, z]) for y, z in ((0, 1.02), (0, 1.17), (-0.015, 1.45), (0, 1.53)))
THIGH, SHIN = np.linalg.norm(KNEE - HIP), np.linalg.norm(ANKLE - KNEE)


def turn(axis, angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array(dict(x=[[1, 0, 0], [0, c, -s], [0, s, c]], y=[[c, 0, s], [0, 1, 0], [-s, 0, c]], z=[[c, -s, 0], [s, c, 0], [0, 0, 1]])[axis])


def unit(v):
    return v / np.linalg.norm(v)


def mirrored(p, sign):
    return p * [sign, 1, 1]


# ---------------------------------------------------------------- shapes in the rest pose
def loft(rings, closed=False):
    """Skin over a stack of rings (K, N, 3), with flat ends unless it is closed to a loop."""
    k, n = rings.shape[:2]
    i, j = np.meshgrid(np.arange(k if closed else k - 1), np.arange(n), indexing="ij")
    a, b, up = i * n, (i + 1) % k * n, (j + 1) % n
    faces = np.stack([a + j, a + up, b + up, b + j], -1).reshape(-1, 4).tolist()
    ends = [] if closed else [list(range(n))[::-1], list(range((k - 1) * n, k * n))]
    return rings.reshape(-1, 3), faces + ends


def upright(rows, n=28):
    """Rings around a vertical limb: rows of (x, y, z, half width, half depth)."""
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    r = np.array(rows, float)[:, None]
    return np.stack([r[..., 0] + r[..., 3] * np.cos(a), r[..., 1] + r[..., 4] * np.sin(a), np.broadcast_to(r[..., 2], (len(rows), n))], -1)


def refined(rows, count):
    r = np.array(rows, float)
    s = np.linspace(0, len(r) - 1, count)
    return np.stack([smooth(np.interp(s, np.arange(len(r)), c), 1.2) for c in r.T], 1)


def rounded_box(centre, half, power=0.38):
    a, b = np.linspace(0, 2 * np.pi, 24, endpoint=False), np.linspace(-1.45, 1.45, 11)
    bend = lambda x: np.sign(x) * np.abs(x) ** power
    x, y = bend(np.cos(b))[:, None] * bend(np.cos(a)), bend(np.cos(b))[:, None] * bend(np.sin(a))
    return loft(np.stack([x, y, np.broadcast_to(bend(np.sin(b))[:, None], x.shape)], -1) * half + centre)


def bar(points, half_width, thickness):
    """A strap: a flat band along a curve."""
    k = np.linspace(0, len(points) - 1, 24)
    p = np.stack([smooth(np.interp(k, np.arange(len(points)), c), 1.5) for c in np.array(points, float).T], 1)
    w, t = np.array([half_width, 0, 0]), np.array([0, thickness, 0])
    return loft(np.stack([p + w, p + w - t, p - w - t, p - w], 1))


def ball(centre, radius, wobble=lambda u, v: 0 * u, n=(48, 26)):
    u, v = np.meshgrid(np.linspace(0, 2 * np.pi, n[0], endpoint=False), np.linspace(0.03, np.pi - 0.03, n[1]))
    d = np.stack([np.sin(v) * np.sin(u), -np.sin(v) * np.cos(u), np.cos(v)], -1)
    return loft(centre + d * np.array(radius) * (1 + wobble(u, v))[..., None])


def build():
    """-> {name: (vertices, faces, {bone: weight per vertex})}"""
    parts = {}

    def add(name, shape, **bones):
        parts[name] = (*shape, {b.replace("_", "."): np.broadcast_to(w, len(shape[0])) for b, w in bones.items()})

    for _, s, sign in SIDES:
        side = lambda p: mirrored(p, sign)
        x = sign
        leg = refined([(0.080 * x, -0.012, 0.97, 0.088, 0.108), (0.088 * x, -0.008, 0.86, 0.088, 0.100), (0.091 * x, 0.002, 0.72, 0.076, 0.085),
                       (0.092 * x, 0.010, 0.58, 0.063, 0.068), (0.092 * x, 0.012, 0.50, 0.057, 0.062), (0.093 * x, -0.004, 0.40, 0.055, 0.063),
                       (0.094 * x, -0.018, 0.27, 0.047, 0.053), (0.095 * x, -0.028, 0.12, 0.038, 0.042)], 34)  # fmt: skip
        v, f = loft(upright(leg))
        w = smoothstep((v[:, 2] - 0.44) / 0.12)
        hip = smoothstep((v[:, 2] - 0.88) / 0.10) * 0.6
        parts["trousers" + s] = (v, f, {"pelvis": hip, "thigh" + s: w * (1 - hip), "shin" + s: 1 - w})
        shaft = refined([(0.095 * x, -0.028, 0.055, 0.047, 0.056), (0.095 * x, -0.027, 0.12, 0.046, 0.052), (0.094 * x, -0.022, 0.20, 0.053, 0.059),
                         (0.093 * x, -0.012, 0.30, 0.063, 0.070), (0.093 * x, -0.005, 0.40, 0.069, 0.076), (0.093 * x, -0.005, 0.425, 0.073, 0.080)], 24)  # fmt: skip
        v, f = loft(upright(shaft))
        w = smoothstep((v[:, 2] - 0.06) / 0.08)
        parts["boot" + s] = (v, f, {"shin" + s: w, "foot" + s: 1 - w})
        y = np.array([-0.098, -0.088, -0.05, 0.0, 0.05, 0.10, 0.14, 0.165, 0.178])
        width, height = np.array([0.020, 0.032, 0.038, 0.037, 0.043, 0.048, 0.043, 0.030, 0.012]), np.array([0.06, 0.085, 0.105, 0.105, 0.082, 0.062, 0.050, 0.040, 0.026])
        a = np.linspace(0, 2 * np.pi, 24, endpoint=False)
        rings = np.stack([np.stack([0.096 * x + 0.05 * x * max(yy, 0) + ww * np.cos(a), np.full(24, yy), np.maximum(hh * (0.5 + 0.55 * np.sin(a)), 0.0)], -1) for yy, ww, hh in zip(y, width, height)])
        v, f = loft(rings)
        w = smoothstep((v[:, 1] - BALL[1] + 0.03) / 0.05)
        parts["shoe" + s] = (v, f, {"foot" + s: 1 - w, "toe" + s: w})
        arm = refined([(*side(SHOULDER + [0, 0, 0.03]), 0.050, 0.055), (*side(SHOULDER - [0, 0, 0.10]), 0.047, 0.052), (*side(ELBOW), 0.040, 0.043),
                       (*side((ELBOW + WRIST) / 2), 0.038, 0.040), (*side(WRIST), 0.028, 0.031)], 26)  # fmt: skip
        v, f = loft(upright(arm, 20))
        w = smoothstep((v[:, 2] - 1.07) / 0.10)
        parts["sleeve" + s] = (v, f, {"upper" + s: w, "lower" + s: 1 - w})
        add("hand" + s, ball(side(WRIST + [0.002, 0.012, -0.085]), (0.022, 0.042, 0.085), n=(20, 14)), **{"lower" + s.replace(".", "_"): 1.0})

    torso = refined([(0, -0.012, 0.88, 0.165, 0.115), (0, -0.005, 0.98, 0.155, 0.108), (0, 0, 1.08, 0.135, 0.095), (0, 0, 1.22, 0.150, 0.108),
                     (0, -0.005, 1.34, 0.172, 0.112), (0, -0.012, 1.42, 0.125, 0.085), (0, -0.012, 1.47, 0.062, 0.062), (0, -0.005, 1.54, 0.055, 0.058)], 36)  # fmt: skip
    v, f = loft(upright(torso, 36))
    low, high = smoothstep((v[:, 2] - 0.98) / 0.08), smoothstep((v[:, 2] - 1.12) / 0.08)
    parts["shirt"] = (v, f, dict(pelvis=1 - low, waist=low - high, chest=high))
    add("face", ball(np.array([0, 0.012, 1.625]), (0.070, 0.088, 0.112)), head=1.0)
    strands = lambda u, v: 0.035 * np.sin(23 * u + 3 * np.sin(4 * v)) * np.sin(v) + 0.025 * np.sin(9 * v + 5 * u)
    add("hair", ball(np.array([0, -0.022, 1.645]), (0.088, 0.096, 0.105), strands), head=1.0)
    add("knot", ball(np.array([0.004, -0.115, 1.625]), (0.058, 0.050, 0.075), lambda u, v: 0.10 * np.sin(5 * u + 9 * v) + 0.05 * np.sin(17 * u - 4 * v)), head=1.0)
    add("tail", ball(np.array([0.006, -0.118, 1.545]), (0.040, 0.034, 0.075), lambda u, v: 0.14 * np.sin(6 * u + 7 * v)), head=0.6, chest=0.4)
    a, b = np.meshgrid(np.linspace(0, 2 * np.pi, 56, endpoint=False), np.linspace(0, 2 * np.pi, 16, endpoint=False), indexing="ij")
    fold = 0.030 + 0.006 * np.sin(3 * b + 4 * a) + 0.004 * np.sin(5 * a)
    out = np.stack([np.sin(a), np.cos(a), 0 * a], -1)
    collar = NECK + np.stack([0.100 * np.sin(a), 0.088 * np.cos(a), -0.010 + 0.012 * np.cos(a)], -1) + fold[..., None] * (np.cos(b)[..., None] * out + np.sin(b)[..., None] * [0, 0, 1.2])
    add("collar", loft(collar, closed=True), chest=1.0)

    back, top = -0.285, NECK[2] - 0.012  # a leather pack over the cloak, a rolled blanket on it
    add("pack", rounded_box([0, back, top - 0.330], [0.150, 0.080, 0.185]), chest=1.0)
    add("flap", rounded_box([0, back - 0.012, top - 0.225], [0.158, 0.084, 0.088]), chest=1.0)
    add("pocket", rounded_box([0, back - 0.088, top - 0.395], [0.095, 0.036, 0.080]), chest=1.0)
    a = np.linspace(0, 2 * np.pi, 20, endpoint=False)
    roll = [np.stack([np.full(20, x), back + 0.030 + 0.058 * r * np.cos(a), top - 0.205 + 0.058 * r * np.sin(a)], -1) for x, r in zip(np.linspace(-0.27, 0.27, 14), [0.86, *[1.0, 1.04] * 6, 0.86])]
    add("roll", loft(np.array(roll)), chest=1.0)
    for _, s, x in SIDES:
        add("strap" + s, bar([(0.095 * x, back + 0.07, top - 0.20), (0.115 * x, -0.150, top - 0.040), (0.125 * x, -0.02, top + 0.002), (0.125 * x, 0.09, top - 0.06), (0.13 * x, 0.14, top - 0.22)], 0.022, 0.007), chest=1.0)
        add("buckle" + s, bar([(0.075 * x, back - 0.100, top - 0.19), (0.075 * x, back - 0.112, top - 0.26), (0.075 * x, back - 0.104, top - 0.33)], 0.013, 0.007), chest=1.0)
    return parts


# ---------------------------------------------------------------- from footsteps to bones
def foot_pose(walk, side, frame):
    """Ankle, rotation of the foot and bend of the toes. On the ground it rolls from heel to ball around a fixed point."""
    sign, t = (-1, 1)[side], frame / FPS
    ankle, tip, heel = (mirrored(p, sign) for p in (ANKLE, BALL, HEEL))
    steps = walk.plants[side]
    i = max([j for j, s in enumerate(steps) if s[0] <= t + 1e-9], default=0)

    def standing(step, u):
        down, up, x, y, heading, running = step
        r = turn("z", -heading)
        origin = np.array([x, y, 0]) - r @ [ankle[0], ankle[1] + 0.03, 0]
        strike = np.radians(20 - 16 * running) * (1 - smoothstep(u / 0.16)) * (down > 0)
        lift = np.radians(46) * smoothstep((u - 0.56) / 0.44) ** 1.3 * (up < len(walk.at) / FPS + 1.2)
        if lift > strike:
            return origin + r @ (tip + turn("x", -lift) @ (ankle - tip)), r @ turn("x", -lift), lift
        return origin + r @ (heel + turn("x", strike) @ (ankle - heel)), r @ turn("x", strike), 0.0

    here = steps[i]
    u = (t - here[0]) / (here[1] - here[0])
    if u <= 1 or i + 1 == len(steps):
        return standing(here, min(u, 1))
    there = steps[i + 1]
    w = (t - here[1]) / (there[0] - here[1])  # in the air
    a, b = standing(here, 1)[0], standing(there, 0)[0]
    running = (here[5] + there[5]) / 2
    e = 0.55 * smoothstep(w) + 0.45 * w
    p = a * (1 - e) + b * e
    p[2] += (0.045 + 0.02 * running) * np.sin(np.pi * w) + 0.27 * running * np.sin(np.pi * np.clip(1.25 * w, 0, 1)) ** 1.5
    heading = here[4] + ((there[4] - here[4] + np.pi) % (2 * np.pi) - np.pi) * smoothstep(w)
    right = np.array([np.cos(heading), -np.sin(heading)])
    crossing = 0.075 - sign * (p[:2] - walk.at[frame]) @ right
    if crossing > 0:  # pass beside the other leg, not through it
        p[:2] += right * sign * crossing * np.sin(np.pi * w)
    lift, strike = -np.radians(46 + 30 * running * np.sin(np.pi * min(w / 0.75, 1))), np.radians(20 - 16 * there[5])
    pitch = lift + (strike - lift) * smoothstep(w / 0.85)
    return p, turn("z", -heading) @ turn("x", pitch), np.radians(25) * (1 - smoothstep(w / 0.4))


class Body:
    """Bones of every frame: {name: (rotation, position, position in the rest pose)}."""

    def __init__(self, walk):
        self.walk, n = walk, len(walk.at)
        speed = np.hypot(*walk.speed.T)
        ahead = np.stack([np.sin(walk.heading), np.cos(walk.heading)], -1)
        self.right = np.stack([ahead[:, 1], -ahead[:, 0]], -1)
        push = np.gradient(walk.speed, axis=0) * FPS
        run, self.moving = walk.running, np.clip(speed / 1.2, 0, 1)
        self.lean = smooth(np.clip((push * ahead).sum(1) * 0.028, -0.10, 0.12), 1.5) + np.radians(2.5 + 9.5 * run)
        self.bank = smooth(np.clip((push * self.right).sum(1) * 0.035, -0.14, 0.14), 2)
        self.stride = np.cos(np.pi * (walk.phase - 0.08))  # 1 when the left foot is in front
        self.look = smooth(np.interp(np.arange(n) + 5, np.arange(n), np.unwrap(walk.heading)), 2)  # the head turns first
        self.feet = [[foot_pose(walk, s, f) for s in (0, 1)] for f in range(n)]
        bob = -0.016 * self.moving * (1 - run) * np.cos(2 * np.pi * (walk.phase - 0.08)) + run * (0.035 * np.cos(2 * np.pi * (walk.phase - 0.85)) - 0.045)
        self.hips = HIP[2] - 0.012 - 0.012 * self.moving + bob
        for _ in range(4):  # lower the hips wherever a leg would be too short for its footprint
            limit = self.hips.copy()
            for f in range(n):
                p, r = self.pelvis(f)
                for (ankle, _, _), (_, _, sign) in zip(self.feet[f], SIDES):
                    joint = p + r @ (mirrored(HIP, sign) - [0, 0, HIP[2]])
                    reach = ankle[2] + np.sqrt(max((0.994 * (THIGH + SHIN)) ** 2 - ((joint - ankle)[:2] ** 2).sum(), 0.09))
                    limit[f] = min(limit[f], self.hips[f] - max(0, joint[2] - reach))
            self.hips = np.minimum(self.hips, smooth(limit, 1.0))
        self.bones = [self.pose(f) for f in range(n)]

    def pelvis(self, f):
        w, run = self.walk, self.walk.running[f]
        sway = -self.moving[f] * (1 - 0.5 * run) * 0.022 * np.sin(np.pi * w.phase[f])
        r = turn("z", -w.heading[f] + self.moving[f] * self.stride[f] * np.radians(5 + 3 * run)) @ turn("y", 0.4 * self.bank[f]) @ turn("x", -0.35 * self.lean[f])
        return np.array([*(w.at[f] + self.right[f] * sway), self.hips[f]]), r

    def pose(self, f):
        w, run, move, lean, bank = self.walk, self.walk.running[f], self.moving[f], self.lean[f], self.bank[f]
        p, r = self.pelvis(f)
        bones = dict(pelvis=(r, p, HIP * [0, 1, 1]))

        def child(name, parent, joint, rotation):
            pr, pp, rest = bones[parent]
            bones[name] = (rotation, pp + pr @ (joint - rest), joint)

        spine = turn("z", -w.heading[f])
        twist = turn("z", -w.heading[f] - move * self.stride[f] * np.radians(6 + 9 * run))
        child("waist", "pelvis", WAIST, spine @ turn("y", 0.7 * bank) @ turn("x", -0.7 * lean))
        child("chest", "waist", CHEST, twist @ turn("y", bank) @ turn("x", -lean))
        child("head", "chest", HEAD, turn("z", -self.look[f]) @ turn("x", -0.02 - 0.2 * lean))
        chest = bones["chest"][0]
        for i, s, sign in SIDES:
            swing = sign * self.stride[f] * move * np.radians(19 + 20 * run) + np.radians(3 - 12 * run)
            upper = chest @ turn("y", -sign * np.radians(5 + 4 * run)) @ turn("x", swing)
            child("upper" + s, "chest", mirrored(SHOULDER, sign), upper)
            child("lower" + s, "upper" + s, mirrored(ELBOW, sign), upper @ turn("z", sign * 0.5 * run) @ turn("x", np.radians(20 + 62 * run + 10 * np.sin(swing))))
            ankle, foot, toes = self.feet[f][i]
            joint = p + r @ (mirrored(HIP, sign) - [0, 0, HIP[2]])
            line = ankle - joint
            d = min(np.linalg.norm(line), 0.999 * (THIGH + SHIN))
            line = unit(line)
            bend = unit(r[:, 1] + 0.6 * unit(foot[:, 1] * [1, 1, 0]))
            bend = unit(bend - (bend @ line) * line)
            c = (THIGH**2 + d**2 - SHIN**2) / (2 * THIGH * d)
            knee = joint + THIGH * (c * line + np.sqrt(max(1 - c * c, 0)) * bend)
            for name, a, b, a0, b0 in (("thigh", joint, knee, HIP, KNEE), ("shin", knee, ankle, KNEE, ANKLE)):
                bones[name + s] = (aligned(b - a, bend) @ aligned(mirrored(b0 - a0, sign), [0, 1, 0]).T, a, mirrored(a0, sign))
            bones["foot" + s] = (foot, ankle, mirrored(ANKLE, sign))
            child("toe" + s, "foot" + s, mirrored(BALL, sign), foot @ turn("x", toes))
        return bones

    def skin(self, f, part):
        v, _, weights = part
        return sum((v - rest) @ r.T * w[:, None] + p * w[:, None] for (r, p, rest), w in ((self.bones[f][b], w) for b, w in weights.items()))


def aligned(direction, pole):
    z = unit(np.asarray(direction, float))
    x = unit(np.cross(pole, z))
    return np.stack([x, np.cross(z, x), z], -1)


# ---------------------------------------------------------------- the cloak
COLS, ROWS, SETTLE, STEPS, ROUNDS = 57, 34, 30, 6, 8


def cloak_at_rest():
    """A grid hanging around shoulders and back, open in front."""
    a = np.linspace(-2.55, 2.55, COLS)
    down = np.linspace(0, 1.04, ROWS)
    profile = np.array([[0, 0.085, 0.080, 0.0], [0.10, 0.185, 0.125, 0.045], [0.17, 0.247, 0.150, 0.105], [0.24, 0.278, 0.165, 0.175], [0.60, 0.330, 0.230, 0.50], [1.08, 0.41, 0.325, 0.925]])
    wide, deep, drop = (np.interp(down, profile[:, 0], profile[:, i])[:, None] for i in (1, 2, 3))
    folds = 1 + 0.09 * np.clip((down - 0.2) / 0.88, 0, 1)[:, None] * np.sin(11 * a + 0.6 * np.sin(3 * a))
    y = NECK[1] - 0.022 * np.minimum(1, down / 0.2)[:, None] - deep * folds * np.cos(a)
    v = np.stack([wide * folds * np.sin(a), y, np.broadcast_to(NECK[2] - 0.012 - drop, (ROWS, COLS))], -1).reshape(-1, 3)
    i = np.arange((ROWS - 1) * COLS).reshape(ROWS - 1, COLS)[:, :-1].ravel()
    return v, np.stack([i, i + 1, i + COLS + 1, i + COLS], 1).tolist()


def springs(rest):
    """Distances to keep, in groups in which no point appears twice, so that a group can be solved at once."""
    grid, groups = np.arange(ROWS * COLS).reshape(ROWS, COLS), []
    for dr, dc, stiff in ((0, 1, 1.0), (1, 0, 1.0), (1, 1, 0.35), (1, -1, 0.35), (0, 2, 0.12), (2, 0, 0.12)):
        a = grid[: ROWS - dr, max(-dc, 0) : COLS - max(dc, 0)]
        b = grid[dr:, max(dc, 0) : COLS + min(dc, 0)]
        order = (np.arange(a.shape[0])[:, None] // dr if dr else np.arange(a.shape[1])[None] // dc) % 2
        order = np.broadcast_to(order, a.shape)
        for k in (0, 1):
            i, j = a[order == k], b[order == k]
            groups.append((i, j, np.linalg.norm(rest[i] - rest[j], axis=1), stiff))
    return groups


def simulate_cloak(body):
    """Position based cloth: gravity, the wind of the walker's own speed, and capsules that keep it off the body."""
    rest, faces = cloak_at_rest()
    groups, dt = springs(rest), 1 / FPS / STEPS
    row = np.arange(len(rest)) // COLS
    hold = np.clip((3 - row) / 1.0, 0, 1)
    under_pack = (np.abs(rest[:, 0]) < 0.15) & (rest[:, 1] < -0.05) & (rest[:, 2] > 0.95) & (rest[:, 2] < 1.33)
    hold = np.maximum(hold, 0.5 * under_pack)[:, None]
    loose = (hold[:, 0] < 1).astype(float)
    pinned_rest = np.where(under_pack[:, None], np.stack([rest[:, 0], np.maximum(rest[:, 1], -0.19), rest[:, 2]], 1), rest)

    def pins(f):
        r, p, at = body.bones[f]["chest"]
        return (pinned_rest - at) @ r.T + p

    def capsules(f):
        b = body.bones[f]
        out = []
        for _, s, _ in SIDES:
            ankle, knee, hip = b["foot" + s][1], b["shin" + s][1], b["thigh" + s][1]
            fingers = b["lower" + s][1] + b["lower" + s][0] @ np.array([0, 0.04, -0.40])
            out += [(hip, knee, 0.105, 0.080), (knee, ankle, 0.088, 0.078), (b["upper" + s][1], b["lower" + s][1], 0.070, 0.058), (b["lower" + s][1], fingers, 0.060, 0.066)]
        up = b["chest"][0] @ np.array([0, 0, 0.17])
        across = b["chest"][0] @ np.array([0.075, 0, 0])
        return out + [(b["pelvis"][1] + k * across, b["chest"][1] + up + k * across, 0.120, 0.110) for k in (-1, 1)]

    frames = [0] * SETTLE + list(range(len(body.bones)))
    x = pins(0)
    x = np.where(hold > 0, x, (rest - body.bones[0]["chest"][2]) @ body.bones[0]["chest"][0].T + body.bones[0]["chest"][1])
    old, was, was_caps, result = x.copy(), pins(0), capsules(0), []
    for tick, f in enumerate(frames):
        now, caps = pins(f), capsules(f)
        for s in range(1, STEPS + 1):
            k = s / STEPS
            v = (x - old) / dt * 0.985
            g = x.reshape(ROWS, COLS, 3)
            n = np.cross(np.gradient(g, axis=1), np.gradient(g, axis=0)).reshape(-1, 3)
            n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-9
            gust = 0.25 * np.sin(0.11 * tick + 2.2 * x[:, 0] + 1.7 * x[:, 2])[:, None] * np.array([1, 0.3, 0])
            through = ((gust - v) * n).sum(1, keepdims=True)
            drag = np.clip(through * (1.2 + 0.75 * np.abs(through)), -32, 32) * n
            old, x = x, x + (v + (drag + [0, 0, -9.81]) * dt) * dt
            target = was * (1 - k) + now * k
            shapes = [tuple(a * (1 - k) + b * k for a, b in zip(p, q)) for p, q in zip(was_caps, caps)]
            for _ in range(ROUNDS):
                for i, j, length, stiff in groups:
                    d = x[j] - x[i]
                    dist = np.linalg.norm(d, axis=1)
                    wi, wj = loose[i], loose[j]
                    move = (stiff * (dist - length) / (dist * np.maximum(wi + wj, 1e-9) + 1e-9))[:, None] * d
                    x[i] += move * wi[:, None]
                    x[j] -= move * wj[:, None]
                x += (target - x) * hold
                for a, b, ra, rb in shapes:
                    axis = b - a
                    t = np.clip((x - a) @ axis / (axis @ axis), 0, 1)
                    away = x - a - t[:, None] * axis
                    dist, r = np.linalg.norm(away, axis=1), ra + (rb - ra) * t
                    inside = dist < r
                    x[inside] += (away[inside] / (dist[inside, None] + 1e-9)) * (r - dist)[inside, None] * loose[inside, None]
                x[:, 2] = np.maximum(x[:, 2], 0.03)
        was, was_caps = now, caps
        if tick >= SETTLE:
            result.append(x.copy())
    return np.stack(result).astype(np.float32), faces


def animate(walk):
    """-> {name: (vertices per frame (F, V, 3), faces)}"""
    body, parts = Body(walk), build()
    moving = {k: (np.stack([body.skin(f, p) for f in range(len(walk.at))]).astype(np.float32), p[1]) for k, p in parts.items()}
    moving["cloak"] = simulate_cloak(body)
    return moving
