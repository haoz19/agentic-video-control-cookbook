"""Where every piece and the playing hand are in every frame of a game, and the rough shape of that hand.

Units: one square = 1, corner of a1 at the origin, files along x, ranks along y, z up. White plays with the right hand from
y < 0, Black with the left from y > 8. One segment is one trip of the hand: come in, take a piece, set it down, leave.
"""
from math import cos, pi, radians, sin

import numpy as np
from skimage.measure import marching_cubes

FRAMES = 124
ENTER, TOUCH, GRIP, LIFT, LAND, RELEASE, CLEAR, GONE = 24, 46, 51, 52, 90, 93, 99, 121
TABLE = -0.36  # height of the table top; the board is at 0
KIND = dict(K="king", Q="queen", R="rook", B="bishop", N="knight", P="pawn")
HOLD = dict(queen=(1.05, 0.115), king=(1.12, 0.115), rook=(0.80, 0.215), bishop=(0.92, 0.142), knight=(0.78, 0.185), pawn=(0.62, 0.13))
OUTSIDE = dict(white=np.array([4.6, -4.6, -0.2]), black=np.array([6.6, 18.2, 0.3]))  # the hand waits there, out of the picture


def ease(u):
    u = min(1.0, max(0.0, u))
    return u**3 * (10 - 15 * u + 6 * u * u)


def square(s):
    return np.array([ord(s[0]) - 96.5, int(s[1]) - 0.5, 0.0])


class Segment:
    """cfg: {"start": {"white": "Kc1 Rh1 ...", "black": "..."}, "moves": [{"side", "piece": "white_rook_h1", "to", ...}], "segment": i}"""

    def __init__(self, cfg):
        self.index, self.count = cfg["segment"], len(cfg["moves"])
        at = {f"{c}_{KIND[p[0]]}_{p[1:]}": square(p[1:]) for c in ("white", "black") for p in cfg["start"][c].split()}
        self.names = list(at)
        for i, m in enumerate(cfg["moves"][: self.index + 1]):
            to = square(m["to"]) if isinstance(m["to"], str) else np.array([*m["to"], TABLE])  # [x, y] = beside the board
            if i == self.index:
                self.start, self.move, self.a, self.b = dict(at), m, at[m["piece"]], to
                before = cfg["moves"][i - 1] if i else m
                self.focus_from = left if i and at[before["piece"]][2] == TABLE else at[before["piece"]]
            left = at[m["piece"]]
            at[m["piece"]] = to
        self.side, self.hero = self.move["side"], self.move["piece"]
        yaw = self.move.get("yaw", 0)
        self.yaw = yaw if isinstance(yaw, list) else [yaw, yaw]

    def carried(self, f):
        n = LAND - LIFT
        u, third = ease((f - LIFT - n * 0.13) / (n * 0.74)), n / 3
        p = self.a + (self.b - self.a) * u
        p[:2] += np.array(self.move.get("bow", [0, 0])) * sin(pi * u)
        p[2] += self.move["lift"] * ease((f - LIFT) / third) * ease((LAND - f) / third)
        return p

    def pieces(self, f):
        return dict(self.start, **{self.hero: self.carried(f)}) if f > LIFT else self.start

    def hand(self, f):
        """(point under the grip, opening 0 to 1, (height, radius) of the grip, turn of the wrist in degrees) or None"""
        if not ENTER < f < GONE:
            return None
        out, rest, grip = OUTSIDE[self.side], np.array([1.05, 0.12]), np.array(HOLD[self.hero.split("_")[1]])
        if TOUCH <= f <= CLEAR:
            opening = 1 - ease((f - TOUCH) / (GRIP - TOUCH)) if f < GRIP else ease((f - RELEASE + 3) / 5)
            above = ease((f - RELEASE) / (CLEAR + 5 - RELEASE)) + (1 - ease((f - TOUCH + 6) / 9) if f < TOUCH + 3 else 0)
            turn = self.yaw[0] + (self.yaw[1] - self.yaw[0]) * ease((f - LIFT) / (LAND - LIFT))
            return self.carried(min(max(f, LIFT), LAND)) + [0, 0, above], opening, grip, turn
        if f < TOUCH:
            s, piece, turn = ease((f - ENTER) / (TOUCH - ENTER)), self.a, self.yaw[0]
            above = ease((f - ENTER) / 9) * ease((TOUCH + 3 - f) / 9)
        else:
            s, piece, turn = 1 - ease((f - CLEAR) / (GONE - CLEAR)), self.b, self.yaw[1]
            above = ease((f - CLEAR + 5) / 10) * ease((GONE - f) / 12)
        return out + (piece - out) * s + [0, 0, above], 0.35 + 0.65 * s, rest + (grip - rest) * s, 8 + (turn - 8) * s


# ---------------------------------------------------------------- shapes made of capsules that melt into each other
# Joints of a right hand holding a queen, relative to her axis, and how each joint moves when the fingers open.
CLOSED = dict(
    thumb=[(0.02, -1.52, 2.36), (-0.26, -1.00, 1.82), (-0.33, -0.52, 1.42), (-0.14, -0.20, 1.05)],
    index=[(0.08, -0.55, 2.22), (0.14, 0.10, 1.86), (0.23, 0.39, 1.46), (0.12, 0.22, 1.08)],
    middle=[(0.41, -0.60, 2.27), (0.47, 0.05, 1.85), (0.43, 0.13, 1.42), (0.25, 0.00, 1.04)],
    ring=[(0.72, -0.72, 2.17), (0.83, -0.15, 1.76), (0.76, -0.17, 1.36), (0.64, -0.40, 1.12)],
    pinky=[(0.98, -0.92, 2.03), (1.11, -0.48, 1.72), (1.05, -0.50, 1.42), (0.94, -0.68, 1.21)],
)
OPEN = dict(
    thumb=[(0, 0, 0), (-0.04, -0.03, 0.02), (-0.16, -0.12, 0.06), (-0.24, -0.22, 0.10)],
    index=[(0, 0, 0), (0.02, 0.10, 0.06), (0.05, 0.24, 0.12), (0.06, 0.32, 0.12)],
    middle=[(0, 0, 0), (0.04, 0.10, 0.06), (0.10, 0.20, 0.10), (0.18, 0.24, 0.10)],
    ring=[(0, 0, 0), (0.03, 0.06, 0.04), (0.06, 0.10, 0.06), (0.08, 0.10, 0.06)],
    pinky=[(0, 0, 0), (0.03, 0.04, 0.03), (0.05, 0.06, 0.04), (0.06, 0.06, 0.04)],
)
THICK = dict(
    thumb=(0.25, 0.185, 0.165, 0.135), index=(0.19, 0.155, 0.138, 0.115), middle=(0.19, 0.158, 0.140, 0.118),
    ring=(0.18, 0.150, 0.132, 0.112), pinky=(0.165, 0.130, 0.115, 0.098),
)  # fmt: skip
SHOULDER = dict(white=np.array([5.2, -7.2, 3.3]), black=np.array([8.0, 21.5, 0.9]))
ELBOW_SIDE = dict(white=np.array([1, -0.3, 0.25]), black=np.array([0.8, 0.0, 0.05]))
SLEEVE = dict(white=[0.50, 0.57, 0.68, 0.95], black=[0.52, 0.62, 0.78, 0.92])


def capsule(p, a, b, ra, rb):
    a, d = np.asarray(a, float), np.asarray(b, float) - a
    t = np.clip(((p - a) @ d) / (d @ d), 0, 1)
    return np.linalg.norm(p - a - t[..., None] * d, axis=-1) - (ra + (rb - ra) * t)


def melt(x, y, k):
    h = np.clip(0.5 + 0.5 * (y - x) / k, 0, 1)
    return y + (x - y) * h - k * h * (1 - h)


def surface(fn, points, margin, step):
    lo, hi = np.min(points, 0) - margin, np.max(points, 0) + margin
    grid = np.stack(np.meshgrid(*[np.arange(a, b, step) for a, b in zip(lo, hi)], indexing="ij"), -1)
    v, f, _, _ = marching_cubes(fn(grid).astype(np.float32), 0, spacing=(step,) * 3)
    return v + lo, f[:, ::-1]


def finger_joints(opening, grip):
    up, wide, joints = grip[0] - 1.05, grip[1] - 0.10, {}
    for k in CLOSED:
        q = np.array(CLOSED[k]) + np.array(OPEN[k]) * opening
        q[:, 2] += up * np.array([0.35, 0.55, 0.85, 1.0]) - [0.10, 0, 0, 0]
        if k in ("thumb", "index", "middle"):
            tip = np.array(CLOSED[k][3][:2])
            q[2:, :2] += tip / np.linalg.norm(tip) * wide * np.array([[0.8], [1.0]])
        joints[k] = q
    return joints, np.array([0.30, -1.88, 2.36 + up * 0.15])


def hand_shape(joints, wrist, back):
    def fn(p):
        far = wrist + back * 0.9
        palm = melt(capsule(p, far, wrist, 0.30, 0.33), capsule(p, far + [0.16, 0, 0], wrist + [0.16, 0, 0], 0.28, 0.31), 0.1)
        for k, dx in dict(index=-0.08, middle=0.05, ring=0.18, pinky=0.30).items():
            palm = melt(palm, capsule(p, wrist + [dx, 0, 0], joints[k][0], 0.29, THICK[k][0] + 0.05), 0.10)
        out = palm
        for k, q in joints.items():
            r = THICK[k]
            d = capsule(p, q[0], q[1], r[0], r[1])
            for i in (1, 2):
                d = melt(d, capsule(p, q[i], q[i + 1], r[i], r[i + 1]), 0.035)
            out = np.minimum(melt(palm, d, 0.16 if k == "thumb" else 0.09), out)
        return out

    return surface(fn, np.vstack([*joints.values(), wrist, wrist + back * 0.9]), 0.45, 0.03)


def cloth_tube(path, radii, folds, step=0.07):
    path = np.asarray(path, float)
    axis = (path[1] - path[0]) / np.linalg.norm(path[1] - path[0])

    def fn(p):
        d = capsule(p, path[0], path[1], radii[0], radii[1])
        for i in range(1, len(path) - 1):
            d = melt(d, capsule(p, path[i], path[i + 1], radii[i], radii[i + 1]), 0.3)
        s, x, z = (p - path[0]) @ axis, p[..., 0], p[..., 2]
        wrinkle = 0.6 * np.sin(s * 5.2 + 2.3 * x + 1.5 * np.sin(z * 3.1)) + 0.4 * np.sin(s * 9.7 - 3.1 * z + 1.1)
        return np.maximum(d + folds * wrinkle, -s)  # cut off square at the wrist

    return surface(fn, path, max(radii) + 0.15, step)


def arm(seg, f):
    """{"hand", "cuff", "sleeve": (vertices, faces)} on the board, or {} while the hand is out of the picture."""
    pose = seg.hand(f)
    if pose is None:
        return {}
    base, opening, grip, yaw = pose
    side, a = seg.side, radians(yaw)
    joints, wrist = finger_joints(opening, grip)
    turn = np.array([[cos(a), -sin(a), 0], [sin(a), cos(a), 0], [0, 0, 1]])
    mirror = np.array([1, -1, 1]) if side == "black" else np.ones(3)
    to_board = lambda v: (v @ turn.T) * mirror + base
    to_hand = lambda v: ((v - base) * mirror) @ turn

    # Two-bone arm from the shoulder to the wrist; the player leans forward when the piece is far away.
    w, shoulder = to_board(wrist), SHOULDER[side].copy()
    d, lower = np.linalg.norm(w - shoulder), 4.7
    upper = 4.3 if side == "white" else max(4.3, d * 1.05 - lower)
    if d > (upper + lower) * 0.95:
        shoulder = w - (w - shoulder) / d * (upper + lower) * 0.95
        d = (upper + lower) * 0.95
    d = max(d, 0.9)
    n = (w - shoulder) / np.linalg.norm(w - shoulder)
    x = (lower**2 - upper**2 + d * d) / (2 * d)
    p = ELBOW_SIDE[side] - n * (ELBOW_SIDE[side] @ n)
    elbow = shoulder + n * x + p / np.linalg.norm(p) * max(lower**2 - x * x, 0) ** 0.5
    elbow, shoulder = to_hand(elbow), to_hand(shoulder)
    back = (elbow - wrist) / np.linalg.norm(elbow - wrist)
    palm = back * 0.6 + [0.05, -0.4, 0]
    palm /= np.linalg.norm(palm)
    opening, forearm = wrist + palm * 0.60, wrist + back * 1.9
    inside = opening + (forearm - opening) / np.linalg.norm(forearm - opening) * 0.2  # the cuff must not come out of the sleeve
    parts = dict(
        hand=hand_shape(joints, wrist, palm),
        cuff=cloth_tube([wrist + palm * 0.38, inside], [0.42, 0.41], 0.010, 0.05),
        sleeve=cloth_tube([opening, forearm, elbow, shoulder], SLEEVE[side], 0.03),
    )
    return {k: (to_board(v).astype(np.float32), t[:, ::-1] if side == "black" else t) for k, (v, t) in parts.items()}
