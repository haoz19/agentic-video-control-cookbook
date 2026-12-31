"""A ball is thrown to a second rider who flies alongside.

ball    one curve in space that travels with both brooms, from the own hand to hers. The line on the picture, the ball in the
        draft and the track that is checked afterwards all come from this curve.
world   the flight example again: same sky, sea and ring, straight ahead at a given speed
riders  cut out of the first frame (parts.png); her catching arm is only a coloured tube, the model paints the real one
"""
import importlib.util
import json
from pathlib import Path

import cv2
import numpy as np

from h3control.draft import FPS, Draft, rot_x, rot_y, rot_z, smooth, smoothstep
from h3control.video import read_image

RIDER, BALL, RIGHT, LEFT = 1, 2, 3, 4  # values in parts.png
NAMES = dict(ring=11, rider=20, arm=21, reach=22, swing=23, throwing_hand=24, held_ball=30, flying_ball=31, hands=255)

spec = importlib.util.spec_from_file_location("flight_program", Path(__file__).parent.parent / "flight" / "program.py")
flight = importlib.util.module_from_spec(spec)
spec.loader.exec_module(flight)


class World(flight.Flight):
    """The world of the flight example, seen from a camera that flies straight on."""

    def __init__(self, c, folder):
        home = folder.parent / "flight"
        base = json.loads((home / "ring.json").read_text())["config"]
        ring = dict(next(m for m in base["landmarks"] if m["kind"] == "ring"), **c["ring"])
        self.cam = c["camera"]
        super().__init__(dict(base, frames=c["frames"], camera_height=self.cam["height"], landmarks=[ring]), home)
        self.first = read_image(folder / c["first"])[..., :3]
        self.hands = np.zeros_like(self.hands)  # hands are layers of their own here

    def plan_path(self):
        k, yaw = np.arange(self.n), np.radians(self.cam["yaw"])
        way = self.cam["speed"] / FPS * k
        self.x, self.z, self.y = np.sin(yaw) * way, np.cos(yaw) * way, 0.25 * np.sin(k / 9) * smoothstep(k / 12)

    def pose(self, k):
        at = [np.interp(k, np.arange(self.n), a) for a in (self.x, self.y, self.z)]
        sway = 0.7 * np.sin(k / 11) * smoothstep(k / 12)
        return np.array(at), rot_y(self.cam["yaw"]) @ rot_x(self.cam["pitch"]) @ rot_z(self.cam["roll"] + sway)


class Ball:
    """The ball of the first frame as a textured sphere, so that its seams keep turning in the air."""

    def __init__(self, img, mask):
        pts = cv2.findNonZero(mask.astype(np.uint8)).reshape(-1, 2)
        (self.x, self.y), self.r = (pts.min(0) + pts.max(0)) / 2, np.ptp(pts, axis=0).mean() / 2
        rx, ry = np.ptp(pts, axis=0) / 2 * 0.97
        n = 256
        g = (np.arange(2 * n) + 0.5) / n - 1
        u, v = np.meshgrid(g, g)
        pick = lambda a: flight.warp(a, self.x + u * rx, self.y + v * ry)
        have = cv2.erode(mask.astype(np.uint8), np.ones((9, 9))).astype(np.float32)
        gaps = (pick(have) < 0.99).astype(np.uint8)  # hidden by the glove, or beyond the rim
        tex = cv2.inpaint(np.clip(pick(img.astype(np.float32)), 0, 255).astype(np.uint8), gaps, 7, cv2.INPAINT_TELEA).astype(np.float32)
        light = cv2.GaussianBlur(tex.mean(-1), (0, 0), 40)[..., None]
        self.tex, self.n = np.clip(tex / light * light.mean(), 0, 255), n

    def draw(self, x, y, r, turn, size, sun=(-0.35, -0.45, -0.6)):
        h, w = size
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        u, v = (xx - x) / r, (yy - y) / r
        q = u * u + v * v
        p = np.stack([u, v, -np.sqrt(np.clip(1 - q, 0, 1))], -1)
        t = p @ rot_z(18).T @ rot_y(turn).T  # spins around a slightly tilted axis
        # The one visible side is projected along all three axes and blended, so no part of the ball is stretched.
        weight = np.abs(t) ** 6
        weight = weight / np.maximum(weight.sum(-1, keepdims=True), 1e-6)
        tex = lambda i, j: flight.warp(self.tex, (t[..., i] + 1) * self.n, (t[..., j] + 1) * self.n)
        rgb = tex(2, 1) * weight[..., :1] + tex(0, 2) * weight[..., 1:2] + tex(0, 1) * weight[..., 2:]
        shade = 0.75 + 0.95 * np.clip(p @ (np.array(sun) / np.linalg.norm(sun)), 0, 1)
        return rgb * shade[..., None], np.clip((1 - np.sqrt(q)) * r + 0.5, 0, 1)


def ball_curve(c, lens):
    """Points of the throw in camera axes, one per frame from release to catch: a steady pass plus a parabola."""
    a, b = (np.array([(x - lens.cx) / lens.f, (y - lens.cy) / lens.f, 1]) * z for x, y, z in (c["from"], c["to"]))
    t = np.linspace(0, 1, c["catch"] - c["release"] + 1)[:, None]
    return a + (b - a) * t - np.array([0, c["arc"], 0]) * 4 * t * (1 - t)


def tube(img, lab, points, widths, colour, value):
    m = np.zeros(lab.shape, np.uint8)
    for p, q, w in zip(points[:-1], points[1:], widths):
        cv2.line(m, tuple(int(v) for v in p), tuple(int(v) for v in q), 255, int(w), cv2.LINE_AA)
    a = cv2.GaussianBlur(m, (0, 0), 1.5).astype(np.float32)[..., None] / 255
    shade = np.linspace(1.15, 0.8, lab.shape[0], dtype=np.float32)[:, None, None]
    lab[m > 127] = value
    return img * (1 - a) + np.array(colour, np.float32) * shade * a


def program(cfg, folder):
    c, world = cfg["throw"], World(cfg, folder)
    n, lens, size = cfg["frames"], world.lens, world.first.shape[:2]
    first, parts = world.first.astype(np.float32), read_mask(folder / cfg["parts"])
    ball = Ball(first, parts == BALL)
    release, catch = c["release"], c["catch"]

    curve = ball_curve(c, lens)
    depth = curve[:, 2:]
    flown = np.concatenate([curve[:, :2] / depth * lens.f + [lens.cx, lens.cy], c["size"] * lens.f / depth], 1)

    # x, y, radius of the ball in every frame: swung forward by the own hand, in the air, pulled in by her.
    k = np.arange(n)
    swing = smoothstep(k[:release] / release)[:, None] ** 1.6
    draw_back = np.sin(np.pi * np.clip(k[:release] / (0.6 * release), 0, 1))[:, None] * [14, 26, 3]
    held = [ball.x, ball.y, ball.r] * (1 - swing) + flown[0] * swing + draw_back
    tuck = smoothstep((k[catch + 1 :] - catch) / 11)[:, None]
    ball_at = np.concatenate([held, flown, flown[-1] * (1 - tuck) + np.array(c["tuck"], float) * tuck])
    bob = np.stack([5 * np.sin(k / 8), 7 * np.sin(k / 6.5)], 1) * smoothstep(k / 10)[:, None]
    near = smooth(np.clip((k - (catch - 11)) / 9, 0, 1), 1)  # how far her arm is stretched out

    cut = {v: cv2.GaussianBlur((parts == v).astype(np.float32), (0, 0), 1) for v in (RIDER, RIGHT, LEFT)}
    shoulder, grip, swept = np.array(c["shoulder"], float), np.array(c["grip"], float), np.zeros(size, np.uint8)
    cv2.fillConvexPoly(swept, cv2.convexHull(np.int32([shoulder, grip, *flown[-6:, :2], c["tuck"][:2]])), 1)
    swept = cv2.dilate(swept, np.ones((91, 91), np.uint8)) > 0

    def frame(i):
        img, lab = world.frame(i)
        img = img.astype(np.float32)
        if release - 4 < i:
            zone = np.zeros(size, np.uint8)
            cv2.circle(zone, (1100, 560), 330, 1, -1)
            lab[(zone > 0) & (lab == 0)] = NAMES["swing"]
        if near[i] > 0.02:
            lab[swept & (lab == 0)] = NAMES["reach"]

        def layer(value, name, dx=0.0, dy=0.0, scale=1.0, about=(0, 0)):
            nonlocal img
            m = np.float32([[scale, 0, about[0] * (1 - scale) + dx], [0, scale, about[1] * (1 - scale) + dy]])
            a = cv2.warpAffine(cut[value], m, size[::-1])[..., None]
            rgb = cv2.warpAffine(first, m, size[::-1], borderMode=cv2.BORDER_REPLICATE)
            img, lab[a[..., 0] > 0.4] = img * (1 - a) + rgb * a, NAMES[name]

        layer(RIDER, "rider", *bob[i])
        x, y, r = ball_at[i]
        if i >= catch:
            x, y = np.array([x, y]) + bob[i] * smoothstep((i - catch) / 6)
        rgb, a = ball.draw(x, y, r, 0 if i < release else 26 * (min(i, catch) - release), size)
        hand = grip * (1 - near[i]) + np.array([x, y + 0.6 * r]) * near[i] if i < catch else np.array([x + 0.2 * r, y + 0.75 * r])

        def arm():
            nonlocal img
            elbow = (shoulder + hand) / 2 + [6, 34 * (1 - near[i]) + 14] + bob[i]
            img = tube(img, lab, [shoulder + bob[i], elbow, hand], [44, 36], (24, 92, 92), NAMES["arm"])
            img = tube(img, lab, [hand - [7, 0], hand + [9, -4]], [34], (46, 28, 22), NAMES["arm"])

        def drawn_ball(name):
            nonlocal img
            img, lab[a > 0.4] = img * (1 - a[..., None]) + rgb * a[..., None], NAMES[name]

        if i < release:
            layer(RIGHT, "throwing_hand", x - ball.x, y - ball.y, r / ball.r, (ball.x, ball.y))
            drawn_ball("held_ball")
        else:
            if near[i] > 0.02:
                arm()
            # The open hand follows through, then sinks: a plain glove shape, the fingers are left to the model.
            s = smoothstep((i - release) / 14)
            palm = np.array(c["from"][:2]) + [40, 150] + s * np.array([100, 80])
            img = tube(img, lab, [palm + [250, 330], palm + [60, 80]], [120], (30, 40, 70), NAMES["throwing_hand"])
            for f in ([-62, -34], [-46, -72], [-12, -88], [24, -78]):
                img = tube(img, lab, [palm, palm + f], [26], (52, 33, 25), NAMES["throwing_hand"])
            img = tube(img, lab, [palm + [55, 72], palm], [84], (48, 30, 23), NAMES["throwing_hand"])
            drawn_ball("flying_ball" if i < catch else "held_ball")
        layer(LEFT, "hands", 0, 3 * np.sin(i / 7) * smoothstep(i / 10))
        return np.clip(img, 0, 255).astype(np.uint8), lab

    with flight.ThreadPool(16) as pool:
        frames, labels = map(np.stack, zip(*pool.map(frame, range(n))))
    frames[0] = world.first
    line = [[release + j, round(float(x), 1), round(float(y), 1)] for j, (x, y, _) in enumerate(flown)]
    path = [[p for p in line if p[0] >= i] for i in range(n)]
    return Draft(frames, labels, NAMES, path, {"flying_ball": line})


def read_mask(path):
    return cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
