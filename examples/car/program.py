"""Racing line and drift angle of a car, given along a road -> a rough 3D render of exactly that drive.

cfg["line"]    [[station, offset], ...]  metres along the road, metres right of the centre line
cfg["drift"]   [[station, degrees], ...] nose turned left of the direction of travel
All motion is computed here; blender_scene.py only builds the rough road, sea and car and renders the frames.
Blender axes: x right, y forward, z up. The numbers under MATCH place this world under the car of the first frame.
"""
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np

from h3control.draft import FPS, Draft, smoothstep
from h3control.video import read_image

NAMES = dict(road=1, smoke=2, car=3)
W, H = 1344, 768
MATCH = dict(focal=1408.0, camera_height=2.8, pitch=12.4, car_x=0.35, ahead=9.75, car_heading=np.arctan2(2.5, -0.8))
SPEED = 15.2  # m/s
ROAD = [(5.4, -22), (3.4, -12), (1.9, -3), (0.75, 5), (0.15, 8.6), (-2.1, 16.5), (-7.1, 24.5), (-12.4, 32.3), (-15.2, 38),
        (-16.6, 43.5), (-17.0, 49.5), (-16.4, 57), (-14.2, 66), (-11.6, 76), (-10.2, 87), (-11.6, 98), (-17, 108), (-27, 115),
        (-40, 119), (-60, 121)]  # fmt: skip
CAR_BOX = [(x, y, z) for x in (-2.3, 2.3) for y in (-1.0, 1.0) for z in (0, 0.85)]
CAR_BOX += [(x, y, 1.17) for x in (-0.9, 0.4) for y in (-0.6, 0.6)]


class Road:
    """Smooth centre line, addressed by station: metres along the road, 0 beside the first camera."""

    def __init__(self, points):
        p = np.array(points, float)
        t = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]

        def catmull_rom(q):
            i = int(np.clip(np.searchsorted(t, q) - 1, 1, len(p) - 3))
            u, (a, b, c, d) = (q - t[i]) / (t[i + 1] - t[i]), p[i - 1 : i + 3]
            return 0.5 * (2 * b + (c - a) * u + (2 * a - 5 * b + 4 * c - d) * u**2 + (3 * b - a - 3 * c + d) * u**3)

        self.xy = np.array([catmull_rom(q) for q in np.linspace(t[1], t[-2], 4000)])
        k = np.hanning(260) / np.hanning(260).sum()
        pad = lambda v: np.pad(v, 130, "reflect", reflect_type="odd")
        self.xy = np.stack([np.convolve(pad(v), k, "same")[130:-130] for v in self.xy.T], 1)
        s = np.r_[0, np.cumsum(np.hypot(*np.diff(self.xy, axis=0).T))]
        self.dir = np.gradient(self.xy, s, axis=0)
        self.s = s - s[np.argmin(np.abs(self.xy[:, 1]))]

    def at(self, s, offset=0.0):
        """Point `offset` metres to the right of the centre line."""
        d = np.stack([np.interp(s, self.s, v) for v in self.dir.T], -1)
        d /= np.linalg.norm(d, axis=-1, keepdims=True)
        right = np.stack([d[..., 1], -d[..., 0]], -1)
        return np.stack([np.interp(s, self.s, v) for v in self.xy.T], -1) + np.asarray(offset)[..., None] * right


def along(keys, s):
    """Smooth curve through [[station, value], ...]."""
    grid = np.linspace(-30, 130, 3200)
    k = np.hanning(110) / np.hanning(110).sum()
    v = np.interp(grid, *np.array(keys, float).T)
    return np.interp(s, grid, np.convolve(np.pad(v, 55, "edge"), k, "same")[55:-55])


def drive(cfg):
    """World positions of car and camera. Index 0 is one frame before the clip, so i = frame + 1."""
    road, m = Road(ROAD), MATCH
    t = np.arange(-1, cfg["frames"] + 2) / FPS
    fade = lambda rate: np.exp(-np.maximum(t, 0) * rate)  # blends from the pose in the first frame into the plan
    cam_s = m["ahead"] + SPEED * t
    car_s = cam_s + cfg.get("speed_up", 0) * np.maximum(t - 3, 0) ** 2

    offset, start = along(cfg["line"], car_s), np.array([m["car_x"], m["ahead"]])
    here, right = road.at(m["ahead"]), road.at(m["ahead"], 1.0) - road.at(m["ahead"])
    offset += ((start - here) @ right - offset[1]) * fade(2.5)
    xy = road.at(car_s, offset)
    v = np.gradient(xy, axis=0)
    heading = np.unwrap(np.arctan2(v[:, 1], v[:, 0]))
    drift = np.radians(along(cfg["drift"], car_s))
    drift -= drift[1] * fade(3)
    yaw = heading + drift
    yaw += (m["car_heading"] - yaw[1]) * fade(4)

    # The camera follows the road, not the car, so different lines share the same shot.
    lag = m["ahead"] + 5 * smoothstep(t / 5.2)
    cam = road.at(cam_s - lag)
    cam = np.c_[cam - cam[1] * fade(1.6)[:, None], m["camera_height"] + 2 * smoothstep((t - 0.4) / 4.6)]
    target = np.c_[road.at(cam_s + 1), np.full(len(t), 0.5)]
    first = np.array([0, m["ahead"], m["camera_height"] - m["ahead"] * np.tan(np.radians(m["pitch"]))])
    target += (first - target[1]) * fade(1.6)[:, None]
    fwd = target - cam
    fwd /= np.linalg.norm(fwd, axis=1, keepdims=True)
    side = np.cross(fwd, [0, 0, 1])
    side /= np.linalg.norm(side, axis=1, keepdims=True)
    axes = np.stack([side, np.cross(side, fwd), -fwd], 2)  # columns: right, up, backwards

    steer = np.clip(-drift * 0.8 + 0.1 * np.gradient(heading) * FPS, -0.55, 0.55)
    spin = np.cumsum(np.hypot(*v.T)) / 0.35
    return dict(road=road, xy=xy, yaw=yaw, drift=drift, steer=steer, spin=spin, cam=cam, axes=axes, view_s=cam_s - lag, cam_s=cam_s)


def project(d, i, points):
    """World points -> (N, 3): x, y in pixels of frame i - 1, and depth."""
    q = (np.atleast_2d(points) - d["cam"][i]) @ d["axes"][i]
    z = np.where(np.abs(q[:, 2]) < 1e-6, 1e-6, -q[:, 2])
    return np.stack([W / 2 + MATCH["focal"] * q[:, 0] / z, H / 2 - MATCH["focal"] * q[:, 1] / z, z], 1)


def car_points(d, i, points):
    c, s = np.cos(d["yaw"][i]), np.sin(d["yaw"][i])
    p = np.array(points, float) @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
    return p + [*d["xy"][i], 0]


def road_mask(d, i):
    s = np.arange(d["view_s"][i] - 2, d["cam_s"][i] + 75, 1.0)
    left, right = (project(d, i, np.c_[d["road"].at(s, np.full(len(s), o)), 0 * s]) for o in (-4.3, 4.9))
    m = np.zeros((H, W), np.uint8)
    for k in range(len(s) - 1):
        q = np.array([left[k], left[k + 1], right[k + 1], right[k]])
        if (q[:, 2] > 0.6).all():
            cv2.fillConvexPoly(m, np.clip(q[:, :2], -4000, 5000).round().astype(np.int32), 1)
    return m > 0


def car_mask(d, i):
    m = np.zeros((H, W), np.uint8)
    hull = cv2.convexHull(project(d, i, car_points(d, i, CAR_BOX))[:, :2].astype(np.float32))
    cv2.fillConvexPoly(m, hull.astype(np.int32), 1)
    return cv2.dilate(m, np.ones((9, 9), np.uint8)) > 0


class Smoke:
    """Puffs left behind by sliding rear tyres: fixed in the world, growing and rising with age."""

    def __init__(self, d):
        self.d, rng = d, np.random.default_rng(2)
        octave = lambda n: cv2.resize(rng.random((max(2, H // n), max(2, W // n))).astype(np.float32), (W * 2, H * 2), interpolation=cv2.INTER_CUBIC)
        self.noise = 0.45 * octave(160) + 0.3 * octave(70) + 0.17 * octave(30) + 0.08 * octave(12)
        self.jitter = np.random.default_rng(5).normal(0, 1, (len(d["xy"]), 2, 3, 3))

    def alpha(self, i):
        t = np.zeros((H, W), np.float32)
        for j in range(max(1, i - 34), i + 1):
            amount, age = np.clip((abs(np.degrees(self.d["drift"][j])) - 12) / 25, 0, 1), (i - j) / FPS
            if amount <= 0:
                continue
            for w, wheel in enumerate(car_points(self.d, j, [(-1.45, 0.84, 0.05), (-1.45, -0.84, 0.05)])):
                spread = self.jitter[j, w] * (0.18, 0.18, 0.1) * (1 + 2 * age)
                for x, y, z in project(self.d, i, wheel + spread + [0.5 * age, 0.1 * age, 0.25 + 0.75 * age]):
                    r = max(MATCH["focal"] * (0.3 + 1.25 * age**0.7) / z, 6)
                    x0, x1, y0, y1 = max(0, int(x - 2 * r)), min(W, int(x + 2 * r) + 1), max(0, int(y - 2 * r)), min(H, int(y + 2 * r) + 1)
                    if z > 0.6 and x0 < x1 and y0 < y1:
                        gx = np.exp(-((np.arange(x0, x1) - x) ** 2) / (2 * (0.55 * r) ** 2))
                        gy = np.exp(-((np.arange(y0, y1) - y) ** 2) / (2 * (0.55 * r) ** 2))
                        t[y0:y1, x0:x1] += 0.3 * amount * np.exp(-1.5 * age) * gy[:, None] * gx
        f = i - 1
        n = self.noise[f * 2 % H :][:H, (f * 7) % W :][:, :W]
        return (1 - np.exp(-t * np.clip((n - 0.25) * 2.2, 0.15, 1.6))) * 0.82, n


def render(d, frames):
    blender = os.environ.get("BLENDER") or shutil.which("blender")
    if not blender:
        raise SystemExit("this draft is rendered with Blender 4.x: put `blender` on PATH or set BLENDER=/path/to/blender")
    with tempfile.TemporaryDirectory() as tmp:
        s = np.arange(-18, 150, 0.5)
        plan = dict(out=tmp, frames=frames, width=W, height=H, focal=MATCH["focal"], station=s.tolist())
        plan |= {k: d[k].tolist() for k in ("xy", "yaw", "steer", "spin", "cam", "axes")}
        plan["road"], plan["right"] = d["road"].at(s).tolist(), (d["road"].at(s, np.ones(len(s))) - d["road"].at(s)).tolist()
        Path(tmp, "plan.json").write_text(json.dumps(plan))
        cmd = [blender, "-b", "--factory-startup", "--python-exit-code", "1", "-P", str(Path(__file__).with_name("blender_scene.py")), "--", f"{tmp}/plan.json"]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError(r.stdout[-2000:] + r.stderr[-2000:])
        return np.stack([read_image(f"{tmp}/{k:04d}.png")[..., :3] for k in range(frames)])


def program(cfg, folder):
    d, n = drive(cfg), cfg["frames"]
    frames, labels, smoke = render(d, n), np.zeros((n, H, W), np.uint8), Smoke(d)
    for k in range(n):
        a, noise = smoke.alpha(k + 1)
        dust = np.array([205, 172, 135]) * (0.75 + 0.5 * noise[..., None])
        frames[k] = np.clip(frames[k] * (1 - a[..., None]) + dust * a[..., None], 0, 255).astype(np.uint8)
        labels[k][road_mask(d, k + 1)] = NAMES["road"]
        labels[k][a > 0.12] = NAMES["smoke"]
        labels[k][car_mask(d, k + 1)] = NAMES["car"]
    ground = np.c_[d["xy"][1 : n + 1], np.zeros(n)]
    seen = [project(d, k + 1, ground) for k in range(n)]
    path = [[[j, *np.round(p[:2], 1).tolist()] for j, p in enumerate(q) if j >= k and p[2] > 0.6] for k, q in enumerate(seen)]
    middle = [project(d, k + 1, [*d["xy"][k + 1], 0.55])[0, :2].round(1).tolist() for k in range(n)]
    return Draft(frames, labels, NAMES, path, dict(car=[[k, *p] for k, p in enumerate(middle)]))
