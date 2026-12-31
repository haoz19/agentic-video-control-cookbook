"""A line drawn on the first frame becomes the flight path of the camera.

drawn pixels -> points on the water -> smooth path walked at a given speed -> camera pose (heading, bank, dive)
sky    the first frame without its landmarks, turned with the camera
water  the same picture plus a noise texture that streams past at the right speed
tower  a solid of revolution textured with its cut-out from the first frame
ring   a thick upright plate, so its opening really is a hole the camera can pass
hands  pasted from the first frame, they do not move with the world
"""
from multiprocessing.pool import ThreadPool

import cv2
import numpy as np
from scipy.interpolate import PchipInterpolator, splev, splprep

from h3control.draft import FPS, Draft, Lens, rot_x, rot_y, rot_z, smooth, smoothstep
from h3control.video import read_image

NAMES = dict(tower=10, ring=11, hands=255)


def warp(img, x, y, border=cv2.BORDER_REPLICATE):
    return cv2.remap(img, x.astype(np.float32), y.astype(np.float32), cv2.INTER_LINEAR, borderMode=border)


class Flight:
    def __init__(self, cfg, folder):
        self.c = c = cfg
        self.first = read_image(folder / c["first"])[..., :3]
        self.sky_plate = read_image(folder / c["empty"])[..., :3].astype(np.float32)
        self.hands = (read_image(folder / c["hands"])[..., 0] > 127).astype(np.float32)
        self.n, self.height, horizon = c["frames"], c["camera_height"], c["horizon"]
        h, w = self.first.shape[:2]
        self.lens = Lens(w, h, c["focal"])
        self.pitch0, self.roll0 = np.degrees(np.arctan((horizon - h / 2) / c["focal"])), c["roll"]
        self.rot0 = rot_x(self.pitch0) @ rot_z(self.roll0)
        self.haze = self.sky_plate[horizon - 60 : horizon - 10].mean((0, 1))
        self.rays_full, self.rays_half = self.lens.rays(), self.lens.rays(0.5)
        rng = np.random.default_rng(0)
        octave = lambda n: cv2.resize(rng.standard_normal((n, n)).astype(np.float32), (2048, 2048), interpolation=cv2.INTER_CUBIC)
        self.waves = 0.7 * octave(96) + 0.6 * octave(256) + 0.35 * octave(600)
        self.plan_path()
        self.landmarks = [self.load_landmark(m, folder) for m in c["landmarks"]]

    # ------------------------------------------------------------ the drawn line becomes a camera path
    def plan_path(self):
        c, n = self.c, self.n
        ground = np.vstack([[0, 0], self.lens.on_ground(c["line"], self.rot0, self.height)])
        spline, _ = splprep(ground.T, s=0, k=3)
        dense = np.array(splev(np.linspace(0, 1, 6000), spline)).T
        length = np.r_[0, np.cumsum(np.hypot(*np.diff(dense, axis=0).T))]

        # Distance travelled per frame. A margin of 12 frames on both sides keeps the smoothing honest at the ends.
        pad = 12
        t = np.arange(-pad, n + pad + 1) / FPS
        speed = PchipInterpolator(*np.array(c["speed"], float).T)
        fine = np.linspace(t[0], t[-1], 4000)
        v = speed(np.clip(fine, c["speed"][0][0], c["speed"][-1][0]))
        dist = np.r_[0, np.cumsum((v[1:] + v[:-1]) / 2 * np.diff(fine))]
        dist = np.interp(t, fine, dist - np.interp(0, fine, dist))

        head, tail = (dense[20] - dense[0]) / length[20], (dense[-1] - dense[-21]) / (length[-1] - length[-21])
        pos = np.stack([np.interp(dist, length, dense[:, i]) for i in (0, 1)], 1)
        pos += np.minimum(dist, 0)[:, None] * head + np.maximum(dist - length[-1], 0)[:, None] * tail  # straight on beyond it
        pos = np.stack([smooth(pos[:, i], 1.5) for i in (0, 1)], 1)

        step = np.gradient(pos, axis=0)
        v = np.hypot(*step.T) * FPS
        heading = np.unwrap(np.arctan2(step[:, 0], step[:, 1]))
        look = smooth(np.interp(np.arange(len(t)) + 3, np.arange(len(t)), heading), 3)  # the eyes lead the turn
        turn = np.gradient(smooth(heading, 3)) * FPS
        most = c.get("max_bank", 48)
        bank = smooth(np.clip(np.degrees(np.arctan(turn * v / 9.8 * 0.16)), -most, most), 3)

        cut = slice(pad, pad + n)
        fade = smoothstep(np.arange(n) / c.get("ease_in", 22))  # frame 0 must be exactly the first frame's camera
        sec = np.arange(n) / FPS
        self.x, self.z = (pos[cut] - pos[pad]).T
        up = PchipInterpolator(*np.array(c["altitude"], float).T)(np.clip(sec, 0, c["altitude"][-1][0]))
        self.y = up[0] - up  # y points down
        climb = np.degrees(np.arctan2(np.gradient(smooth(self.y, 3)) * FPS, np.maximum(v[cut], 5)))
        self.dive = smooth(-climb * 0.2, 3) * fade
        self.yaw, self.bank = np.degrees(look[cut]) * fade, bank[cut] * fade
        if c.get("look"):  # extra head turn, [[second, degrees], ...]
            self.yaw = self.yaw + np.interp(sec, *np.array(c["look"], float).T)

    def pose(self, k):
        at = lambda a: np.interp(k, np.arange(self.n), a)
        r = rot_y(at(self.yaw)) @ rot_x(self.pitch0 + at(self.dive)) @ rot_z(at(self.bank) + self.roll0)
        return np.array([at(self.x), at(self.y), at(self.z)]), r

    # ------------------------------------------------------------ the world
    def load_landmark(self, m, folder):
        rgba = read_image(folder / m["image"]).astype(np.float32)
        rgb, alpha = rgba[..., :3], rgba[..., 3]
        m = dict(m, rgb=rgb, alpha=alpha / 255, rows=rgba.shape[0], cols=rgba.shape[1])
        if m["kind"] == "tower":
            gaps = (alpha < 250).astype(np.uint8)
            m["rgb"] = cv2.inpaint(rgb.astype(np.uint8), gaps, 5, cv2.INPAINT_TELEA).astype(np.float32)
            mid = m["cols"] / 2
            r = [max(mid - x.min(), x.max() - mid) if len(x := np.flatnonzero(row > 127)) else 1 for row in alpha]
            r = cv2.dilate(np.array(r, np.float32)[:, None], np.ones((9, 1)))
            m["radius"] = np.maximum(cv2.GaussianBlur(r, (1, 15), 0)[:, 0], 1)
        return m

    def sky(self, d):
        """Colour of the empty first frame in direction d. Past its edge the picture is folded back, darker behind."""
        az = np.degrees(np.arctan2(d[..., 0], d[..., 2]))
        a = np.abs(az)
        m = np.mod(a - 44, 52)
        folded = np.radians(np.sign(az) * np.where(a <= 44, a, np.where(m < 26, 44 - m, m - 8)))
        flat = np.hypot(d[..., 0], d[..., 2])
        p = np.stack([np.sin(folded) * flat, d[..., 1], np.cos(folded) * flat], -1) @ self.rot0
        z = np.maximum(p[..., 2], 1e-3)
        img = warp(self.sky_plate, p[..., 0] / z * self.lens.f + self.lens.cx, p[..., 1] / z * self.lens.f + self.lens.cy, cv2.BORDER_REFLECT)
        behind = smoothstep((a - 40) / 110)[..., None]
        return img * (1 - behind * (1 - np.array([0.66, 0.6, 0.8], np.float32)))

    def water(self, k, taps=8):
        """Streaming texture on the water, blurred over the shutter."""
        out = 0
        for j in range(taps):
            p, r = self.pose(np.clip(k + (j / (taps - 1) - 0.5) * 0.6, 0, self.n - 1))
            d, up = self.rays_half @ r.T.astype(np.float32), self.height - p[1]
            down = np.maximum(d[..., 1], 1e-3)
            t = up / down
            tex = warp(self.waves, np.mod((p[0] + d[..., 0] * t) * 9, 2048), np.mod((p[2] + d[..., 2] * t) * 9, 2048))
            out = out + tex * np.where((d[..., 1] > 1e-3) & (t < 60 * up), np.exp(-t / (5.5 * up)), 0) / taps
        return out

    def draw_tower(self, m, d, to):
        dist = np.hypot(to[0], to[2])
        n = np.array([to[0], 0, to[2]]) / dist
        den = d @ n.astype(np.float32)
        t = dist / np.maximum(den, 1e-3)
        hit = d * t[..., None] - to.astype(np.float32)
        scale = m["rows"] / m["height"]
        row = m["rows"] + hit[..., 1] * scale
        radius = np.interp(np.clip(row, 0, m["rows"] - 1), np.arange(m["rows"]), m["radius"])
        u = hit @ np.array([n[2], 0, -n[0]], np.float32) * scale / radius
        # Angle on the wall, measured from the side the first frame shows; the cut-out is mirrored around the back.
        around = np.degrees(np.arcsin(np.clip(u, -1, 1)) + np.arctan2(to[0], to[2]) - np.arctan2(m["x"], m["z"]))
        around = np.abs(np.mod(around + 50, 200) - 100) - 50
        rgb = warp(m["rgb"], m["cols"] / 2 - radius * 0.9 * np.sin(np.radians(around)), row)
        a = warp(m["alpha"], m["cols"] / 2 + u * radius, row, cv2.BORDER_CONSTANT)
        return rgb, np.where((den > 1e-3) & (np.abs(u) < 1.05) & (row < m["rows"]), a, 0)

    def draw_plate(self, m, d, to, offset):
        z = to[2] + offset
        ok = d[..., 2] * np.sign(z) > 1e-3
        t = z / np.where(ok, d[..., 2], 1)
        scale = m["rows"] / m["height"]
        x, y = m["cols"] / 2 + (d[..., 0] * t - to[0]) * scale, m["rows"] + (d[..., 1] * t - to[1]) * scale
        rgb = warp(m["rgb"], x, y) * (1 if offset == 0 else 0.62)  # the inside of the ring is darker
        return rgb, np.where(ok & (t > 0.3), warp(m["alpha"], x, y, cv2.BORDER_CONSTANT), 0)

    def frame(self, k):
        w, h = self.lens.w, self.lens.h
        p, r = self.pose(k)
        img = self.sky(self.rays_half @ r.T.astype(np.float32))
        img = img * (1 + min(1, k / 4) * 0.6 * self.water(k)[..., None])
        img = cv2.resize(img.astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
        lab = np.zeros((h, w), np.uint8)

        d, layers = self.rays_full @ r.T.astype(np.float32), []
        for m in self.landmarks:
            to = np.array([m["x"], self.height, m["z"]]) - p
            haze = np.clip(1 - np.exp(-((np.hypot(to[0], to[2]) / 260) ** 1.5)), 0, 0.9)
            for off in np.linspace(m.get("thick", 0), 0, 7) if m["kind"] == "ring" else [0]:
                layers.append((np.hypot(to[0], to[2] + off), m, to, off, haze))
        for _, m, to, off, haze in sorted(layers, key=lambda e: -e[0]):
            rgb, a = self.draw_tower(m, d, to) if m["kind"] == "tower" else self.draw_plate(m, d, to, off)
            img = img * (1 - a[..., None]) + (rgb * (1 - haze) + self.haze * haze) * a[..., None]
            lab[a > 0.3] = NAMES[m["kind"]]

        sway = (0, 0) if k == 0 else (4 * np.sin(2 * np.pi * k / 40), abs(4 * np.sin(2 * np.pi * k / 31)))
        move = np.float32([[1, 0, sway[0]], [0, 1, sway[1]]])
        a = cv2.warpAffine(cv2.GaussianBlur(self.hands, (0, 0), 1), move, (w, h))
        near = cv2.warpAffine(self.first.astype(np.float32), move, (w, h), borderMode=cv2.BORDER_REPLICATE)
        img = img * (1 - a[..., None]) + near * a[..., None]
        lab[a > 0.1] = NAMES["hands"]
        return np.clip(img, 0, 255).astype(np.uint8), lab

    def path_seen_from(self, k):
        """The rest of the path on the water, as frame k sees it."""
        pose, out = self.pose(k), []
        for j in range(k, self.n, 2):
            q = self.lens.project([self.x[j], self.height, self.z[j]], pose)
            if q and -2000 < q[0] < 3400 and q[1] < 1500:
                out.append([j, round(float(q[0]), 1), round(float(q[1]), 1)])
        return out

    def track(self, m):
        out = []
        for k in range(self.n):
            q = self.lens.project([m["x"], self.height - m["height"] / 2, m["z"]], self.pose(k))
            if q and abs(q[0]) < 4000:
                out.append([k, round(float(q[0]), 1), round(float(q[1]), 1)])
        return out


def program(cfg, folder):
    f = Flight(cfg, folder)
    with ThreadPool(16) as pool:
        frames, labels = map(np.stack, zip(*pool.map(f.frame, range(f.n))))
    frames[0] = f.first
    path = [f.path_seen_from(k) for k in range(f.n)]
    return Draft(frames, labels, NAMES, path, {m["kind"]: f.track(m) for m in f.landmarks})
