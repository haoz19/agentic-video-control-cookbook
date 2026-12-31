"""A game of chess from its move list -> a rough 3D render of the hand that plays one move.

game.py says where pieces and hand are, blender_scene.py renders them, this file joins them with the backdrop and labels
every pixel. Nearly all of the picture is held tightly, so that each piece keeps its shape and its square.
"""
import json
import os
import shutil
import subprocess
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from h3control.draft import Draft
from h3control.video import read_image

from game import FRAMES, TABLE, Segment, arm, ease
from knight import knight_head

W, H = 1344, 768
NAMES = dict(pieces=1, far_pieces=2, board=3, sleeve=4, hand=5)
AIM, DISTANCE, LENS, AZIMUTH, ELEVATION = np.array([3.4, 4.35, 0.55]), 17.5, 50, np.radians(-64), np.radians(18)
BACK = np.array([np.sin(AZIMUTH) * np.cos(ELEVATION), -np.cos(AZIMUTH) * np.cos(ELEVATION), np.sin(ELEVATION)])  # board to camera
HORIZON, SUN_AT = 300, (670, 255)
SUN, DUSK = np.array([255, 176, 92], np.float32), np.array([128, 92, 124], np.float32)


def camera_and_focus(seg, f):
    ahead = -BACK * [1, 1, 0]
    ahead /= np.linalg.norm(ahead)
    right = np.cross(-BACK, [0, 0, 1])
    right /= np.linalg.norm(right)
    t = -0.45 + 1.6 * (seg.index * (FRAMES - 1) + f) / (seg.count * (FRAMES - 1))  # one slow push-in over the whole game
    at = AIM + BACK * DISTANCE + (ahead * 1.5 - right * 0.5 + [0, 0, -0.35]) * t
    hero = seg.pieces(f)[seg.hero]
    if seg.b[2] == TABLE:  # the focus does not follow a captured piece off the board
        hero = hero + (seg.a - hero) * ease((f - 60) / 25)
    focus = seg.focus_from + (hero - seg.focus_from) * ease((f - 6) / 34)
    return at, float((focus + [0, 0, 0.9] - at) @ -BACK) - 0.15


def render(seg, samples):
    blender = os.environ.get("BLENDER") or shutil.which("blender")
    if not blender:
        raise SystemExit("this draft is rendered with Blender 4.x: put `blender` on PATH or set BLENDER=/path/to/blender")
    with tempfile.TemporaryDirectory() as tmp:
        shapes = dict(zip(("knight_v", "knight_f"), knight_head()))
        with ProcessPoolExecutor() as pool:
            for f, parts in enumerate(pool.map(arm, [seg] * FRAMES, range(FRAMES))):
                for k, (v, t) in parts.items():
                    shapes[f"{k}_v_{f}"], shapes[f"{k}_f_{f}"] = v, t
        np.savez(f"{tmp}/shapes.npz", **shapes)
        rows = []
        for f in range(FRAMES):
            at, focus = camera_and_focus(seg, f)
            rows.append(dict(pieces={n: p.tolist() for n, p in seg.pieces(f).items()}, camera=at.tolist(), focus=focus))
        plan = dict(out=tmp, shapes=f"{tmp}/shapes.npz", names=seg.names, side=seg.side, table=TABLE, view=(-BACK).tolist(), lens=LENS,
                    clock=seg.index * (FRAMES - 1), width=W, height=H, samples=samples, frames=rows)  # fmt: skip
        Path(tmp, "plan.json").write_text(json.dumps(plan))
        cmd = [blender, "-b", "--factory-startup", "--python-exit-code", "1", "-P", str(Path(__file__).with_name("blender_scene.py"))]
        r = subprocess.run([*cmd, "--", f"{tmp}/plan.json"], capture_output=True, text=True)
        if r.returncode:
            raise SystemExit(f"Blender failed:\n{r.stderr[-3000:]}")
        rgba = np.stack([read_image(Path(tmp, f"{f:04d}.png")) for f in range(FRAMES)])
        numbers = np.load(f"{tmp}/numbers.npy")
    return rgba, np.stack([cv2.medianBlur(n, 5) for n in numbers])


class Backdrop:
    """A picture of a ruined cathedral above the waterline, its mirror image below, mist and sun shafts in front."""

    def __init__(self, plate):
        self.plate, self.sill = plate.astype(np.float32), len(plate) - HORIZON
        self.y, self.x = np.mgrid[:H, :W].astype(np.float32)
        rng = np.random.default_rng(1)
        n = cv2.GaussianBlur(rng.standard_normal((H, 2 * W)).astype(np.float32), (0, 0), sigmaX=150, sigmaY=16)
        lo, hi = np.percentile(n, (1, 99))
        self.fog = np.clip((n - lo) / (hi - lo), 0, 1)
        self.spokes = np.r_[rng.random(120), 0]
        self.spokes[-1] = self.spokes[0]
        near = np.exp(-(((self.x - SUN_AT[0]) / 420) ** 2))[..., None]
        self.tint = SUN * near + DUSK * (1 - near)
        self.vignette = (1 - 0.4 * np.clip(np.hypot((self.x - W / 2) / W * 1.9, (self.y - H / 2) / H * 1.7) - 0.6, 0, 1))[..., None]

    def mist(self, t):
        band = np.exp(-(((self.y - HORIZON) / np.where(self.y < HORIZON, 72, 62)) ** 2))
        return (band * (0.42 + 0.55 * np.roll(self.fog, int(1.6 * t), 1)[:, :W]))[..., None]

    def shafts(self, t):
        angle = np.arctan2(self.y - SUN_AT[1], self.x - SUN_AT[0]) / (2 * np.pi) + 0.5
        turn = lambda a: np.interp(a % 1 * 120, np.arange(121), self.spokes)
        light = 0.30 + 0.95 * turn(angle + 0.00055 * t) * turn(0.62 * angle + 0.3 - 0.0008 * t)
        fade = np.exp(-np.hypot(self.x - SUN_AT[0], 1.1 * (self.y - SUN_AT[1])) / 470)
        return (cv2.GaussianBlur(light.astype(np.float32), (0, 0), 4) * fade)[..., None] * SUN * 0.42

    def compose(self, rgba, in_front, t):
        """`in_front`: 0 to 1 per pixel, things nearer than the shafts of light."""
        zoom = 1 + 0.00004 * t
        row = np.where(self.y < HORIZON, self.y, HORIZON - 0.85 * (self.y - HORIZON))  # below the waterline: its reflection
        src = ((self.x - SUN_AT[0]) / zoom + SUN_AT[0], (np.clip(row, 0, HORIZON - 1) - HORIZON) / zoom + len(self.plate) - 1)
        back = cv2.remap(self.plate, *(s.astype(np.float32) for s in src), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        depth = np.clip((self.y - HORIZON) / 200, 0, 1)[..., None]
        back = np.where(self.y[..., None] > HORIZON, cv2.GaussianBlur(back, (0, 0), sigmaX=3, sigmaY=9) * (0.96 - 0.5 * depth), back)
        mist = self.mist(t)
        back = back * (1 - 0.8 * mist) + self.tint * 0.8 * mist

        a = rgba[..., 3:].astype(np.float32) / 255
        u = rgba[..., :3].astype(np.float32) / 255
        u = 0.5 * u + 0.5 * u * u * (3 - 2 * u)
        grey = u.mean(-1, keepdims=True)
        front = 255 * np.clip(grey + 1.08 * (u - grey), 0, 1) * np.array([1.03, 1, 0.94], np.float32)
        far = np.clip((420 - self.y) / 130, 0, 1)[..., None] * mist * 0.2
        out = (front * (1 - far) + self.tint * far) * a + back * (1 - a)
        light = np.clip(self.shafts(t) * (1 - 0.8 * in_front[..., None]), 0, 250) / 255
        return np.clip((255 - (255 - out) * (1 - light)) * self.vignette, 0, 255).astype(np.uint8)


def label(numbers, names):
    """Object numbers -> regions. Pieces that look small in the first frame are a region of their own."""
    out = np.zeros_like(numbers)
    out[(numbers >= 100) & (numbers <= 103)] = NAMES["board"]
    out[numbers == 111], out[numbers == 110] = NAMES["sleeve"], NAMES["hand"]
    for i in range(1, len(names) + 1):
        rows = np.flatnonzero((numbers[0] == i).any(1))
        out[numbers == i] = NAMES["far_pieces" if len(rows) and np.ptp(rows) < 100 else "pieces"]
    return out


def program(cfg, folder):
    seg = Segment(cfg)
    rgba, numbers = render(seg, cfg.get("samples", 8))
    backdrop, frames = Backdrop(read_image(folder / "arch.png")[..., :3]), []
    for f in range(FRAMES):
        moving = cv2.GaussianBlur(((numbers[f] == 110) | (numbers[f] == 111)).astype(np.float32), (0, 0), 4)
        frames.append(backdrop.compose(rgba[f], moving, seg.index * (FRAMES - 1) + f))

    path = []
    right = np.cross(-BACK, [0, 0, 1])
    right, focal = right / np.linalg.norm(right), LENS / 36 * W
    for f in range(FRAMES):
        at, line = camera_and_focus(seg, f)[0], []
        for j in range(max(f, 52), 91, 2):
            d = seg.carried(j) + [0, 0, 0.6] - at
            z = d @ -BACK
            line.append([j, round(W / 2 + focal * (d @ right) / z, 1), round(H / 2 - focal * (d @ np.cross(right, -BACK)) / z, 1)])
        path.append(line)
    return Draft(np.stack(frames), label(numbers, seg.names), NAMES, path)
