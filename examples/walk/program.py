"""Keys and mouse -> a third-person walk through ruins, as a rough 3D render.

motion.py turns the input into a path, a camera and footprints, person.py puts a body on the footprints, blender_scene.py
renders the scene. A long walk is generated in overlapping parts; "start" is the frame at which this part begins.
"""
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np

from h3control.draft import Draft, smooth
from h3control.video import read_image

from motion import simulate
from person import animate

W, H, FOCAL = 1344, 768, 900
NAMES = dict(walker=1, legs=2)


def render(cfg, walk, frames):
    blender = os.environ.get("BLENDER") or shutil.which("blender")
    if not blender:
        raise SystemExit("this draft is rendered with Blender 4.x: put `blender` on PATH or set BLENDER=/path/to/blender")
    with tempfile.TemporaryDirectory() as tmp:
        arrays = {}
        for name, (vertices, faces) in animate(walk).items():
            arrays[f"v_{name}"], longest = vertices, max(map(len, faces))
            arrays[f"f_{name}"] = np.array([[*f, *[-1] * (longest - len(f))] for f in faces])
        np.savez(f"{tmp}/walker.npz", **arrays)
        plan = dict(out=tmp, walker=f"{tmp}/walker.npz", camera=walk.camera.tolist(), yaw=walk.yaw.tolist(), pitch=walk.pitch.tolist(),
                    path=walk.at.tolist(), focal=FOCAL, width=W, height=H, samples=cfg.get("samples", 32), percent=cfg.get("percent", 75), exposure=0.45, frames=frames)  # fmt: skip
        Path(tmp, "plan.json").write_text(json.dumps(plan))
        cmd = [blender, "-b", "--factory-startup", "--python-exit-code", "1", "-P", str(Path(__file__).with_name("blender_scene.py"))]
        r = subprocess.run([*cmd, "--", f"{tmp}/plan.json"], capture_output=True, text=True)
        if r.returncode:
            raise SystemExit(f"Blender failed:\n{r.stdout[-1500:]}\n{r.stderr[-3000:]}")
        images = np.stack([cv2.resize(read_image(Path(tmp, f"{f:04d}.png"))[..., :3], (W, H), interpolation=cv2.INTER_CUBIC) for f in frames])
        labels = np.stack([cv2.resize(m, (W, H), interpolation=cv2.INTER_NEAREST) for m in np.load(f"{tmp}/labels.npy")])
    return images, labels


def tone_curves(render, picture):
    """Per colour channel, the curve that gives the render the light of the first frame."""
    q, curves = np.linspace(0, 1, 257), []
    for a, b in zip(render.reshape(-1, 3).T, picture.reshape(-1, 3).T):
        x = np.maximum.accumulate(np.quantile(a, q) + np.arange(257) * 1e-3)
        curves.append(smooth(np.interp(np.arange(256), x, np.quantile(b, q)), 5))
    return np.stack(curves, -1)


def program(cfg, folder):
    walk = simulate(cfg)
    start, n = cfg["start"], cfg["frames"]
    images, labels = render(cfg, walk, [0, *range(start, start + n)])
    if cfg.get("first"):  # the light of the painted first frame, for as long as the camera is inside the hall
        curves, grey = tone_curves(images[0], read_image(folder / cfg["first"])[..., :3]), np.arange(256)[:, None]
        for k in range(n):
            out = np.clip((walk.camera[start + k, 1] - 6.5) / 6.5, 0, 1)
            bright = np.clip((grey / 255 - 0.55) / 0.35, 0, 1)
            much = 0.75 * (1 - out * out * (3 - 2 * out)) * (1 - bright * bright * (3 - 2 * bright))
            table = np.clip(grey * (1 - much) + curves * much, 0, 255).astype(np.uint8)
            images[k + 1] = np.stack([table[images[k + 1, ..., c], c] for c in range(3)], -1)
    fastest = max(max(map(abs, r["mouse"])) for r in walk.inputs) or 1
    inputs = [dict(r, mouse=[round(m / fastest, 3) for m in r["mouse"]]) for r in walk.inputs[start : start + n]]
    return Draft(images[1:], labels[1:], NAMES, inputs=inputs)
