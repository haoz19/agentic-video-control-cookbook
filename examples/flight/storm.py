"""The weather of a finished flight changes in the middle of the shot, the place and the camera path stay.

Sky and sea are drawn again with a storm plate along the same camera path. Stone and hands come from the finished clip and
are only graded to the new light, so their shape is given to the model a second time.
"""
import importlib.util
import json

import cv2
import numpy as np

from h3control.draft import Draft, smoothstep

GREY = np.array([0.3, 0.59, 0.11], np.float32)


def storm_plate(plate):
    """Cold, dark version of the empty first frame with clouds above the horizon."""
    h, w = plate.shape[:2]
    grey = plate @ GREY
    detail = np.clip(grey - cv2.GaussianBlur(grey, (0, 0), 45), -40, 28)
    rng, y = np.random.default_rng(3), np.arange(h, dtype=np.float32)[:, None]
    clouds = 0
    for cells, amount in ((4, 1.0), (9, 0.6), (20, 0.35), (45, 0.2)):
        cell = rng.standard_normal((cells, 2 * cells)).astype(np.float32)
        clouds = clouds + amount * cv2.resize(cell, (w, h), interpolation=cv2.INTER_CUBIC)
    light = np.interp(y, [0, 120, 240, 288, 300, 400, 768], [34, 44, 78, 104, 62, 42, 20])
    light = light * (1 + 0.28 * np.where(y < 290, clouds, 0)) + 1.1 * detail
    return (np.clip(light, 3, 190)[..., None] * np.array([0.86, 1.0, 1.16])).astype(np.float32)


def regrade(img, lamps):
    """Golden light to steel blue. Small bright spots inside `lamps` stay warm."""
    grey = img @ GREY
    spots = np.clip((grey - cv2.GaussianBlur(grey, (0, 0), 14) - 10) / 22, 0, 1) * lamps
    spots = cv2.GaussianBlur(spots.astype(np.float32), (0, 0), 1.2)[..., None]
    cold = (0.45 * img + 0.55 * grey[..., None]) * np.array([0.48, 0.60, 0.78], np.float32)
    warm = np.minimum(1.25 * grey, 255)[..., None] * np.array([1.0, 0.62, 0.22], np.float32)
    return cold * (1 - spots) + warm * spots


def rain(shape, amount, rng):
    """Streaks of drops that fly towards the camera."""
    h, w = shape
    n, out = int(5200 * amount), np.zeros(shape, np.float32)
    z = rng.uniform(2.2, 22, n)
    x, y = rng.uniform(-1.1, 1.1, n) * z, rng.uniform(-0.75, 0.75, n) * z
    near = np.maximum(z - 0.28, 0.6)
    a = np.stack([w / 2 + 750 * x / z, 0.42 * h + 750 * y / z], 1)
    b = np.stack([w / 2 + 750 * (x + 0.05) / near, 0.42 * h + 750 * (y + 0.17) / near], 1)
    for p, q, close in zip((a * 8).astype(int).tolist(), (b * 8).astype(int).tolist(), z < 6):
        cv2.line(out, p, q, 0.42 if close else 0.24, 1, cv2.LINE_AA, 3)
    return cv2.GaussianBlur(out, (0, 0), 1)[..., None] * amount


def program(cfg, folder):
    spec = importlib.util.spec_from_file_location("flight_program", folder / "program.py")
    flight = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(flight)

    clip, start, ramp = cfg["base"], cfg["start"], cfg["ramp"]
    f = flight.Flight(json.loads((folder / cfg["flight"]).read_text())["config"], folder)
    f.sky_plate = storm_plate(f.sky_plate)
    f.haze = np.array([75, 87, 100], np.float32)
    with flight.ThreadPool(16) as pool:
        world, labels = map(np.stack, zip(*pool.map(f.frame, range(f.n))))
    rng, left = np.random.default_rng(7), np.linspace(0, 1, clip.shape[2], dtype=np.float32)[None, :, None]
    frames = clip.copy()
    for k in range(start, f.n):
        old, lab = clip[k].astype(np.float32), labels[k]
        kept = cv2.GaussianBlur((lab > 0).astype(np.float32), (0, 0), 2)[..., None]
        new = world[k] * (1 - kept) + regrade(old, lab == flight.NAMES["ring"]) * kept
        now = smoothstep((k - start) / ramp - 0.6 * left)  # the storm comes in from the left
        img = old * (1 - now) + new * now
        falling = np.clip((k - start - 12) / 16, 0, 1)
        if cfg.get("rain") and falling > 0:
            dry = 1 - 0.85 * cv2.GaussianBlur((lab == flight.NAMES["hands"]).astype(np.float32), (0, 0), 3)[..., None]
            light = np.array([120, 140, 165], np.float32) * (0.55 + img.mean(-1, keepdims=True) / 160)
            img = img + rain(lab.shape, falling, rng) * dry * light * cfg["rain"]
        frames[k] = np.clip(img, 0, 255).astype(np.uint8)
    return Draft(frames, labels, flight.NAMES, [f.path_seen_from(k) for k in range(f.n)])
