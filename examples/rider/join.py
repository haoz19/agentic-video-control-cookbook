"""A second rider joins a flight, in the place that was circled on a paused frame.

step "add"   the paused frame stands still; the circle is noise 1, everything else noise 0, so only the circle is painted
step "join"  her cut-out (all that changed inside the circle) flies along in the continued draft of the same flight
How she comes into the picture is made afterwards by enter.py.
"""
import importlib.util
import json
from pathlib import Path

import cv2
import numpy as np

from h3control.draft import Draft, smoothstep

NAMES = dict(tower=10, ring=11, rider=20, circle=40, hands=255)

spec = importlib.util.spec_from_file_location("flight_program", Path(__file__).parent.parent / "flight" / "program.py")
flight = importlib.util.module_from_spec(spec)
spec.loader.exec_module(flight)


def inside(c, size):
    m = np.zeros(size, np.uint8)
    cv2.ellipse(m, [int(v) for v in c["centre"]], [int(v) for v in c["radii"]], 0, 0, 360, 1, -1)
    return m


def difference(before, after, region):
    """What was added between two pictures, as a soft mask."""
    d = np.abs(cv2.GaussianBlur(after, (0, 0), 1).astype(np.float32) - cv2.GaussianBlur(before, (0, 0), 1)).max(-1)
    m = ((d > 26) & (region > 0)).astype(np.uint8)
    m = cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9))), cv2.MORPH_OPEN, np.ones((5, 5)))
    _, part, stats, _ = cv2.connectedComponentsWithStats(m)
    body = (part == 1 + stats[1:, cv2.CC_STAT_AREA].argmax()).astype(np.uint8)
    holes = cv2.findContours(body, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
    return cv2.GaussianBlur(cv2.drawContours(body, holes, -1, 1, -1).astype(np.float32), (0, 0), 1.2)


def program(cfg, folder):
    n, paused = cfg["frames"], cfg["flight"][cfg["pause"]]
    if cfg["step"] == "add":
        labels = inside(cfg["circle"], paused.shape[:2]) * NAMES["circle"]
        return Draft(np.repeat(paused[None], n, 0), np.repeat(labels[None], n, 0), NAMES)

    route, pause, still = json.loads((folder / cfg["route"]).read_text()), cfg["pause"], cfg["still"][-1]
    f = flight.Flight(dict(route["config"], frames=pause + n), (folder / cfg["route"]).parent)
    her = difference(paused, still, inside(cfg["circle"], still.shape[:2]))
    pixels = still.astype(np.float32)

    def frame(k):
        img, lab = f.frame(pause + k)
        go = smoothstep(k / 14)
        x, y = 9 * np.sin(k / 9) * go, (12 * np.sin(k / 6.5) - 6 * np.sin(k / 3.7)) * go
        move = cv2.getRotationMatrix2D(cfg["circle"]["centre"], 1.6 * np.sin(k / 8) * go, 1)
        move[:, 2] += x, y
        a = cv2.warpAffine(her, move, lab.shape[::-1])
        rgb = cv2.warpAffine(pixels, move, lab.shape[::-1], borderMode=cv2.BORDER_REPLICATE)
        front = lab == NAMES["hands"]
        a = np.where(front, 0, a)[..., None]
        lab[a[..., 0] > 0.4] = NAMES["rider"]
        return np.clip(img * (1 - a) + rgb * a, 0, 255).astype(np.uint8), lab

    with flight.ThreadPool(16) as pool:
        frames, labels = map(np.stack, zip(*pool.map(frame, range(n))))
    frames[0] = still
    return Draft(frames, labels, NAMES)
