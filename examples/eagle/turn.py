"""The mouse turns the camera to the stone eagle. No 3D scene: two pictures, the frame in which she arrives (the last one of
cfg["after"]) and a still of the terrace with the statue, are swept past one camera that turns by the mouse angle.
The statue is a layer of its own that comes in faster than the view behind it, because it stands closer.
"""
import cv2
import numpy as np

from h3control.draft import Draft, rot_y, smoothstep
from h3control.video import read_image

FOCAL = 900


def program(cfg, folder):
    n, lock = cfg["frames"], cfg["overlap"]
    arrival = cfg["after"][-1].astype(np.float32)
    still = read_image(folder / cfg["still"])[..., :3].astype(np.float32)
    mask = read_image(folder / cfg["mask"])[..., 0] > 127
    h, w = mask.shape

    # the mouse: `turn` degrees in the frames `mouse`, slow, fast, slow
    a, b = cfg["mouse"]
    speed = np.zeros(n)
    speed[a:b] = np.sin(np.pi * (np.arange(b - a) + 0.5) / (b - a)) ** 2
    angle = cfg["turn"] * np.cumsum(speed) / speed.sum()

    lens = np.array([[FOCAL, 0, w / 2], [0, FOCAL, h / 2], [0, 0, 1.0]])
    turned = lambda deg: lens @ rot_y(-deg) @ np.linalg.inv(lens)
    warp = lambda img, m, edge=cv2.BORDER_CONSTANT: cv2.warpPerspective(img, m, (w, h), flags=cv2.INTER_CUBIC, borderMode=edge)
    full = np.ones((h, w), np.float32)

    # the still gets the light of the arrival frame, measured where both show the same
    seen = warp(full, turned(cfg["still_at"])) > 0.99
    both = seen & (np.arange(w) < 850)
    there = warp(arrival, turned(cfg["still_at"]), cv2.BORDER_REFLECT_101)
    still = np.clip(still * there[both].mean(0) / still[both].mean(0), 0, 255)

    # the view behind the statue: the arrival frame where it reaches that far, a rough fill elsewhere
    hole = cv2.dilate(mask.astype(np.uint8), np.ones((13, 13)))
    small = cv2.resize(still.astype(np.uint8), (w // 4, h // 4), interpolation=cv2.INTER_AREA)
    rough = cv2.inpaint(small, cv2.resize(hole, (w // 4, h // 4), interpolation=cv2.INTER_NEAREST), 6, cv2.INPAINT_TELEA)
    rough = np.where(seen[..., None], there, cv2.resize(rough, (w, h)).astype(np.float32))
    soft = cv2.GaussianBlur(hole.astype(np.float32), (0, 0), 4)[..., None]
    behind = still * (1 - soft) + rough * soft
    statue = cv2.GaussianBlur(cv2.erode(mask.astype(np.uint8), np.ones((3, 3))).astype(np.float32), (0, 0), 1.2)

    frames = np.empty((n, h, w, 3), np.uint8)
    labels = np.zeros((n, h, w), np.uint8)
    frames[:lock] = cfg["after"][-lock:]
    for i in range(lock, n):
        u, rest = angle[i] / cfg["turn"], angle[i] - cfg["still_at"]
        near = cv2.distanceTransform((warp(full, turned(rest)) > 0.99).astype(np.uint8), cv2.DIST_L2, 3)
        mix = (smoothstep((u - 0.3) / 0.65) * np.clip(near / 90, 0, 1))[..., None]
        img = warp(arrival, turned(angle[i]), cv2.BORDER_REFLECT_101) * (1 - mix) + warp(behind, turned(rest), cv2.BORDER_REPLICATE) * mix
        slide = np.array([[1, 0, cfg["slide"][0] * (1 - u) + cfg["slide"][1] * u], [0, 1, 0], [0, 0, 1.0]]) @ turned(rest)
        alpha = np.clip(warp(statue, slide), 0, 1)[..., None]
        frames[i] = np.clip(img * (1 - alpha) + warp(still, slide) * alpha, 0, 255)
        her = int(cfg["her"] + FOCAL * np.tan(np.radians(-rest)))
        if 0.02 < u < 0.98:
            labels[i, :620, her + 260 :] = 2
        labels[i, 190:690, max(her - 150, 0) : her + 150] = 1
    inputs = [{"mouse": [float(s), 0]} for s in speed]
    return Draft(frames, labels, {"her": 1, "statue side": 2}, inputs=inputs)
