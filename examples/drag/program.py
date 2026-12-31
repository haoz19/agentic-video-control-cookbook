"""Move cut-out objects over a still picture. The shortest way to a draft; start here for a new idea.

cfg["objects"]  [{"name", "outline": [[x, y], ...] on the first frame, "move": [[frame, x, y, scale, degrees], ...]}]
                x, y is where the bottom centre of the object goes, scale 1 is its size in the first frame.
                Later objects are drawn in front of earlier ones. "keep": true leaves the object where it is.
cfg["empty"]    optional picture of the scene without the objects; without it the holes are filled from around them
cfg["camera"]   optional [[frame, zoom, x, y], ...]: zoom in on the point x, y
"""
import cv2
import numpy as np
from scipy.interpolate import PchipInterpolator

from h3control.draft import Draft
from h3control.video import read_image


def curve(keys, n):
    """Smooth curve through [[frame, values...], ...], one row per frame; it holds still after the last key."""
    k = np.array(keys, float)
    if len(k) == 1:
        return np.repeat(k[:, 1:], n, 0)
    return PchipInterpolator(k[:, 0], k[:, 1:])(np.clip(np.arange(n), k[0, 0], k[-1, 0]))


def program(cfg, folder):
    first = read_image(folder / cfg["first"])[..., :3]
    n, (h, w) = cfg["frames"], first.shape[:2]
    masks, moves = [], []
    for o in cfg["objects"]:
        m = cv2.fillPoly(np.zeros((h, w), np.uint8), [np.array(o["outline"], np.int32)], 1)
        x, y, bw, bh = cv2.boundingRect(m)
        o["foot"] = (x + bw / 2, y + bh)
        masks.append(m)
        rest = [[0, *o["foot"], 1, 0]]
        moves.append(curve(rest if o.get("keep") else o["move"], n))
    if cfg.get("empty"):
        plate = read_image(folder / cfg["empty"])[..., :3]
    else:
        holes = cv2.dilate(np.maximum.reduce(masks), np.ones((15, 15), np.uint8))
        plate = cv2.inpaint(first, holes, 9, cv2.INPAINT_TELEA)
    camera = curve(cfg.get("camera", [[0, 1, w / 2, h / 2]]), n)
    names = {o["name"]: i + 1 for i, o in enumerate(cfg["objects"])}

    frames, labels = np.zeros((n, h, w, 3), np.uint8), np.zeros((n, h, w), np.uint8)
    feet = np.zeros((len(masks), n, 2))
    view = lambda k: np.array([[z := camera[k][0], 0, camera[k][1] * (1 - z)], [0, z, camera[k][2] * (1 - z)], [0, 0, 1]])
    for k in range(n):
        v = view(k)
        img = cv2.warpAffine(plate, v[:2], (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT).astype(np.float32)
        for i, (o, m, move) in enumerate(zip(cfg["objects"], masks, moves)):
            x, y, scale, turn = move[k]
            a = np.vstack([cv2.getRotationMatrix2D(o["foot"], -turn, scale), [0, 0, 1]])
            a[:2, 2] += np.array([x, y]) - o["foot"]
            a = (v @ a)[:2]
            alpha = cv2.warpAffine(cv2.GaussianBlur(m.astype(np.float32), (0, 0), 1), a, (w, h))
            img += (cv2.warpAffine(first, a, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT) - img) * alpha[..., None]
            labels[k][alpha > 0.3] = i + 1
            feet[i, k] = (v @ [x, y, 1])[:2]
        frames[k] = np.clip(img, 0, 255).astype(np.uint8)
    frames[0] = first

    # The control line: where the first moving object still has to go, as frame k sees it.
    lead = next(i for i, o in enumerate(cfg["objects"]) if not o.get("keep"))
    path = [[[j, *(view(k) @ [*moves[lead][j, :2], 1])[:2].round(1).tolist()] for j in range(k, n, 2)] for k in range(n)]
    tracks = {o["name"]: [[k, *p] for k, p in enumerate(f.round(1).tolist())] for o, f in zip(cfg["objects"], feet)}
    return Draft(frames, labels, names, path, tracks)
