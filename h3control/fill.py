"""Paint one frame where a finished film skips a step. All frames that are there stay as they are.

MiniMax-H3 packs every 17 frames into five steps in time, and the first of the five holds a single frame. In a window of 73
frames that is frame 17, 34 or 51: put the missing frame there, give all others as finished, and leave this one to the model.
"""
import cv2
import numpy as np

from .regions import pool

WINDOW, ALONE = 73, (34, 17, 51)


def _flow(a, b):
    a, b = (cv2.cvtColor(x, cv2.COLOR_RGB2GRAY) for x in (a, b))
    return cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM).calc(a, b, None)


def skipped(film, ratio=1.55):
    """[(frame, how much larger the step to it is than the two around it)], the largest first."""
    small = [cv2.resize(f, (448, 256), interpolation=cv2.INTER_AREA) for f in film]
    step = np.array([0, *(np.hypot(*np.moveaxis(_flow(a, b), -1, 0)).mean() for a, b in zip(small, small[1:]))])
    around = np.maximum((step[1:-2] + step[3:]) / 2, 0.3)
    found = [(k + 2, float(r)) for k, r in enumerate(step[2:-1] / around) if r > ratio]
    return sorted(found, key=lambda x: -x[1])


def _between(a, b):
    y, x = np.mgrid[: a.shape[0], : a.shape[1]].astype(np.float32)
    half = lambda src, f: cv2.remap(src, x - f[..., 0] / 2, y - f[..., 1] / 2, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return cv2.addWeighted(half(a, _flow(a, b)), 0.5, half(b, _flow(b, a)), 0.5, 0)


def window(film, at):
    """The job for a new frame before frame `at`, and its place in the 73 frames."""
    place = next((p for p in ALONE if p <= at <= len(film) - (WINDOW - 1 - p)), None)
    if place is None:
        raise SystemExit(f"a frame before {at} needs 17 frames before it and 21 after it; the film has {len(film)}")
    past, future = film[at - place : at], film[at : at + WINDOW - 1 - place]
    frames = np.concatenate([past, _between(past[-1], future[0])[None], future])
    free = np.zeros(frames.shape[:3], np.float32)
    free[place] = 1
    return dict(frames=WINDOW, draft=frames, release=np.float32(pool(free) == 1), first=frames[0], clean=True), place


def fit(new, before, after):
    """The light of the new frame between that of its neighbours, and no sharper than they are."""
    wide = lambda x: cv2.GaussianBlur(x.astype(np.float32), (0, 0), 40)
    sharp = lambda x: cv2.Laplacian(cv2.cvtColor(x.clip(0, 255).astype(np.uint8), cv2.COLOR_RGB2GRAY), cv2.CV_64F).var()
    new = new + (wide(before) + wide(after)) / 2 - wide(new)
    want, soft = (sharp(before) + sharp(after)) / 2, cv2.GaussianBlur(new, (0, 0), 1)
    mixes = [new * (1 - w) + soft * w for w in np.linspace(0, 1, 11)]
    return next((m for m in mixes if sharp(m) <= want), soft).clip(0, 255).round().astype(np.uint8)
