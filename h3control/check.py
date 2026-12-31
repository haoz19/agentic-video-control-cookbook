"""Compare a finished clip with its draft: numbers for what can be measured, a contact sheet for what has to be looked at."""
import cv2
import numpy as np


def _edges(img):
    g = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), (0, 0), 1.5).astype(np.float32)
    e = np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))
    return e / (cv2.GaussianBlur(e, (0, 0), 25) + 4)  # relative to the surroundings, so dark areas count as well


def _outline(mask):
    m = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    m[:3], m[-3:], m[:, :3], m[:, -3:] = 0, 0, 0, 0
    return np.argwhere(m)[:, ::-1]


def offsets(clip, labels, value, reach=48):
    """Shift (dx, dy) that best puts the outline of a region in the draft onto edges in the clip, per frame.
    Rows: frame, dx, dy in full-size pixels. Frames without a clear match are left out. Near matches count for more than
    far ones, because a landscape is full of other edges."""
    out = []
    shifts = np.array([(x, y) for y in range(-reach, reach + 1, 2) for x in range(-reach, reach + 1, 2)])
    near = 1 - 0.6 * np.hypot(*shifts.T) / reach
    for k in range(len(clip)):
        small = cv2.resize(clip[k], None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
        p = _outline(cv2.resize((labels[k] == value).astype(np.uint8), small.shape[1::-1], interpolation=cv2.INTER_NEAREST))
        if len(p) < 60:
            continue
        p = p[:: max(1, len(p) // 600)]
        e = np.pad(_edges(small), reach, mode="constant")
        score = np.array([e[p[:, 1] + y + reach, p[:, 0] + x + reach].mean() for x, y in shifts])
        usual = np.median(score)
        score *= near
        i = score.argmax()
        if score[i] > 1.35 * usual:
            out.append([k, *(shifts[i] * 2).tolist()])
    return out


def keep_light(clip, reference=6):
    """One tone curve per channel for the whole clip, so that brightness does not change after the first frame.
    The curve maps frame `reference` to frame 0; optical flow finds the points that both frames show."""
    gray = [cv2.cvtColor(clip[k], cv2.COLOR_RGB2GRAY) for k in (0, reference)]
    flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM).calc(*gray, None)
    y, x = np.mgrid[: clip.shape[1], : clip.shape[2]].astype(np.float32)
    x, y = x + flow[..., 0], y + flow[..., 1]
    moved = cv2.remap(clip[reference], x, y, cv2.INTER_LINEAR)
    both = (x > 0) & (y > 0) & (x < clip.shape[2] - 1) & (y < clip.shape[1] - 1)
    ramp, out = np.minimum(np.arange(len(clip)) / reference, 1), clip.copy()
    for c in range(3):
        have, want = moved[both][:, c], clip[0][both][:, c]
        steps = np.unique(np.percentile(have, np.linspace(1, 99, 16)).astype(int))
        bins = [(have >= lo) & (have < hi) for lo, hi in zip(steps, steps[1:])]
        gain = np.array([(want[b].mean() + 1) / (have[b].mean() + 1) if b.any() else 1 for b in bins])
        gain = cv2.GaussianBlur(np.clip(gain, 0.8, 1.6)[:, None], (1, 5), 0)[:, 0]
        curve = np.interp(np.arange(256), np.r_[(steps[1:] + steps[:-1]) / 2, 255], np.r_[gain, 1]) * np.arange(256)
        curve = np.maximum.accumulate(curve)
        for k in range(1, len(clip)):
            table = np.arange(256) * (1 - ramp[k]) + curve * ramp[k]
            out[k][..., c] = np.clip(table, 0, 255).round().astype(np.uint8)[clip[k][..., c]]
    return out


def match_light(clip, previous):
    """One gain per channel, so that the clip starts as bright as the last frame of the one before it."""
    a, b = previous.astype(np.float32), clip[0].astype(np.float32)
    ok = (a.max(2) < 235) & (b.max(2) < 235)
    gain, v = np.clip(a[ok].sum(0) / b[ok].sum(0), 0.92, 1.08), np.arange(256, dtype=np.float32)
    out = clip.copy()
    for c, g in enumerate(gain):
        table = np.where(v < 200, v * g, 200 * g + (v - 200) * (255 - 200 * g) / 55)
        out[..., c] = np.clip(table, 0, 255).round().astype(np.uint8)[clip[..., c]]
    return out


def continue_from(clip, before):
    """`clip` repeats the last frames of a finished clip: match its light there, then fade over from one to the other."""
    n = len(before)
    fade = ((np.arange(n) + 1) / (n + 1))[:, None, None, None].astype(np.float32)
    out = clip.copy()
    for c in range(3):  # each grey level gets the change that it needs in the repeated frames
        have, want = clip[1:n, ::2, ::2, c].ravel(), before[1:n, ::2, ::2, c].ravel().astype(np.float32)
        count = np.bincount(have, minlength=256)
        shift = np.bincount(have, want - have, 256) / np.maximum(count, 1)
        near = lambda x: cv2.GaussianBlur(x.astype(np.float64)[:, None], (1, 41), 0)[:, 0]
        shift = near(shift * count) / (near(count) + 1e-6)
        table = np.maximum.accumulate(np.arange(256) + np.clip(shift, -20, 20))
        out[..., c] = np.clip(table, 0, 255).round().astype(np.uint8)[clip[..., c]]
    out[:n] = (before * (1 - fade) + out[:n] * fade + 0.5).astype(np.uint8)
    return out


def check(clip, draft, regions=(), continued=False):
    """Returns (report dict, contact sheet). A clip that repeats the end of another one cannot jump after its first frame."""
    report, notes = {}, []
    for name in regions:
        o = np.array(offsets(clip, draft.labels, draft.names[name]), float).reshape(-1, 3)
        seen = int(sum((draft.labels[k] == draft.names[name]).sum() > 2000 for k in range(len(clip))))
        d = np.hypot(o[:, 1], o[:, 2])
        report[name] = dict(frames_visible=seen, frames_measured=len(o))
        if len(o):
            report[name] |= dict(median_px=round(float(np.median(d)), 1), p90_px=round(float(np.percentile(d, 90)), 1))
            if np.median(d) > 0.03 * clip.shape[2]:
                notes.append(f"{name} is {np.median(d):.0f} px off its place: lower its noise by 0.03")
        elif seen:
            notes.append(f"{name}: no clear outline found in the clip, look at the sheet")

    small = np.stack([cv2.resize(f, (336, 192), interpolation=cv2.INTER_AREA) for f in clip]).astype(np.float32)
    step = np.abs(np.diff(small, axis=0)).mean((1, 2, 3))
    light = small.mean((1, 2, 3))
    report["first_step"] = round(float(step[0] / np.median(step[1:9])), 2)
    report["light_after_first_frame"] = round(float(light[4] / light[0]), 2)
    if report["first_step"] > 2.5 and step[0] > 3 and not continued:
        notes.append("the clip jumps after the first frame: make draft frame 1 match the first frame, or lower the overall noise")
    if not 0.85 < report["light_after_first_frame"] < 1.18:
        notes.append("brightness changes right after the first frame: match the draft's light to it, or set \"keep_light\": true")
    report["notes"] = notes
    return report, sheet(clip, draft)


def sheet(clip, draft, count=8, width=480):
    """Rows of draft over clip, with region outlines and the control line drawn on both. Without a draft: the clip alone."""
    ks = np.linspace(0, len(clip) - 1, count).round().astype(int)
    h = round(width * clip.shape[1] / clip.shape[2])
    cells = []
    for k in ks:
        pair = []
        for src in (draft.frames, clip) if len(draft.frames) else (clip,):
            img = src[k].copy()
            for i, v in enumerate(draft.names.values()):
                c, _ = cv2.findContours((draft.labels[k] == v).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(img, c, -1, [(0, 255, 255), (255, 0, 255), (0, 255, 0)][i % 3], 2)
            if draft.path and len(draft.path[k]) > 1:
                p = np.clip([q[1:] for q in draft.path[k]], -4000, 6000).round().astype(np.int32)
                cv2.polylines(img, [p], False, (255, 190, 60), 4, cv2.LINE_AA)
            img = cv2.resize(img, (width, h), interpolation=cv2.INTER_AREA)
            cv2.putText(img, f"{k}", (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
            pair.append(img)
        cells.append(np.vstack(pair))
    half = (count + 1) // 2
    return np.vstack([np.hstack(cells[:half]), np.hstack(cells[half : 2 * half])])
