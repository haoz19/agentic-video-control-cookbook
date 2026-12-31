"""Show the input on the result: the drawn line, the typed instruction, the pressed keys and the mouse.

The clip is held on its first frame while the instruction is typed and the line is drawn, then it plays with the rest of
the line lying in the scene, hidden behind the regions in front of it. Every mark comes from the draft, nothing is tracked.
"""
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FPS = 24
INK = (14, 16, 20)


def font(size):
    return ImageFont.load_default(size)  # Aileron, public domain, ships with Pillow


def ease(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def draw_line(img, pts, now, colour, hide=None, upto=1.0):
    """pts: [[path frame, x, y], ...]. The line is thick where the path is close in time, thin far ahead."""
    p = np.array([q for q in pts if -3000 < q[1] < 5000 and -3000 < q[2] < 4000], float)
    if len(p) < 2:
        return img
    p = p[: max(2, int(np.ceil(len(p) * upto)))]
    h, w = img.shape[:2]
    core, glow, white = (np.zeros((h, w), np.uint8) for _ in range(3))
    for a, b in zip(p[:-1], p[1:]):
        k = np.clip(24 / (a[0] - now + 6), 0.45, 1.7) * w / 1344
        ends = [tuple(int(round(v * 16)) for v in q[1:]) for q in (a, b)]
        for m, width in ((glow, 22), (core, 8), (white, 3)):
            cv2.line(m, *ends, 255, max(1, round(width * k)), cv2.LINE_AA, 4)
    masks = [cv2.GaussianBlur(m, (0, 0), s).astype(np.float32) / 255 for m, s in ((glow, 9), (core, 1), (white, 0.8))]
    if hide is not None:
        masks = [m * (1 - hide) for m in masks]
    glow, core, white = (m[..., None] for m in masks)
    c, out = np.array(colour, np.float32), img.astype(np.float32)
    out = out + c * glow * 0.55
    out = out * (1 - 0.92 * core) + c * 0.92 * core
    out = out * (1 - 0.85 * white) + 255 * 0.85 * white
    return np.clip(out, 0, 255).astype(np.uint8)


def in_front(labels, values, w):
    m = np.isin(labels, values).astype(np.uint8)
    m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    return cv2.GaussianBlur(m.astype(np.float32), (0, 0), 2)


def wrap(text, f, width):
    lines = [""]
    for word in text.split():
        t = f"{lines[-1]} {word}".strip()
        if lines[-1] and f.getlength(t) > width:
            lines.append(word)
        else:
            lines[-1] = t
    return lines


def panel(img, box, radius, alpha=0.62):
    """Darkened, blurred rectangle with round corners."""
    m = Image.new("L", img.shape[1::-1], 0)
    ImageDraw.Draw(m).rounded_rectangle(box, radius, fill=255)
    m = np.asarray(m, np.float32)[..., None] / 255
    dark = cv2.GaussianBlur(img, (0, 0), 14) * (1 - alpha) + np.array(INK, np.float32) * alpha
    return (img * (1 - m) + dark * m).astype(np.uint8)


def draw_prompt(img, text, shown, colour, cursor=True):
    h, w = img.shape[:2]
    f, k = font(round(h * 0.047)), h / 768
    lines = wrap(text, f, w * 0.80)
    row, pad = round(h * 0.064), round(22 * k)
    top = h - round(46 * k) - row * len(lines) - 2 * pad
    box = [w * 0.07, top, w * 0.93, h - round(46 * k)]
    im = Image.fromarray(panel(img, box, 26 * k))
    d, left = ImageDraw.Draw(im), shown
    d.rounded_rectangle(box, 26 * k, outline=tuple(colour), width=max(1, round(2.5 * k)))
    x, y = box[0] + 30 * k, top + pad
    for i, line in enumerate(lines):
        part = line[: max(0, left)]
        d.text((x, y + i * row + row / 2), part, font=f, fill=(245, 247, 250), anchor="lm")
        if cursor and 0 <= left <= len(line):
            cx = x + f.getlength(part) + 4 * k
            d.rectangle([cx, y + i * row + row * 0.12, cx + 4 * k, y + i * row + row * 0.88], fill=tuple(colour))
        left -= len(line) + 1
    return np.asarray(im)


def draw_keys(img, state, colour):
    """state: {"keys": ["W", ...], "mouse": [dx, dy]}, dx and dy between -1 and 1. Without "keys" only the mouse is drawn."""
    h, w = img.shape[:2]
    k, gap, x0, y1 = round(h * 0.078), round(h * 0.008), round(h * 0.05), round(h * 0.785)
    place = {"W": (1, -1), "A": (0, 0), "S": (1, 0), "D": (2, 0), "Shift": (0, 1)}
    boxes = {n: (x0 + c * (k + gap), y1 + r * (k + gap), 2 * k + gap if n == "Shift" else k) for n, (c, r) in place.items()}
    mx, my = x0 + 4.1 * (k + gap), y1 + 0.1 * k
    if "keys" not in state:
        boxes, mx = {}, x0 + 1.4 * k
    for x, y, wide in boxes.values():
        img = panel(img, [x, y, x + wide, y + k], k * 0.22)
    im = Image.fromarray(img)
    d = ImageDraw.Draw(im)
    for n, (x, y, wide) in boxes.items():
        on = n in state["keys"]
        d.rounded_rectangle([x, y, x + wide, y + k], k * 0.22, fill=tuple(colour) if on else None, outline=(255, 255, 255), width=2)
        d.text((x + wide / 2, y + k / 2), n, font=font(round(k * (0.5 if len(n) == 1 else 0.36))), fill=INK if on else (245, 247, 250), anchor="mm")
    dx, dy = state.get("mouse", (0, 0))
    moving = abs(dx) + abs(dy) > 0.02
    cx, cy, line = mx + dx * k * 0.35, my + dy * k * 0.35, tuple(colour) if moving else (255, 255, 255)
    d.rounded_rectangle([cx - 0.36 * k, cy - 0.55 * k, cx + 0.36 * k, cy + 0.55 * k], 0.36 * k, outline=line, width=3, fill=INK)
    d.rounded_rectangle([cx - 0.05 * k, cy - 0.38 * k, cx + 0.05 * k, cy - 0.14 * k], 0.05 * k, fill=line)
    if moving:
        d.line([cx, cy, cx + dx * k * 0.9, cy + dy * k * 0.9], fill=line, width=4)
    return np.asarray(im)


def overlay(clip, draft, spec):
    """spec: {"line": true, "colour": [r, g, b], "front": [regions the line passes behind], "text": instruction,
    "text_at": clip frame at which the instruction is sent}. Yields frames."""
    colour = spec.get("colour", [255, 190, 60])
    front = [draft.names[n] for n in spec.get("front", draft.names)]
    text, at = spec.get("text"), spec.get("text_at", 0)
    typing = int(len(text) * FPS / 26) if text else 0
    if spec.get("line") and not draft.path:
        raise ValueError("this draft has no path to draw")

    def scene(k, upto=1.0):
        img = clip[k]
        if spec.get("line") and upto > 0:
            hide = in_front(draft.labels[k], front, img.shape[1])
            img = draw_line(img, draft.path[k], k, colour, hide, upto)
        return draw_keys(img, draft.inputs[k], colour) if draft.inputs else img

    if text and at == 0:
        for i in range(typing + 14):
            yield draw_prompt(scene(0, 0), text, int(i * 26 / FPS), colour)
    if spec.get("line"):
        for i in range(34):
            yield scene(0, ease(i / 28))
    for k in range(len(clip)):
        img = scene(k)
        if text and at and at - typing - 10 <= k < at + 10:
            img = draw_prompt(img, text, int((k - at + typing + 6) * 26 / FPS), colour, k < at)
        yield img
