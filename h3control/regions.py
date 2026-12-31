"""Region labels of a draft (one name per pixel) -> release level per H3 token."""
import cv2
import numpy as np

# Pixel frames behind each latent frame, repeating. A token covers 32 x 32 pixels of those frames.
SPAN = (1, 4, 4, 4, 4)
TOKEN = 32


def pool(mask):
    """(F, H, W) -> (T, H/32, W/32): share of each token's pixels that the mask covers."""
    f, h, w = mask.shape
    m = np.asarray(mask, np.float32).reshape(f, h // TOKEN, TOKEN, w // TOKEN, TOKEN).mean((2, 4))
    out, k = [], 0
    while k < f:
        n = SPAN[len(out) % 5]
        out.append(m[k : k + n].mean(0))
        k += n
    return np.stack(out)


def valid_num_frames(n):
    """The video VAE takes 17 * k + 5 frames."""
    return n >= 22 and (n - 5) % 17 == 0


def tokens_in(frames):
    """How many latent frames lie completely within the first `frames` frames."""
    n = k = 0
    while k + SPAN[n % 5] <= frames:
        k += SPAN[n % 5]
        n += 1
    if k != frames:
        raise ValueError(f"{frames} frames end inside a latent frame; use 1, 5, 9, 13, 17, 18, 22, 26, 30, 34, ...")
    return n


def _grown(mask, grow, hull):
    """Dilate by `grow` pixels, after filling the convex hull of each frame if asked."""
    out = mask.astype(np.uint8)
    k = np.ones((2 * grow + 1, 2 * grow + 1), np.uint8)
    for i, m in enumerate(out):
        pts = cv2.findNonZero(m)
        if pts is None or len(pts) < 50:
            out[i] = 0
            continue
        if hull:
            m = cv2.fillConvexPoly(np.zeros_like(m), cv2.convexHull(pts), 1)
        out[i] = cv2.dilate(m, k) if grow else m
    return out


def release_map(labels, names, rules, change=None):
    """
    labels  (F, H, W) uint8, names {region: label value}
    rules   applied in order, later ones win: {"region", "noise", "cover": .08, "grow": 0, "hull": false}
            `region` is a name, a list of names, or "all". A token is claimed when more than `cover` of it is covered.
            "touching": other region, only tokens that this other region covers by 45 % or more as well.
            Use a small `cover` for things that must stay (thin stone, wheels), a large one for soft borders.
    change  {"frame": k, "ramp": 10, "before": .3}: tokens before frame k stay at `before`, for edits that start mid-clip.
    """
    r = None
    for rule in rules:
        region, noise = rule["region"], float(rule["noise"])
        if not 0 <= noise <= 1:
            raise ValueError(f"the noise of {region} is {noise}; it goes from 0 to 1")
        if region == "all":
            r = np.full(pool(labels[..., :] * 0).shape, noise, np.float32)
            continue
        if r is None:
            raise ValueError('the first rule must be {"region": "all", ...}')
        region = [region] if isinstance(region, str) else region
        unknown = {*region, *([rule["touching"]] if rule.get("touching") else [])} - set(names)
        if unknown:
            raise ValueError(f"unknown regions {sorted(unknown)}; the draft has {sorted(names)}")
        m = np.isin(labels, [names[n] for n in region])
        if rule.get("grow") or rule.get("hull"):
            m = _grown(m, rule.get("grow", 0), rule.get("hull", False))
        claimed = pool(m) > rule.get("cover", 0.08)
        if rule.get("touching"):
            claimed &= pool(labels == names[rule["touching"]]) > 0.45
        r = np.where(claimed, noise, r)
    if r is None:
        raise ValueError('there are no region rules; start with {"region": "all", "noise": 0.97}')
    if change:
        f = np.arange(len(labels))
        on = np.clip((f - change["frame"]) / change.get("ramp", 10), 0, 1)
        on = pool(np.broadcast_to(on[:, None, None], labels.shape))
        r = change.get("before", 0.3) + (r - change.get("before", 0.3)) * on
    return r.astype(np.float32)
