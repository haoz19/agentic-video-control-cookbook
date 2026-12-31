"""Head of the knight: a side silhouette, inflated and carved. Returns vertices and faces, one square = 1."""
import cv2
import numpy as np
from scipy.interpolate import splev, splprep
from scipy.ndimage import gaussian_filter
from skimage.measure import marching_cubes

SILHOUETTE = [(-0.19, 0.20), (-0.245, 0.34), (-0.25, 0.50), (-0.215, 0.68), (-0.14, 0.83), (-0.075, 0.93), (-0.035, 1.04), (0.02, 0.955),
              (0.06, 0.90), (0.12, 0.83), (0.20, 0.725), (0.285, 0.635), (0.315, 0.575), (0.295, 0.515), (0.235, 0.495), (0.165, 0.525),
              (0.095, 0.535), (0.05, 0.49), (0.055, 0.42), (0.11, 0.34), (0.17, 0.27), (0.19, 0.20)]  # fmt: skip
SCALE, X0, Z0, NX, NY, NZ, FINE = 200, -0.36, 0.14, 150, 96, 190, 4


def _distance(img):
    d = cv2.distanceTransform(img, cv2.DIST_L2, 5)
    return cv2.resize(d, (NX, NZ), interpolation=cv2.INTER_AREA) / FINE / SCALE


def _pixels(points):
    return [np.int32((np.array(points) - (X0, Z0)) * SCALE * FINE)]


def knight_head():
    spline, _ = splprep(np.array(SILHOUETTE).T, s=0.00015, k=3)
    img = cv2.fillPoly(np.zeros((NZ * FINE, NX * FINE), np.uint8), _pixels(np.array(splev(np.linspace(0, 1, 500), spline)).T), 255)
    inside, outside = _distance(img), _distance(255 - img)
    x, z = np.meshgrid(X0 + (np.arange(NX) + 0.5) / SCALE, Z0 + (np.arange(NZ) + 0.5) / SCALE)
    thick = np.interp(z, [0.2, 0.45, 0.7, 0.9, 1.04], [0.185, 0.145, 0.125, 0.085, 0.05]) * np.interp(x, [0.05, 0.3], [1, 0.68])
    half = thick * np.sqrt(np.clip(1 - (1 - np.clip(inside / 0.11, 0, 1)) ** 2, 0, 1))

    def groove(points, width, depth):
        line = cv2.polylines(np.full((NZ * FINE, NX * FINE), 255, np.uint8), _pixels(points), False, 0, 1)
        return depth * np.exp(-((_distance(line) / width) ** 2))

    def bump(cx, cz, sx, sz, height):
        return height * np.exp(-(((x - cx) / sx) ** 2 + ((z - cz) / sz) ** 2))

    half -= groove([(0.32, 0.55), (0.25, 0.565), (0.19, 0.585)], 0.010, 0.035)  # mouth
    half -= groove([(-0.02, 0.92), (-0.09, 0.78), (-0.125, 0.62), (-0.12, 0.44), (-0.09, 0.30)], 0.012, 0.035)  # mane
    for y in 0.40 + 0.105 * np.arange(5):
        cx = np.interp(y, [0.3, 0.5, 0.7, 0.9], [-0.10, -0.13, -0.12, -0.03])
        half -= groove([(cx, y), (cx - 0.06, y - 0.035), (cx - 0.14, y - 0.02)], 0.009, 0.022)
    half += bump(0.075, 0.785, 0.024, 0.019, 0.022) + bump(0.055, 0.645, 0.07, 0.075, 0.018)  # eye, cheek
    half -= groove([(0.04, 0.80), (0.075, 0.825), (0.115, 0.80)], 0.009, 0.016) + bump(0.272, 0.612, 0.014, 0.012, 0.03)  # brow, nostril
    half = np.where(inside > 0, np.maximum(half, 0.004), -np.minimum(outside, 0.1))

    y = np.abs((np.arange(NY) - (NY - 1) / 2) / SCALE)[:, None, None]
    ears = np.where(z > 0.93, y - np.clip((z - 0.93) / 0.11, 0, 1) * 0.035, 1)
    volume = gaussian_filter(np.minimum(half[None] - y, ears), 0.8)
    v, f, _, _ = marching_cubes(np.pad(volume, 1, constant_values=-0.1), 0)
    v = v - 1
    v = np.stack([X0 + (v[:, 2] + 0.5) / SCALE, (v[:, 0] - (NY - 1) / 2) / SCALE, Z0 + (v[:, 1] + 0.5) / SCALE], 1)
    return v.astype(np.float32), f[:, ::-1].astype(np.int32)
