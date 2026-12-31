"""What a control program returns, and the geometry most programs need.

A control program is a Python file with `def program(cfg, folder) -> Draft`. It draws a rough video in which position,
timing and camera are right and looks do not matter, and says which pixels belong to which region.
Camera axes: x right, y down, z forward. Units: metres, degrees, frames at 24 fps.
"""
import json
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from .video import read_video, write_video

FPS = 24


@dataclass
class Draft:
    frames: np.ndarray  # (F, H, W, 3) uint8
    labels: np.ndarray  # (F, H, W) uint8, one region per pixel
    names: dict  # {region name: value in labels}; pixels with other values are background
    path: list = field(default_factory=list)  # per frame, the control line as [[path frame, x, y], ...] in that frame
    tracks: dict = field(default_factory=dict)  # {object: [[frame, x, y], ...]}, where it is meant to be
    inputs: list = field(default_factory=list)  # per frame, {"keys": [...], "mouse": [dx, dy]} for keyboard control

    def save(self, folder):
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        write_video(folder / "draft.mp4", self.frames, crf=8)
        np.savez_compressed(folder / "labels.npz", labels=self.labels)
        (folder / "draft.json").write_text(json.dumps(dict(names=self.names, path=self.path, tracks=self.tracks, inputs=self.inputs)))

    @classmethod
    def load(cls, folder):
        folder = Path(folder)
        meta = json.loads((folder / "draft.json").read_text())
        return cls(read_video(folder / "draft.mp4"), np.load(folder / "labels.npz")["labels"], **meta)


def smooth(v, sigma):
    """Gaussian smoothing of a 1D signal, ends extended."""
    n = int(4 * sigma)
    k = np.exp(-0.5 * (np.arange(-n, n + 1) / sigma) ** 2)
    return np.convolve(np.pad(np.asarray(v, float), n, mode="edge"), k / k.sum(), "valid")


def smoothstep(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def rot_x(deg):
    return Rotation.from_euler("x", deg, degrees=True).as_matrix()


def rot_y(deg):
    return Rotation.from_euler("y", deg, degrees=True).as_matrix()


def rot_z(deg):
    return Rotation.from_euler("z", deg, degrees=True).as_matrix()


class Lens:
    """Pinhole camera; a pose is (position, 3x3 rotation from camera to world)."""

    def __init__(self, width, height, focal):
        self.w, self.h, self.f = width, height, focal
        self.cx, self.cy = width / 2, height / 2

    def rays(self, scale=1.0):
        """Direction of every pixel in camera axes, z = 1."""
        w, h = int(self.w * scale), int(self.h * scale)
        x, y = np.meshgrid((np.arange(w) + 0.5) / scale, (np.arange(h) + 0.5) / scale)
        return np.stack([(x - self.cx) / self.f, (y - self.cy) / self.f, np.ones_like(x)], -1).astype(np.float32)

    def project(self, point, pose, near=0.4):
        """World point -> (x, y, depth) in pixels, or None behind the camera."""
        q = pose[1].T @ (np.asarray(point, float) - pose[0])
        return (q[0] / q[2] * self.f + self.cx, q[1] / q[2] * self.f + self.cy, q[2]) if q[2] > near else None

    def on_ground(self, pixels, rotation, height):
        """Pixels of a drawn line -> (x, z) where they meet a ground plane `height` below the camera."""
        p = np.asarray(pixels, float)
        d = np.stack([(p[:, 0] - self.cx) / self.f, (p[:, 1] - self.cy) / self.f, np.ones(len(p))], -1) @ rotation.T
        if (d[:, 1] <= 0).any():
            raise ValueError("the line crosses the horizon; a ground path has to stay below it")
        return (d * (height / d[:, 1])[:, None])[:, [0, 2]]
