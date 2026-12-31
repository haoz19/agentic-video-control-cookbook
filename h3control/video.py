"""Read and write videos and images as uint8 RGB arrays, through the ffmpeg command line tool."""
import subprocess
from itertools import chain
from pathlib import Path

import cv2
import numpy as np


def read_image(path):
    a = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if a is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(a, cv2.COLOR_BGRA2RGBA if a.shape[-1] == 4 else cv2.COLOR_BGR2RGB)


def write_image(path, a):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), a[..., ::-1])


EXACT = ["-sws_flags", "bicubic+accurate_rnd+full_chroma_int"]
RAW = ["-f", "rawvideo", "-pix_fmt", "rgb24"]


def read_video(path, exact=False):
    """Frames as (F, H, W, 3). ffmpeg's quick conversion makes them about one grey level darker, which adds up when each shot
    continues the one before; `exact` avoids that."""
    ask = "ffprobe -v error -select_streams v:0 -show_entries stream=width,height -of csv=p=0".split()
    width, height = map(int, subprocess.check_output([*ask, str(path)], text=True).strip().split(","))
    raw = subprocess.check_output(["ffmpeg", "-loglevel", "error", "-i", str(path), *(EXACT if exact else []), *RAW, "pipe:1"])
    return np.frombuffer(raw, np.uint8).reshape(-1, height, width, 3)


def write_video(path, frames, fps=24, crf=14):
    """frames: any iterable of (H, W, 3) uint8 arrays."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    frames = iter(frames)
    first = next(frames)
    height, width = first.shape[:2]
    source = [*RAW, "-video_size", f"{width}x{height}", "-framerate", str(fps), "-i", "pipe:0"]
    colour = "-color_primaries bt709 -color_trc bt709 -colorspace bt709 -vf scale=out_color_matrix=bt709:out_range=tv".split()
    h264 = ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", str(crf), *colour, "-movflags", "+faststart"]
    encoder = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", *source, *h264, str(path)], stdin=subprocess.PIPE)
    for f in chain([first], frames):
        encoder.stdin.write(np.ascontiguousarray(f).tobytes())
    encoder.stdin.close()
    if encoder.wait():
        raise RuntimeError(f"ffmpeg could not write {path}")
