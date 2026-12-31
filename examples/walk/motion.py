"""Keys and mouse -> where the walker is, where the camera is, and where each foot lands.

World: metres, x right, y forward, z up. Headings are clockwise from +y, so moving the mouse right makes them grow.
Every foot is planted on one fixed point of the ground until it lifts off, which is why it cannot slide.
"""
from dataclasses import dataclass

import numpy as np

from h3control.draft import FPS, smoothstep

SUB = 10  # integration steps per frame


@dataclass
class Walk:
    inputs: list  # per frame, {"keys": [...], "mouse": [dx, dy]}
    at: np.ndarray  # (F, 2) position on the ground
    speed: np.ndarray  # (F, 2) velocity
    heading: np.ndarray  # (F,) radians
    camera: np.ndarray  # (F, 3)
    yaw: np.ndarray  # (F,) of the camera
    pitch: np.ndarray
    running: np.ndarray  # (F,) 0 walk .. 1 run
    phase: np.ndarray  # (F,) steps taken; the left foot lands on even numbers
    plants: tuple = ()  # (left, right), each [(down, up, x, y, heading, running), ...] in seconds


def forward(angle):
    return np.stack([np.sin(angle), np.cos(angle)], -1)


def rightward(angle):
    return np.stack([np.cos(angle), -np.sin(angle)], -1)


def wrapped(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


def input_rows(cfg):
    """"keys": [[name, first, last], ...], "mouse": [[first, last, dx, dy], ...] in frames and pixels -> one row per frame."""
    n = cfg["length"]
    held = [[k for k in ("W", "A", "S", "D", "Shift") if any(k == name and a <= f <= b for name, a, b in cfg["keys"])] for f in range(n)]
    mouse = np.zeros((n, 2))
    for a, b, dx, dy in cfg["mouse"]:
        f = np.arange(a, b + 1)
        stroke = np.sin(np.pi * (f - a + 0.5) / len(f)) ** 2
        ok = f < n
        mouse[f[ok]] += np.outer(stroke / stroke.sum(), (dx, dy))[ok]
    return [dict(keys=k, mouse=m.round(2).tolist()) for k, m in zip(held, mouse)]


def simulate(cfg):
    rows, dt = input_rows(cfg), 1 / FPS / SUB
    p, v, pull, focus = np.zeros((4, 2))
    heading = turning = yaw = aim = 0.0
    pitch = tilt = cfg["pitch"]
    log = []
    for row in rows:
        keys = row["keys"]
        aim, tilt = aim + row["mouse"][0] * cfg["mouse_speed"], tilt - row["mouse"][1] * cfg["mouse_speed"]
        run = "Shift" in keys
        push = np.array([("D" in keys) - ("A" in keys), ("W" in keys) - ("S" in keys)], float)
        for _ in range(SUB):
            yaw, pitch = yaw + (aim - yaw) * dt / 0.05, pitch + (tilt - pitch) * dt / 0.05
            want = push[0] * rightward(yaw) + push[1] * forward(yaw)
            if push.any():
                want *= (cfg["run"] if run else cfg["walk"]) / np.hypot(*want)
            k = 5.5 if run else 9.0
            pull = pull + (k * k * (want - v) - 2 * k * pull) * dt  # critically damped: no sudden starts
            v = v + pull * dt
            p = p + v * dt
            error = 0.0
            if push.any() and np.hypot(*v) > 0.15:
                side = np.clip(wrapped(np.arctan2(*want) - yaw), -1.15, 1.15)  # sideways, the back stays partly to the camera
                error = wrapped(yaw + side - heading)
            turning = np.clip(turning + (81 * error - 18 * turning) * dt, -4.5, 4.5)
            heading += turning * dt
            focus = focus + (p - focus) * dt / 0.22
        at = focus - forward(yaw) * cfg["distance"] + rightward(yaw) * cfg["shoulder"]
        log.append([*p, *v, heading, *at, cfg["height"], yaw, pitch])
    a = np.array(log)
    return footsteps(Walk(rows, a[:, :2], a[:, 2:4], a[:, 4], a[:, 5:8], a[:, 8], a[:, 9], None, None), cfg)


def footsteps(w, cfg):
    """Step length follows speed; the foot comes down where the body will be halfway through that step."""
    n, rate = len(w.at), FPS * 8
    last = (n - 1) / FPS
    t = np.arange(0, last + 1.5, 1 / rate)
    fine = lambda x: np.interp(t, np.arange(n) / FPS, x)
    v, heading = np.stack([fine(w.speed[:, 0]), fine(w.speed[:, 1])], 1), fine(w.heading)
    at = np.stack([fine(w.at[:, 0]), fine(w.at[:, 1])], 1) + v * np.maximum(t - last, 0)[:, None]
    speed = np.hypot(*v.T)
    running = smoothstep((speed - 1.15 * cfg["walk"]) / (0.9 * cfg["run"] - 1.15 * cfg["walk"]))
    length = (0.36 + 0.20 * np.minimum(speed, 1.6)) * (1 - running) + (0.33 + 0.225 * speed) * running
    turn = np.minimum(np.abs(np.gradient(heading, t)), 4)
    cadence = (speed > 0.12) * (np.maximum(speed / length, 1.55) + 0.12 * turn)
    phase = np.cumsum(cadence) / rate
    on_ground = 0.61 * (1 - running) + 0.30 * running

    plants = []
    for side in (0, 1):
        feet, sign = [], (-1, 1)[side]
        for k in range(side, int(phase[-1]) + 1, 2):
            first = k == side and side == 0
            down = -1.0 if first else np.interp(k, phase, t)
            up = max(np.interp(k + 2 * np.interp(max(down, 0), t, on_ground), phase, t), down + 0.05)
            if up > last + 1.4:
                up = t[-1]
            middle = 0.0 if first else 0.57 * down + 0.43 * up
            i = min(int(middle * rate), len(t) - 1)
            spot = at[i] + rightward(heading[i]) * sign * 0.09 * (1 - 0.35 * running[i])
            feet.append([down, up, *spot, heading[i] + 0.1 * sign, running[i]])
        if side == 1:  # before the first step the right foot stands beside the left one
            feet.insert(0, [-1.0, float(np.interp(0.35, phase, t)), *(rightward(0) * 0.09), 0.1, 0.0])
        plants.append(feet)
    # the first step from standing still is a normal one
    left, step = np.array(plants[0][0][2:4]), np.array(plants[1][1][2:4])
    plants[1][1][2:4] = left + (step - left) * min(1, 0.66 / np.hypot(*(step - left)))
    frame = lambda x: np.interp(np.arange(n) / FPS, t, x)
    w.running, w.phase, w.plants = frame(running), frame(phase), tuple(plants)
    return w
