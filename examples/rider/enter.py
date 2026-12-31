"""python examples/rider/enter.py [out]: the finished flight in which the second rider comes in from the left.

THIS PART IS COMPOSITED, the model does not generate her entrance. For 13 frames her picture is cut out of the finished
"join" clip, moved in from the left and laid over the same frames of the flight without her. The last 3 of them fade to
the untouched "join" clip, and everything after that is the output of the model as it is.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from h3control.__main__ import load_scenes
from h3control.draft import Draft, smoothstep
from h3control.video import read_video, write_video

FRAMES, FADE, SUBFRAMES = 13, 3, 9
FROM = dict(shift=-600, scale=1.10, tilt=7)

here, out = Path(__file__).parent, Path(sys.argv[1] if len(sys.argv) > 1 else "out")
scene = load_scenes(here / "join.json", out)[0]
flight, join, draft = read_video(scene.clips["flight"]), read_video(scene.clip), Draft.load(scene.out)
pause, centre = scene.spec["config"]["pause"], scene.spec["config"]["circle"]["centre"]
h, w = join.shape[1:3]

entrance = []
for k in range(1, FRAMES + 1):
    her = cv2.dilate((draft.labels[k] == draft.names["rider"]).astype(np.uint8), np.ones((13, 13)))
    her = cv2.GaussianBlur(her.astype(np.float32), (0, 0), 4)[..., None]
    layer, alpha = 0, 0
    for t in k + (np.arange(SUBFRAMES) / SUBFRAMES - 0.5) * 0.8:  # motion blur
        away = (1 - np.clip(t / FRAMES, 0, 1)) ** 2.2
        m = cv2.getRotationMatrix2D(centre, FROM["tilt"] * away, 1 + (FROM["scale"] - 1) * away)
        m[0, 2] += FROM["shift"] * away
        a = cv2.warpAffine(her, m, (w, h))[..., None]
        layer = layer + cv2.warpAffine(join[k].astype(np.float32), m, (w, h), borderMode=cv2.BORDER_REPLICATE) * a / SUBFRAMES
        alpha = alpha + a / SUBFRAMES
    front = cv2.GaussianBlur((draft.labels[k] == draft.names["hands"]).astype(np.float32), (0, 0), 1.5)[..., None]
    alpha, layer = alpha * (1 - front), layer * (1 - front)
    img = flight[pause + k] * (1 - alpha) + layer
    fade = smoothstep((k - (FRAMES - FADE)) / (FADE + 1))
    entrance.append(np.clip(img * (1 - fade) + join[k] * fade, 0, 255).astype(np.uint8))

film = np.concatenate([flight[: pause + 1], np.stack(entrance), join[FRAMES + 1 :]])
write_video(scene.out / "entered.mp4", film)
first, last = pause + 1, pause + FRAMES
(scene.out / "entered.json").write_text(json.dumps(dict(composited_frames=[first, last], frames=len(film))))
print(f"{scene.out / 'entered.mp4'}: {len(film)} frames, {first} to {last} are composited")
