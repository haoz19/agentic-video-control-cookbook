---
name: agentic-video-control-cookbook
description: Turn one sentence about a video ("the car takes the inside line, then drifts", "fly through the ring") into a control program for MiniMax-H3, run it, check the result and revise it. Use when a user wants a generated video in which a path, camera move, timing or mid-shot change has to be exact.
---

# Write the control program, run it, look, revise

Runs on [MiniMax-H3](https://github.com/MiniMax-AI/MiniMax-H3).

You are the programmer in the loop. The user says what should happen; you write three things, run them, look at the
result, and change them until it is right. The weights of the video model never change.

| You write | It decides | File |
|---|---|---|
| a **draft**: a small Python program that draws a rough video | where things are, when, and how the camera moves | `program.py` |
| **region noise**: one number per region of the draft | how closely the model has to follow the draft there | `scene.json` |
| a **prompt** and a **first frame** | what everything looks like | `scene.json` |

This is training-free, explicit-condition video generation. It edits noisy latents only, not encoder features or attention, and uses no gradients.

## The loop

1. **Turn the sentence into checks.** Write down 2 to 4 things that must be true and can be seen, such as "the car touches
   the left line at 1.5 s" or "exactly one ring, passed through its middle". You will judge every result against them.
2. **Get a first frame** (1344 x 768): the user's picture, or `python -m h3control still "..." --seeds 0 1 2 3` and pick one.
   With `--pictures a.png b.png` the description can say "as in Picture 1", to keep a person or a place. `still` needs the GPU. Without one, use a photo, a CC0 picture or a picture from another tool. Crop it like this:
   `ffmpeg -i photo.jpg -vf "scale=1344:768:force_original_aspect_ratio=increase,crop=1344:768" -frames:v 1 first.png`
   Look at it, and write down pixel positions of the subject, the horizon and anything the path touches. Positions count in
   the full-size picture: if your viewer shows it 1024 wide, multiply what you read by 1344 / 1024.
3. **Write the draft program.** Copy the closest example:
   - `examples/drag/boat.json`: move cut-out objects over a still picture. No 3D, no Blender, seconds to run. Start here.
     The top of its `program.py` explains the fields. The first entry of `move` has to be the place where the object already
     stands: the middle and the bottom of the box around `outline`. Otherwise it jumps in frame 1. The hole that it leaves is
     filled from the pixels around it, which smears. Better: put a picture without the object next to the scene and name it in
     `"empty"`. Then look at that spot in the draft.
   - `examples/flight`: a line drawn on the picture becomes a camera flight. NumPy only.
   - `examples/car`: a full 3D scene, needs Blender. For large camera moves with a subject that turns.
   - `examples/walk`: keys and mouse move a walking figure and the camera behind it. Needs Blender.
   - `examples/rider`: add a character in a circled place of a paused clip, then throw something to it. NumPy only.
   - `examples/chess`: a 3D scene with a hand that grips and carries things, and shots that continue each other. Needs Blender.
   - `examples/eagle`: a story told line by line. Most of its shots have **no draft**: text, still pictures and the last frames of
     the shot before are enough when what happens matters more than exactly where. Also shows how a mouse turn joins two pictures.
4. **`python -m h3control draft my/scene.json`** and open `out/<name>/draft.jpg`. Fix the draft now: this costs no GPU time.
   `<name>` is folder and file: `examples/drag/boat.json` goes to `out/drag_boat/`. A wrong frame count or region name stops here.
   Scenes with `base`, `clips` or `reads_after` (such as `flight/storm.json` and `rider/join.json`) need the finished clip of another
   scene even for the draft; the message says which one to run first. Blender examples need Blender 4.2 to 4.5 and are slow
   without a GPU: lower `samples` in `config` to look at position and timing (times in `docs/details.md`).
   Position, size, timing and occlusion must be right. Frame 0 must match the first frame in place, size and light.
5. **Set the region noise** (table below) and write the prompt.
6. **`python -m h3control run my/scene.json --seeds 1 2`**. About 5 minutes per clip on an H100.
   With several seeds, put the number of the best one into `"seed"`: other scenes continue from that clip.
7. **Look.** Open `check_s*.jpg` (draft above, clip below) and frames of the clip itself; read `check_s*.json`. Numbers only
   cover position. Count the objects, look at hands, wheels and the first second yourself.
8. **Change one thing** using the failure table, and go to 6. Keep a list of what you tried and what happened.

**Expect several rounds.** One good run in one try is luck. In our demo video the two car clips took 39 generations of which 3
were used, the flights 129 of which 7 were used, the chess game 82 of which 11 were used. Try 2 or 3 seeds for each noise setting before you judge the setting, and pick the best.
Stop after about 6 rounds without progress, and tell the user which check still fails and why.
Never report a clip as good without having opened its frames.

## The control program

```python
from h3control.draft import Draft

def program(cfg, folder):          # cfg is "config" from scene.json, folder is where scene.json lies
    ...
    return Draft(frames, labels, names, path, tracks)
```

- `frames` (F, H, W, 3) uint8. F is 17k + 5: 90 (3.8 s), 107 (4.5 s), **124 (5.2 s)**. H and W are multiples of 32.
- `labels` (F, H, W) uint8 and `names` `{"car": 3}`: which pixels belong to which region. Unlabelled pixels are background.
- `path`, optional: the control line as each frame sees it, one list per frame: `[[path frame, x, y], ...]`, where `path frame` is
  the frame at which that point is reached. Leave out the part that is already behind. Used for the overlay and the sheet only.
- `tracks`, optional: `{"car": [[frame, x, y], ...]}`, for your own checks.
- `inputs`, optional: per frame `{"keys": ["W"], "mouse": [0.5, 0]}`, when a list of key presses drives the motion. Shown in the overlay.

Compute motion, do not guess it frame by frame: gravity for a throw, constant speed along a spline for a car, perspective
for size. `h3control/draft.py` has a camera, line-to-ground projection and smoothing. A draft may be ugly, but it must not
contain anything that should not be in the video: a leftover patch is painted as a real object.

## scene.json

```json
{
 "program": "program.py",
 "config": {"first": "first.png", "frames": 124},
 "first": "first.png",
 "prompt": "...",
 "regions": [
  {"region": "all", "noise": 0.97},
  {"region": "car", "noise": 0.94, "cover": 0}
 ],
 "sample": {"seed": 1, "steps": 28, "warmup": 4, "frames": 124, "height": 768, "width": 1344},
 "check": ["car"],
 "overlay": {"line": true, "text": "Hug the inside line"}
}
```

- `last`: optional last frame, given to the model like the first.
- `segments`: several linked shots in one file, see `examples/chess/game.json`. Each entry has a `name` and its own `config`,
  `seed`, `text`, `act` and `keep`; `{text}`, `{act}` and `{keep}` in the prompt are replaced by them. `"after": "previous"` starts a shot on the last
  frame of the one before and matches its brightness. `game.json:2_Qe6` runs one of them.
- `"overlap": 17` in a segment, together with `"after": "previous"`, makes one long shot out of several, see
  `examples/walk/walk.json`. The segment repeats that many last frames of the one before, so its draft must start that much
  earlier (17, 18, 22, 26, 30, 34 fit). The model gets the finished frames as they are and continues their motion.
  A segment can have its own `sample` and `regions`. `film_s<seed>.mp4` is the whole shot up to that segment.
  `"overlap": 1` shares only one picture: the shot starts on it, nothing else is carried over.
- `"clean": true` in `sample`: tokens with noise 0 are given without noise and marked as finished, like a keyframe. Use it with
  `overlap`: the model then continues motion and light more smoothly.
- `after_frames`: how many frames of the shot before are used. When a shot goes wrong near its end, continue from the last good
  frame instead of running it again. `overlap` counts back from there.
- `pictures`: what the text encoder sees as "Picture 1", "Picture 2" in the prompt, for people, places and things that must look
  the same. Without it, these are the first and the last frame. A video stands for its last frame.
- No `program`: the scene has no draft. The model gets the prompt, `first`, `last`, `pictures` and the frames before it. Leave out
  `regions` and `config` as well, and do not set `warmup`.
- `clips`: `{"name": "other.json"}`, finished clips that the program needs. It gets the frames as `cfg["name"]`.
- `"after": "other.json"` starts the shot on the last frame of that clip; `"other.json:name"` names one of several segments, and a
  video file works too. With `"reads_after": true` the program gets those frames as `cfg["after"]`.
- `base`: another scene file whose finished clip is edited, see `examples/flight/storm.json`. The program gets its frames as
  `cfg["base"]`. Together with `change`, the frames before the change stay those of the finished clip.
- `regions`: applied in order, later rules win. `cover` is the share of a 32 x 32 pixel token that must be covered (default
  0.08; 0 = any pixel; 0.95 = only full tokens, for soft edges). `grow` widens a region by pixels, `hull` fills its hull.
  `"touching": "hand"` limits a rule to tokens where that other region lies too, for a hand that holds something.
- `change`: `{"frame": 30, "ramp": 10, "before": 0.3}` keeps the draft almost untouched before that frame. For edits of an
  existing clip that start in the middle.
- `overlay`: `line` draws the path, `colour` is `[r, g, b]`, `front` lists the regions that the line passes behind (default: all).
  `text` is the instruction and `text_at` the frame at which it is sent; without it, it is typed before the clip starts.
- `steps`: 14 is enough to judge a setting, 28 for the final clip. `warmup`: 3 or 4.

### Region noise

The scale is H3's own, and it is steep near 1: most of the picture is decided above 0.9. 1 ignores the draft, 0 keeps it.

| Region | Start with | Why |
|---|---|---|
| Sky, sea, distant scenery | 0.97 to 0.985 | camera motion is kept, everything else is new |
| Ground the path lies on | 0.955 | lane lines and curves stay in place |
| The controlled subject, 3D draft | 0.94 to 0.955 | position and angle kept, surface repainted |
| Things pasted from the first frame, hands | 0.92 | already look right |
| A thrown ball in the air | 0.60 | above 0.8 its seams and pattern get lost; in the hand 0.84 |
| Landmarks that must be hit exactly | 0.86 to 0.90 | thin shapes get lost above that |
| Small detailed things whose shape and place are everything (chess pieces) | 0.42 to 0.52, board 0.62 | the draft must then look good itself: real materials, real light |
| Legs of a walking or running figure | 0.78 to 0.82, the body 0.86 to 0.90, the scene 0.90 to 0.93 | feet stay where the draft plants them |
| Unchanged part of an existing clip | 0.3 | practically kept |
| Everything outside a circle in which something new is painted | 0, the circle 1 | see `examples/rider/add.json` |

Steps of 0.01 to 0.03 matter. Below about 0.85 the draft's look shows through. Keep the borders between regions
soft: large steps between neighbours show, unless an object's own outline hides them.

### Prompt

One paragraph of 120 to 220 words in this order: shot type and camera, subject with material and colour, place, light; then
the motion **in the same order as the draft**, with left and right as seen in the picture; then what stays constant and how
many there are ("There is exactly one car, wheels stay on the asphalt"); then film look, "one continuous shot, no cuts, no
text". Prompt and draft must say the same. When they disagree, you get both, or a blur.
The short sentence of the user goes to `overlay.text`; the model gets the full paragraph.

## When it goes wrong

| What you see | Change |
|---|---|
| Subject leaves the path | lower its noise by 0.02 to 0.03; check that the prompt names the same direction |
| Subject looks like the draft: flat, plastic | raise its noise by 0.01 to 0.02 |
| Subject changes shape or appears twice | lower its noise by 0.02, `"grow": 16`; say "exactly one"; give the draft a better silhouette |
| Extra copy next to a landmark | `{"region": "ring", "noise": <landmark + 0.035>, "hull": true, "grow": 56, "cover": 0.5}` before the landmark rule |
| A second ball at the moment of release | the model packs frames in groups of 4 (1, then 5, 9, 13, 17, 18, 22, ...): let it leave the hand on the first frame of a group |
| Subject is mush | it is too small: below about 100 px nothing survives. Bring the camera closer or make it bigger |
| Subject is a black silhouette | it is backlit: move the sun to the side in first frame and draft, and name the light on it in the prompt |
| Jump after the first frame | draft frame 1 differs from the first frame: match position, size and lens; ease the motion in over about 20 frames |
| Brightness drops after the first frame | match the draft's exposure to the first frame, or `"keep_light": true` |
| Jump before the last frame | the last frame must be reachable: end the draft exactly on it |
| Background slides or freezes | the draft's ground texture has to move at the right speed; do not lower the background noise |
| Arm bends or a finger is missing | give the draft a real 3D arm or hand, keep it connected to the edge of the frame, noise 0.88 to 0.92 |
| Strange new object | something in the draft suggests it: look at that spot in `draft.mp4` |
| A landmark comes back after the camera has passed it | say in the prompt that it lies behind the camera and what is ahead instead; background noise 0.01 lower; another seed |
| One step is twice as large as those around it | `python -m h3control fill my/scene.json` lists such places, `--at 104` paints the missing frame; all others stay |
| Everything soft | 28 steps; do not repair a finished clip with a second pass at 0.8, that blurred it in our tests |
| Out of memory at `[text encoder]` | it needs about 64 GiB whatever the clip looks like; fewer frames do not help. Free the card or use an 80 GB one |
| Out of memory at `[video model]` | fewer frames help a little: 68.6 GiB with 124 frames, 65.1 with 56, 63.0 with 22 |

## Say it honestly

Clips take minutes, not real time. The overlay shows the input; it is drawn on the clip afterwards. If you show pressed keys
(`inputs` of a `Draft`), say that they were a fixed list before the run: it is not a playable game.
If part of a clip is composited, such as the entrance made by `examples/rider/enter.py`, say so wherever you show it.
