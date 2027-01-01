# Details

Numbers, settings and limits behind the [README](../README.md).

## Commands

```bash
python -m h3control draft <scene.json>     # the draft only, no GPU
python -m h3control run <scene.json> ...   # draft, video, comparison and overlay
python -m h3control -h                     # everything else
```

`out/<name>/` holds the draft, the clip, a sheet that compares both, and the clip with the input drawn on it. `<name>` is folder and
file: `examples/drag/boat.json` goes to `out/drag_boat/`.

`run` first looks for the GPU, then makes and checks the drafts, and only then downloads the weights. A draft is made again when its
program, its config or a picture that it reads has changed. `flight/storm.json`, `rider/add.json`, `rider/join.json` and `eagle`
start from finished clips; if one is missing, the message says which command makes it.
The weights are downloaded at a pinned revision on first use, or read from `$H3_WEIGHTS`.

## Examples

| Example | Control | Draft program |
|---|---|---|
| [`flight`](../examples/flight) | a line drawn on the first frame is the path of the camera | NumPy |
| [`flight/storm.json`](../examples/flight/storm.json) | a typed change of weather at a given moment; the stone ring and the path stay | NumPy |
| [`car`](../examples/car) | racing line, drift angle and text | Blender |
| [`chess`](../examples/chess) | a list of moves; the last frame of a shot is the first frame of the next | Blender |
| [`drag`](../examples/drag) | a cut-out object moved along a line, the template for new ideas | OpenCV |
| [`walk`](../examples/walk) | W, A, S, D, Shift and mouse moves, as a list with times; three overlapping parts make one long shot | Blender |
| [`rider`](../examples/rider) | a circle and a typed line add a second rider; a drawn line is the path of the ball | NumPy |
| [`eagle`](../examples/eagle) | eight typed lines over 12 shots; one mouse turn; each shot goes on from the one before | none, except for the mouse turn (OpenCV) |

### The teammate: 13 frames are composited

`rider` runs in this order:

```bash
# the flight, her picture in the circle, the flight with her
python -m h3control run examples/flight/straight.json examples/rider/add.json examples/rider/join.json
# her entrance: out/rider_join/entered.mp4
python examples/rider/enter.py
# two throws
python -m h3control run examples/rider/throw_flat.json examples/rider/throw_lob.json
```

The model generates the second rider and the flight with her. Her entrance from the left is **not**
generated: `enter.py` cuts her out of the finished clip and moves her in over 13 frames.

### The stone eagle: text and pictures, almost no drafts

The story of our demo video in five files, 12 shots. Each file continues the one before, so run them in this order:

```bash
python -m h3control run examples/eagle/{1_wake,2_fly,3_orbit,4_winter,5_land}.json
```

`out/eagle_5_land_arch/film_s2.mp4` is all of it in one film, 34 s long. `film_overlay_s2.mp4` shows the input on it; in the last three
shots it stops while the line is typed. This is what the model gets:

| Shots | Given |
|---|---|
| walk to the edge | text, the last 22 frames of the walk (`walk_end.mp4`), a still to end on |
| turn to the statue | text, 22 frames of the shot before, and a draft made from two pictures that the mouse turns by 7.9 degrees |
| wake, grab, left, right | text and 22 frames of the shot before |
| her face, back behind her, winter | text, 22 frames of the shot before, a still to end on |
| island, landing, arch | text, the last picture of the shot before, a still to end on |

Each shot is one of several takes; the files hold the seeds that worked for us. The short lines on the film are what a person types, the
model gets the long prompt that the agent writes from them.

There is no 3D scene, no drawn line and no key press in it, and the only mouse input is that one turn, scripted. The text encoder also
sees one or two stills with each shot (`pictures`), so that the woman, the eagle and the places stay the same. The stills were made with
MiniMax-H3.

The 22 frames are not always the last ones: where a shot got worse near its end, the next one starts earlier (`after_frames`).
`walk_end.mp4` is from our demo video. To start from your own walk, set `"after": "../walk/walk.json:3_valley"` and `"after_frames": 75`
in the first shot.

**Skipped steps.** Now and then a shot moves much further from one frame to the next than around it. This lists such places, and with
`--at` paints one frame in between; all frames that were there stay:

```bash
python -m h3control fill examples/eagle/2_fly.json:right
python -m h3control fill examples/eagle/2_fly.json:right --at 104
```

In the demo video, six frames of the story were painted this way and two were interpolated with optical flow. In its last part we also
took out 21 frames in which she stood still for too long.

## Memory and time

Measured on one H100 with 80 GB, for a clip of 1344 x 768 and 124 frames (5.2 s):

| | |
|---|---|
| GPU memory, peak | 63.7 GiB while the text encoder runs, 68.6 GiB while the video model runs |
| Video model with fewer frames | 65.1 GiB with 56 frames, 63.0 GiB with 22 |
| Denoising, 4 + 28 steps (`flight`) | 5.5 min per clip |
| Denoising, 3 + 14 steps (`car`) | 3 min per clip |
| Denoising, 26 steps (`chess`) | 4.5 min per shot |
| Loading and encoding | about 2 min per run |
| The stone eagle, loading included | about 5 min per shot, an hour for all 12 |

A chess shot needs the shot before it. `game.json:2_Qe6` runs a single one.

### Blender drafts

`car`, `chess` and `walk` are rendered with Blender 4.2 to 4.5. Without a GPU this is slow. Approximate times on 8 CPU cores, for `car` and `walk` estimated from the first frames:

| | As shipped | With a lower `samples` in `config` |
|---|---|---|
| `car`, one clip | about 70 min (48 samples) | about 10 min (4 samples) |
| `chess`, one shot | 18 min (8 samples) | 9 min (2 samples) |
| `walk`, first part | about 75 min (32 samples) | about 18 min (4 samples) |

A low number is enough to check position and timing. Use the shipped one for the draft that you generate from.

## How many tries it takes

It does not work in one shot. Expect several seeds and noise values, and pick.
This is what our demo video took, everything that was tried on the way included:

| | Generations used | Not used | GPU hours, used + not used |
|---|---|---|---|
| Car, 2 clips | 3 | 36 | 0.14 + 1.66 |
| Flight and storm | 7 | 122 | 0.37 + 4.18 |
| Chess, 10 linked shots and an insert | 11 | 71 | 0.61 + 2.00 |

Those clips were made with an earlier version of the sampling code. This repository is a rewrite on the public
[diffusers](https://github.com/huggingface/diffusers) classes for MiniMax-H3, so the same seed can give a different picture.

## How the noise works

1. A **control program** draws a rough video: simple geometry, right positions, right timing.
2. The draft is encoded and noised. Every 32 x 32 pixel token has a **release level** *r*. While the noise level is above *r*,
   the token is reset after each step to the noised draft; below *r* the model paints it freely. Sky gets 0.97, a car 0.94, a
   landmark 0.88.
3. Where a shot continues another one, the repeated frames have release level 0. With `"clean": true` the model is also told that they
   are finished, as it is for a keyframe.
4. The first frame, and if wanted the last one, is given to MiniMax-H3 as its normal keyframe condition, with the prompt.

## Where each idea is in the code

No code was copied from any of these works.

| Work | The idea | Here |
|---|---|---|
| [SDEdit](https://sde-image-editing.github.io) ([paper](https://arxiv.org/abs/2108.01073), [code](https://github.com/ermongroup/SDEdit)) | add noise to a rough picture, then let the model finish it | every draft starts this way: `h3control/model.py` |
| [Blended Latent Diffusion](https://omriavrahami.com/blended-latent-diffusion-page/) ([paper](https://arxiv.org/abs/2206.02779), [code](https://github.com/omriav/blended-latent-diffusion)) | after each step, put the noised original back outside the region that is edited | the reset in `h3control/model.py` |
| [Time-to-Move](https://time-to-move.github.io) ([paper](https://arxiv.org/abs/2511.08633), [code](https://github.com/time-to-move/TTM)) | a crude animation as the draft, with a different noise level where the motion must be exact | `h3control/regions.py`; close to its dual-clock denoising, with one level for each region of the scene instead of two |
| [Code Video Model](https://code-video-model.github.io) ([paper](https://code-video-model.github.io/tech_report.pdf), [code](https://github.com/code-video-model/CodeVideoModel)) | an agent writes a program that renders a rough video, and the model follows it only in the early steps | the `program.py` of each example; theirs is given to the model as a reference video, ours as noised latents |
| [Latent Space Programming](https://latent-space-programming.github.io) | an LLM writes code that edits the latent itself, looks at the result, and rewrites it | the write, look, rewrite loop in [`SKILL.md`](../SKILL.md) |

## Compared with Latent Space Programming

Its paper and code were not public when we last looked, on 2027-01-01. We know it from its project page, with the pseudocode shown
there, and from its authors' public posts. Nothing of theirs is used here: no code, images or videos.

| | |
|---|---|
| Shared | an LLM writes a program for the control, looks at the result and revises it; weights fixed; a draft that is noised, then held in place outside a mask at every step; more freedom in some regions than in others; motion computed outside the model; clean frames carried over from one clip to the next |
| Different | in LSP, noised drafts are one of several skills, and its programs also work on encoder features, latents and attention; here, drafts drawn in pixels or rendered in 3D do most of the work. LSP programs can score previews during sampling; here only finished clips are checked. A drawn line or typed text can be the input here |
| Not here | moving encoder features; attention steering; gradient refinement of latents; searching over latents during sampling; a separate timestep for every token, except that finished frames are marked as finished; attention to earlier views as scene memory (the chess program only keeps track of the board); their benchmarks, and audio, robotics, biology and image editing |

We have not measured this repository on their benchmarks and make no claim about how the two compare in quality.

## Closest papers

- **Drafts and local denoising**: [SDEdit](https://arxiv.org/abs/2108.01073), [Blended Latent Diffusion](https://arxiv.org/abs/2206.02779), [PhysGen](https://arxiv.org/abs/2409.18964), [Time-to-Move](https://arxiv.org/abs/2511.08633)
- **Attention and features**, not used here: [Prompt-to-Prompt](https://arxiv.org/abs/2208.01626), [FreeTraj](https://arxiv.org/abs/2406.16863), [VideoHandles](https://arxiv.org/abs/2503.01107)
- **Gradients towards a target**, not used here: [ReSample](https://arxiv.org/abs/2307.08123), [Frame Guidance](https://arxiv.org/abs/2506.07177)
- **A language model writes the control**: [Code Video Model](https://code-video-model.github.io), [LLM-grounded Video Diffusion](https://arxiv.org/abs/2309.17444), [Self-correcting LLM-controlled Diffusion](https://arxiv.org/abs/2311.16090), [Video-MSG](https://arxiv.org/abs/2504.08641), [Code as Pixels](https://arxiv.org/abs/2612.17346)

The full list is in [RELATED_WORK.md](../RELATED_WORK.md).
