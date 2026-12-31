# open-latent-space-programming

**Our unofficial take on [Latent Space Programming (LSP)](https://latent-space-programming.github.io), running on MiniMax-H3. Not affiliated with the LSP authors.**

![Same first frame, two drawn lines, two flights](assets/flight.gif)

*Same first frame, two drawn lines, two clips. Made with this repository: `examples/flight`.*

## What it is

The weights of the video model stay as they are, and the video is controlled with conditions a person can read: a trajectory,
a mask, a rough draft video, a prompt. In [Latent Space Programming](https://latent-space-programming.github.io) (LSP, by
Jaiswal, Bagchi, Hebert and Pathak) a language model writes these conditions as a program, looks at the result and rewrites
it. [`SKILL.md`](SKILL.md) lets your own agent work in that way here.

LSP's paper and code were not public when we last looked, on 2026-12-31. We know it from its project page, and nothing of
theirs is used here: no code, images or videos.

**Use it through your agent.** Give your coding agent the link to this repository and say what you want to see:

> Read SKILL.md in this repository. Make a video in which a red paper boat follows an S-shaped line across a pond while the
> first rain drops fall.

The agent writes a small program that draws a rough draft, sets how strictly each region has to follow it, writes the prompt,
runs MiniMax-H3, looks at the result and revises.

## Install

One NVIDIA GPU with 80 GB, Python 3.12 or newer, `ffmpeg`, about 150 GB of disk for the weights. Blender 4.x for the car and chess examples only.

```bash
git clone https://github.com/haoz19/open-latent-space-programming && cd open-latent-space-programming
pip install -e . --extra-index-url https://download.pytorch.org/whl/cu128
```

The [MiniMax-H3 weights](https://huggingface.co/MiniMaxAI/MiniMax-H3) are downloaded at a pinned revision on first use, or read
from `$H3_WEIGHTS`. They come with [their own license](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE).

## Run

![A storm rolls in, a car drifts through a bend, a hand moves a bishop, a paper boat crosses a pond](assets/examples.jpg)

*The other examples: `flight/storm.json`, `car/drift.json`, a shot of `chess/game.json`, `drag/boat.json`. Made with this repository.*

```bash
python -m h3control run examples/flight/ring.json examples/flight/tower.json   # a drawn line becomes a flight
python -m h3control run examples/flight/storm.json                             # new weather in the middle of a finished flight
python -m h3control run examples/car/inside.json examples/car/drift.json       # racing line and driving style together
python -m h3control run examples/drag/boat.json                                 # a paper boat on an S-shaped line
G=examples/chess/game.json                                                     # a hand plays three moves in four linked shots
python -m h3control run $G:1_Rd1 $G:2_Qe6 $G:3a_take $G:3b_Bxd7
```

`out/<name>/` then holds the draft, the clip, a sheet that compares both, and the clip with the input drawn on it.
`python -m h3control draft <scene.json>` runs the control program alone, without a GPU.

| Example | Control | Draft program |
|---|---|---|
| [`flight`](examples/flight) | a line drawn on the first frame is the path of the camera | NumPy |
| [`flight/storm.json`](examples/flight/storm.json) | a typed change of weather at a given moment; the stone ring and the path stay | NumPy |
| [`car`](examples/car) | racing line, drift angle and text | Blender |
| [`chess`](examples/chess) | a list of moves; the last frame of a shot is the first frame of the next | Blender |
| [`drag`](examples/drag) | a cut-out object moved along a line, the template for new ideas | OpenCV |

Examples for keyboard and mouse control, adding a teammate and throwing the ball are being cleaned up and will follow soon.

Measured on one H100 with 80 GB, for a clip of 1344 x 768 and 124 frames (5.2 s):

| | |
|---|---|
| GPU memory, peak | 73.4 GiB while the text encoder runs, 68.6 GiB while the video model runs |
| Denoising, 4 + 28 steps (`flight`) | 5.5 min per clip |
| Denoising, 3 + 14 steps (`car`) | 3 min per clip |
| Denoising, 26 steps (`chess`) | 4.5 min per shot |
| Loading and encoding | about 2 min per run |

Every command above was run with this code. `game.json` holds the whole game, seven moves in ten shots; so far only the
first three moves (four shots, up to `3b_Bxd7`) have been generated with this repository, the other shots only as drafts.

**It does not work in one shot.** Expect to try several seeds and noise values and to pick. Clips are not generated in real time.
This is what our demo video took, everything that was tried on the way included:

| | Generations used | Not used | GPU hours, used + not used |
|---|---|---|---|
| Car, 2 clips | 3 | 36 | 0.14 + 1.66 |
| Flight and storm | 7 | 122 | 0.37 + 4.18 |
| Chess, 10 linked shots and an insert | 11 | 71 | 0.61 + 2.00 |

## How it works

1. A **control program** draws a rough video: simple geometry, right positions, right timing.
2. The draft is encoded and noised. Every 32 x 32 pixel token has a **release level** *r*. While the noise level is above *r*,
   the token is reset after each step to the noised draft; below *r* the model paints it freely. Sky gets 0.97, a car 0.94, a
   landmark 0.88.
3. The first frame, and if wanted the last one, is given to MiniMax-H3 as its normal keyframe condition, with the prompt.

**This is not a new method.** Starting from a noised draft is [SDEdit](https://arxiv.org/abs/2108.01073). A different noise level per
region, for a crude animation, is [Time-to-Move](https://arxiv.org/abs/2511.08633); our rule is very close to its dual-clock denoising,
with one level per region of a 3D scene. Many thanks to the authors of both.

### Compared with Latent Space Programming

| | |
|---|---|
| Similar | an LLM writes a program for the control, looks at the result and revises it; weights fixed; noised draft with local denoising; motion computed outside the model |
| Ours | drafts drawn in pixels or rendered in 3D, then encoded; noise per region taken from the 3D scene; drawn line and typed text as input; checks against the draft |
| Not here | moving encoder features; attention steering; gradient refinement of latents; per-token timesteps; scene memory; their benchmarks, and audio, robotics, biology and image editing |

We have not measured this repository on their benchmarks and make no claim about how the two compare in quality.

### Related work

The closest ones to this code:

- **Drafts and local denoising**: [SDEdit](https://arxiv.org/abs/2108.01073), [Blended Latent Diffusion](https://arxiv.org/abs/2206.02779), [PhysGen](https://arxiv.org/abs/2409.18964), [Time-to-Move](https://arxiv.org/abs/2511.08633)
- **Attention and features**, not used here: [Prompt-to-Prompt](https://arxiv.org/abs/2208.01626), [FreeTraj](https://arxiv.org/abs/2406.16863), [VideoHandles](https://arxiv.org/abs/2503.01107)
- **Gradients towards a target**, not used here: [ReSample](https://arxiv.org/abs/2307.08123), [Frame Guidance](https://arxiv.org/abs/2506.07177)
- **A language model writes the control**: [LLM-grounded Video Diffusion](https://arxiv.org/abs/2309.17444), [Self-correcting LLM-controlled Diffusion](https://arxiv.org/abs/2311.16090), [Video-MSG](https://arxiv.org/abs/2504.08641), [Code as Pixels](https://arxiv.org/abs/2612.17346)

**[RELATED_WORK.md](RELATED_WORK.md) lists 103 papers**, sorted by what you give and how it reaches the model.

## Demo video and this code

The clips of our demo video were made with an earlier version of the sampling code. This repository is a rewrite on the public
[diffusers](https://github.com/huggingface/diffusers) classes for MiniMax-H3, so the same seed can give a different picture. The images on this page
come from this repository.

## License

The code is [Apache-2.0](LICENSE). Model weights and third-party parts have their own terms, see [THIRD_PARTY.md](THIRD_PARTY.md).

## Thanks

To Shantanu Jaiswal, Anurag Bagchi, Martial Hebert and Deepak Pathak for Latent Space Programming: [project page](https://latent-space-programming.github.io),
[launch post](https://x.com/deepakpathak/status/2138320054005686614). Their paper and code were not out on 2026-12-31; we will link them here once they are.

To MiniMax for the open weights of [MiniMax-H3](https://github.com/MiniMax-AI/MiniMax-H3), and to the diffusers and Blender projects.
