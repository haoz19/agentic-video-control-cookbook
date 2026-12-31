# Agentic Video Control Cookbook

**Training-free recipes for explicit video control: draw a path, type a line, press a key. Your coding agent does the rest.**

Our unofficial take on [Latent Space Programming (LSP)](https://latent-space-programming.github.io), running on MiniMax-H3.

![Same first frame, two drawn lines, two flights](assets/flight.gif)

*Same first frame, two drawn lines, two clips. Made with this repository: `examples/flight`.*

## What it is

This is a cookbook, not a new method and not a paper. It collects known training-free ways to control a video model and turns
them into examples that your coding agent can run and change. [Where the ideas come from](#where-the-ideas-come-from) names
the work behind each one.

The weights of the video model stay as they are, and the video is controlled with conditions a person can read: a trajectory,
a mask, a rough draft video, a prompt.

[Latent Space Programming](https://latent-space-programming.github.io) (LSP) is by Jaiswal, Bagchi, Hebert and Pathak.
LSP's twist: an LLM writes code that edits the latent itself, looks at the result, and rewrites it.
[`SKILL.md`](SKILL.md) gives your own agent the same loop here: write a draft and its noise levels, look at the result, rewrite.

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
git clone https://github.com/haoz19/agentic-video-control-cookbook && cd agentic-video-control-cookbook
pip install -e . --extra-index-url https://download.pytorch.org/whl/cu128
```

The [MiniMax-H3 weights](https://huggingface.co/MiniMaxAI/MiniMax-H3) are downloaded at a pinned revision on first use, or read
from `$H3_WEIGHTS`. Run `hf auth login` before that: without an account, Hugging Face may stop a download of this size half way.
They come with [their own license](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE).

## Run

![A storm rolls in, a car drifts through a bend, a hand moves a bishop, a paper boat crosses a pond](assets/examples.jpg)

*The other examples: `flight/storm.json`, `car/drift.json`, a shot of `chess/game.json`, `drag/boat.json`. Made with this repository.*

```bash
python -m h3control run examples/flight/ring.json examples/flight/tower.json   # a drawn line becomes a flight
python -m h3control run examples/flight/storm.json                             # new weather in the middle of a finished flight
python -m h3control run examples/car/inside.json examples/car/drift.json       # racing line and driving style together
python -m h3control run examples/drag/boat.json                                 # a paper boat on an S-shaped line
python -m h3control run examples/chess/game.json                                # a whole game: seven moves in ten linked shots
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

More examples are being cleaned up and will follow soon: keyboard and mouse control, adding a teammate, throwing the ball, and the
stone eagle (circle it to wake it, fly it with WASD, through a waterfall into winter, land on a floating island).

Measured on one H100 with 80 GB, for a clip of 1344 x 768 and 124 frames (5.2 s):

| | |
|---|---|
| GPU memory, peak | 73.4 GiB while the text encoder runs, 68.6 GiB while the video model runs |
| Denoising, 4 + 28 steps (`flight`) | 5.5 min per clip |
| Denoising, 3 + 14 steps (`car`) | 3 min per clip |
| Denoising, 26 steps (`chess`) | 4.5 min per shot |
| Loading and encoding | about 2 min per run |

Every scene above was generated with this code. `game.json:2_Qe6` runs one shot of the game; each shot needs the one before it.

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

### Where the ideas come from

None of this is new. These are the works whose ideas are in the code, and where to find them. No code was copied from any of them.

| Work | The idea | Here |
|---|---|---|
| [SDEdit](https://sde-image-editing.github.io) ([paper](https://arxiv.org/abs/2108.01073), [code](https://github.com/ermongroup/SDEdit)) | add noise to a rough picture, then let the model finish it | every draft starts this way: `h3control/model.py` |
| [Blended Latent Diffusion](https://omriavrahami.com/blended-latent-diffusion-page/) ([paper](https://arxiv.org/abs/2206.02779), [code](https://github.com/omriav/blended-latent-diffusion)) | after each step, put the noised original back outside the region that is edited | the reset in `h3control/model.py` |
| [Time-to-Move](https://time-to-move.github.io) ([paper](https://arxiv.org/abs/2511.08633), [code](https://github.com/time-to-move/TTM)) | a crude animation as the draft, with a different noise level where the motion must be exact | `h3control/regions.py`; close to its dual-clock denoising, with one level for each region of the scene instead of two |
| [Code Video Model](https://code-video-model.github.io) ([paper](https://code-video-model.github.io/tech_report.pdf), [code](https://github.com/code-video-model/CodeVideoModel)) | an agent writes a program that renders a rough video, and the model follows it only in the early steps | the `program.py` of each example; theirs is given to the model as a reference video, ours as noised latents |
| [Latent Space Programming](https://latent-space-programming.github.io) ([post](https://x.com/deepakpathak/status/2138320054005686614); paper and code not out yet) | an LLM writes code that edits the latent itself, looks at the result, and rewrites it | the write, look, rewrite loop in [`SKILL.md`](SKILL.md) |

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
- **A language model writes the control**: [Code Video Model](https://code-video-model.github.io), [LLM-grounded Video Diffusion](https://arxiv.org/abs/2309.17444), [Self-correcting LLM-controlled Diffusion](https://arxiv.org/abs/2311.16090), [Video-MSG](https://arxiv.org/abs/2504.08641), [Code as Pixels](https://arxiv.org/abs/2612.17346)

**[RELATED_WORK.md](RELATED_WORK.md) lists 132 papers**, sorted by what you give and how it reaches the model.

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
