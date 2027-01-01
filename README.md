# Agentic Video Control Cookbook

Unofficial reproduction of [Latent Space Programming](https://latent-space-programming.github.io). We mainly try to reproduce the effects in its demos, not the full method.

**Training-free recipes for explicit video control: draw a path, type a line, press a key. Your coding agent does the rest.**

<a href="https://x.com/HaoZhang623/status/2138617226420760698"><img src="assets/readme/hero.webp" width="100%" alt="A loop from our demo video. Scripted keys and mouse moves take a woman in a red cloak out of a stone hall. After that the story is typed, line by line: the stone eagle wakes up, she catches its legs and they fly off, the camera swings round to her face, the waterfall freezes, she lands on a floating island and walks through the arch, back into the hall."></a>

[Watch the full demo on X](https://x.com/HaoZhang623/status/2138617226420760698)

Runs on [MiniMax-H3](https://github.com/MiniMax-AI/MiniMax-H3).

[Quick start](#quick-start) · [Recipes](#recipes) · [135 related papers](RELATED_WORK.md)

## Recipes

Pick how you want to steer. Click a clip for its code.

### Draw a path

Same first frame, different line, different video.

<table align="left"><tr><td><a href="examples/flight/ring.json"><img src="assets/readme/ring.webp" width="380" alt="Through the ring: Draw a line on the picture. You fly along it."></a><br>
<b><a href="examples/flight/ring.json">Through the ring</a></b><br>Draw a line on the picture.<br>You fly along it.</td></tr></table>
<table align="left"><tr><td><a href="examples/flight/tower.json"><img src="assets/readme/tower.webp" width="380" alt="Around the tower: Same picture, another line. You circle the tower."></a><br>
<b><a href="examples/flight/tower.json">Around the tower</a></b><br>Same picture, another line.<br>You circle the tower.</td></tr></table>
<br clear="all">
<table align="left"><tr><td><a href="examples/car/inside.json"><img src="assets/readme/inside.webp" width="380" alt="Hug the inside line: Draw the line, say how to drive. The car stays on it."></a><br>
<b><a href="examples/car/inside.json">Hug the inside line</a></b><br>Draw the line, say how to drive.<br>The car stays on it.</td></tr></table>
<table align="left"><tr><td><a href="examples/car/drift.json"><img src="assets/readme/drift.webp" width="380" alt="Drift: Same car, same corner, new line. Now it slides through."></a><br>
<b><a href="examples/car/drift.json">Drift</a></b><br>Same car, same corner, new line.<br>Now it slides through.</td></tr></table>
<br clear="all">
<table align="left"><tr><td><a href="examples/rider/throw_flat.json"><img src="assets/readme/flat.webp" width="380" alt="Fast pass: Draw a flat line to her. She catches it on that line."></a><br>
<b><a href="examples/rider/throw_flat.json">Fast pass</a></b><br>Draw a flat line to her.<br>She catches it on that line.</td></tr></table>
<table align="left"><tr><td><a href="examples/rider/throw_lob.json"><img src="assets/readme/lob.webp" width="380" alt="High lob: Draw an arc instead. The ball goes up and over."></a><br>
<b><a href="examples/rider/throw_lob.json">High lob</a></b><br>Draw an arc instead.<br>The ball goes up and over.</td></tr></table>
<br clear="all">

### Type a line

<table align="left"><tr><td><a href="examples/flight/storm.json"><img src="assets/readme/storm.webp" width="380" alt="Call in a storm: Type it halfway through the clip. The weather turns, the path stays."></a><br>
<b><a href="examples/flight/storm.json">Call in a storm</a></b><br>Type it halfway through the clip.<br>The weather turns, the path stays.</td></tr></table>
<table align="left"><tr><td><a href="examples/rider/join.json"><img src="assets/readme/teammate.webp" width="380" alt="Add a teammate: Circle a spot, type who is there. She flies along from then on."></a><br>
<b><a href="examples/rider/join.json">Add a teammate</a></b><br>Circle a spot, type who is there.<br>She flies along from then on.</td></tr></table>
<br clear="all">

The model generates her and the flight. Only the 13 frames in which she enters the full clip are
[composited](docs/details.md#the-teammate-13-frames-are-composited); the clip above skips them.

<table align="left"><tr><td><a href="examples/eagle/1_wake.json"><img src="assets/readme/wake.webp" width="380" alt="Wake the statue: Type one line. The stone breaks off a living eagle."></a><br>
<b><a href="examples/eagle/1_wake.json">Wake the statue</a></b><br>Type one line.<br>The stone breaks off a living eagle.</td></tr></table>
<table align="left"><tr><td><a href="examples/eagle/2_fly.json"><img src="assets/readme/grab.webp" width="380" alt="Fly away with it: Type the next line. She jumps and grabs its legs."></a><br>
<b><a href="examples/eagle/2_fly.json">Fly away with it</a></b><br>Type the next line.<br>She jumps and grabs its legs.</td></tr></table>
<br clear="all">

These two shots have no draft: the model gets [text, still pictures and the end of the shot before](docs/details.md#the-stone-eagle-text-and-pictures-almost-no-drafts).
The [other three files](examples/eagle) tell the rest: her face, deep winter, the floating island, the arch.

### Press a key

Inputs are scripted, not played live.

<table align="left"><tr><td><a href="examples/walk"><img src="assets/readme/walk.webp" width="380" alt="Walk, turn, run: List keys and mouse moves with times. She walks, turns and runs on cue."></a><br>
<b><a href="examples/walk">Walk, turn, run</a></b><br>List keys and mouse moves with times.<br>She walks, turns and runs on cue.</td></tr></table>
<table align="left"><tr><td><a href="examples/walk"><img src="assets/readme/walkdraft.webp" width="380" alt="What your agent draws for it: A rough 3D scene, moved by the keys. The model repaints it."></a><br>
<b><a href="examples/walk">What your agent draws for it</a></b><br>A rough 3D scene, moved by the keys.<br>The model repaints it.</td></tr></table>
<br clear="all">

### Give it moves, one by one

<table align="left"><tr><td><a href="examples/chess/game.json"><img src="assets/readme/queen.webp" width="380" alt="Play chess: Type the next move. A hand plays it on the board."></a><br>
<b><a href="examples/chess/game.json">Play chess</a></b><br>Type the next move.<br>A hand plays it on the board.</td></tr></table>
<table align="left"><tr><td><a href="examples/chess/game.json"><img src="assets/readme/mate.webp" width="380" alt="Keep going: Ten linked shots, seven moves. This is the last one: checkmate."></a><br>
<b><a href="examples/chess/game.json">Keep going</a></b><br>Ten linked shots, seven moves.<br>This is the last one: checkmate.</td></tr></table>
<br clear="all">

## Why

A video model can already generate endless variations of a scene. It just doesn't know which one you want. Telling it is
enough, so the weights stay as they are.

If a person does the telling, the control has to be something a person can read: a path, a marked region, a rough 3D scene, a
list of keys. Editing the latent counts too, because it still lines up with the pixels: change one region, and that region of
the video changes.

## How it works

<p align="center">
<a href="docs/details.md#how-the-noise-works">
<picture>
  <source media="(max-width: 600px)" srcset="assets/readme/how-tall.webp">
  <img src="assets/readme/how-wide.webp" width="100%" alt="Five steps: you draw a line and type a line, your agent writes a small program, the program renders a rough draft, each region gets its own noise level, MiniMax-H3 repaints the draft">
</picture>
</a>
</p>

Your agent writes a small program that renders a rough draft: right place, right time, crude looks. The draft gets noise, less
where the video must follow it, more where the model is free. MiniMax-H3 repaints it. Your agent looks at the result and
rewrites the program until it fits.

Numbers, settings and limits: [docs/details.md](docs/details.md).

## Quick start

**With your coding agent.** Paste this:

```text
Set up https://github.com/haoz19/agentic-video-control-cookbook
and read its SKILL.md. Then make a video: a red paper boat
follows an S-shaped line across a pond while the first rain
drops fall.
```

<table align="left"><tr><td><a href="examples/drag/boat.json"><img src="assets/readme/boat.webp" width="380" alt="That prompt, as a recipe: No 3D, no Blender. The best one to copy for your own idea."></a><br>
<b><a href="examples/drag/boat.json">That prompt, as a recipe</a></b><br>No 3D, no Blender.<br>The best one to copy for your own idea.</td></tr></table>
<br clear="all">

**By hand.**

```bash
git clone https://github.com/haoz19/agentic-video-control-cookbook
cd agentic-video-control-cookbook
pip install -e . --extra-index-url https://download.pytorch.org/whl/cu128

hf auth login    # optional

# the rough draft only, no GPU needed
python -m h3control draft examples/drag/boat.json

# the video, in out/drag_boat/
python -m h3control run examples/drag/boat.json
```

The weights are public and download without a login, but the download may be throttled; before you use them, read the
[MiniMax-H3 license](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE), including its regional limits.

Drafts need no GPU, with one exception: `flight/storm.json`, `rider/add.json`, `rider/join.json` and `eagle` start from finished
clips, so those clips have to be made first.

| | You need |
|---|---|
| GPU | one NVIDIA card with 80 GB; the peak we measured is 68.6 GiB |
| Disk | about 150 GB, the weights are downloaded on the first run |
| Time | 3 to 6 minutes for a 5-second clip on an H100, plus about 2 minutes to load |
| Software | Python 3.12 or newer, `ffmpeg`; Blender 4.2 to 4.5 for car, chess and walk |

Expect a few tries: change the seed or a noise value, run again, keep the best. It is not real time.

## Where the ideas come from

**[Latent Space Programming](https://latent-space-programming.github.io)** is the main inspiration for this repository: an LLM writes code that edits the latent itself, looks at the result, and rewrites it.

We aim for similar effects mostly by adding noise to a rough draft and letting the model repaint it, which Latent Space Programming (LSP) also does for some edits. Several of its latent operations, such as moving encoder features, steering attention and refining latents with gradients, are not implemented here: see the [comparison](docs/details.md#compared-with-latent-space-programming).

The recipes put existing training-free methods to work; they are not a new method and not a paper. No code was copied from these works.

- **[SDEdit](https://sde-image-editing.github.io)**: add noise to a rough picture and let the model finish it.
- **[Blended Latent Diffusion](https://omriavrahami.com/blended-latent-diffusion-page/)**: put the original back outside the edited region after every step.
- **[Time-to-Move](https://time-to-move.github.io)**: a crude animation as the draft, with a different noise level per region.
- **[Code Video Model](https://code-video-model.github.io)**: an agent codes a rough video, and a frozen model follows it. The closest to this repository.

More: [135 related papers](RELATED_WORK.md), and [which file uses which idea](docs/details.md#where-each-idea-is-in-the-code).

## License

Code: [Apache-2.0](LICENSE). Weights and other parts: [THIRD_PARTY.md](THIRD_PARTY.md). Thanks to MiniMax for the open weights of
[MiniMax-H3](https://github.com/MiniMax-AI/MiniMax-H3), and to diffusers and Blender.
All clips are generated. The top one is from our demo video, the others were made with this repository.
