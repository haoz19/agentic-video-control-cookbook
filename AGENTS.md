# For agents

The Agentic Video Control Cookbook is a collection of training-free recipes for explicit video control. It is our unofficial take on [Latent Space Programming (LSP)](https://latent-space-programming.github.io), running on MiniMax-H3. Not affiliated with the LSP authors.

Read [SKILL.md](SKILL.md) before you write or run anything. It explains how to turn a sentence into a draft, region noise and
a prompt, how to check the result and what to change when it is wrong.

- Install and weights: [README.md](README.md#install).
- `python -m h3control -h` lists the commands. Results go to `out/`, which is not tracked.
- Make a new folder under `examples/` for a new idea; do not change the shipped scenes.
- Code: `h3control/model.py` (MiniMax-H3 with the hold rule), `regions.py` (labels to noise per token), `draft.py` (what a
  control program returns), `check.py`, `overlay.py`.
