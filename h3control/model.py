"""MiniMax-H3 with a draft video held in place, region by region. No training, no gradients, no LoRA.

Every video token has a release level r in [0, 1]. While the noise level sigma is above r, the token is reset after each
step to the noised draft, (1 - sigma) * draft + sigma * noise. Once sigma drops to r, the model owns the token.

    r = 1            the model paints from pure noise, the draft is ignored
    r = 0.85 - 0.98  the model repaints the texture and keeps layout and motion
    r = 0            the draft is kept

One r for all tokens is SDEdit. A different r per region is the region-dependent noise of Time-to-Move.
With "clean", tokens with r = 0 are given without noise and the model is told so, as for a keyframe. It then sees finished
frames as finished frames, which is what continuing a clip needs.
Built on the MiniMax-H3 classes in Hugging Face diffusers; this file only adds the hold rule and the staging of models.
"""
import gc
import os
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

# Must be set before transformers is imported: otherwise it fetches compiled code from the Hub to speed up some layers.
os.environ.setdefault("USE_HUB_KERNELS", "NO")

from diffusers import AutoencoderKLMiniMaxH3, MiniMaxH3Transformer3DModel
from diffusers.modular_pipelines.minimax_h3.before_denoise import (
    MiniMaxH3PrepareLayoutStep,
    MiniMaxH3SetTimestepsStep,
    patchify_video_latents,
)
from diffusers.modular_pipelines.minimax_h3.encoders import encode_vae_condition, get_qwen3vl_prompt_embeds
from diffusers.modular_pipelines.minimax_h3.modular_pipeline import audio_latent_num_frames, video_latent_num_frames

from .regions import valid_num_frames

REPO = "MiniMaxAI/MiniMax-H3"
REVISION = "12253298adb81e36757eabebb81d2ba1c0cc70cc"
# The repository also holds a second transformer and a second copy in another format; this is the part used here.
FILES = ["LICENSE*", "*.json", "transformer/*", "text_encoder/*", "tokenizer/*", "processor/*", "vae/*"]

FPS = 24
PATCH = (1, 2, 2)
TEXT, VIDEO, AUDIO = 1, 0, 2  # modality tags of the packed sequence
VIDEO_SHIFT, AUDIO_SHIFT = 12.0, 3.0
ANCHOR_TIME = 0.999  # keyframes are conditioned at this near-clean level
PIXEL_MEAN, PIXEL_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def weights_dir():
    """Local folder with the weights: $H3_WEIGHTS, or the pinned Hugging Face revision (downloaded on first use)."""
    if os.environ.get("H3_WEIGHTS"):
        return Path(os.environ["H3_WEIGHTS"])
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(REPO, revision=REVISION, allow_patterns=FILES))


def sigma_grid(steps, start=1.0, warmup=0):
    """Base grid from 1 to 0, before the per-modality shift: `warmup` steps above video noise `start`, `steps` below it.

    H3's schedule spends most of its steps near sigma = 1, so a plain grid cut at `start` would leave very few steps.
    """
    base = start / (VIDEO_SHIFT - (VIDEO_SHIFT - 1) * start)
    below = np.linspace(base, 0, steps + 1)
    return below if start >= 1 or warmup == 0 else np.concatenate([np.linspace(1, base, warmup + 1)[:-1], below])


def shifted(base, shift):
    return shift * base / (1 + (shift - 1) * base)


@contextmanager
def _stage(name):
    t = time.time()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    try:
        yield
    finally:
        gc.collect()
        peak = torch.cuda.max_memory_allocated() / 2**30
        torch.cuda.empty_cache()
        print(f"[{name}] {time.time() - t:.0f} s, peak {peak:.1f} GiB", flush=True)


class H3:
    """Loads one large model at a time, so a single 80 GB card is enough."""

    def __init__(self, device="cuda"):
        self.root, self.device = weights_dir(), torch.device(device)

    @torch.no_grad()
    def encode_text(self, requests):
        """requests: [(prompt, [PIL images])]. Keyframes are shown to the text encoder as well as to the video model."""
        from transformers import AutoProcessor, AutoTokenizer, Qwen3VLForConditionalGeneration

        with _stage("text encoder"):
            tok = AutoTokenizer.from_pretrained(self.root / "tokenizer")
            proc = AutoProcessor.from_pretrained(self.root / "processor")
            enc = Qwen3VLForConditionalGeneration.from_pretrained(
                self.root / "text_encoder", dtype=torch.bfloat16, device_map={"": self.device}
            ).eval()
            out = []
            for prompt, images in requests:
                ids, tags, vision = [], [], {}
                if images:
                    v = proc.image_processor(images=images, return_tensors="pt")
                    vision = {k: v[k] for k in ("pixel_values", "image_grid_thw")}
                    for i, grid in enumerate(v["image_grid_thw"]):
                        label = tok(f"<Picture {i + 1}>: ", add_special_tokens=False)["input_ids"]
                        n = int(grid.prod()) // proc.image_processor.merge_size**2
                        block = tok.convert_tokens_to_ids(["<|vision_start|>", *["<|image_pad|>"] * n, "<|vision_end|>"])
                        ids += label + block
                        tags += [TEXT] * len(label) + [VIDEO] * len(block)
                words = tok(prompt, add_special_tokens=False)["input_ids"]
                ids, tags = ids + words, tags + [TEXT] * len(words)
                emb = get_qwen3vl_prompt_embeds(enc, proc, ids, vision, 50, self.device, torch.bfloat16)
                out.append((emb.cpu(), torch.tensor(tags)))
            del enc
        return out

    @contextmanager
    def _vae(self, name):
        with _stage(name):
            self.vae = AutoencoderKLMiniMaxH3.from_pretrained(self.root / "vae", torch_dtype=torch.float32)
            self.vae = self.vae.to(self.device).eval().requires_grad_(False)
            stat = lambda x: torch.tensor(x, device=self.device)[None, :, None, None, None]
            c = self.vae.config
            self.lat_mean, self.lat_std = stat(c.latents_mean), stat(c.latents_std)
            self.px_mean, self.px_std = stat(PIXEL_MEAN), stat(PIXEL_STD)
            try:
                yield
            finally:  # also when the caller stops reading clips early
                del self.vae

    @torch.no_grad()
    def encode_images(self, jobs):
        """Fill job["cond"] from its keyframes and job["latents"] from its draft."""
        with self._vae("video encoder"):
            for j in jobs:
                px = lambda f: torch.from_numpy(np.array(f)).to(self.device).movedim(-1, 0)[None]
                keys = [f for f in (j.get("first"), j.get("last")) if f is not None]
                j["cond"] = [encode_vae_condition(self.vae, px(f[None]), PIXEL_MEAN, PIXEL_STD) for f in keys]
                if j.get("draft") is not None:
                    x = (px(j["draft"]).float() / 255 - self.px_mean) / self.px_std
                    z = self.vae.encode(x, return_dict=False)[0].mode().float()
                    j["latents"] = ((z - self.lat_mean) / self.lat_std).cpu()

    @torch.no_grad()
    def decode(self, latents):
        with self._vae("video decoder"):
            for z in latents:
                latent = self.lat_mean + self.lat_std * z.to(self.device)
                with torch.autocast("cuda", torch.float16):
                    (video,) = self.vae.decode(latent, return_dict=False)
                video = 255 * (self.px_mean + self.px_std * video.float())
                yield video[0].movedim(0, -1).round().clamp(0, 255).byte().cpu().numpy()

    @torch.no_grad()
    def denoise(self, jobs):
        with _stage("video model"):
            dit = MiniMaxH3Transformer3DModel.from_pretrained(
                self.root / "transformer", torch_dtype=torch.bfloat16, device_map={"": self.device}
            ).eval()
            out = []
            for j in jobs:
                t = time.time()
                out.append(self._denoise_one(dit, j))
                print(f"  {j['name']}: {time.time() - t:.0f} s", flush=True)
            del dit
        return out

    def _denoise_one(self, dit, j):
        """job: text, cond, frames, height, width, seed, steps, and with a draft: latents, release, start, warmup, clean."""
        d = self.device
        embeds, tags = j["text"]
        T, h, w = video_latent_num_frames(j["frames"], 17, 5), j["height"] // 16, j["width"] // 16
        A = audio_latent_num_frames(j["frames"])
        anchors = tuple(k for k in ("first", "last") if j.get(k) is not None)
        pos, tag, vi, ai, ti, n_cond, _ = MiniMaxH3PrepareLayoutStep.build_packed_sequence(
            tags, T, h, w, A, PATCH, 2, AUDIO, VIDEO, anchors
        )
        layout = dict(position_ids=pos, token_tags=tag, video_indices=vi, audio_indices=ai, text_indices=ti)
        layout = {k: v.to(d) for k, v in layout.items()}

        # The video noise is drawn first, so one seed gives the same noise with and without keyframes.
        g = torch.Generator().manual_seed(j["seed"])
        noise = patchify_video_latents(torch.randn((1, 24, T, h, w), generator=g), PATCH).to(d)
        audio = torch.randn(2 * A, 32, generator=g).to(d)
        cond = [ANCHOR_TIME * c + (1 - ANCHOR_TIME) * torch.randn(c.shape, generator=g) for c in j["cond"]]
        cond = torch.cat([patchify_video_latents(c, PATCH) for c in cond]).to(d) if cond else noise[:0]

        draft = release = None
        start = j.get("start", 1.0)
        if j.get("latents") is not None:
            draft = patchify_video_latents(j["latents"], PATCH).to(d)
            release = torch.as_tensor(j["release"], dtype=torch.float32).reshape(-1, 1).to(d)
            if len(release) != len(draft):
                raise ValueError(f"release map has {len(release)} tokens, the draft {len(draft)}")

        clean = draft is not None and j.get("clean", False)
        if clean:
            done, finished = release <= 0, ANCHOR_TIME * draft + (1 - ANCHOR_TIME) * noise
            done_rows = vi[n_cond:][done[:, 0].cpu()]

        def hold(x, sigma):
            if draft is not None:
                x = torch.where(sigma > release + 1e-6, (1 - sigma) * draft + sigma * noise, x)
            return torch.where(done, finished, x) if clean else x

        base = sigma_grid(j["steps"], start, j.get("warmup", 0))
        sv, sa = shifted(base, VIDEO_SHIFT), shifted(base, AUDIO_SHIFT)
        x = noise.clone()
        if draft is not None and sv[0] < 1:
            x = torch.where(release >= 1, noise, (1 - sv[0]) * draft + sv[0] * noise)
        if clean:
            x = torch.where(done, finished, x)
        embeds = embeds.to(d)
        for i in range(len(base) - 1):
            s, s_next, a, a_next = (float(v) for v in (sv[i], sv[i + 1], sa[i], sa[i + 1]))
            time_, index = MiniMaxH3SetTimestepsStep.build_row_timesteps(
                vi, ai, n_cond, 0, len(ti), 1 - s, 1 - a, max(1 - s, ANCHOR_TIME), 1.0
            )
            if clean:
                rows = time_[index]
                rows[done_rows] = max(1 - s, ANCHOR_TIME)
                time_, index = torch.unique(rows, return_inverse=True)
            v, va = dit(
                hidden_states=torch.cat([cond, x])[None], audio_hidden_states=audio[None], encoder_hidden_states=embeds,
                timestep=time_.to(d), timestep_indices=index.to(d), return_dict=False, **layout,
            )  # fmt: skip
            x = hold(x + (s - s_next) * v[0, n_cond:].float(), s_next)
            audio = audio + (a - a_next) * va[0].float()
        if release is not None:
            x = torch.where(release <= 0, draft, x)
        z = x.reshape(T, h // 2, w // 2, 24, 2, 2).permute(3, 0, 1, 4, 2, 5)
        return z.reshape(1, 24, T, h, w).contiguous().cpu()

    def generate(self, jobs):
        """jobs: dicts with name, prompt, frames, height, width, seed, steps and optional first, last, draft, release, pictures.
        `pictures` are shown to the text encoder only, as Picture 1, Picture 2, ...; without them it sees first and last.
        Yields one uint8 video (F, H, W, 3) per job, in order. Models are loaded once for the whole list."""
        from PIL import Image

        for j in jobs:
            if not valid_num_frames(j["frames"]) or j["height"] % 32 or j["width"] % 32:
                raise ValueError(f"{j['name']}: frames must be 17k + 5, height and width multiples of 32")
            size = (j["height"], j["width"], 3)
            bad = [k for k in ("first", "last") if j.get(k) is not None and j[k].shape != size]
            if bad or (j.get("draft") is not None and j["draft"].shape != (j["frames"], *size)):
                raise ValueError(f"{j['name']}: draft and keyframes must be {size[1]} x {size[0]}, the draft {j['frames']} frames long")
        keys = [[j[k] for k in ("first", "last") if j.get(k) is not None] for j in jobs]
        shown = [[Image.fromarray(np.array(p)) for p in j.get("pictures", k)] for j, k in zip(jobs, keys)]
        for j, text in zip(jobs, self.encode_text([(j["prompt"], im) for j, im in zip(jobs, shown)])):
            j["text"] = text
        self.encode_images(jobs)
        yield from self.decode(self.denoise(jobs))
