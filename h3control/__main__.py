"""python -m h3control {draft,run,check,overlay} scene.json [scene.json ...]
python -m h3control still "description of a first frame" [--seeds 0 1 2 3] [--pictures a.png b.png]
python -m h3control fill scene.json [--at 104 130]

draft    run the control program only (CPU): draft.mp4 and a sheet to look at
run      draft, generate with MiniMax-H3, check, overlay
check    compare existing clips with their drafts again
overlay  draw the input on existing clips again
still    let MiniMax-H3 paint candidates for a first frame
fill     let MiniMax-H3 paint one frame where the finished film skips a step; without --at, list such places
Results go to out/<folder>_<scene>/. game.json:2_Qe6 picks one segment of a scene that has several.
See SKILL.md for the scene format.
"""
import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

from .check import check, continue_from, keep_light, match_light, sheet
from .draft import Draft, smoothstep
from .fill import fit, skipped, window
from .overlay import overlay
from .regions import pool, release_map, tokens_in, valid_num_frames
from .video import read_image, read_video, write_image, write_video

OWN = ("after", "overlap", "after_frames", "program", "regions", "first", "last", "pictures", "clips", "reads_after")  # what a segment can set for itself
PICTURES = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
VIDEOS = {".mp4", ".mov", ".mkv"}
TEXT_ENCODER = 64  # GiB; it has to fit whatever the clip looks like


def load_scenes(arg, out, seed=None):
    """One scene per file, or one per entry of "segments". Segments share everything they do not set themselves."""
    path, _, only = str(arg).partition(".json:")
    path = Path(path if path.endswith(".json") else path + ".json").resolve()
    spec = json.loads(path.read_text())
    segments, scenes = spec.pop("segments", [{}]), []
    for seg in segments:
        s = {"after": None, "after_frames": None, "overlap": 0, "regions": [], **spec, **{k: seg[k] for k in OWN if k in seg}}
        s |= {k: {**spec.get(k, {}), **seg.get(k, {})} for k in ("config", "sample", "overlay")}
        s["sample"]["seed"] = seed if seed is not None else seg.get("seed", s["sample"].get("seed", 0))
        for k in ("text", "act", "keep"):
            s["prompt"] = s["prompt"].replace(f"{{{k}}}", seg.get(k, "")).strip()
        if seg.get("text"):
            s["overlay"]["text"] = seg["text"]
        name = "_".join(filter(None, [path.parent.name, path.stem, seg.get("name")]))
        source = path.relative_to(Path.cwd()) if path.is_relative_to(Path.cwd()) else path  # what to type for this scene
        scenes.append(Scene(name, path.parent, s, Path(out), f"{source}:{seg['name']}" if seg.get("name") else str(source)))
        if s["after"] == "previous":
            scenes[-1].after = load_scenes(f"{path}:{segments[len(scenes) - 2]['name']}", out)[0] if seed is not None else scenes[-2]
        elif s["after"] and Path(s["after"]).suffix in VIDEOS:
            scenes[-1].after = Footage(path.parent / s["after"])
        elif s["after"]:
            scenes[-1].after = load_scenes(path.parent / s["after"], out)[0]
    return [s for s in scenes if not only or s.name.endswith("_" + only)]


class Footage:
    """A video file that a scene continues, in place of the clip of another scene."""

    def __init__(self, path):
        if not path.exists():
            raise SystemExit(f"{path} is missing")
        self.clip = path

    def whole(self, kind):
        return read_video(self.clip)


class Scene:
    def __init__(self, name, folder, spec, out, source):
        self.name, self.folder, self.spec, self.sample, self.source = name, folder, spec, spec["sample"], source
        self.out, self.after, self.tag = out / name, None, f"_s{self.sample['seed']}"
        self.base = load_scenes(folder / spec["base"], out)[0] if spec.get("base") else None
        self.needs = {k: load_scenes(folder / p, out)[0] for k, p in spec.get("clips", {}).items()}
        if self.base:
            self.needs["base"] = self.base
        self.clips = {k: s.clip for k, s in self.needs.items()}

    def file(self, kind, ext):
        return self.out / f"{kind}{self.tag}{ext}"

    @property
    def clip(self):
        return self.file("clip", ".mp4")

    def before(self):
        """The frames of the clip that this one continues, as far as they are used."""
        return read_video(self.after.clip, exact=self.sample.get("clean", False))[: self.spec["after_frames"]]

    def whole(self, kind):
        """This clip (or its overlay) together with all those that it continues with an overlap."""
        own = kind if self.spec.get("overlay") else "clip"
        video, n = read_video(self.file(own, ".mp4")), self.spec["overlap"]
        if not n:
            return video
        unused = len(read_video(self.after.clip)) - len(self.before())
        film = self.after.whole(kind)
        return np.concatenate([film[: len(film) - unused - n], video])

    def waits_for(self):
        """Clips that have to be there before the draft can be made, and those that this scene starts from."""
        return [*self.reads(), *([self.after.clip] if self.after else [])]

    def reads(self):
        """Clips that the program of this scene reads."""
        return [*self.clips.values(), *([self.after.clip] if self.spec.get("reads_after") else [])]

    def missing(self, scenes):
        """Which of these scenes, and of those they start from, have no finished clip yet, in the order to run them."""
        out = []
        for s in scenes:
            if not s.clip.exists():
                out += [m for m in s.missing([*s.needs.values(), *([s.after] if s.after else [])]) if m not in out] + [s.source]
        return list(dict.fromkeys(out))

    def require(self, scenes):
        first = self.missing(scenes)
        if first:
            need = " and ".join(s.source for s in scenes if not s.clip.exists())
            where = "" if str(self.out.parent) == "out" else f" --out {self.out.parent}"
            self.stop(
                f"this needs the finished clip of {need}, and there is none in {self.out.parent}/ yet.\n"
                f"Make it first, on a machine with the GPU: python -m h3control run {' '.join(first)}{where}"
            )

    def stop(self, why):
        raise SystemExit(f"{self.name}: {why}")

    def check_settings(self):
        """Mistakes in the scene file that can be seen before anything runs."""
        n, h, w = (self.sample[k] for k in ("frames", "height", "width"))
        if not valid_num_frames(n):
            k = max((n - 5) // 17, 1)
            self.stop(f"\"frames\" is {n}, but MiniMax-H3 takes 17 * k + 5 frames; the nearest are {17 * k + 5} and {17 * k + 22}")
        if h % 32 or w % 32:
            self.stop(f"the size is {w} x {h}, but width and height have to be multiples of 32")
        overlap, used = self.spec["overlap"], self.spec["after_frames"]
        if self.after and used and used < overlap:
            self.stop(f"\"after_frames\" is {used}, less than the {overlap} frames of \"overlap\"")
        if self.spec["config"].get("frames", n) != n:
            self.stop(f"\"frames\" is {self.spec['config']['frames']} in \"config\" and {n} in \"sample\"")
        for k in ("first", "last"):
            if self.spec.get(k):
                have = read_image(self.folder / self.spec[k]).shape[:2]
                if have != (h, w):
                    self.stop(f"{self.spec[k]} is {have[1]} x {have[0]}, but \"sample\" asks for {w} x {h}; crop it first (SKILL.md, first frame)")

    def check_draft(self, d):
        """The draft has to fit the sample, and every region that the scene file names has to exist in it."""
        want = tuple(self.sample[k] for k in ("frames", "height", "width"))
        if d.frames.shape[:3] != want or d.labels.shape != want:
            self.stop(f"the draft is {d.frames.shape[:3]}, sample asks for {want}")
        try:
            release_map(d.labels, d.names, self.spec["regions"], self.spec.get("change"))
        except ValueError as e:
            self.stop(e)
        for where, names in (("check", self.spec.get("check", [])), ("overlay.front", self.spec.get("overlay", {}).get("front", []))):
            if set(names) - set(d.names):
                self.stop(f"unknown regions {sorted(set(names) - set(d.names))} in \"{where}\"; the draft has {sorted(d.names)}")

    def sources(self):
        """Files the program can read: code and pictures next to it, and files named in the config, a scene with its pictures."""
        texts, todo = [], [self.spec["config"]]
        while todo:
            v = todo.pop()
            todo += v.values() if isinstance(v, dict) else v if isinstance(v, list) else []
            texts += [v] if isinstance(v, str) and len(v) < 200 else []
        named = {p for t in texts if (p := self.folder / t).is_file()}
        folders = {self.folder, (self.folder / self.spec["program"]).parent, *(p.parent for p in named if p.suffix == ".json")}
        beside = {p for f in folders for p in f.iterdir() if p.suffix.lower() in PICTURES | {".py"}}
        return sorted({p.resolve() for p in named | beside})

    def draft(self):
        """Run the control program, or reuse its result when nothing that it reads has changed."""
        self.check_settings()
        if not self.spec.get("program"):  # text, stills and the frames before it are all that this scene gives to the model
            size = (0, self.sample["height"], self.sample["width"])
            return Draft(np.zeros((*size, 3), np.uint8), np.zeros(size, np.uint8), {})
        self.require([*self.needs.values(), *([self.after] if self.spec.get("reads_after") else [])])
        key = hashlib.sha256(json.dumps(self.spec["config"], sort_keys=True).encode())
        for p in [*self.sources(), *self.reads()]:
            key.update(p.name.encode() + hashlib.sha256(p.read_bytes()).digest())
        key, stamp = key.hexdigest(), self.out / "draft.key"
        if stamp.exists() and stamp.read_text() == key:
            d = Draft.load(self.out)
            self.check_draft(d)
            return d
        program = self.folder / self.spec["program"]
        spec = importlib.util.spec_from_file_location(f"program_{self.name}", program)
        module = importlib.util.module_from_spec(spec)
        sys.path.insert(0, str(program.parent))
        spec.loader.exec_module(module)
        print(f"{self.name}: running {program.name}", flush=True)
        videos = {k: read_video(p) for k, p in self.clips.items()} | ({"after": self.before()} if self.spec.get("reads_after") else {})
        d = module.program(dict(self.spec["config"], **videos), self.folder)
        sys.path.remove(str(program.parent))
        d.save(self.out)  # before the check: a wrong region name is no reason to render again
        stamp.write_text(key)
        self.check_draft(d)
        return d

    def job(self, d):
        n, job = self.spec["overlap"], dict(self.sample, name=self.name + self.tag, prompt=self.spec["prompt"])
        for k in ("first", "last"):
            if self.spec.get(k):
                job[k] = read_image(self.folder / self.spec[k])[..., :3]
        if "pictures" in self.spec:
            job["pictures"] = [picture(self.folder / p) for p in self.spec["pictures"]]
        if len(d.frames):
            release = release_map(d.labels, d.names, self.spec["regions"], self.spec.get("change"))
            job |= dict(draft=d.frames, release=release, start=float(release.max()))
        if self.after:
            before = self.before()
            job["first"] = before[-max(n, 1)]
            if n > 1:  # the finished frames are given as they are, so the model sees how everything moves
                if not len(d.frames):
                    rest = np.repeat(before[-1:], self.sample["frames"], 0)
                    job |= dict(draft=rest, release=np.ones_like(pool(rest[..., 0])))
                job["draft"] = np.concatenate([before[-n:], job["draft"][n:]])
                job["release"][: tokens_in(n)] = 0
        return job

    def polish(self, clip):
        """Small repairs of light and joints; the picture itself is not touched."""
        if self.spec.get("keep_light"):
            clip = keep_light(clip)
        if self.after and self.spec["overlap"] > 1:
            clip = continue_from(clip, self.before()[-self.spec["overlap"] :])
        elif self.after:
            clip = match_light(clip, self.before()[-1])
        if self.base and self.spec.get("change"):  # before the change, the clip that is edited stays as it is
            old, at = read_video(self.base.clip), self.spec["change"]["frame"]
            w = smoothstep((np.arange(len(clip)) - at) / 12)[:, None, None, None].astype(np.float32)
            clip = (old * (1 - w) + clip * w + 0.5).astype(np.uint8)
        return clip

    def finish(self, clip, d):
        report, picture = check(clip, d, self.spec.get("check", []), continued=self.spec["overlap"] > 1)
        self.file("check", ".json").write_text(json.dumps(report, indent=1))
        write_image(self.file("check", ".jpg"), picture)
        print(f"{self.name}{self.tag}: {json.dumps(report)}\n  look at {self.file('check', '.jpg')}", flush=True)

    def draw(self, clip, d):
        if self.spec.get("overlay"):
            write_video(self.file("overlay", ".mp4"), overlay(clip, d, self.spec["overlay"]))


def picture(path):
    """A picture for the text encoder; of a video its last frame."""
    return read_video(path)[-1] if path.suffix in VIDEOS else read_image(path)[..., :3]


def need_gpu(instead):
    """Stop before the weights are downloaded when this machine cannot use them."""
    import torch

    if not torch.cuda.is_available():
        raise SystemExit(f"This step needs an NVIDIA GPU with 80 GB, and PyTorch finds none here. Nothing was downloaded.\n{instead}")
    card = torch.cuda.get_device_properties(0)
    if card.total_memory < TEXT_ENCODER * 2**30:
        raise SystemExit(
            f"This step needs an NVIDIA GPU with 80 GB. {card.name} has {card.total_memory / 2**30:.0f} GiB, and the text encoder "
            f"alone takes {TEXT_ENCODER}. Nothing was downloaded.\n{instead}"
        )


def run(scenes):
    """Generate all scenes; those that start from another clip wait until it is there."""
    need_gpu("The draft can be made and checked without one: python -m h3control draft " + " ".join(dict.fromkeys(s.source for s in scenes)))
    todo, coming = list(scenes), {s.clip for s in scenes}
    for s in todo:
        s.check_settings()
        s.require([n for n in [*s.needs.values(), *([s.after] if s.after else [])] if n.clip not in coming])
        if not coming & set(s.reads()):
            s.draft()
    from .model import H3

    model = H3()
    while todo:
        coming = {s.clip for s in todo}
        ready = [s for s in todo if not coming & set(s.waits_for())]
        drafts = [s.draft() for s in ready]
        for s, d, clip in zip(ready, drafts, model.generate([s.job(d) for s, d in zip(ready, drafts)])):
            clip = s.polish(clip)
            write_video(s.clip, clip)
            s.finish(clip, d)
            s.draw(clip, d)
            if s.spec["overlap"]:
                write_video(s.file("film", ".mp4"), s.whole("clip"))
                write_video(s.file("film_overlay", ".mp4"), s.whole("overlay"))
        todo = [s for s in todo if s not in ready]


def still(prompt, seeds, pictures, out):
    need_gpu("Without one, take a photo or a picture from another tool as the first frame, see SKILL.md.")
    from .model import H3

    base = dict(prompt=prompt, frames=22, height=768, width=1344, steps=28, pictures=[picture(Path(p)) for p in pictures])
    for s, clip in zip(seeds, H3().generate([dict(base, name=f"seed {s}", seed=s) for s in seeds])):
        write_image(out / f"{s}.png", clip[14])
        print(out / f"{s}.png")


def fill(scene, places, seeds):
    """The film up to this scene with new frames in it; `places` count in the film as it is now."""
    scene.require([scene])
    path = scene.file("film" if scene.spec["overlap"] else "clip", ".mp4")
    film = read_video(path)
    if not places:
        print(f"{path}: {len(film)} frames, steps much larger than those around them:")
        print("\n".join(f"  --at {k}   {r:.1f} times" for k, r in skipped(film)) or "  none")
        return
    base = {k: v for k, v in scene.job(scene.draft()).items() if k in ("prompt", "pictures", "height", "width")}
    jobs = [dict(base, name=f"frame before {k}, seed {s}", seed=s, steps=30, **window(film, k)[0]) for s in seeds for k in places]
    need_gpu("")
    from .model import H3

    clips = H3().generate(jobs)
    for s in seeds:
        new = [fit(next(clips)[window(film, k)[1]], film[k - 1], film[k]) for k in places]
        out = path.with_name(f"{path.stem}_filled_s{s}.mp4")
        write_video(out, np.insert(film, places, new, 0))
        print(f"look at {out}, new frames {[k + sum(p < k for p in places) for k in places]}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["draft", "run", "check", "overlay", "still", "fill"])
    ap.add_argument("scene", nargs="+", help="scene files, or the description for `still`")
    ap.add_argument("--seeds", type=int, nargs="+", help="try these seeds instead of the one in the scene")
    ap.add_argument("--at", type=int, nargs="+", default=[], help="for `fill`: paint a new frame before each of these")
    ap.add_argument("--pictures", nargs="+", default=[], help="for `still`: Picture 1, Picture 2, ... of the description")
    ap.add_argument("--out", default="out")
    a = ap.parse_args()
    if a.step == "still":
        return still(a.scene[0], a.seeds or [0, 1, 2, 3], a.pictures, Path(a.out) / "still")
    if a.step == "fill":
        return fill(load_scenes(a.scene[0], a.out)[-1], a.at, a.seeds or [0])
    scenes = [s for p in a.scene for seed in (a.seeds or [None]) for s in load_scenes(p, a.out, seed)]
    if a.step == "run":
        return run(scenes)
    for s in scenes:
        if a.step != "draft":
            s.require([s])
        d = s.draft()
        if a.step == "draft" and not len(d.frames):
            print(f"{s.name}: has no draft; the model gets text, stills and the frames before it", flush=True)
        elif a.step == "draft":
            write_image(s.out / "draft.jpg", sheet(d.frames, d))
            print(f"{s.name}: look at {s.out}/draft.jpg and draft.mp4", flush=True)
        if a.step == "check":
            s.finish(read_video(s.clip), d)
        if a.step == "overlay":
            s.draw(read_video(s.clip), d)


if __name__ == "__main__":
    main()
