"""python -m h3control {draft,run,check,overlay} scene.json [scene.json ...]
python -m h3control still "description of a first frame" [--seeds 0 1 2 3]

draft    run the control program only (CPU): draft.mp4 and a sheet to look at
run      draft, generate with MiniMax-H3, check, overlay
check    compare existing clips with their drafts again
overlay  draw the input on existing clips again
still    let MiniMax-H3 paint candidates for a first frame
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

from .check import check, keep_light, match_light, sheet
from .draft import Draft, smoothstep
from .overlay import overlay
from .regions import release_map
from .video import read_image, read_video, write_image, write_video


def load_scenes(arg, out, seed=None):
    """One scene per file, or one per entry of "segments". Segments share everything they do not set themselves."""
    path, _, only = str(arg).partition(".json:")
    path = Path(path if path.endswith(".json") else path + ".json").resolve()
    spec = json.loads(path.read_text())
    segments, scenes = spec.pop("segments", [{}]), []
    for seg in segments:
        s = dict(spec, config=dict(spec["config"], **seg.get("config", {})), sample=dict(spec["sample"]))
        s["sample"]["seed"] = seed if seed is not None else seg.get("seed", s["sample"].get("seed", 0))
        s["after"] = seg.get("after")
        for k in ("text", "act", "keep"):
            s["prompt"] = s["prompt"].replace(f"{{{k}}}", seg.get(k, "")).strip()
        if seg.get("text"):
            s["overlay"] = dict(s.get("overlay", {}), text=seg["text"])
        name = "_".join(filter(None, [path.parent.name, path.stem, seg.get("name")]))
        scenes.append(Scene(name, path.parent, s, Path(out)))
        if s["after"] == "previous":
            scenes[-1].after = load_scenes(f"{path}:{segments[len(scenes) - 2]['name']}", out)[0] if seed is not None else scenes[-2]
    return [s for s in scenes if not only or s.name.endswith("_" + only)]


class Scene:
    def __init__(self, name, folder, spec, out):
        self.name, self.folder, self.spec, self.sample = name, folder, spec, spec["sample"]
        self.out, self.after, self.tag = out / name, None, f"_s{self.sample['seed']}"
        self.base = load_scenes(folder / spec["base"], out)[0] if spec.get("base") else None

    def file(self, kind, ext):
        return self.out / f"{kind}{self.tag}{ext}"

    @property
    def clip(self):
        return self.file("clip", ".mp4")

    def waits_for(self):
        """Clips of other scenes that this one starts from: the clip it edits, or the one it continues."""
        return [s.clip for s in (self.base, self.after) if s]

    def draft(self):
        """Run the control program, or reuse its result when neither the program nor its input changed."""
        program = self.folder / self.spec["program"]
        code = b"".join(p.read_bytes() for p in sorted(program.parent.glob("*.py")))
        config = json.dumps(self.spec["config"], sort_keys=True).encode()
        key = hashlib.sha256(code + config + (self.base.clip.read_bytes() if self.base else b"")).hexdigest()
        stamp = self.out / "draft.key"
        if stamp.exists() and stamp.read_text() == key:
            return Draft.load(self.out)
        spec = importlib.util.spec_from_file_location(f"program_{self.name}", program)
        module = importlib.util.module_from_spec(spec)
        sys.path.insert(0, str(program.parent))
        spec.loader.exec_module(module)
        print(f"{self.name}: running {program.name}", flush=True)
        d = module.program(dict(self.spec["config"], **({"base": read_video(self.base.clip)} if self.base else {})), self.folder)
        sys.path.remove(str(program.parent))
        want = tuple(self.sample[k] for k in ("frames", "height", "width"))
        if d.frames.shape[:3] != want or d.labels.shape != want:
            raise SystemExit(f"{self.name}: the draft is {d.frames.shape[:3]}, sample asks for {want}")
        d.save(self.out)
        stamp.write_text(key)
        return d

    def job(self, d):
        release = release_map(d.labels, d.names, self.spec["regions"], self.spec.get("change"))
        job = dict(self.sample, name=self.name + self.tag, prompt=self.spec["prompt"], draft=d.frames, release=release)
        job["start"] = float(release.max())
        for k in ("first", "last"):
            if self.spec.get(k):
                job[k] = read_image(self.folder / self.spec[k])[..., :3]
        if self.after:
            job["first"] = read_video(self.after.clip)[-1]
        return job

    def polish(self, clip):
        """Small repairs of light and joints; the picture itself is not touched."""
        if self.spec.get("keep_light"):
            clip = keep_light(clip)
        if self.after:
            clip = match_light(clip, read_video(self.after.clip)[-1])
        if self.base and self.spec.get("change"):  # before the change, the clip that is edited stays as it is
            old, at = read_video(self.base.clip), self.spec["change"]["frame"]
            w = smoothstep((np.arange(len(clip)) - at) / 12)[:, None, None, None].astype(np.float32)
            clip = (old * (1 - w) + clip * w + 0.5).astype(np.uint8)
        return clip

    def finish(self, clip, d):
        report, picture = check(clip, d, self.spec.get("check", []))
        self.file("check", ".json").write_text(json.dumps(report, indent=1))
        write_image(self.file("check", ".jpg"), picture)
        print(f"{self.name}{self.tag}: {json.dumps(report)}\n  look at {self.file('check', '.jpg')}", flush=True)

    def draw(self, clip, d):
        if self.spec.get("overlay"):
            write_video(self.file("overlay", ".mp4"), overlay(clip, d, self.spec["overlay"]))


def run(scenes):
    """Generate all scenes; those that start from another clip wait until it is there."""
    from .model import H3

    model, todo = H3(), list(scenes)
    for s in todo:
        if not s.base:
            s.draft()
    while todo:
        coming = {s.clip for s in todo}
        ready = [s for s in todo if not coming & set(s.waits_for())]
        for s in ready:
            missing = [str(c) for c in s.waits_for() if not c.exists()]
            if missing:
                raise SystemExit(f"{s.name} starts from {missing[0]}: run that scene first")
        drafts = [s.draft() for s in ready]
        for s, d, clip in zip(ready, drafts, model.generate([s.job(d) for s, d in zip(ready, drafts)])):
            clip = s.polish(clip)
            write_video(s.clip, clip)
            s.finish(clip, d)
            s.draw(clip, d)
        todo = [s for s in todo if s not in ready]


def still(prompt, seeds, out):
    from .model import H3

    base = dict(prompt=prompt, frames=22, height=768, width=1344, steps=28)
    for s, clip in zip(seeds, H3().generate([dict(base, name=f"seed {s}", seed=s) for s in seeds])):
        write_image(out / f"{s}.png", clip[14])
        print(out / f"{s}.png")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["draft", "run", "check", "overlay", "still"])
    ap.add_argument("scene", nargs="+", help="scene files, or the description for `still`")
    ap.add_argument("--seeds", type=int, nargs="+", help="try these seeds instead of the one in the scene")
    ap.add_argument("--out", default="out")
    a = ap.parse_args()
    if a.step == "still":
        return still(a.scene[0], a.seeds or [0, 1, 2, 3], Path(a.out) / "still")
    scenes = [s for p in a.scene for seed in (a.seeds or [None]) for s in load_scenes(p, a.out, seed)]
    if a.step == "run":
        return run(scenes)
    for s in scenes:
        d = s.draft()
        if a.step == "draft":
            write_image(s.out / "draft.jpg", sheet(d.frames, d))
            print(f"{s.name}: look at {s.out}/draft.jpg and draft.mp4", flush=True)
        if a.step == "check":
            s.finish(read_video(s.clip), d)
        if a.step == "overlay":
            s.draw(read_video(s.clip), d)


if __name__ == "__main__":
    main()
