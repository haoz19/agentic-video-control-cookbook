"""Run a scene script inside Blender and read back the frames it renders."""
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

from .video import read_image

OLDEST, NEWEST = (4, 2), (4, 5)  # both ends tested; 5.0 removed calls that the scene scripts use


def find_blender():
    """The Blender program: $BLENDER, or `blender` on the PATH. Stops when there is none or its version does not fit."""
    want = "This draft needs Blender {}.{} to {}.{}".format(*OLDEST, *NEWEST)
    blender = os.environ.get("BLENDER") or shutil.which("blender")
    if not blender or not shutil.which(blender):
        raise SystemExit(f"{want}: put `blender` on the PATH or set BLENDER=/path/to/blender. Found: {blender or 'none'}")
    said = subprocess.run([blender, "--version"], capture_output=True, text=True).stdout
    found = re.search(r"Blender (\d+)\.(\d+)", said)
    if not found or not OLDEST <= tuple(map(int, found.groups())) <= NEWEST:
        raise SystemExit(f"{want}, but {blender} is {found[0] if found else 'of an unknown version'}. Set BLENDER=/path/to/blender to use another one.")
    return blender


def render(script, plan, folder, names):
    """Give `plan` to the scene script, show progress, and return the pictures `names` that it writes to `folder`."""
    blender, folder = find_blender(), Path(folder)
    (folder / "plan.json").write_text(json.dumps(plan))
    cmd = [blender, "-b", "--factory-startup", "--python-exit-code", "1", "-P", str(script), "--", str(folder / "plan.json")]
    done, log = 0, []
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as p:
        for line in p.stdout:
            log = [*log[-60:], line]
            if line.startswith("Saved:") and ".png" in line:
                done += 1
                if done in (1, len(names)) or done % 10 == 0:
                    print(f"  Blender: frame {done} of {len(names)}", flush=True)
    if p.returncode:
        raise SystemExit("Blender failed:\n" + "".join(log))
    return [read_image(folder / n) for n in names]
