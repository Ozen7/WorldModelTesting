"""Write what is on screen every 0.1 s (10 Hz) of a run as a lossless video, for stability/warp_error.py.

Reads <run>/comparable.json (docker/phone/comparable.py: "display_10hz", the index of the frame on
screen at each 0.1 s step under the common display rule; a held frame repeats) and <run>/lossless.mkv
(the run's frames in order), and writes <run>/display10hz/lossless.mkv (FFV1, RGB: the exact pixels)
with lossless.json (t = seconds since the first frame was shown). Needs ffmpeg and numpy (any of the
images has both), paths as the container sees them:

    apptainer/run.sh worldmirror python - /phone/runs/<config>/<run>/<model> < docker/phone/display_10hz.py
"""
import json
import os
import subprocess
import sys

import numpy as np

run = sys.argv[1]
sel = json.load(open(os.path.join(run, "comparable.json")))["display_10hz"]
src = os.path.join(run, "lossless.mkv")
w, h = map(int, subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                                "stream=width,height", "-of", "csv=p=0", src],
                               capture_output=True, text=True, check=True).stdout.strip().split(",")[:2])
out = os.path.join(run, "display10hz")
os.makedirs(out, exist_ok=True)
dec = subprocess.Popen(["ffmpeg", "-v", "quiet", "-i", src, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                       stdout=subprocess.PIPE)          # stopped early once the last needed frame is read
enc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
                        "-r", "10", "-i", "-", "-c:v", "ffv1", "-level", "3", "-g", "1", "-pix_fmt", "bgr0",
                        os.path.join(out, "lossless.mkv")], stdin=subprocess.PIPE)
n, i, frame, written = w * h * 3, -1, None, 0
for s in sel:                                  # indices never decrease (display order)
    while i < s["index"]:
        buf = dec.stdout.read(n)
        if len(buf) < n:
            sys.exit(f"{src}: ran out of frames at {i + 1}, needed {s['index']}")
        frame, i = buf, i + 1
    enc.stdin.write(frame)
    written += 1
enc.stdin.close()
dec.stdout.close()
dec.wait()
assert enc.wait() == 0, "ffmpeg failed"
json.dump({"video": "lossless.mkv", "size": [w, h], "native_size": [w, h], "fps": 10,
           "notes": "the frame on screen every 0.1 s under the common display rule (docker/phone/comparable.py); "
                    "t = seconds since the first frame was shown; source = index in ../lossless.mkv",
           "frames": [{"t": s["t"], "source": s["index"]} for s in sel]},
          open(os.path.join(out, "lossless.json"), "w"), indent=1)
print(f"{out}/lossless.mkv: {written} frames ({len(set(x['index'] for x in sel))} distinct) from {src}")
