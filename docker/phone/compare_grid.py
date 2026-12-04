"""2x2 comparison video of one streaming run (user, 2026-12-03): original | interp60 / interp90 | up2x.

All four are played on the head clock at 90 fps: each cell shows the newest frame whose head time
has passed, so the cells stay in step and differ only in smoothness and detail (latency is not
shown). Every cell is drawn at the up2x size; the other three are enlarged with bicubic scaling,
as a display would. Inputs (as the postproc container sees them): the run's lossless.mkv with its
comparable.json head times, and each variant's every_frame/lossless.mkv + lossless.json.

    apptainer/run.sh postproc python - /phone/runs/<config>/<run>/<model> /pp/<config>/<run>/<model> \
        /pp/compare/<name>.mp4 < docker/phone/compare_grid.py
"""
import json
import os
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

run, pp, out = sys.argv[1:4]
FPS = 90


def probe(v):
    o = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height",
                        "-of", "csv=p=0", v], capture_output=True, text=True, check=True).stdout
    return tuple(map(int, o.strip().split(",")[:2]))


class Stream:
    """Frames of one video, read forward; at(t) = the newest frame with head time <= t."""
    def __init__(self, video, heads, label, size):
        self.w, self.h = probe(video)
        self.heads, self.label, self.size = heads, label, size
        self.dec = subprocess.Popen(["ffmpeg", "-v", "quiet", "-i", video, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                                    stdout=subprocess.PIPE)
        self.i, self.cell = -1, None

    def at(self, t):
        n, changed = self.w * self.h * 3, False
        while self.i + 1 < len(self.heads) and self.heads[self.i + 1] <= t + 1e-9:
            buf = self.dec.stdout.read(n)
            if len(buf) < n:
                break
            self.i, changed, raw = self.i + 1, True, buf
        if changed:
            im = Image.frombuffer("RGB", (self.w, self.h), raw)
            if im.size != self.size:
                im = im.resize(self.size, Image.BICUBIC)
            d = ImageDraw.Draw(im)
            font = ImageFont.load_default(size=max(18, self.size[1] // 28))
            box = d.textbbox((0, 0), self.label, font=font)
            d.rectangle((0, 0, box[2] + 16, box[3] + 12), fill=(0, 0, 0))
            d.text((8, 6), self.label, fill=(255, 255, 255), font=font)
            self.cell = np.asarray(im)
        return self.cell


comp = json.load(open(os.path.join(run, "comparable.json")))
model, cfg = comp["model"], comp["config"]
ev = {v: json.load(open(os.path.join(pp, v, "every_frame", "lossless.json"))) for v in ("interp60", "interp90", "up2x")}
W2, H2 = probe(os.path.join(pp, "up2x", "every_frame", "lossless.mkv"))
nat = comp["native_fps"]
streams = [
    Stream(os.path.join(run, "lossless.mkv"), [f["head_t"] for f in comp["per_frame"]],
           f"original ({comp['effective_fps']:.1f} fps, bicubic to {W2}x{H2})", (W2, H2)),
    Stream(os.path.join(pp, "interp60", "every_frame", "lossless.mkv"), [f["t"] for f in ev["interp60"]["frames"]],
           "RIFE interp to 60 fps (bicubic)", (W2, H2)),
    Stream(os.path.join(pp, "interp90", "every_frame", "lossless.mkv"), [f["t"] for f in ev["interp90"]["frames"]],
           "RIFE interp to 90 fps (bicubic)", (W2, H2)),
    Stream(os.path.join(pp, "up2x", "every_frame", "lossless.mkv"), [f["t"] for f in ev["up2x"]["frames"]],
           f"Real-ESRGAN x2 ({W2}x{H2}, {nat:g} fps cap)", (W2, H2)),
]
t0 = max(s.heads[0] for s in streams)
t1 = min(s.heads[-1] for s in streams)
os.makedirs(os.path.dirname(out), exist_ok=True)
enc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{2 * W2}x{2 * H2}",
                        "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
                        "-pix_fmt", "yuv420p", "-movflags", "+faststart", out], stdin=subprocess.PIPE)
grid = np.zeros((2 * H2, 2 * W2, 3), np.uint8)
k = 0
while t0 + k / FPS <= t1 + 1e-9:
    t = t0 + k / FPS
    for j, s in enumerate(streams):
        c = s.at(t)
        grid[(j // 2) * H2:(j // 2 + 1) * H2, (j % 2) * W2:(j % 2 + 1) * W2] = c
    enc.stdin.write(grid.tobytes())
    k += 1
enc.stdin.close()
assert enc.wait() == 0, "ffmpeg failed"
for s in streams:
    s.dec.kill()
print(f"{out}: {k} frames at {FPS} fps ({k / FPS:.1f} s of head time {t0:.2f}-{t1:.2f} s), {2 * W2}x{2 * H2}, {model} {cfg}")
