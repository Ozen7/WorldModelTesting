"""Check the camera sign conventions from a `session.py --script signs` run.

The script turns the camera right by 20 deg during t = 1..2 s and up by 10 deg during 3..4 s.
A right turn must move the picture's content left; looking up must move it down. This measures
the image shift between the frames just before and after each ramp (phase correlation) and
compares it with the camera pose the game reports.

    apptainer/matrix-game-4/run.sh python /scripts/check_signs.py /outputs/<run>
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

run = Path(sys.argv[1])
fr = json.loads((run / "frames.json").read_text())["frames"]
video = run / ("generated.mp4" if (run / "generated.mp4").exists() else "lowpoly.mp4")
info = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height",
                       "-of", "csv=p=0", str(video)], capture_output=True, text=True, check=True).stdout
w, h = map(int, info.strip().split(",")[:2])
raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(video), "-f", "rawvideo", "-pix_fmt", "gray", "-"],
                     capture_output=True, check=True).stdout
img = np.frombuffer(raw, np.uint8).reshape(-1, h, w).astype(np.float32)


def at(t):
    return min(range(len(fr)), key=lambda i: abs(fr[i]["capture_s"] - t))


def shift(a, b):
    """(dx, dy) in pixels that moves image a onto image b (+x right, +y down)."""
    h, w = a.shape
    win = np.outer(np.hanning(h), np.hanning(w))
    A, B = np.fft.fft2((a - a.mean()) * win), np.fft.fft2((b - b.mean()) * win)
    r = np.fft.ifft2(B * np.conj(A) / (np.abs(B * np.conj(A)) + 1e-6)).real
    y, x = np.unravel_index(np.argmax(r), r.shape)
    return (x - w if x > w // 2 else x), (y - h if y > h // 2 else y)


# One comparison across the whole ramp locks onto the wrong peak on generated frames (the
# third-person character stays put while the re-rendered world turns; seen on 2026-11-16:
# +74, -72 px for a pure right turn). Adding up frame-to-frame shifts of the top half (sky and
# buildings, above the character) is robust; it is what the verdicts use.
top = h // 2
out = {}
for name, (ta, tb) in {"yaw_right_20": (0.95, 2.3), "pitch_up_10": (2.95, 4.3)}.items():
    i, j = at(ta), at(tb)
    dx, dy = shift(img[i], img[j])
    steps = [shift(img[k][:top], img[k + 1][:top]) for k in range(i, j)]
    out[name] = dict(frames=[i, j], camera_yaw_deg=[round(fr[i]["yaw"], 2), round(fr[j]["yaw"], 2)],
                     camera_pitch_deg=[round(fr[i]["pitch"], 2), round(fr[j]["pitch"], 2)],
                     image_shift_px=[int(sum(d[0] for d in steps)), int(sum(d[1] for d in steps))],
                     image_shift_px_one_step_full_frame=[int(dx), int(dy)])
out["right_turn_moves_content_left"] = out["yaw_right_20"]["image_shift_px"][0] < 0
out["look_up_moves_content_down"] = out["pitch_up_10"]["image_shift_px"][1] > 0
out["camera_yaw_increases_on_right_turn"] = out["yaw_right_20"]["camera_yaw_deg"][1] > out["yaw_right_20"]["camera_yaw_deg"][0]
out["video"] = video.name
print(json.dumps(out, indent=1))
(run / "signs.json").write_text(json.dumps(out, indent=1))
