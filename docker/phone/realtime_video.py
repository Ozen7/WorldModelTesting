"""Replay a head-driven run in real time, side by side with the head motion.

Every model's head-motion run writes its generated frames (in generation order) and a
`stream.json` that says when each frame would be on screen. This script plays the frames
back on the head trace's own clock: at display time t it shows the newest frame that was
ready by t, so slow models visibly lag, stutter or wait. The left panel shows the head
(yaw tape, pitch bar, top-down position trail) at the same moment.

stream.json (paths are relative to its own folder unless absolute):
  model           display name, e.g. "Matrix-Game 2.0"
  label           one line of conditions, e.g. "A100 40 GB, 352x640, 12 frames per 0.90 s step"
  motion          the motion.json that drove the run (headset_to_actions.py: fps, t, yaw_deg,
                  pitch_deg, pos_m)
  video           the generated frames, in generation order (any fps; every frame is used once)
  frame_ready_s   per generated frame: when it is ready to show, in seconds on the head trace's
                  clock (t = 0 at the window start). Excludes one-time startup (model load,
                  compile); include the per-step latency and any input lag.
  frame_head_t_s  optional, per generated frame: the head time whose pose produced it (drawn as
                  the lag behind the head)
  pregenerated_s  optional: for methods that generate offline and are then viewed in real time
                  (a panorama, a video, a 3D scene): seconds of generation before t = 0, shown
                  as a caption. Their frame_ready_s is then simply the display time.
  startup_s       optional: one-time startup, shown as a caption
  notes           optional: one short caption line

Writes <stream folder>/realtime.mp4 (30 fps, H.264) and prints a summary.

    apptainer/run.sh worldmirror python - --stream /phone/<run>/stream.json \
        < docker/phone/realtime_video.py
"""
import argparse
import json
import math
import os
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont

p = argparse.ArgumentParser()
p.add_argument("--stream", required=True, help="stream.json of a head-driven run")
p.add_argument("--out", help="output video (default: realtime.mp4 next to stream.json)")
p.add_argument("--height", type=int, default=480, help="output height in pixels")
p.add_argument("--fps", type=int, default=30)
p.add_argument("--tail", type=float, default=1.0, help="seconds to keep playing after the last frame is ready")
args = p.parse_args()

root = os.path.dirname(os.path.abspath(args.stream))
path = lambda s: s if os.path.isabs(s) else os.path.join(root, s)  # noqa: E731
st = json.load(open(args.stream))
mo = json.load(open(path(st["motion"])))
mt = np.asarray(mo["t"], float)
yaw = np.asarray(mo["yaw_deg"], float)
pitch = np.asarray(mo["pitch_deg"], float)
pos = np.asarray(mo["pos_m"], float)                      # [right, up, forward] in metres
ready = np.asarray(st["frame_ready_s"], float)
head_t = np.asarray(st["frame_head_t_s"], float) if st.get("frame_head_t_s") else None
assert np.all(np.diff(ready) >= -1e-9), "frame_ready_s must not decrease"


def probe(video):
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "stream=width,height", "-of", "csv=p=0", video],
                         capture_output=True, text=True, check=True).stdout
    w, h = map(int, out.strip().split(",")[:2])
    return w, h


video = path(st["video"])
gw, gh = probe(video)
H = args.height - args.height % 2
GW = int(round(gw * H / gh)) // 2 * 2                      # generated frame, scaled to height H
LW = 400                                                   # head panel width
W = LW + GW
raw = subprocess.run(["ffmpeg", "-v", "error", "-i", video, "-vf", f"scale={GW}:{H}:flags=area",
                      "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
gen = np.frombuffer(raw, np.uint8).reshape(-1, H, GW, 3)
assert len(gen) == len(ready), f"{len(gen)} frames in {video}, {len(ready)} in frame_ready_s"


def font(size):
    for f in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
              "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"):
        if os.path.exists(f):
            return ImageFont.truetype(f, size)
    try:
        return ImageFont.load_default(size=size)
    except TypeError:                                      # Pillow < 10.1
        return ImageFont.load_default()


F_BIG, F, F_SMALL = font(20), font(15), font(12)
BG, FG, DIM, ACC, WARN = (18, 18, 22), (235, 235, 235), (120, 120, 130), (90, 170, 255), (255, 170, 60)
T_END = max(mt[-1], ready[-1]) + args.tail
N = int(math.ceil(T_END * args.fps))


def head_panel(t):
    img = Image.new("RGB", (LW, H), BG)
    d = ImageDraw.Draw(img)
    y_now, p_now = np.interp(t, mt, yaw), np.interp(t, mt, pitch)
    d.text((14, 10), "Head (Who Is Alyx, p43)", font=F_BIG, fill=FG)
    d.text((14, 38), f"t = {min(t, mt[-1]):5.2f} s    yaw {y_now:+6.1f}°    pitch {p_now:+5.1f}°",
           font=F, fill=FG)
    # yaw tape: 120 degrees across, centred on the current yaw
    tx0, tx1, ty = 14, LW - 14, 90
    d.rectangle([tx0, ty - 18, tx1, ty + 18], outline=DIM)
    for a in range(int(y_now - 60) // 10 * 10, int(y_now + 61), 10):
        x = tx0 + (a - (y_now - 60)) / 120 * (tx1 - tx0)
        if tx0 <= x <= tx1:
            big = a % 30 == 0
            d.line([x, ty + 18, x, ty + (4 if big else 10)], fill=FG if big else DIM)
            if big:
                d.text((x - 10, ty - 17), f"{a:+d}" if a else "0", font=F_SMALL, fill=FG)
    d.polygon([((tx0 + tx1) / 2 - 6, ty + 26), ((tx0 + tx1) / 2 + 6, ty + 26), ((tx0 + tx1) / 2, ty + 18)], fill=ACC)
    d.text((tx0, ty + 28), "yaw (+ right)", font=F_SMALL, fill=DIM)
    # pitch bar: -45..+45
    px, py0, py1 = LW - 40, 140, H - 30
    d.rectangle([px - 8, py0, px + 8, py1], outline=DIM)
    for a in (-45, -30, -15, 0, 15, 30, 45):
        y = py0 + (45 - a) / 90 * (py1 - py0)
        d.line([px - 14, y, px - 8, y], fill=DIM)
        d.text((px - 44, y - 7), f"{a:+d}" if a else "0", font=F_SMALL, fill=DIM)
    yp = py0 + (45 - float(np.clip(p_now, -45, 45))) / 90 * (py1 - py0)
    d.rectangle([px - 8, yp - 3, px + 8, yp + 3], fill=ACC)
    d.text((px - 30, py1 + 6), "pitch", font=F_SMALL, fill=DIM)
    # top-down trail of the head position (right, forward), auto-scaled, with the heading
    cx0, cy0, cx1, cy1 = 14, 140, LW - 80, H - 30
    d.rectangle([cx0, cy0, cx1, cy1], outline=DIM)
    xz = pos[:, [0, 2]]
    span = max(0.25, float(np.abs(xz).max()) * 1.2)
    sc = min(cx1 - cx0, cy1 - cy0) / 2 / span
    cx, cy = (cx0 + cx1) / 2, (cy0 + cy1) / 2
    to = lambda q: (cx + q[0] * sc, cy - q[1] * sc)  # noqa: E731
    k = int(np.searchsorted(mt, t, side="right"))
    if k > 1:
        d.line([to(q) for q in xz[:k]], fill=ACC, width=2)
    here = to([np.interp(t, mt, xz[:, 0]), np.interp(t, mt, xz[:, 1])])
    a = math.radians(y_now)
    d.line([here, (here[0] + 30 * math.sin(a), here[1] - 30 * math.cos(a))], fill=WARN, width=3)
    d.ellipse([here[0] - 4, here[1] - 4, here[0] + 4, here[1] + 4], fill=FG)
    d.text((cx0 + 4, cy0 + 4), f"position, top-down (±{span:.2f} m)", font=F_SMALL, fill=DIM)
    return img


def model_panel(t, i):
    if i < 0:
        img = Image.new("RGB", (GW, H), (8, 8, 10))
        d = ImageDraw.Draw(img)
        d.text((20, H / 2 - 10), f"waiting for the first frame ({ready[0]:.2f} s)", font=F_BIG, fill=WARN)
    else:
        img = Image.fromarray(gen[i])
        d = ImageDraw.Draw(img)
    lines = [f"{st.get('model', '')}  ·  {st.get('label', '')}"]
    if i >= 0:
        s = f"frame {i + 1}/{len(ready)}"
        if head_t is not None:
            s += f"  ·  shows head at {head_t[i]:.2f} s  ·  {1000 * (t - head_t[i]):.0f} ms behind"
        lines.append(s)
    cap = []
    if st.get("pregenerated_s") is not None:
        cap.append(f"generated beforehand in {st['pregenerated_s']:.0f} s, then viewed live")
    if st.get("startup_s") is not None:
        cap.append(f"one-time startup {st['startup_s']:.0f} s (not shown)")
    if st.get("notes"):
        cap.append(st["notes"])
    box_h = 8 + 20 * len(lines)
    d.rectangle([0, 0, GW, box_h], fill=(0, 0, 0))
    for j, s in enumerate(lines):
        d.text((10, 4 + 20 * j), s, font=F if j == 0 else F_SMALL, fill=FG if j == 0 else DIM)
    if cap:
        d.rectangle([0, H - 6 - 18 * len(cap), GW, H], fill=(0, 0, 0))
        for j, s in enumerate(cap):
            d.text((10, H - 2 - 18 * (len(cap) - j)), s, font=F_SMALL, fill=DIM)
    return img


out = args.out or os.path.join(root, "realtime.mp4")
enc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                        "-r", str(args.fps), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
                        "-movflags", "+faststart", out], stdin=subprocess.PIPE)
shown, lag = [], []
for n in range(N):
    t = n / args.fps
    i = int(np.searchsorted(ready, t + 1e-9, side="right")) - 1
    frame = Image.new("RGB", (W, H))
    frame.paste(head_panel(t), (0, 0))
    frame.paste(model_panel(t, i), (LW, 0))
    enc.stdin.write(frame.tobytes())
    shown.append(i)
    if i >= 0 and head_t is not None and t <= mt[-1]:
        lag.append(t - head_t[i])
enc.stdin.close()
assert enc.wait() == 0, "ffmpeg failed"
shown = np.asarray(shown)
summary = {"out": out, "display_s": round(T_END, 2), "generated_frames": len(ready),
           "first_frame_s": round(float(ready[0]), 3),
           "distinct_frames_shown": int(len(set(shown[shown >= 0].tolist()))),
           "effective_fps_while_streaming": round(len(ready) / max(1e-9, ready[-1] - ready[0]), 2) if len(ready) > 1 else None}
if lag:
    summary["lag_behind_head_s"] = {"median": round(float(np.median(lag)), 3), "max": round(float(np.max(lag)), 3)}
print(json.dumps(summary))
