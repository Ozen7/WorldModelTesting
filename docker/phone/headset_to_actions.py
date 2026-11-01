"""Turn a VR headset's recorded head rotation into a motion trace and Matrix-Game 2.0 actions.

Reads one Who Is Alyx recording (vr-controllers.csv: OpenVR tracking of an HTC Vive Pro at
~96 Hz; headset orientation as quaternion hmd_rot_w/x/y/z; world X right, Y up; the headset
looks down its local -Z) and takes one window of it. Only head rotation is used; position
is ignored.

Writes to --out (default /phone/<name>):
  motion.json               yaw and pitch at 30 Hz from the window start (yaw + = turned
                            right, pitch + = looked up), for worldmirror_look_around.py
  matrix-game/actions.json  one mouse [pitch, yaw] per Matrix-Game frame, grouped by step,
                            movement keys off
  capture.json              source, window and summary

Matrix-Game frame n shows time n/12 s (12 fps; the first step has 9 frames, later steps 12).
Its mouse input is a turn rate; calibrate_matrix_game.py measured what each value does, per
axis and direction. Every latent frame (4 video frames) gets one command that turns the
generated camera toward the head's angle at the end of those frames. Limits that keep the
picture coherent (beyond them black regions appear and never clear):
  - at most --max-mouse on either axis, and --max-pitch-up when looking up
  - one axis per latent frame: turning and tilting together breaks the picture even at
    values each axis handles alone, so the axis further behind moves and the other waits
What a fast turn leaves unfinished carries over. Pitch is taken relative to the window start,
as in worldmirror_look_around.py.

Run from docker/:
  docker compose run --rm -T -v E:/datasets:/datasets:ro worldmirror python - \
    --csv /datasets/who-is-alyx/players/43/2022-05-23/vr-controllers.csv --start 300 \
    --name alyx-p43-0500 < phone/headset_to_actions.py
"""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--csv", required=True, help="Who Is Alyx vr-controllers.csv")
p.add_argument("--start", type=float, required=True, help="window start, seconds into the recording")
p.add_argument("--seconds", type=float, default=10.0, help="window length")
p.add_argument("--name", required=True)
p.add_argument("--out", help="output directory (default: /phone/<name>)")
p.add_argument("--calibration", help="calibration.json from calibrate_matrix_game.py (default: the values below)")
p.add_argument("--max-mouse", type=float, default=0.1,
               help="largest mouse value sent (0.1 = about 16 deg/s; 0.2 already breaks the picture in the head clip)")
p.add_argument("--max-pitch-up", type=float, default=0.05,
               help="largest upward pitch value: looking up faster than this blacks out part of the picture")
p.add_argument("--hold", type=int, default=4,
               help="frames each command is held (4 = one latent frame)")
p.add_argument("--both-axes", action="store_true",
               help="allow turning and tilting in the same latent frame (breaks the picture)")
args = p.parse_args()

MG_FPS = 12
TRACE_FPS = 30
# Mouse value -> camera turn in deg/s, measured with calibrate_matrix_game.py on the bundled
# demo scene (2026-10-27, a fresh session per direction). Left turns respond from 0.02; right
# turns and tilts only from about 0.03. Looking up is from the steps before the picture broke.
TABLES = {"yaw": [[-0.1, -15.7], [-0.05, -8.7], [-0.02, -3.2], [0.0, 0.0], [0.02, 0.0], [0.05, 6.7],
                  [0.1, 16.1], [0.2, 31.8]],
          "pitch": [[-0.2, -28.4], [-0.1, -14.6], [-0.05, -5.0], [-0.02, 0.0], [0.0, 0.0], [0.02, 0.0],
                    [0.05, 5.8], [0.1, 14.2]]}
if args.calibration:
    cal = json.load(open(args.calibration))
    TABLES = {"yaw": cal["yaw_table"], "pitch": cal["pitch_table"]}

# Read only the headset columns inside the window (plus a margin).
t, quat = [], []
lo, hi = args.start - 1, args.start + args.seconds + 1
with open(args.csv) as f:
    for row in csv.DictReader(f):
        s = float(row["delta_time_ms"]) / 1000
        if s < lo:
            continue
        if s > hi:
            break
        t.append(s)
        quat.append([float(row[f"hmd_rot_{k}"]) for k in "wxyz"])
t, quat = np.array(t), np.array(quat)
if len(t) == 0 or t[-1] < args.start + args.seconds:
    raise SystemExit("the window runs past the end of the recording")


def rotation(w, x, y, z):
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


R = np.array([rotation(*q) for q in quat])
fwd = R @ np.array([0.0, 0.0, -1.0])
right = R @ np.array([1.0, 0.0, 0.0])
up = np.array([0.0, 1.0, 0.0])
i0 = int(np.argmin(np.abs(t - args.start)))
f0 = fwd[i0] - (fwd[i0] @ up) * up
f0 /= np.linalg.norm(f0)
r0 = right[i0] - (right[i0] @ up) * up
r0 /= np.linalg.norm(r0)
fh = fwd - np.outer(fwd @ up, up)
yaw = np.degrees(np.unwrap(np.arctan2(fh @ r0, fh @ f0)))      # + = turned right
yaw -= yaw[i0]
pitch = np.degrees(np.arcsin(np.clip(fwd @ up, -1, 1)))         # + = looking up, 0 = level
rel = t - args.start

# 30 Hz trace for rendering
ts = np.arange(0, args.seconds + 1e-9, 1 / TRACE_FPS)
yaw_s, pitch_s = np.interp(ts, rel, yaw), np.interp(ts, rel, pitch)
out = Path(args.out or f"/phone/{args.name}")
(out / "matrix-game").mkdir(parents=True, exist_ok=True)
json.dump({"fps": TRACE_FPS, "t": ts.round(4).tolist(), "yaw_deg": yaw_s.round(3).tolist(),
           "pitch_deg": pitch_s.round(3).tolist(),
           "note": "yaw relative to the window start, + = right; pitch from level, + = up"},
          open(out / "motion.json", "w"))

# Matrix-Game: one mouse value per frame, held for --hold frames (frame 0 is the start image;
# latent frames then cover frames 1-4, 5-8, ...). The camera's predicted angle follows the
# head's, turning at most max-mouse x gain per second.
n_frames = 9 + 12 * ((int(args.seconds * MG_FPS) - 9) // 12)       # whole steps only
tf = np.arange(n_frames) / MG_FPS
target = np.stack([np.interp(tf, rel, pitch) - np.interp(0, rel, pitch), np.interp(tf, rel, yaw)], 1)
tables = [np.array(TABLES[k]).T for k in ("pitch", "yaw")]          # [values, deg/s] per axis
to_mouse = lambda rate, k: float(np.interp(rate, tables[k][1], tables[k][0]))   # noqa: E731
to_rate = lambda value, k: float(np.interp(value, tables[k][0], tables[k][1]))  # noqa: E731
cam, mouse = np.zeros_like(target), np.zeros_like(target)          # [pitch, yaw] per frame
lo, hi = np.array([-args.max_mouse, -args.max_mouse]), np.array([args.max_pitch_up, args.max_mouse])
for a in range(1, n_frames, args.hold):
    b = min(a + args.hold, n_frames)
    behind = target[b - 1] - cam[a - 1]
    v = np.clip([to_mouse(behind[k] * MG_FPS / (b - a), k) for k in (0, 1)], lo, hi)
    v[np.abs(behind) < 0.05] = 0.0
    if not args.both_axes and (v != 0).all():
        v[np.argmin(np.abs(behind))] = 0.0
    mouse[a:b] = v
    cam[a:b] = cam[a - 1] + np.outer(np.arange(1, b - a + 1), [to_rate(v[k], k) / MG_FPS for k in (0, 1)])
steps = []
for k, (a, b) in enumerate([(0, 9)] + [(s, s + 12) for s in range(9, n_frames, 12)], 1):
    m = mouse[a:b].mean(0)
    label = ("I" if m[0] > 0.005 else "K" if m[0] < -0.005 else "") + ("L" if m[1] > 0.005 else "J" if m[1] < -0.005 else "")
    head_rate = (target[b - 1] - target[max(a - 1, 0)]) * MG_FPS / (b - max(a - 1, 0) - 1 or 1)
    steps.append({"step": k, "frames": [a, b - 1], "t0": round(a / MG_FPS, 3), "t1": round((b - 1) / MG_FPS, 3),
                  "yaw_deg_s": round(float(head_rate[1]), 1), "pitch_deg_s": round(float(head_rate[0]), 1),
                  "mouse": mouse[a:b].round(4).tolist(), "keyboard": [0, 0, 0, 0], "label": (label or "U") + "Q",
                  "predicted_camera_deg": cam[a:b].round(2).tolist(), "head_deg": target[a:b].round(2).tolist()})
meta = {"source": "Who Is Alyx", "recording": args.csv, "device": "HTC Vive Pro headset, OpenVR tracking",
        "used": "head rotation only (yaw, pitch); position and roll ignored"}
json.dump({"capture": meta, "mapping": {"method": "per frame; follow the head angle at a capped turn rate",
           "value_to_deg_s": TABLES, "max_mouse": args.max_mouse, "max_pitch_up": args.max_pitch_up,
           "hold_frames": args.hold, "both_axes": args.both_axes, "fps": MG_FPS, "angles": "[pitch, yaw] in degrees; pitch relative to the window start"},
           "steps": steps}, open(out / "matrix-game/actions.json", "w"), indent=2)

win = (rel >= 0) & (rel <= args.seconds)
summary = {"capture": meta, "name": args.name, "window_s": [args.start, args.start + args.seconds],
           "sample_rate_hz": round(float(1 / np.median(np.diff(t))), 1),
           "yaw_range_deg": [round(float(yaw[win].min()), 1), round(float(yaw[win].max()), 1)],
           "pitch_range_deg": [round(float(pitch[win].min()), 1), round(float(pitch[win].max()), 1)],
           "matrix_game_steps": len(steps), "actions": " ".join(s["label"] for s in steps)}
json.dump(summary, open(out / "capture.json", "w"), indent=2)
print(json.dumps(summary, indent=2))
for s in steps:
    m = np.array(s["mouse"])
    lag = np.array(s["head_deg"][-1]) - np.array(s["predicted_camera_deg"][-1])
    print(f"step {s['step']:2d} {s['t0']:5.2f}-{s['t1']:5.2f} s  head yaw {s['yaw_deg_s']:6.1f} pitch "
          f"{s['pitch_deg_s']:6.1f} deg/s  mouse yaw {m[:, 1].min():+.3f}..{m[:, 1].max():+.3f} pitch "
          f"{m[:, 0].min():+.3f}..{m[:, 0].max():+.3f}  camera behind by yaw {lag[1]:+.1f} pitch {lag[0]:+.1f} deg")
print(f"wrote {out}")
