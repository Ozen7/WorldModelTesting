"""Turn a VR headset's recorded head rotation into a motion trace and Matrix-Game 2.0 actions.

Reads one Who Is Alyx recording (vr-controllers.csv: OpenVR tracking of an HTC Vive Pro at
~96 Hz; headset orientation as quaternion hmd_rot_w/x/y/z, position hmd_pos_x/y/z in cm;
world X right, Y up; the headset looks down its local -Z) and takes one window of it. Head
rotation becomes the mouse. With --move head, the head's physical movement (leaning,
stepping) also becomes W/S/A/D.

Writes to --out (default /phone/<name>):
  motion.json               yaw and pitch at 30 Hz from the window start (yaw + = turned
                            right, pitch + = looked up), for worldmirror_look_around.py
  matrix-game/actions.json  one mouse [pitch, yaw] per Matrix-Game frame, grouped by step,
                            and one [W, S, A, D] per frame with --move head (else keys off)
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
as in worldmirror_look_around.py. With --max-dilation > 1, generated time runs slower than head
time while the head is faster than the caps (each frame records the head time it shows).

Keys (--move head): the horizontal velocity of the neck pivot (a neck model removes the
headset's swing when the head only turns), in the frame of where the head faces,
divided by --walk-speed gives W/S (forward/back) and D/A (right/left) between 0 and 1. The
velocity is per generated frame (displacement between the head times of consecutive frames,
times 12), so it stays right under dilation. --key-mode fraction sends the values as they are;
pwm sends full presses on that share of frames (sigma-delta), like the on/off key states
logged from games for its training data.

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
               help="allow turning and tilting in the same latent frame (breaks the picture when tilting up)")
p.add_argument("--both-axes-down", action="store_true",
               help="turn and tilt together while tilting down (stable up to 0.1 on both in the 2026-11-06 "
                    "sweeps); tilting up still waits for its own latent frame")
p.add_argument("--max-dilation", type=float, default=1.0,
               help="let generated time run up to this many times slower than head time while the head "
                    "moves faster than the caps allow (1 = real time, the camera lags instead)")
p.add_argument("--move", choices=["off", "head"], default="off",
               help="head: W/S/A/D from the head's physical movement (off: rotation only)")
p.add_argument("--walk-speed", type=float, default=1.4,
               help="head speed in m/s that maps to a full key press (1.4 = walking pace)")
p.add_argument("--move-deadzone", type=float, default=0.05, help="head speeds below this (m/s) send no keys")
p.add_argument("--neck-forward", type=float, default=0.08, help="neck model: headset in front of the neck pivot (m)")
p.add_argument("--neck-up", type=float, default=0.075, help="neck model: headset above the neck pivot (m)")
p.add_argument("--key-mode", choices=["fraction", "pwm"], default="fraction",
               help="fractional key values, or full presses for that share of frames")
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
t, quat, pos = [], [], []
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
        pos.append([float(row[f"hmd_pos_{k}"]) / 100 for k in "xyz"])      # cm -> m
t, quat, pos = np.array(t), np.array(quat), np.array(pos)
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
d0 = pos - pos[i0]                                              # head position in the start heading's axes
pos_start = np.stack([d0 @ r0, d0 @ up, d0 @ f0], 1)             # [right, up, forward] in m
json.dump({"fps": TRACE_FPS, "t": ts.round(4).tolist(), "yaw_deg": yaw_s.round(3).tolist(),
           "pitch_deg": pitch_s.round(3).tolist(),
           "pos_m": np.stack([np.interp(ts, rel, pos_start[:, k]) for k in range(3)], 1).round(4).tolist(),
           "note": "yaw relative to the window start, + = right; pitch from level, + = up; pos_m: head "
                   "position from the window start in the start heading's [right, up, forward], metres"},
          open(out / "motion.json", "w"))

# Matrix-Game: one mouse value per frame, held for --hold frames (frame 0 is the start image;
# latent frames then cover frames 1-4, 5-8, ...). The camera's predicted angle follows the
# head's, turning at most max-mouse x gain per second. Each generated frame shows the head at
# head time tau; in real time tau advances 1/12 s per frame. With --max-dilation > 1 it advances
# more slowly while the camera could not keep up at its caps, so fast turns get more frames.
rt_frames = 9 + 12 * ((int(args.seconds * MG_FPS) - 9) // 12)      # whole steps only
t_end = (rt_frames - 1) / MG_FPS                                    # head time the run covers
head = lambda tt: np.stack([np.interp(tt, rel, pitch) - np.interp(0, rel, pitch),  # noqa: E731
                            np.interp(tt, rel, yaw)], -1)
tables = [np.array(TABLES[k]).T for k in ("pitch", "yaw")]          # [values, deg/s] per axis
to_mouse = lambda rate, k: float(np.interp(rate, tables[k][1], tables[k][0]))   # noqa: E731
to_rate = lambda value, k: float(np.interp(value, tables[k][0], tables[k][1]))  # noqa: E731
lo, hi = np.array([-args.max_mouse, -args.max_mouse]), np.array([args.max_pitch_up, args.max_mouse])
tau, target, cam, mouse = [0.0], [head(0.0)], [np.zeros(2)], [np.zeros(2)]   # per frame; [pitch, yaw]
while True:
    a, t0 = len(tau), tau[-1]
    if args.max_dilation <= 1:                                      # real time: exactly rt_frames
        if a >= rt_frames:
            break
        m = min(args.hold, rt_frames - a)
    else:                                                           # until the head time is covered,
        done = t0 >= t_end - 1e-9                                   # then pad to a whole step
        if done and (a - 9) % 12 == 0:
            break
        m = (9 - a) % 12 if done else args.hold
    t1 = min(t0 + m / MG_FPS, t_end)
    if args.max_dilation > 1 and t1 > t0:
        # seconds the camera needs at its caps to reach the head at t1 (axes take turns unless --both-axes)
        need = head(t1) - cam[-1]
        need_s = [abs(need[k]) / max(abs(to_rate(hi[k] if need[k] > 0 else lo[k], k)), 1e-6) for k in (0, 1)]
        together = args.both_axes or (args.both_axes_down and need[0] < 0)
        slow = min(max((max(need_s) if together else sum(need_s)) * MG_FPS / m, 1.0), args.max_dilation)
        t1 = t0 + (t1 - t0) / slow
    tt = t0 + (t1 - t0) * np.arange(1, m + 1) / m
    goal = head(tt)
    behind = goal[-1] - cam[-1]
    v = np.clip([to_mouse(behind[k] * MG_FPS / m, k) for k in (0, 1)], lo, hi)
    v[np.abs(behind) < 0.05] = 0.0
    if not args.both_axes and (v != 0).all() and not (args.both_axes_down and v[0] < 0):
        v[np.argmin(np.abs(behind))] = 0.0
    for j in range(m):
        tau.append(float(tt[j]))
        target.append(goal[j])
        mouse.append(v.copy())
        cam.append(cam[-1] + np.array([to_rate(v[k], k) for k in (0, 1)]) / MG_FPS)
tau, target, cam, mouse = np.array(tau), np.array(target), np.array(cam), np.array(mouse)
n_frames = len(tau)

keys = np.zeros((n_frames, 4))                                     # [W, S, A, D] per frame
if args.move == "head":
    # Track the neck pivot, not the headset: the headset sits in front of the neck, so turning
    # the head alone swings it sideways (standard VR neck model: eyes 8 cm forward and 7.5 cm
    # up from the pivot; the headset looks down its local -Z). Smooth over ~0.25 s, then take
    # each frame's displacement in the frame of where the head faces (horizontal forward, right).
    neck = pos - R @ np.array([0.0, args.neck_up, -args.neck_forward])
    k = max(int(round(0.25 / np.median(np.diff(t)))), 1)
    smooth = np.stack([np.convolve(neck[:, j], np.ones(k) / k, mode="same") for j in range(3)], 1)
    hp = np.stack([np.interp(tau, rel, smooth[:, j]) for j in range(3)], 1)
    fwd_h = fh / np.linalg.norm(fh, axis=1, keepdims=True)
    rh = right - np.outer(right @ up, up)
    rh /= np.linalg.norm(rh, axis=1, keepdims=True)
    fwd_f = np.stack([np.interp(tau, rel, fwd_h[:, j]) for j in range(3)], 1)
    right_f = np.stack([np.interp(tau, rel, rh[:, j]) for j in range(3)], 1)
    vel = np.diff(hp, axis=0, prepend=hp[:1]) * MG_FPS               # m per generated second
    speed = np.stack([(vel * fwd_f).sum(1), (vel * right_f).sum(1)], 1)
    speed[np.linalg.norm(speed, axis=1) < args.move_deadzone] = 0.0
    val = np.clip(np.stack([speed[:, 0], -speed[:, 0], -speed[:, 1], speed[:, 1]], 1) / args.walk_speed, 0, 1)
    if args.key_mode == "pwm":
        acc = np.zeros(4)
        for n in range(n_frames):
            acc += val[n]
            keys[n] = acc >= 0.5
            acc -= keys[n]
    else:
        keys = val
steps = []
for k, (a, b) in enumerate([(0, 9)] + [(s, s + 12) for s in range(9, n_frames, 12)], 1):
    m = mouse[a:b].mean(0)
    label = ("I" if m[0] > 0.005 else "K" if m[0] < -0.005 else "") + ("L" if m[1] > 0.005 else "J" if m[1] < -0.005 else "")
    held = keys[a:b].mean(0)
    move_label = "".join(c for c, v in zip("WSAD", held) if v > 0.02) or "Q"
    a0 = max(a - 1, 0)
    head_rate = (target[b - 1] - target[a0]) / max(tau[b - 1] - tau[a0], 1e-6)
    steps.append({"step": k, "frames": [a, b - 1], "t0": round(float(tau[a]), 3), "t1": round(float(tau[b - 1]), 3),
                  "yaw_deg_s": round(float(head_rate[1]), 1), "pitch_deg_s": round(float(head_rate[0]), 1),
                  "mouse": mouse[a:b].round(4).tolist(),
                  "keyboard": keys[a:b].round(3).tolist() if args.move == "head" else [0, 0, 0, 0],
                  "label": (label or "U") + move_label,
                  "head_time_s": tau[a:b].round(4).tolist(),
                  "predicted_camera_deg": cam[a:b].round(2).tolist(), "head_deg": target[a:b].round(2).tolist()})
meta = {"source": "Who Is Alyx", "recording": args.csv, "device": "HTC Vive Pro headset, OpenVR tracking",
        "used": "head rotation (yaw, pitch)" + (" and horizontal head movement" if args.move == "head" else "")
                + "; roll" + ("" if args.move == "head" else " and position") + " ignored"}
json.dump({"capture": meta, "mapping": {"method": "per frame; follow the head angle at a capped turn rate",
           "value_to_deg_s": TABLES, "max_mouse": args.max_mouse, "max_pitch_up": args.max_pitch_up,
           "hold_frames": args.hold, "both_axes": args.both_axes,
           "both_axes_down": args.both_axes_down, "max_dilation": args.max_dilation,
           "move": args.move, "walk_speed_m_s": args.walk_speed, "move_deadzone_m_s": args.move_deadzone,
           "key_mode": args.key_mode,
           "generated_frames": n_frames, "real_time_frames": rt_frames, "fps": MG_FPS, "angles": "[pitch, yaw] in degrees; pitch relative to the window start"},
           "steps": steps}, open(out / "matrix-game/actions.json", "w"), indent=2)

win = (rel >= 0) & (rel <= args.seconds)
summary = {"capture": meta, "name": args.name, "window_s": [args.start, args.start + args.seconds],
           "sample_rate_hz": round(float(1 / np.median(np.diff(t))), 1),
           "yaw_range_deg": [round(float(yaw[win].min()), 1), round(float(yaw[win].max()), 1)],
           "pitch_range_deg": [round(float(pitch[win].min()), 1), round(float(pitch[win].max()), 1)],
           "matrix_game_steps": len(steps), "matrix_game_frames": n_frames,
           "dilation": round(n_frames / rt_frames, 2), "actions": " ".join(s["label"] for s in steps)}
json.dump(summary, open(out / "capture.json", "w"), indent=2)
print(json.dumps(summary, indent=2))
for s in steps:
    m = np.array(s["mouse"])
    lag = np.array(s["head_deg"][-1]) - np.array(s["predicted_camera_deg"][-1])
    print(f"step {s['step']:2d} {s['t0']:5.2f}-{s['t1']:5.2f} s  head yaw {s['yaw_deg_s']:6.1f} pitch "
          f"{s['pitch_deg_s']:6.1f} deg/s  mouse yaw {m[:, 1].min():+.3f}..{m[:, 1].max():+.3f} pitch "
          f"{m[:, 0].min():+.3f}..{m[:, 0].max():+.3f}  camera behind by yaw {lag[1]:+.1f} pitch {lag[0]:+.1f} deg")
print(f"wrote {out}")
