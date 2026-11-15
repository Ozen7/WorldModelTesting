"""Turn a phone capture into inputs for WorldMirror 2.0 and Matrix-Game 2.0.

Superseded: here the phone's video is the scene. The project now uses a motion trace
only (docs/motion-input.md, headset_to_actions.py). Kept as the record of the ARKitScenes
run in benchmarks/rtx-4070-ti-super/*_phone-arkitscenes-41069050.json.

A capture is an RGB video plus the device's ARKit camera track (pose + intrinsics per
frame). Two layouts are read:
  --arkitscenes DIR  an Apple ARKitScenes raw scene: vga_wide/, vga_wide_intrinsics/, lowres_wide.traj
  --stray DIR        a Stray Scanner (iPhone app) export: rgb.mp4, odometry.csv, camera_matrix.csv

One window of the capture (--start, --seconds) is used for both models, so their outputs
show the same footage. The default 18.75 s is exactly one 19-step Matrix-Game session
(9 frames, then 12 per step, at 12 fps).

Writes to --out (default /phone/<name>):
  input.mp4                   the window as H.264, 640 px wide (for viewing)
  worldmirror/images/         --views frames spread evenly over the window
  worldmirror/cameras.json    the ARKit poses (c2w, OpenCV) and intrinsics of those frames
  matrix-game/start.png       the first frame of the window
  matrix-game/actions.json    one camera + movement action per Matrix-Game step
  capture.json                source, window, and motion summary

Mapping a step's phone motion to Matrix-Game's controls (the model was trained on
discrete keys and a mouse whose preset step is 0.1):
  mouse  [pitch, yaw] = 0.1 x rate / reference rate, clipped to +-0.1; 45 deg/s of yaw or
         30 deg/s of pitch gives the full 0.1; under 4 deg/s counts as no movement
  keys   W/S when the phone moves forward/back faster than 0.08 m/s along its heading,
         D/A for the same speed sideways; both may be held at once (e.g. W+D)

Run from docker/ (no image rebuild needed):
  docker compose run --rm -T worldmirror python - --stray /phone/captures/<name> < phone/prepare_capture.py
"""
import argparse
import csv
import json
import math
import os
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np

p = argparse.ArgumentParser()
src = p.add_mutually_exclusive_group(required=True)
src.add_argument("--arkitscenes", help="ARKitScenes raw scene directory")
src.add_argument("--stray", help="Stray Scanner export directory")
p.add_argument("--name", help="output name (default: the source directory name)")
p.add_argument("--out", help="output directory (default: /phone/<name>)")
p.add_argument("--start", type=float, default=0.0, help="window start, seconds into the capture")
p.add_argument("--seconds", type=float, default=18.75, help="window length (default: one 19-step session)")
p.add_argument("--views", type=int, default=16, help="frames for WorldMirror (16 fits 16 GB at 518 px)")
p.add_argument("--width", type=int, default=640, help="width of the frames written (height keeps aspect)")
args = p.parse_args()

MG_FPS = 12                 # Matrix-Game 2.0 writes 12 fps; a step is 12 frames, the first is 9
CAM_VALUE = 0.1             # Matrix-Game's preset mouse step
YAW_REF, PITCH_REF = 45.0, 30.0   # deg/s that map to the full CAM_VALUE
ROT_DEADZONE = 4.0          # deg/s
MOVE_THRESHOLD = 0.08       # m/s

# ---------------------------------------------------------------------------
# Readers: each returns times (s, from 0), c2w poses (OpenCV), K per pose, and a
# function that returns the RGB frame nearest a time, plus the video file if any.
# ---------------------------------------------------------------------------


def rodrigues(v):
    th = np.linalg.norm(v)
    if th < 1e-12:
        return np.eye(3)
    k = v / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K


def quat_to_matrix(x, y, z, w):
    n = math.sqrt(x * x + y * y + z * z + w * w)
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def read_arkitscenes(root):
    root = Path(root)
    # lowres_wide.traj: timestamp, axis-angle (3), translation (3) of the world-to-camera
    # transform, 10 Hz; inverting gives camera-to-world in OpenCV axes (ARKitScenes' own
    # loaders back-project depth with a +z-forward pinhole model).
    ts, c2w = [], []
    for line in open(root / "lowres_wide.traj"):
        v = [float(x) for x in line.split()]
        w2c = np.eye(4)
        w2c[:3, :3] = rodrigues(np.array(v[1:4]))
        w2c[:3, 3] = v[4:7]
        ts.append(v[0])
        c2w.append(np.linalg.inv(w2c))
    frames = sorted((root / "vga_wide").glob("*.png"))
    f_ts = np.array([float(f.stem.split("_")[-1]) for f in frames])
    intr_dir = root / "vga_wide_intrinsics"
    t0 = max(ts[0], f_ts[0])

    def nearest(t_abs):
        return int(np.argmin(np.abs(f_ts - t_abs)))

    Ks = []
    for t in ts:
        w, h, fx, fy, cx, cy = map(float, open(intr_dir / (frames[nearest(t)].stem + ".pincam")).read().split())
        Ks.append(np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]]))

    def frame_at(t_rel):
        return cv2.imread(str(frames[nearest(t0 + t_rel)]))

    def write_video(start, seconds, path, width):
        sel = [f for f, t in zip(frames, f_ts) if t0 + start <= t <= t0 + start + seconds]
        with tempfile.TemporaryDirectory() as tmp:
            for i, f in enumerate(sel):
                os.symlink(f.resolve(), f"{tmp}/{i:05d}.png")
            fps = (len(f_ts) - 1) / (f_ts[-1] - f_ts[0])
            ffmpeg(["-framerate", f"{fps:.3f}", "-i", f"{tmp}/%05d.png"], path, width)

    times = np.array(ts) - t0
    keep = times >= 0
    # The world's gravity axis is estimated below; only scenes with sky_direction "Up" in
    # ARKitScenes' metadata.csv are upright, so pick one of those.
    return (times[keep], np.array(c2w)[keep], np.array(Ks)[keep], frame_at, write_video, None,
            {"source": "ARKitScenes", "scene": root.name, "camera": "wide, 640x480 at 30 fps",
             "poses": "ARKit lowres_wide.traj, 10 Hz", "device": "iPad Pro (2020), per the ARKitScenes paper"})


def read_stray(root):
    root = Path(root)
    # Format: https://github.com/strayrobots/scanner/blob/main/docs/format.md
    # odometry.csv (with a header): timestamp, frame, x, y, z, qx, qy, qz, qw and, in newer
    # app versions, fx, fy, cx, cy: ARKit's camera-to-world transform per rgb.mp4 frame, in
    # ARKit's gravity-aligned world (y up). ARKit cameras use OpenGL axes (y up, looking
    # down -z); they are flipped to OpenCV here.
    rows = [{k.strip(): v.strip() for k, v in r.items() if k} for r in csv.DictReader(open(root / "odometry.csv"))]
    ts = np.array([float(r["timestamp"]) for r in rows])
    frame_idx = [int(float(r["frame"])) for r in rows]
    c2w = []
    for r in rows:
        m = np.eye(4)
        m[:3, :3] = quat_to_matrix(*(float(r[k]) for k in ("qx", "qy", "qz", "qw")))
        m[:3, 3] = [float(r[k]) for k in ("x", "y", "z")]
        c2w.append(m)
    c2w = np.array(c2w) @ np.diag([1, -1, -1, 1])
    if all(r.get("fx") for r in rows):
        Ks = np.array([[[float(r["fx"]), 0, float(r["cx"])], [0, float(r["fy"]), float(r["cy"])], [0, 0, 1]]
                       for r in rows])
    else:
        Ks = np.repeat(np.loadtxt(root / "camera_matrix.csv", delimiter=",")[None], len(rows), 0)
    video = root / "rgb.mp4"   # HEVC, decoded by ffmpeg in the sensor's orientation, as ARKit reports it
    w, rate = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                              "stream=width,r_frame_rate", "-of", "csv=p=0", str(video)],
                             capture_output=True, text=True, check=True).stdout.strip().split(",")[:2]
    num, den = rate.split("/")
    fps = float(num) / float(den)

    def frame_at(t_rel):
        i = frame_idx[int(np.argmin(np.abs(ts - ts[0] - t_rel)))]
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run(["ffmpeg", "-loglevel", "error", "-noautorotate", "-ss", f"{i / fps:.4f}",
                            "-i", str(video), "-frames:v", "1", f"{tmp}/frame.png"], check=True)
            return cv2.imread(f"{tmp}/frame.png")

    def write_video(start, seconds, path, width):
        t = frame_idx[0] / fps + start      # the first pose's frame is the capture's time 0
        ffmpeg(["-noautorotate", "-ss", f"{t:.3f}", "-t", f"{seconds:.3f}", "-i", str(video)], path, width)

    return (ts - ts[0], c2w, Ks, frame_at, write_video, np.array([0.0, -1.0, 0.0]),
            {"source": "Stray Scanner", "scene": root.name, "camera": f"rgb.mp4, {w} px wide at {fps:.0f} fps",
             "poses": "ARKit odometry.csv", "device": "iPhone/iPad with LiDAR"})


VIDEO_ROTATE = ""   # ffmpeg filter that turns the capture upright, set below


def ffmpeg(inputs, path, width):
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *inputs, "-vf", f"{VIDEO_ROTATE}scale={width}:-2",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", "-movflags", "+faststart",
                    str(path)], check=True)


def resize(img, width):
    h, w = img.shape[:2]
    return cv2.resize(img, (width, round(h * width / w / 2) * 2), interpolation=cv2.INTER_AREA)


# ---------------------------------------------------------------------------

root = args.arkitscenes or args.stray
times, c2w, Ks, read_frame, write_video, down, meta = (read_arkitscenes if args.arkitscenes else read_stray)(root)
name = args.name or Path(root).name
out = Path(args.out or f"/phone/{name}")
if times[-1] < args.start + args.seconds:
    raise SystemExit(f"capture is {times[-1]:.1f} s; the window {args.start}+{args.seconds} s does not fit. "
                     f"Lower --start or --seconds.")
for sub in ("worldmirror/images", "matrix-game"):
    (out / sub).mkdir(parents=True, exist_ok=True)
    for f in (out / sub).iterdir():          # clear inputs from an earlier run, keep results
        if f.is_file():
            f.unlink()

if down is None:
    # Gravity: the mean image-down axis of an upright handheld capture, snapped to a world
    # axis when close.
    down = c2w[:, :3, 1].mean(0)
    down /= np.linalg.norm(down)
    axis = np.eye(3)[np.argmax(np.abs(down))] * np.sign(down[np.argmax(np.abs(down))])
    if down @ axis > math.cos(math.radians(15)):
        down = axis

# Turn the frames upright. ARKit reports images in the sensor's landscape orientation, so a
# phone held in portrait gives sideways frames. Gravity in camera axes says which way is
# down; rotating the image means rotating the camera axes and intrinsics with it.
g = np.mean([m[:3, :3].T @ down for m in c2w], axis=0)
h0, w0 = read_frame(0.0).shape[:2]
if abs(g[1]) >= abs(g[0]):
    turn = None if g[1] > 0 else "180"
else:
    turn = "cw" if g[0] > 0 else "ccw"    # gravity points to image right: turn clockwise
if turn:
    M = {"cw": [[0, 1, 0], [-1, 0, 0], [0, 0, 1]],      # new axes (columns) in old camera axes
         "ccw": [[0, -1, 0], [1, 0, 0], [0, 0, 1]],
         "180": [[-1, 0, 0], [0, -1, 0], [0, 0, 1]]}[turn]
    c2w[:, :3, :3] = c2w[:, :3, :3] @ np.array(M, dtype=float)
    fx, fy, cx, cy = Ks[:, 0, 0].copy(), Ks[:, 1, 1].copy(), Ks[:, 0, 2].copy(), Ks[:, 1, 2].copy()
    if turn == "180":
        Ks[:, 0, 2], Ks[:, 1, 2] = w0 - 1 - cx, h0 - 1 - cy
    else:
        Ks[:, 0, 0], Ks[:, 1, 1] = fy, fx
        Ks[:, 0, 2], Ks[:, 1, 2] = (h0 - 1 - cy, cx) if turn == "cw" else (cy, w0 - 1 - cx)
    VIDEO_ROTATE = {"cw": "transpose=1,", "ccw": "transpose=2,", "180": "hflip,vflip,"}[turn]
ROTATE = {"cw": cv2.ROTATE_90_CLOCKWISE, "ccw": cv2.ROTATE_90_COUNTERCLOCKWISE, "180": cv2.ROTATE_180}


def frame_at(t):
    img = read_frame(t)
    return cv2.rotate(img, ROTATE[turn]) if turn else img


def heading(m):
    """Horizontal forward and right unit vectors, and pitch (deg, up positive), of a pose."""
    f, r = m[:3, 2], m[:3, 0]
    fh, rh = f - (f @ down) * down, r - (r @ down) * down
    return fh / np.linalg.norm(fh), rh / np.linalg.norm(rh), math.degrees(math.asin(-np.clip(f @ down, -1, 1)))


def pose_at(t):
    return c2w[int(np.argmin(np.abs(times - t)))]


# Matrix-Game steps: step 1 yields 9 frames, later steps 12, at 12 fps.
ends = [9 / MG_FPS + 12 / MG_FPS * k for k in range(64)]
ends = [e for e in ends if e <= args.seconds + 1e-6]
steps, t_prev = [], 0.0
for k, t_end in enumerate(ends, 1):
    a, b = args.start + t_prev, args.start + t_end
    m0, m1 = pose_at(a), pose_at(b)
    f0, r0, p0 = heading(m0)
    f1, _, p1 = heading(m1)
    dt = b - a
    yaw = math.degrees(math.acos(np.clip(f0 @ f1, -1, 1))) * (1 if (f1 - f0) @ r0 >= 0 else -1) / dt
    pitch = (p1 - p0) / dt
    move = m1[:3, 3] - m0[:3, 3]
    move -= (move @ down) * down
    fwd, right = (move @ f0) / dt, (move @ r0) / dt
    rate = lambda v, ref: 0.0 if abs(v) < ROT_DEADZONE else CAM_VALUE * max(-1.0, min(1.0, v / ref))  # noqa: E731
    mouse = [round(rate(pitch, PITCH_REF), 4), round(rate(yaw, YAW_REF), 4)]
    keys = [int(fwd > MOVE_THRESHOLD), int(fwd < -MOVE_THRESHOLD),
            int(right < -MOVE_THRESHOLD), int(right > MOVE_THRESHOLD)]
    cam_label = ("I" if mouse[0] > 0 else "K" if mouse[0] < 0 else "") + \
                ("L" if mouse[1] > 0 else "J" if mouse[1] < 0 else "")
    key_label = "".join(c for c, on in zip("WSAD", keys) if on)
    steps.append({"step": k, "t0": round(a, 3), "t1": round(b, 3),
                  "yaw_deg_s": round(yaw, 1), "pitch_deg_s": round(pitch, 1),
                  "forward_m_s": round(fwd, 3), "right_m_s": round(right, 3),
                  "mouse": mouse, "keyboard": keys, "label": (cam_label or "U") + (key_label or "Q")})
    t_prev = t_end

cv2.imwrite(str(out / "matrix-game/start.png"), resize(frame_at(args.start), args.width))
json.dump({"capture": meta, "mapping": {"cam_value": CAM_VALUE, "yaw_ref_deg_s": YAW_REF,
                                        "pitch_ref_deg_s": PITCH_REF, "rotation_deadzone_deg_s": ROT_DEADZONE,
                                        "move_threshold_m_s": MOVE_THRESHOLD, "fps": MG_FPS},
           "steps": steps}, open(out / "matrix-game/actions.json", "w"), indent=2)

# WorldMirror: evenly spaced frames, named by their time, with matching ARKit cameras.
extr, intr = [], []
for i, t in enumerate(np.linspace(args.start, args.start + args.seconds, args.views)):
    stem = f"t{t:07.3f}"
    img = frame_at(t)
    h0, w0 = img.shape[:2]
    small = resize(img, args.width)
    cv2.imwrite(str(out / "worldmirror/images" / f"{stem}.png"), small)
    j = int(np.argmin(np.abs(times - t)))
    K = Ks[j].copy()                   # K is for the frame as read; scale it to the written size
    K[0] *= small.shape[1] / w0
    K[1] *= small.shape[0] / h0
    extr.append({"camera_id": stem, "matrix": c2w[j].round(6).tolist()})
    intr.append({"camera_id": stem, "matrix": K.round(4).tolist()})
json.dump({"num_cameras": len(extr), "extrinsics": extr, "intrinsics": intr},
          open(out / "worldmirror/cameras.json", "w"), indent=2)

write_video(args.start, args.seconds, out / "input.mp4", args.width)

pos = c2w[:, :3, 3][(times >= args.start) & (times <= args.start + args.seconds)]
summary = {"capture": meta, "name": name, "window_s": [args.start, args.start + args.seconds],
           "capture_length_s": round(float(times[-1]), 2), "views": args.views, "matrix_game_steps": len(steps),
           "path_length_m": round(float(np.linalg.norm(np.diff(pos, axis=0), axis=1).sum()), 2),
           "gravity_axis": down.round(3).tolist(), "rotated": turn or "no",
           "actions": " ".join(s["label"] for s in steps)}
json.dump(summary, open(out / "capture.json", "w"), indent=2)
print(json.dumps(summary, indent=2))
print(f"wrote {out}")
