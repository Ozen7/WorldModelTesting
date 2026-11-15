"""Measure the camera path of a generated video with WorldMirror 2.0.

Matrix-Game 2.0 is steered by unitless mouse and key values. To see what a run actually did,
this script reconstructs the camera of every frame of its video with WorldMirror 2.0
(feed-forward pose estimation, no training) and reports, per frame:

  yaw_deg, pitch_deg, roll_deg   relative to frame 0 (yaw + = turned right, pitch + = up)
  pos                            camera position in frame 0's axes [right, up, forward], in
                                 units of frame 0's median scene depth (WorldMirror's scale
                                 is only approximate, so this is relative)
  focal_px                       estimated focal length at the video's own width

The video is cut into overlapping windows (WorldMirror reconstructs a window at a time),
and the windows are chained through their first shared frame: rotation exactly, translation
scaled by that frame's predicted depth in both windows.

Checked against the image-shift measurement of calibrate_matrix_game.py on the RTX
calibration sweeps (2026-11-06): WorldMirror's rotation over a whole sweep is within ~20%,
but it spreads it unevenly. The first 1 s step after a command change reads about twice the
rate of the second, where the image shifts show the two equal. Its focal length (56 deg
horizontal field of view) also disagrees with the image-shift fit (86 deg). So use
calibrate_matrix_game.py for rotation, and this script for translation (key input), which
image shifts cannot measure; treat its numbers as relative.

Run (Apptainer, from the repo root):
  apptainer/run.sh worldmirror python - --video /phone/<run>/0000.png.mp4 \
    --out /phone/<run>/camera_wm.json < docker/phone/measure_camera.py
"""
import argparse
import json
import math
import subprocess
import tempfile
import time
from glob import glob

import numpy as np
import torch

from hyworld2.worldrecon.pipeline import WorldMirrorPipeline

p = argparse.ArgumentParser()
p.add_argument("--video", required=True)
p.add_argument("--out", required=True, help="output JSON")
p.add_argument("--window", type=int, default=32, help="frames per WorldMirror pass")
p.add_argument("--overlap", type=int, default=8, help="frames shared by consecutive windows")
p.add_argument("--stride", type=int, default=1, help="use every n-th frame")
p.add_argument("--target-size", type=int, default=518)
p.add_argument("--weights", default="/weights/HY-World-2.0")
args = p.parse_args()
assert 2 <= args.overlap < args.window
torch.set_grad_enabled(False)

tmp = tempfile.mkdtemp()
subprocess.run(["ffmpeg", "-v", "error", "-i", args.video, f"{tmp}/%05d.png"], check=True)
paths = sorted(glob(f"{tmp}/*.png"))[:: args.stride]
n = len(paths)
probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                        "stream=width,height", "-of", "csv=p=0", args.video],
                       capture_output=True, text=True, check=True).stdout.strip().split(",")
vid_w, vid_h = int(probe[0]), int(probe[1])

t0 = time.perf_counter()
pipe = WorldMirrorPipeline.from_pretrained(args.weights, enable_bf16=True)
load_s = time.perf_counter() - t0

starts = list(range(0, max(n - args.overlap, 1), args.window - args.overlap))
c2w = [None] * n          # global camera-to-world, OpenCV axes (x right, y down, z forward)
focal = [None] * n
dmed = [None] * n         # median predicted depth of each frame, in frame 0's units
infer_s = 0.0
for k, a in enumerate(starts):
    b = min(a + args.window, n)
    pred, imgs, dt = pipe._run_inference(paths[a:b], args.target_size, None, None)
    infer_s += dt
    if k == 0:
        print("prediction keys:", sorted(pred.keys()))
    H, W = imgs.shape[-2:]
    P = pred["camera_poses"][0].float().cpu().numpy()          # (S, 4, 4) c2w
    K = pred["camera_intrs"][0].float().cpu().numpy()          # (S, 3, 3)
    D = pred["depth"][0].float().cpu().numpy().reshape(b - a, -1)
    med = [float(np.median(x[x > 0])) if (x > 0).any() else float("nan") for x in D]
    if k == 0:
        G = np.eye(4)                                          # window frame 0 = global frame 0
        scale = 1.0
    else:
        # chain through the first shared frame: rotation exactly; translation scale from that
        # frame's predicted depth in both windows (independent of how far the camera moved)
        scale = dmed[a] / med[0] if med[0] > 0 and dmed[a] and dmed[a] > 0 else 1.0
        cur0 = P[0].copy()
        cur0[:3, 3] *= scale
        G = c2w[a] @ np.linalg.inv(cur0)
    for j in range(b - a):
        if c2w[a + j] is not None and j < args.overlap and k > 0:
            continue                                           # keep the earlier window's estimate
        m = P[j].copy()
        m[:3, 3] *= scale
        c2w[a + j] = G @ m
        focal[a + j] = float(K[j, 0, 0]) * vid_w / W
        dmed[a + j] = med[j] * scale
    print(f"window {k + 1}/{len(starts)}: frames {a}-{b - 1}, {dt:.2f} s, scale {scale:.3f}")

depth0 = dmed[0] if dmed[0] and dmed[0] > 0 else None
R0, t0w = c2w[0][:3, :3], c2w[0][:3, 3]
x0, up0, z0 = R0[:, 0], -R0[:, 1], R0[:, 2]
rows = []
for i, m in enumerate(c2w):
    f, r = m[:3, 2], m[:3, 0]
    yaw = math.degrees(math.atan2(f @ x0, f @ z0))
    pitch = math.degrees(math.asin(np.clip(f @ up0, -1, 1)))
    # roll: angle of the camera's right vector out of the level plane, + = clockwise as seen
    roll = math.degrees(math.asin(np.clip(-(r @ up0), -1, 1)))
    d = m[:3, 3] - t0w
    pos = np.array([d @ x0, d @ up0, d @ z0]) / (depth0 or 1.0)
    rows.append([yaw, pitch, roll, *pos, focal[i]])
rows = np.array(rows)
rows[:, 0] = np.degrees(np.unwrap(np.radians(rows[:, 0])))

result = {"video": args.video, "frames": n, "stride": args.stride, "window": args.window,
          "overlap": args.overlap, "target_size": args.target_size, "video_size": [vid_w, vid_h],
          "depth0_median": depth0, "load_s": round(load_s, 2), "inference_s": round(infer_s, 2),
          "gpu": torch.cuda.get_device_name(0),
          "focal_px_median": round(float(np.median(rows[:, 6])), 1),
          "hfov_deg": round(math.degrees(2 * math.atan(vid_w / 2 / np.median(rows[:, 6]))), 1),
          "yaw_deg": rows[:, 0].round(2).tolist(), "pitch_deg": rows[:, 1].round(2).tolist(),
          "roll_deg": rows[:, 2].round(2).tolist(), "pos": rows[:, 3:6].round(4).tolist(),
          "note": "angles relative to frame 0 (yaw + right, pitch + up); pos in frame 0's "
                  "[right, up, forward] axes, in units of frame 0's median depth"}
json.dump(result, open(args.out, "w"))
print(json.dumps({k: v for k, v in result.items() if not isinstance(v, list)}, indent=2))
print(f"yaw range {rows[:, 0].min():+.1f}..{rows[:, 0].max():+.1f}, pitch {rows[:, 1].min():+.1f}.."
      f"{rows[:, 1].max():+.1f}, final pos {np.round(rows[-1, 3:6], 3).tolist()}")
