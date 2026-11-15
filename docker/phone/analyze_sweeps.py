"""Summarise the Matrix-Game input sweeps from plan_sweeps.py, measured with measure_camera.py.

For every step of every sweep: the command, the camera's turn and tilt rate (deg/s), its
speed along its own right / up / forward axes (scene depths per second, relative to the
first frame's median depth), and the share of near-black pixels (a broken picture). The
first latent frame (4 frames) of each step is skipped, since it still blends the previous
command. Writes <dir>/summary.json and prints one table per sweep.

  apptainer/run.sh worldmirror python - < docker/phone/analyze_sweeps.py
"""
import argparse
import glob
import json
import os
import subprocess

import numpy as np

FPS, W, H, LATENT, BLACK = 12, 640, 352, 4, 0.02

p = argparse.ArgumentParser()
p.add_argument("--dir", default="/phone/sweeps")
p.add_argument("--sweeps", nargs="*", help="default: every folder with camera_wm.json")
args = p.parse_args()


def luma(video):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", video, "-vf", f"scale={W}:{H}", "-f", "rawvideo",
                          "-pix_fmt", "gray", "-"], check=True, capture_output=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, H, W)


def slope(y):
    t = np.arange(len(y)) / FPS
    return float(np.polyfit(t, y, 1)[0]) if len(y) > 1 else float("nan")


def describe(step):
    m, k = np.array(step["mouse"], float), np.array(step["keyboard"], float)
    m = m.mean(0) if m.ndim == 2 else m
    duty = float((k.max(1) > 0).mean()) if k.ndim == 2 else None
    k = k.max(0) if k.ndim == 2 else k
    return m, k, duty


names = args.sweeps or sorted(os.path.basename(os.path.dirname(f)) for f in glob.glob(f"{args.dir}/*/camera_wm.json"))
summary = {}
for name in names:
    d = f"{args.dir}/{name}"
    plan = json.load(open(f"{d}/actions.json"))["steps"]
    bench = json.load(open(sorted(glob.glob(f"{d}/*_20*.json"))[-1]))["per_step"]
    cam = json.load(open(f"{d}/camera_wm.json"))
    yaw, pitch, pos = np.array(cam["yaw_deg"]), np.array(cam["pitch_deg"]), np.array(cam["pos"])
    lum = luma(f"{d}/0000.png.mp4")
    assert len(lum) == len(yaw), f"{name}: {len(lum)} video frames, {len(yaw)} measured"
    rows, i = [], 0
    for s, a in zip(bench, plan):
        n = s["frames"]
        sl = slice(i + LATENT, i + n)
        i += n
        m, k, duty = describe(a)
        v = [slope(pos[sl, j]) for j in range(3)]
        rows.append({"step": s["step"], "label": a["label"], "mouse": m.round(3).tolist(), "keys": k.round(3).tolist(),
                     "key_duty": duty, "yaw_deg_s": round(slope(yaw[sl]), 2), "pitch_deg_s": round(slope(pitch[sl]), 2),
                     "right_per_s": round(v[0], 4), "up_per_s": round(v[1], 4), "forward_per_s": round(v[2], 4),
                     "black": round(float((lum[sl] < 10).mean()), 3)})
    summary[name] = {"hfov_deg": cam["hfov_deg"], "steps": rows}
    print(f"\n== {name}  (WorldMirror field of view {cam['hfov_deg']} deg)")
    print(f"{'step':>4} {'label':>12} {'yaw/s':>7} {'pitch/s':>7} {'right/s':>8} {'up/s':>7} {'fwd/s':>7} {'black':>6}")
    for r in rows:
        flag = "  BROKEN" if r["black"] > BLACK else ""
        print(f"{r['step']:>4} {r['label']:>12} {r['yaw_deg_s']:>7.1f} {r['pitch_deg_s']:>7.1f} {r['right_per_s']:>8.3f} "
              f"{r['up_per_s']:>7.3f} {r['forward_per_s']:>7.3f} {r['black']:>6.3f}{flag}")
json.dump(summary, open(f"{args.dir}/summary.json", "w"), indent=2)
print(f"\nwrote {args.dir}/summary.json")
