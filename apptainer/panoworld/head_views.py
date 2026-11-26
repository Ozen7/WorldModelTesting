"""View a PanoWorld 360-degree video through a recorded head trace, as a headset would.

PanoWorld generates an equirectangular (ERP) video offline; a headset then shows, at every
display time t, a perspective view of the ERP frame playing at t, looking along the head's
yaw and pitch. This script does that for a motion.json (docker/phone/headset_to_actions.py)
and writes, into --out:
  erp.mp4          the generated ERP video, as generated (copied)
  views.mp4        one perspective view per display frame (the trace's fps), H.264
  lossless.mkv     the same views losslessly (FFV1, RGB) for stability/warp_error.py, with
  lossless.json    each view's trace time, ready time, clip frame and head pose
                   (pass --erp the lossless <name>.mkv that profile_generate.py writes, so the
                   views come from the exact generated pixels rather than upstream's H.264)
  stream.json      for docker/phone/realtime_video.py (see its docstring)
  head_views.json  resampling timings and the settings used
  check_*.png      sign-convention checks on a real frame

Head position (pos_m) is ignored: a 360-degree video is rendered from one fixed viewpoint, so
it supports rotation only (3 degrees of freedom); leaning or walking cannot change the view.

ERP convention, from PanoWorld's pers2equi_simple (cosmos_predict2/_src/predict2/utils/
pano_conditioning.py): column 0 is longitude -180 deg, the last column +180 deg (both ends are
the same meridian), longitude 0 is the centre column, where the input image is placed
(--yaw 0); +longitude is to the right of the input view. Row 0 is latitude +90 (up).
So head yaw +psi (right) looks at longitude +psi, pitch +theta (up) at latitude +theta.

    apptainer/run_panoworld.sh python - --erp /outputs/<run>/pano_v3_512x1024_equirect_s42.mp4 \
        --gen-json /outputs/<run>/pano_v3_512x1024_equirect_s42.json \
        --motion /phone/a100/alyx-p43-0500/motion.json \
        --out /phone/a100/alyx-p43-0500/panoworld < apptainer/panoworld/head_views.py
"""
import argparse
import json
import math
import os
import shutil
import subprocess
import time

import cv2
import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--erp", required=True, help="PanoWorld ERP video (mp4)")
p.add_argument("--motion", required=True, help="motion.json with fps, t, yaw_deg, pitch_deg")
p.add_argument("--out", required=True, help="output folder")
p.add_argument("--gen-json", help="generate_pano.py's <output>.json (total_time_s) or a benchmark JSON (wall_s)")
p.add_argument("--pregenerated-s", type=float, help="generation wall time, if not taken from --gen-json")
p.add_argument("--clip-fps", type=float, help="native fps of the ERP clip (default: from the file; PanoWorld writes 16)")
p.add_argument("--loop", choices=["pingpong", "loop"], default="pingpong",
               help="after the clip ends: play it backwards and forwards again (pingpong) or restart (loop)")
p.add_argument("--fov", type=float, default=90.0, help="horizontal field of view in degrees")
p.add_argument("--size", default="854x480", help="view size WxH (16:9 by default)")
p.add_argument("--threads", type=int, default=4, help="OpenCV threads for the resampling (a phone has 4-8 big cores)")
p.add_argument("--label", default=None)
args = p.parse_args()
cv2.setNumThreads(args.threads)
os.makedirs(args.out, exist_ok=True)
VW, VH = map(int, args.size.lower().split("x"))


def probe(video):
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "stream=width,height,r_frame_rate", "-of", "json", video],
                         capture_output=True, text=True, check=True).stdout
    s = json.loads(out)["streams"][0]
    num, den = map(int, s["r_frame_rate"].split("/"))
    return s["width"], s["height"], num / den


W, H, fps_file = probe(args.erp)
clip_fps = args.clip_fps or fps_file
raw = subprocess.run(["ffmpeg", "-v", "error", "-i", args.erp, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                     capture_output=True, check=True).stdout
erp = np.frombuffer(raw, np.uint8).reshape(-1, H, W, 3)
n_clip = len(erp)
print(f"ERP {W}x{H}, {n_clip} frames at {clip_fps:g} fps ({n_clip / clip_fps:.2f} s)")

mo = json.load(open(args.motion))
t = np.asarray(mo["t"], float)
yaw = np.asarray(mo["yaw_deg"], float)
pitch = np.asarray(mo["pitch_deg"], float)

# Camera rays for the output view: x forward, y right, z up (the frame pers2equi_simple uses).
tx = math.tan(math.radians(args.fov) / 2)
ty = tx * VH / VW
fov_y = math.degrees(2 * math.atan(ty))
u = (np.arange(VW) + 0.5) / VW * 2 - 1
v = (np.arange(VH) + 0.5) / VH * 2 - 1
uu, vv = np.meshgrid(u * tx, -v * ty)                    # image right -> +y, image up -> +z
rays = np.stack([np.ones_like(uu), uu, vv], -1).reshape(-1, 3).astype(np.float32)
rays /= np.linalg.norm(rays, axis=1, keepdims=True)


def view_maps(yaw_deg, pitch_deg):
    """Source ERP coordinates (map_x, map_y) for a view at this yaw (+right) and pitch (+up)."""
    a, b = math.radians(yaw_deg), math.radians(pitch_deg)
    r_pitch = np.array([[math.cos(b), 0, -math.sin(b)], [0, 1, 0], [math.sin(b), 0, math.cos(b)]], np.float32)
    r_yaw = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]], np.float32)
    d = rays @ (r_yaw @ r_pitch).T
    lon = np.arctan2(d[:, 1], d[:, 0])
    lat = np.arcsin(np.clip(d[:, 2], -1, 1))
    # columns: linspace(-pi, pi, W) -> period W-1 columns; rows: linspace(pi/2, -pi/2, H)
    mx = np.mod((lon + math.pi) / (2 * math.pi) * (W - 1), W - 1)
    my = (math.pi / 2 - lat) / math.pi * (H - 1)
    return mx.reshape(VH, VW).astype(np.float32), my.reshape(VH, VW).astype(np.float32)


def render(frame, yaw_deg, pitch_deg):
    mx, my = view_maps(yaw_deg, pitch_deg)
    return cv2.remap(frame, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


# --- sign-convention self-test on a synthetic ERP whose colour encodes longitude/latitude ---
lon_img = np.linspace(-180, 180, W, dtype=np.float32)[None, :].repeat(H, 0)
lat_img = np.linspace(90, -90, H, dtype=np.float32)[:, None].repeat(W, 1)
for y_, p_ in [(0, 0), (30, 0), (-60, 0), (0, 20), (150, -10)]:
    mx, my = view_maps(y_, p_)
    c_lon = cv2.remap(lon_img, mx, my, cv2.INTER_LINEAR)[VH // 2, VW // 2]
    c_lat = cv2.remap(lat_img, mx, my, cv2.INTER_LINEAR)[VH // 2, VW // 2]
    assert abs(c_lon - y_) < 1 and abs(c_lat - p_) < 1, (y_, p_, c_lon, c_lat)
    # the right edge of the view must be further right (larger longitude) than the centre
    r_lon = cv2.remap(lon_img, mx, my, cv2.INTER_LINEAR)[VH // 2, VW - 1]
    assert (r_lon - c_lon) % 360 < 180, "view is mirrored"
print("[ok] sign check: +yaw looks at +longitude (right of the input view), +pitch at +latitude (up)")

# --- check on a real frame: views at yaw 0 / +45 / -45 / pitch +30, with the ERP for reference ---
f0 = erp[0]
checks = {"yaw0": (0, 0), "yaw+45": (45, 0), "yaw-45": (-45, 0), "pitch+30": (0, 30)}
tiles = []
for name, (y_, p_) in checks.items():
    img = render(f0, y_, p_)
    cv2.putText(img, f"{name}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 0), 2)
    tiles.append(img)
grid = np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])])
erp_ref = cv2.resize(f0, (grid.shape[1], grid.shape[1] * H // W))
for lon_deg in (-45, 0, 45):                                # mark the view centres on the ERP
    x = int((lon_deg + 180) / 360 * (erp_ref.shape[1] - 1))
    cv2.line(erp_ref, (x, 0), (x, erp_ref.shape[0] - 1), (255, 255, 0), 1)
    cv2.putText(erp_ref, f"{lon_deg:+d}", (x + 4, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
cv2.imwrite(os.path.join(args.out, "check_views.png"), cv2.cvtColor(np.vstack([erp_ref, grid]), cv2.COLOR_RGB2BGR))


# --- which clip frame plays at display time t ---
def clip_index(time_s):
    k = int(math.floor(time_s * clip_fps + 1e-9))
    if args.loop == "loop":
        return k % n_clip
    period = 2 * (n_clip - 1)
    m = k % period
    return m if m < n_clip else period - m


# --- render every display frame, timing the resampling (maps + remap) per view ---
idx = [clip_index(x) for x in t]
for _ in range(3):                                           # warm-up
    render(erp[0], 0, 0)
views, lat_ms = [], []
for i in range(len(t)):
    t0 = time.perf_counter()
    img = render(erp[idx[i]], yaw[i], pitch[i])
    lat_ms.append((time.perf_counter() - t0) * 1000)
    views.append(img)
lat_ms = np.asarray(lat_ms)
fps = float(mo.get("fps", round(1 / np.median(np.diff(t)))))

views_mp4 = os.path.join(args.out, "views.mp4")
enc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{VW}x{VH}",
                        "-r", f"{fps:g}", "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
                        "-movflags", "+faststart", views_mp4], stdin=subprocess.PIPE)
for img in views:
    enc.stdin.write(np.ascontiguousarray(img).tobytes())
enc.stdin.close()
assert enc.wait() == 0, "ffmpeg failed"
enc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{VW}x{VH}",
                        "-r", f"{fps:g}", "-i", "-", "-c:v", "ffv1", "-level", "3", "-g", "1", "-pix_fmt", "bgr0",
                        os.path.join(args.out, "lossless.mkv")], stdin=subprocess.PIPE)
for img in views:
    enc.stdin.write(np.ascontiguousarray(img).tobytes())
enc.stdin.close()
assert enc.wait() == 0, "ffmpeg failed"
lossless_src = args.erp.endswith(".mkv")
json.dump({"video": "lossless.mkv", "size": [VW, VH], "native_size": [VW, VH], "erp_size": [W, H], "fps": fps,
           "erp_source": args.erp, "erp_source_lossless": lossless_src,
           "notes": "one view per trace sample; t = trace time, ready_s = t + median resampling time",
           "frames": [{"t": round(float(t[i]), 4), "ready_s": round(float(t[i]) + float(np.median(lat_ms)) / 1000, 4),
                       "clip_frame": int(idx[i]), "pose": {"yaw_deg": round(float(yaw[i]), 3),
                                                           "pitch_deg": round(float(pitch[i]), 3)}}
                      for i in range(len(t))]},
          open(os.path.join(args.out, "lossless.json"), "w"), indent=1)
if lossless_src:
    shutil.copyfile(args.erp, os.path.join(args.out, "erp.mkv"))
else:
    shutil.copyfile(args.erp, os.path.join(args.out, "erp.mp4"))

pregen = args.pregenerated_s
gen_info = {}
if args.gen_json:
    gen_info = json.load(open(args.gen_json))
    pregen = pregen or gen_info.get("wall_s") or gen_info.get("total_time_s")
view_s = float(np.median(lat_ms)) / 1000
motion_rel = os.path.relpath(os.path.abspath(args.motion), os.path.abspath(args.out))
res = gen_info.get("resolution", f"{H},{W}")
label = args.label or (f"{res.replace(',', 'x') if isinstance(res, str) else res} ERP, "
                       f"{n_clip} frames at {clip_fps:g} fps, {args.loop}; {args.fov:g}° view")
stream = {
    "model": "PanoWorld",
    "label": label,
    "motion": motion_rel,
    "video": "views.mp4",
    "frame_ready_s": [round(float(x) + view_s, 4) for x in t],
    "frame_head_t_s": [round(float(x), 4) for x in t],
    "pregenerated_s": round(float(pregen), 1) if pregen else None,
    "notes": f"rotation only (head position ignored); view resampling {np.median(lat_ms):.1f} ms on the CPU",
}
json.dump(stream, open(os.path.join(args.out, "stream.json"), "w"), indent=1)
summary = {
    "erp": {"width": W, "height": H, "frames": n_clip, "fps": clip_fps, "seconds": round(n_clip / clip_fps, 3)},
    "playback": args.loop,
    "view": {"width": VW, "height": VH, "fov_x_deg": args.fov, "fov_y_deg": round(fov_y, 2)},
    "display": {"fps": fps, "frames": len(t), "seconds": round(float(t[-1]), 3)},
    "resample_ms": {"median": round(float(np.median(lat_ms)), 3), "p95": round(float(np.percentile(lat_ms, 95)), 3),
                    "max": round(float(lat_ms.max()), 3), "device": "CPU (OpenCV remap, maps rebuilt per view)",
                    "cpu_threads": cv2.getNumThreads()},
    "clip_frames_shown": [int(x) for x in idx],
    "pregenerated_s": stream["pregenerated_s"],
    "head_position": "ignored (a 360-degree video is a single viewpoint: 3-DoF rotation only)",
}
json.dump(summary, open(os.path.join(args.out, "head_views.json"), "w"), indent=1)
print(json.dumps({k: summary[k] for k in ("erp", "playback", "view", "resample_ms", "pregenerated_s")}))
