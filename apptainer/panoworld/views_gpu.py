"""Re-time PanoWorld's head views on the GPU (docs/plan.md step 5: the CPU view times are discarded).

A headset showing PanoWorld's 360-degree video cuts, at every display time, the perspective view the
head looks at out of the ERP frame playing then. head_views.py did that on the CPU (OpenCV remap,
4 threads), so its times measured each node's CPU. This does the same views on the GPU the way
HY-Pano's look-around does (apptainer/hyworld/pano_look_around.py: camera rays rotated by the head,
longitude/latitude, torch grid_sample, bilinear), with PanoWorld's own ERP convention and view
(head_views.py: columns linspace(-180, 180) degrees, rows +90 to -90; 854x480, 90 degree horizontal
FOV; the clip plays forward and back). The ERP frames stay on the GPU as a player's textures; each
view's time is the rotation, the lookup and the sampling, synchronized, like HY-Pano's.

Reads the run folder that head_views.py wrote (erp.mkv: the lossless generated video; ../motion.json)
and writes <run>/gpu_views/: lossless.mkv + lossless.json (the views, for stability) and
views_gpu.json (per-view times, and the mean difference from the CPU views as a check).

    apptainer/run.sh worldmirror python - /phone/runs/<config>/panoworld-<job>/panoworld < apptainer/panoworld/views_gpu.py
"""
import json
import math
import os
import subprocess
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

run = sys.argv[1]
hv = json.load(open(os.path.join(run, "head_views.json")))
VW, VH, fov = hv["view"]["width"], hv["view"]["height"], hv["view"]["fov_x_deg"]
clip_fps, loop = hv["erp"]["fps"], hv.get("playback", "pingpong")
src = os.path.join(run, "erp.mkv")
W, H = hv["erp"]["width"], hv["erp"]["height"]
raw = subprocess.run(["ffmpeg", "-v", "error", "-i", src, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                     capture_output=True, check=True).stdout
erp_u8 = np.frombuffer(raw, np.uint8).reshape(-1, H, W, 3)
n_clip = len(erp_u8)
mo = json.load(open(os.path.join(run, "..", "motion.json")))
t, yaw, pitch = mo["t"], mo["yaw_deg"], mo["pitch_deg"]

torch.set_grad_enabled(False)
dev = torch.device("cuda")
erp = torch.from_numpy(erp_u8.copy()).to(dev).permute(0, 3, 1, 2).float() / 255     # N x 3 x H x W
tx = math.tan(math.radians(fov) / 2)
ty = tx * VH / VW
u = ((torch.arange(VW, device=dev) + 0.5) / VW * 2 - 1) * tx
v = -((torch.arange(VH, device=dev) + 0.5) / VH * 2 - 1) * ty
vv, uu = torch.meshgrid(v, u, indexing="ij")
rays = torch.stack([torch.ones_like(uu), uu, vv], -1)                  # x forward, y right, z up
rays = rays / rays.norm(dim=-1, keepdim=True)


def rot(yaw_deg, pitch_deg):
    a, b = math.radians(yaw_deg), math.radians(pitch_deg)
    r_pitch = [[math.cos(b), 0, -math.sin(b)], [0, 1, 0], [math.sin(b), 0, math.cos(b)]]
    r_yaw = [[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]]
    return torch.tensor(np.array(r_yaw) @ np.array(r_pitch), dtype=torch.float32, device=dev)


def render(k, yaw_deg, pitch_deg):
    d = rays @ rot(yaw_deg, pitch_deg).T
    lon = torch.atan2(d[..., 1], d[..., 0])
    lat = torch.asin(d[..., 2].clamp(-1, 1))
    mx = torch.remainder((lon + math.pi) / (2 * math.pi) * (W - 1), W - 1)   # pixel coordinates, as cv2.remap
    my = (math.pi / 2 - lat) / math.pi * (H - 1)
    grid = torch.stack([mx / (W - 1) * 2 - 1, my / (H - 1) * 2 - 1], -1)[None]
    return F.grid_sample(erp[k:k + 1], grid, mode="bilinear", padding_mode="border", align_corners=True)[0]


def clip_index(time_s):
    k = int(math.floor(time_s * clip_fps + 1e-9))
    if loop == "loop":
        return k % n_clip
    period = 2 * (n_clip - 1)
    m = k % period
    return m if m < n_clip else period - m


def sync():
    torch.cuda.synchronize()
    return time.perf_counter()


for _ in range(5):                                                       # warm-up
    render(0, 0.0, 0.0)
views, ms = [], []
for i in range(len(t)):
    t0 = sync()
    img = render(clip_index(t[i]), yaw[i], pitch[i])
    ms.append((sync() - t0) * 1000)
    views.append((img.clamp(0, 1) * 255).round().to(torch.uint8).permute(1, 2, 0).cpu().numpy())

out = os.path.join(run, "gpu_views")
os.makedirs(out, exist_ok=True)
enc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{VW}x{VH}",
                        "-r", str(mo["fps"]), "-i", "-", "-c:v", "ffv1", "-level", "3", "-g", "1", "-pix_fmt", "bgr0",
                        os.path.join(out, "lossless.mkv")], stdin=subprocess.PIPE)
for f in views:
    enc.stdin.write(f.tobytes())
enc.stdin.close()
assert enc.wait() == 0
json.dump({"video": "lossless.mkv", "size": [VW, VH], "native_size": [VW, VH], "fps": mo["fps"],
           "notes": "PanoWorld head views cut on the GPU (views_gpu.py); t = trace time, ready_s = t + view time",
           "frames": [{"t": t[i], "ready_s": round(t[i] + ms[i] / 1000, 5),
                       "pose": {"yaw_deg": yaw[i], "pitch_deg": pitch[i]}} for i in range(len(t))]},
          open(os.path.join(out, "lossless.json"), "w"), indent=1)

# Check against the CPU views head_views.py wrote (same view, OpenCV remap with border replicate).
cpu = subprocess.run(["ffmpeg", "-v", "error", "-i", os.path.join(run, "lossless.mkv"), "-f", "rawvideo",
                      "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
cpu = np.frombuffer(cpu, np.uint8).reshape(-1, VH, VW, 3)
diff = float(np.mean([np.abs(a.astype(np.int16) - b).mean() for a, b in zip(cpu, views)]))
ms = np.asarray(ms)
res = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "views": len(ms),
       "view_ms": {"median": round(float(np.median(ms)), 4), "p95": round(float(np.percentile(ms, 95)), 4),
                   "max": round(float(ms.max()), 4), "device": "GPU (torch grid_sample, as HY-Pano's look-around)"},
       "view": {"width": VW, "height": VH, "fov_x_deg": fov}, "erp": {"width": W, "height": H, "frames": n_clip,
                                                                     "fps": clip_fps, "playback": loop},
       "mean_abs_diff_vs_cpu_views_u8": round(diff, 3),
       "peak_vram_gib": round(torch.cuda.max_memory_allocated() / 2**30, 3)}
json.dump(res, open(os.path.join(out, "views_gpu.json"), "w"), indent=1)
print(json.dumps(res))
