"""Look around inside a generated 360° panorama, steered by a recorded head rotation (3DoF).

For every motion sample (motion.json from headset_to_actions.py) a pinhole view (default
90° horizontal FOV) is cut out of the equirectangular panorama at the head's yaw and pitch,
one frame at a time as a viewer would, and the per-frame latency is timed. Yaw 0 looks at
the panorama's centre column (where HY-Pano 2.0 puts the input photo); pitch is the head's
absolute pitch from level, since the panorama's horizon is level. Head position cannot be
applied: a panorama has no depth.

The GPU path (torch grid_sample, what a headset renderer would do) is the timed one used
for stream.json. The same views are also timed on the CPU with OpenCV remap (map
computation included) as a phone-side reference.

Writes to --out: look_around.mp4, timing.json, stream.json (docker/phone/realtime_video.py), and
for the stability metric (stability/warp_error.py) every view losslessly in lossless.mkv (FFV1, RGB)
with lossless.json (each view's trace time, ready time and head pose). Both are written after the
timed loop, from the frames it kept in memory.

  flock /bigtemp/bmz5ds/gpu.lock apptainer/run.sh worldmirror python - \
      --pano /phone/a100/alyx-p43-0500/hyworld-qwen/panorama.png \
      --pano-timing /phone/a100/alyx-p43-0500/hyworld-qwen/panorama_timing.json \
      --motion /phone/a100/alyx-p43-0500/motion.json \
      --out /phone/a100/alyx-p43-0500/hyworld-qwen < apptainer/hyworld/pano_look_around.py
"""
import argparse
import json
import math
import os
import subprocess
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

p = argparse.ArgumentParser()
p.add_argument("--pano", required=True)
p.add_argument("--pano-timing", help="timing JSON from pano_qwen.py (fills pregenerated_s, startup_s)")
p.add_argument("--motion", required=True)
p.add_argument("--out", required=True)
p.add_argument("--width", type=int, default=640)
p.add_argument("--height", type=int, default=480)
p.add_argument("--hfov", type=float, default=90.0)
args = p.parse_args()
torch.set_grad_enabled(False)
os.makedirs(args.out, exist_ok=True)
dev = torch.device("cuda")

pano_u8 = np.asarray(Image.open(args.pano).convert("RGB"))
PH, PW = pano_u8.shape[:2]
# one wrapped column on each side, so bilinear sampling is seamless at longitude ±180°
pano = torch.from_numpy(np.concatenate([pano_u8[:, -1:], pano_u8, pano_u8[:, :1]], 1)).to(dev)
pano = pano.permute(2, 0, 1)[None].float() / 255
W, H = args.width, args.height
f = (W / 2) / math.tan(math.radians(args.hfov) / 2)
vfov = 2 * math.degrees(math.atan((H / 2) / f))

# camera rays, x right, y up, z forward (pixel centres)
xs = (torch.arange(W, device=dev) + 0.5 - W / 2) / f
ys = -(torch.arange(H, device=dev) + 0.5 - H / 2) / f
rays = torch.stack(torch.meshgrid(xs, ys, indexing="xy") + (torch.ones(H, W, device=dev),), -1)
rays = rays / rays.norm(dim=-1, keepdim=True)                       # H x W x 3


def rot(yaw_deg, pitch_deg, xp=torch, device=dev):
    """Head rotation: pitch up about x, then yaw right about y (world y up, z forward)."""
    a, b = math.radians(pitch_deg), math.radians(yaw_deg)
    Rx = [[1, 0, 0], [0, math.cos(a), math.sin(a)], [0, -math.sin(a), math.cos(a)]]
    Ry = [[math.cos(b), 0, math.sin(b)], [0, 1, 0], [-math.sin(b), 0, math.cos(b)]]
    R = np.array(Ry) @ np.array(Rx)                                 # camera -> world
    return torch.tensor(R, dtype=torch.float32, device=device) if xp is torch else R


def render_gpu(yaw, pitch):
    d = rays @ rot(yaw, pitch).T                                    # world directions
    lon = torch.atan2(d[..., 0], d[..., 2])                         # 0 = forward, + = right
    lat = torch.asin(d[..., 1].clamp(-1, 1))                        # + = up
    u = (lon / (2 * math.pi) + 0.5) * PW + 1                        # +1: wrapped column
    v = (0.5 - lat / math.pi) * PH
    grid = torch.stack([u / (PW + 2) * 2 - 1, v / PH * 2 - 1], -1)[None]
    return F.grid_sample(pano, grid, mode="bilinear", padding_mode="border", align_corners=False)[0]


# CPU reference: the same view with numpy maps + cv2.remap (BORDER_WRAP handles the seam)
rays_np = rays.cpu().numpy()


def render_cpu(yaw, pitch):
    d = rays_np @ rot(yaw, pitch, xp=np).T
    lon = np.arctan2(d[..., 0], d[..., 2])
    lat = np.arcsin(np.clip(d[..., 1], -1, 1))
    mx = ((lon / (2 * np.pi) + 0.5) * PW - 0.5).astype(np.float32)
    my = ((0.5 - lat / np.pi) * PH - 0.5).astype(np.float32)
    return cv2.remap(pano_u8, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)


# sign checks: turning right / looking up moves the centre ray right / up
c = rays[H // 2, W // 2]
assert (rot(10, 0) @ c)[0] > 0 and (rot(0, 10) @ c)[1] > 0


def sync():
    torch.cuda.synchronize()
    return time.perf_counter()


motion = json.load(open(args.motion))
ts, yaws, pitches = motion["t"], motion["yaw_deg"], motion["pitch_deg"]
for _ in range(5):                                                 # warm-up
    render_gpu(0, 0)
    render_cpu(0, 0)
frames, gpu_ms, gpu_rb_ms, cpu_ms = [], [], [], []
for yaw, pitch in zip(yaws, pitches):
    t0 = sync()
    img = render_gpu(yaw, pitch)
    t1 = sync()
    frames.append((img.clamp(0, 1) * 255).round().to(torch.uint8).permute(1, 2, 0).cpu().numpy())
    t2 = time.perf_counter()
    gpu_ms.append((t1 - t0) * 1000)
    gpu_rb_ms.append((t2 - t0) * 1000)
    t3 = time.perf_counter()
    cpu = render_cpu(yaw, pitch)
    cpu_ms.append((time.perf_counter() - t3) * 1000)
# the two paths should agree (same view, slightly different interpolation at the edges)
diff = float(np.abs(cpu.astype(int) - frames[-1].astype(int)).mean())

video = os.path.join(args.out, "look_around.mp4")
proc = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                         "-s", f"{W}x{H}", "-r", str(motion["fps"]), "-i", "-", "-c:v", "libx264",
                         "-pix_fmt", "yuv420p", "-crf", "18", "-movflags", "+faststart", video],
                        stdin=subprocess.PIPE)
for fr in frames:
    proc.stdin.write(np.ascontiguousarray(fr).tobytes())
proc.stdin.close()
assert proc.wait() == 0

# Lossless copy of the same frames for the stability metric (FFV1 decodes to the exact pixels).
proc = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                         "-s", f"{W}x{H}", "-r", str(motion["fps"]), "-i", "-", "-c:v", "ffv1", "-level", "3",
                         "-g", "1", "-pix_fmt", "bgr0", os.path.join(args.out, "lossless.mkv")], stdin=subprocess.PIPE)
for fr in frames:
    proc.stdin.write(np.ascontiguousarray(fr).tobytes())
proc.stdin.close()
assert proc.wait() == 0
json.dump({"video": "lossless.mkv", "size": [W, H], "native_size": [W, H], "fps": motion["fps"],
           "notes": "one view per trace sample; t = trace time, ready_s = t + GPU render time",
           "frames": [{"t": round(t, 4), "ready_s": round(t + ms / 1000, 4),
                       "pose": {"yaw_deg": round(y, 3), "pitch_deg": round(pi, 3)}}
                      for t, ms, y, pi in zip(ts, gpu_ms, yaws, pitches)]},
          open(os.path.join(args.out, "lossless.json"), "w"), indent=1)

stat = lambda a: {"median": round(float(np.median(a)), 3), "p95": round(float(np.percentile(a, 95)), 3),  # noqa: E731
                  "max": round(float(np.max(a)), 3)}
timing = {"panorama": args.pano, "panorama_size": [PW, PH], "view_size": [W, H],
          "hfov_deg": args.hfov, "vfov_deg": round(vfov, 1), "dof": 3, "motion": args.motion,
          "frames": len(frames), "gpu": torch.cuda.get_device_name(0),
          "render_gpu_ms": stat(gpu_ms), "render_gpu_incl_readback_ms": stat(gpu_rb_ms),
          "render_cpu_opencv_ms": stat(cpu_ms), "cpu_threads": cv2.getNumThreads(),
          "gpu_vs_cpu_mean_abs_diff_u8": round(diff, 2),
          "peak_vram_gib": round(torch.cuda.max_memory_allocated() / 2**30, 3)}
json.dump(timing, open(os.path.join(args.out, "timing.json"), "w"), indent=2)

pt = json.load(open(args.pano_timing)) if args.pano_timing else None
label = f"{timing['gpu'].replace('NVIDIA ', '')}, {PW}x{PH} panorama"
stream = {"model": "HY-World 2.0 panorama (HY-Pano 2.0, Qwen backend)",
          "motion": os.path.relpath(os.path.abspath(args.motion), os.path.abspath(args.out)),
          "video": "look_around.mp4",
          "frame_ready_s": [round(t + ms / 1000, 4) for t, ms in zip(ts, gpu_ms)],
          "notes": f"3DoF: {args.hfov:.0f}° view turns with head yaw/pitch; head position not applied (no depth)",
          "source": {"timing": "timing.json"}}
if pt:
    s = pt["settings"]
    label += (f" in {pt['times_s']['generation']:.0f} s ({s['steps']} steps, {s['offload']} offload), "
              f"{np.median(gpu_ms):.2f} ms per view")
    stream["pregenerated_s"] = pt["times_s"]["generation"]
    stream["startup_s"] = round(pt["times_s"]["load_cpu"] + pt["times_s"]["lora"] + pt["times_s"]["placement"], 2)
    stream["source"]["panorama_timing"] = os.path.relpath(os.path.abspath(args.pano_timing), os.path.abspath(args.out))
else:
    label += f", {np.median(gpu_ms):.2f} ms per view"
stream = {"model": stream.pop("model"), "label": label, **stream}
json.dump(stream, open(os.path.join(args.out, "stream.json"), "w"), indent=1)
print(json.dumps(timing, indent=2))
print(json.dumps({k: v for k, v in stream.items() if k != "frame_ready_s"}, indent=2))
