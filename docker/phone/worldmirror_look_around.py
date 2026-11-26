"""Look around inside a WorldMirror 2.0 reconstruction, steered by a recorded head rotation.

The scene is reconstructed once from --views frames of --scene (default: the bundled
Messy_Room sequence). The camera then stays at one of the input cameras (default: the
middle one) and turns by the yaw and pitch in motion.json (from headset_to_actions.py),
rendering one Gaussian-splat frame per motion sample. Frames are rendered one at a time,
as a viewer would, so the per-frame time is the latency to show a new head pose.

Writes to --out: look_around.mp4, look_around_depth.mp4, timing.json, and for the stability
metric (stability/warp_error.py) every frame losslessly in lossless.mkv (FFV1, RGB) with
lossless.json (each frame's trace time, ready time and head pose), written after the timed loop.
Precision is upstream's default (WorldMirrorPipeline enable_bf16=False) unless --bf16 is given;
runs before 2026-11-16 used bf16.

Run from docker/:
  docker compose run --rm -T worldmirror python - --motion /phone/<name>/motion.json \
    --out /phone/<name>/worldmirror < phone/worldmirror_look_around.py
"""
import argparse
import json
import math
import subprocess
import time
from glob import glob
from pathlib import Path

import numpy as np
import torch

from hyworld2.worldrecon.pipeline import WorldMirrorPipeline, compute_adaptive_target_size

p = argparse.ArgumentParser()
p.add_argument("--motion", required=True, help="motion.json from headset_to_actions.py")
p.add_argument("--out", required=True)
p.add_argument("--scene", default="examples/worldrecon/realistic/Messy_Room")
p.add_argument("--views", type=int, default=16)
p.add_argument("--target-size", type=int, default=518)
p.add_argument("--camera", type=int, default=-1, help="input camera to stand at (default: the middle one)")
p.add_argument("--weights", default="/weights/HY-World-2.0")
p.add_argument("--bf16", action="store_true", help="enable_bf16=True (not upstream's default)")
args = p.parse_args()
torch.set_grad_enabled(False)
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)


def sync():
    torch.cuda.synchronize()
    return time.perf_counter()


frames = sorted(glob(f"{args.scene}/*.png") + glob(f"{args.scene}/*.jpg"))
img_paths = [frames[i] for i in np.linspace(0, len(frames) - 1, args.views).round().astype(int)]

t0 = sync()
pipe = WorldMirrorPipeline.from_pretrained(args.weights, enable_bf16=args.bf16)
load_s = sync() - t0
predictions, imgs, infer_s = pipe._run_inference(
    img_paths, compute_adaptive_target_size(img_paths, args.target_size), None, None)
_, S, _, H, W = imgs.shape

model = pipe.model.module if hasattr(pipe.model, "module") else pipe.model
gs = model.gs_renderer
splats = {k: v.float() if isinstance(v, torch.Tensor) else v for k, v in predictions["splats"].items()}
try:
    splats = gs.prune_gs(splats, gs.voxel_size)        # as upstream's video renderer does
except (AttributeError, RuntimeError):
    pass
colors = splats["sh"][:1] if "sh" in splats else splats["colors"][:1]
sh_degree = gs.sh_degree if "sh" in splats else None
cam = S // 2 if args.camera < 0 else args.camera
c2w_ref = predictions["camera_poses"][0, cam].float()
K = predictions["camera_intrs"][0, cam].float()


def rodrigues(axis, angle):
    k = axis / torch.linalg.norm(axis)
    Kx = torch.tensor([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]], device=axis.device)
    return torch.eye(3, device=axis.device) + math.sin(angle) * Kx + (1 - math.cos(angle)) * Kx @ Kx


def pose(yaw_deg, pitch_deg):
    """Reference camera turned right by yaw (about its own down axis) and up by pitch.
    Camera axes are OpenCV: x right, y down, z forward."""
    R_ref = c2w_ref[:3, :3]
    a = math.radians(pitch_deg)
    pitch_up = torch.tensor([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]],
                            device=R_ref.device)
    m = c2w_ref.clone()
    m[:3, :3] = rodrigues(R_ref[:, 1], math.radians(yaw_deg)) @ R_ref @ pitch_up
    return m


# Sign check: a right turn moves the view toward the camera's right, looking up moves it up.
f_ref, right_ref, down_ref = c2w_ref[:3, 2], c2w_ref[:3, 0], c2w_ref[:3, 1]
assert (pose(10, 0)[:3, 2] - f_ref) @ right_ref > 0 and (pose(0, 10)[:3, 2] - f_ref) @ down_ref < 0

motion = json.load(open(args.motion))
yaws = motion["yaw_deg"]
pitches = [v - motion["pitch_deg"][0] for v in motion["pitch_deg"]]   # start level with the camera


def render(m):
    rgb, depth, _ = gs.rasterizer.rasterize_batches(
        splats["means"][:1], splats["quats"][:1], splats["scales"][:1], splats["opacities"][:1], colors,
        m[None, None], K[None, None], width=W, height=H, sh_degree=sh_degree)
    return rgb[0, 0], depth[0, 0, ..., 0]


for _ in range(3):                                   # warm-up
    render(pose(0, 0))
rgb_frames, depth_frames, ms = [], [], []
for yaw, pitch in zip(yaws, pitches):
    t = sync()
    rgb, depth = render(pose(yaw, pitch))
    ms.append((sync() - t) * 1000)
    rgb_frames.append((rgb.clamp(0, 1) * 255).to(torch.uint8).cpu().numpy())
    depth_frames.append(depth.cpu().numpy())


def write(frames_u8, path):
    h, w = frames_u8[0].shape[:2]
    proc = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                             "-s", f"{w}x{h}", "-r", str(motion["fps"]), "-i", "-", "-c:v", "libx264",
                             "-pix_fmt", "yuv420p", "-crf", "20", "-movflags", "+faststart", str(path)],
                            stdin=subprocess.PIPE)
    for f in frames_u8:
        proc.stdin.write(np.ascontiguousarray(f).tobytes())
    proc.stdin.close()
    proc.wait()


import matplotlib.pyplot as plt  # noqa: E402

d = np.stack(depth_frames)
valid = d[d > 0]
near, far = np.log(np.quantile(valid, 0.01)), np.log(np.quantile(valid, 0.99))
vis = 1 - (np.log(np.clip(d, 1e-6, None)) - near) / (far - near)
depth_u8 = [(plt.cm.turbo(np.clip(v, 0, 1))[..., :3] * 255).astype(np.uint8) * (dd > 0)[..., None]
            for v, dd in zip(vis, d)]
write(rgb_frames, out / "look_around.mp4")
write(depth_u8, out / "look_around_depth.mp4")

# Lossless copy of the RGB frames for the stability metric (FFV1 decodes to the exact pixels).
proc = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                         "-s", f"{W}x{H}", "-r", str(motion["fps"]), "-i", "-", "-c:v", "ffv1", "-level", "3",
                         "-g", "1", "-pix_fmt", "bgr0", str(out / "lossless.mkv")], stdin=subprocess.PIPE)
for f in rgb_frames:
    proc.stdin.write(np.ascontiguousarray(f).tobytes())
proc.stdin.close()
assert proc.wait() == 0, "ffmpeg failed"
json.dump({"video": "lossless.mkv", "size": [int(W), int(H)], "native_size": [int(W), int(H)], "fps": motion["fps"],
           "notes": "Gaussian scene rendered at each trace pose (rotation about input camera "
                    f"{cam}; head position not applied); t = trace time, ready_s = t + render time",
           "frames": [{"t": round(t, 4), "ready_s": round(t + m / 1000, 4),
                       "pose": {"yaw_deg": round(y, 3), "pitch_deg": round(pi, 3)}}
                      for t, m, y, pi in zip(motion["t"], ms, yaws, pitches)]},
          open(out / "lossless.json", "w"), indent=1)

ms = np.array(ms)
timing = {"scene": args.scene, "views": S, "resolution": [int(W), int(H)], "camera_index": cam,
          "gaussians": int(splats["means"][0].shape[0]), "motion": args.motion, "frames": len(ms),
          "load_s": round(load_s, 2), "inference_s": round(infer_s, 3),
          "render_ms_median": round(float(np.median(ms)), 2), "render_ms_p95": round(float(np.percentile(ms, 95)), 2),
          "render_ms_max": round(float(ms.max()), 2), "render_fps_median": round(float(1000 / np.median(ms)), 1),
          "gpu": torch.cuda.get_device_name(0), "peak_vram_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
          "enable_bf16": args.bf16}
json.dump(timing, open(out / "timing.json", "w"), indent=2)
print(json.dumps(timing, indent=2))
