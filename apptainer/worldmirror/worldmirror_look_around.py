"""Look around inside a WorldMirror 2.0 reconstruction, steered by a recorded head rotation.

The scene is reconstructed once from --views frames of --scene (default: the bundled
Messy_Room sequence). The camera then stays at one of the input cameras (default: the
middle one) and turns by the yaw and pitch in motion.json (from headset_to_actions.py),
rendering one Gaussian-splat frame per motion sample. With --use-position it also moves by the
trace's pos_m (head position plus any walk, [right, up, forward] of the start heading = the
reference camera's right, -down and forward axes) times --pos-scale scene units per metre (1.0,
as MoVerse's headless.py; the reconstruction's scale is not known to be metric, so timing.json
records the reference view's median depth in scene units to judge it). Frames are rendered one at a time,
as a viewer would, so the per-frame time is the latency to show a new head pose.

Writes to --out: look_around.mp4, look_around_depth.mp4, timing.json, and for the stability
metric (stability/warp_error.py) every frame losslessly in lossless.mkv (FFV1, RGB) with
lossless.json (each frame's trace time, ready time and head pose), written after the timed loop.
Precision is upstream's default (WorldMirrorPipeline enable_bf16=False) unless --bf16 is given;
runs before 2026-11-16 used bf16.

Run from the repo root (slurm/worldmirror.sbatch does this):
  apptainer/run.sh worldmirror python - --motion /phone/<trace>/motion.json \
    --out /phone/<run>/worldmirror < apptainer/worldmirror/worldmirror_look_around.py
"""
import argparse
import json
import math
import os
import queue
import struct
import subprocess
import threading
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
p.add_argument("--use-position", action="store_true", help="move the camera by the trace's pos_m (default: rotation only)")
p.add_argument("--pos-scale", type=float, default=1.0, help="scene units per metre of pos_m")
p.add_argument("--realtime", action="store_true", help="render each view at its trace time (live viewer pacing)")
p.add_argument("--emit", help="also hand every view to the post-processing on this GPU through this FIFO "
                              "(implies --realtime)")
args = p.parse_args()
torch.set_grad_enabled(False)
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)


def sync():
    torch.cuda.synchronize()
    return time.perf_counter()


class Emitter(threading.Thread):
    """--emit: frames to the post-processing running on the same GPU (apptainer/postproc/postprocess.py
    --source fifo:<path>; docs/plan.md). Opening the FIFO waits until the post-processing has loaded
    and warmed up. One JSON header line (t0 = head time 0 on the monotonic clock, which both
    processes share), then per frame "<idd" (index, head time, ready time, both on the head clock)
    and the RGB bytes. Written from this thread, so the model's loop never waits on it."""
    def __init__(self, path, meta):
        super().__init__(daemon=True)
        self.q, self.meta, self.n = queue.Queue(), meta, 0
        self.f = open(path, "wb")
        self.start()

    def begin(self, t0):
        self.q.put(("meta", t0))

    def put(self, frames_u8, head_ts, ready_t):
        self.q.put(("frames", frames_u8, head_ts, ready_t))

    def close(self):
        self.q.put(None)
        self.join()

    def run(self):
        while (item := self.q.get()) is not None:
            if item[0] == "meta":
                self.f.write((json.dumps(dict(self.meta, t0=item[1])) + "\n").encode())
            else:
                for a, ht in zip(item[1], item[2]):
                    self.f.write(struct.pack("<idd", self.n, float(ht), float(item[3])))
                    self.f.write(np.ascontiguousarray(a, dtype=np.uint8).tobytes())
                    self.n += 1
            self.f.flush()
        self.f.close()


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


def pose(yaw_deg, pitch_deg, pos_m=(0.0, 0.0, 0.0)):
    """Reference camera turned right by yaw (about its own down axis) and up by pitch, moved by
    pos_m = [right, up, forward] metres. Camera axes are OpenCV: x right, y down, z forward."""
    R_ref = c2w_ref[:3, :3]
    a = math.radians(pitch_deg)
    pitch_up = torch.tensor([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]],
                            device=R_ref.device)
    m = c2w_ref.clone()
    m[:3, :3] = rodrigues(R_ref[:, 1], math.radians(yaw_deg)) @ R_ref @ pitch_up
    m[:3, 3] = c2w_ref[:3, 3] + args.pos_scale * (pos_m[0] * R_ref[:, 0] - pos_m[1] * R_ref[:, 1] + pos_m[2] * R_ref[:, 2])
    return m


# Sign check: a right turn moves the view toward the camera's right, looking up moves it up.
f_ref, right_ref, down_ref = c2w_ref[:3, 2], c2w_ref[:3, 0], c2w_ref[:3, 1]
assert (pose(10, 0)[:3, 2] - f_ref) @ right_ref > 0 and (pose(0, 10)[:3, 2] - f_ref) @ down_ref < 0

motion = json.load(open(args.motion))
yaws = motion["yaw_deg"]
pitches = [v - motion["pitch_deg"][0] for v in motion["pitch_deg"]]   # start level with the camera
zero = [[0.0, 0.0, 0.0]] * len(yaws)
positions = motion["pos_m"] if args.use_position else zero
assert len(positions) == len(yaws)


def render(m):
    rgb, depth, _ = gs.rasterizer.rasterize_batches(
        splats["means"][:1], splats["quats"][:1], splats["scales"][:1], splats["opacities"][:1], colors,
        m[None, None], K[None, None], width=W, height=H, sh_degree=sh_degree)
    return rgb[0, 0], depth[0, 0, ..., 0]


for _ in range(3):                                   # warm-up
    render(pose(0, 0))
realtime = args.realtime or bool(args.emit)
em = Emitter(args.emit, {"model": "worldmirror", "mode": "pre-generated", "native_fps": motion["fps"],
                         "width": int(W), "height": int(H),
                         "trace": os.path.basename(os.path.dirname(os.path.abspath(args.motion))),
                         "config": os.environ.get("CONFIG", "")}) if args.emit else None
clock0 = time.perf_counter() + 1.0 if realtime else None   # head time 0, one second from now
if em:
    em.begin(clock0)
rgb_frames, depth_frames, ms = [], [], []
for t_head, yaw, pitch, pos_m in zip(motion["t"], yaws, pitches, positions):
    if realtime:
        wait = clock0 + t_head - time.perf_counter()
        if wait > 0:
            time.sleep(wait)
    t = sync()
    rgb, depth = render(pose(yaw, pitch, pos_m))
    ms.append((sync() - t) * 1000)
    rgb_frames.append((rgb.clamp(0, 1) * 255).to(torch.uint8).cpu().numpy())
    if em:
        em.put([rgb_frames[-1]], [t_head], time.perf_counter() - clock0)
    depth_frames.append(depth.cpu().numpy())
if em:
    em.close()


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
                    f"{cam}; " + (f"moved by pos_m x {args.pos_scale} scene units per metre" if args.use_position
                                 else "head position not applied") + "); t = trace time, ready_s = t + render time",
           "frames": [{"t": round(t, 4), "ready_s": round(t + m / 1000, 4),
                       "pose": {"yaw_deg": round(y, 3), "pitch_deg": round(pi, 3),
                                **({"pos_m": [round(v, 4) for v in pm]} if args.use_position else {})}}
                      for t, m, y, pi, pm in zip(motion["t"], ms, yaws, pitches, positions)]},
          open(out / "lossless.json", "w"), indent=1)

ms = np.array(ms)
timing = {"scene": args.scene, "views": S, "resolution": [int(W), int(H)], "camera_index": cam,
          "gaussians": int(splats["means"][0].shape[0]), "motion": args.motion, "frames": len(ms),
          "load_s": round(load_s, 2), "inference_s": round(infer_s, 3),
          "render_ms_median": round(float(np.median(ms)), 2), "render_ms_p95": round(float(np.percentile(ms, 95)), 2),
          "render_ms_max": round(float(ms.max()), 2), "render_fps_median": round(float(1000 / np.median(ms)), 1),
          "gpu": torch.cuda.get_device_name(0), "peak_vram_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
          "enable_bf16": args.bf16, "use_position": args.use_position, "pos_scale": args.pos_scale,
          "realtime": realtime, "emit": args.emit,
          "reference_median_depth_scene_units": round(float(np.median(depth_frames[0][depth_frames[0] > 0])), 3),
          "input_camera_spread_scene_units": round(float(torch.linalg.norm(
              predictions["camera_poses"][0, :, :3, 3].float() - c2w_ref[:3, 3], dim=-1).max()), 3)}
json.dump(timing, open(out / "timing.json", "w"), indent=2)
print(json.dumps(timing, indent=2))
