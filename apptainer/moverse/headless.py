"""MoVerse stage III without the browser: load the web server's own pipeline, then drive its camera.

The script imports world_engine/server_pano_gs.py, loads the model and the scene exactly as the
server's main() does (same arguments as run_sh/run_web_server_pano_gs.sh), and calls the server's
per-step function _run_pipeline_step(). Only the camera input differs: instead of the browser's
accumulated WASD/mouse deltas, each frame gets an absolute pose (yaw, pitch, position).

Pose convention (checked with `poses`): yaw_deg + = turn right, pitch_deg + = look up, from level;
pos_m = [right, up, forward] in metres, in the frame of the starting heading. The scene's starting
camera is identity (alcove has no camera_position in scenes_gs.yaml). In MoVerse's world frame
(OpenCV-style: x right, y down, z forward) that is CameraController._total_yaw = yaw,
_total_pitch = -pitch, camera centre = [right, -up, forward] * --pos-scale.

Modes (paths are inside the container; run with apptainer/run_moverse.sh):
  poses   render-only check of the pose convention: scaffold renders at a few poses plus the
          image shift between them -> <out>/poses.png, poses.json
  smoke   a short session (--steps chunks) with a slow right turn -> <out>/gen.mp4, render.mp4,
          frames, smoke.json
  bench   warmup, then a sustained session of --steps chunks along a scripted camera path ->
          <out>/<gpu>_<variant>.json (load time, per-chunk latency, fps, peak VRAM)
  head    live replay of a head trace (motion.json from docker/phone/headset_to_actions.py) on the
          real clock: each chunk uses the head poses up to the moment it starts, as the server's
          ControlAccumulator would -> <out>/gen.mp4, render.mp4, stream.json, timing.json, and
          lossless.mkv + lossless.json (every displayed frame losslessly, with time and pose, for
          stability/warp_error.py; written after the replay)

    apptainer/run_moverse.sh python - head --motion /phone/a100/alyx-p43-0500/motion.json \
        --out /phone/a100/alyx-p43-0500/moverse < apptainer/moverse/headless.py
"""
import argparse
import json
import math
import os
import socket
import subprocess
import sys
import queue
import struct
import threading
import time
from datetime import datetime

p = argparse.ArgumentParser()
p.add_argument("mode", choices=["poses", "smoke", "bench", "head"])
p.add_argument("--out", required=True, help="output folder")
p.add_argument("--scene", default="alcove")
p.add_argument("--no-taehv", action="store_true",
               help="decode with the full Wan VAE instead of TAEHV (upstream's script uses --taehv)")
p.add_argument("--steps", type=int, default=60, help="chunks in the measured session (smoke, bench)")
p.add_argument("--warmup", type=int, default=6, help="chunks in a throwaway session before measuring")
p.add_argument("--motion", help="motion.json (head mode)")
p.add_argument("--emit", help="head mode: also hand every frame to the post-processing on this GPU through this FIFO")
p.add_argument("--pos-scale", type=float, default=1.0, help="scene units per metre of head motion")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--variant", help="name for the benchmark JSON (default: taehv or wan-vae)")
args = p.parse_args()

os.chdir("/app")
sys.path.insert(0, "/app")
os.makedirs(args.out, exist_ok=True)
variant = args.variant or ("wan-vae" if args.no_taehv else "taehv")

# The server's own command line (run_sh/run_web_server_pano_gs.sh); stage I-II paths omitted,
# they are only read by "Create New Scene".
server_argv = ["server_pano_gs.py",
               "--config_path", "configs/inference/cond_inference_multi.yaml",
               "--scenes_config", "world_engine/scenes_gs.yaml",
               "--translation_step", "0.02", "--rotation_step_deg", "0.05", "--render_fov_deg", "85",
               "--show_render", "--taehv_checkpoint", "checkpoints/taew2_1.pth",
               "--host", "127.0.0.1", "--port", "8889"]
if not args.no_taehv:
    server_argv.append("--taehv")
sys.argv = server_argv

import numpy as np  # noqa: E402
import torch  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

import world_engine.server_pano_gs as srv  # noqa: E402


# ── nvidia-smi peak memory (whole GPU; the shared GPU lock keeps other jobs off it) ───────────
class SmiPeak:
    def __init__(self):
        self.peak = 0
        self.proc = subprocess.Popen(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits",
                                      "-lms", "200"], stdout=subprocess.PIPE, text=True)
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for line in self.proc.stdout:
            try:
                self.peak = max(self.peak, int(line.strip()))
            except ValueError:
                pass

    def reset(self):
        self.peak = 0

    def stop(self):
        self.proc.terminate()


smi = SmiPeak() if args.mode != "poses" else None
GiB = 1024 ** 3

# ── load, as server_pano_gs.main() does ──────────────────────────────────────────────────────
sargs = srv.parse_args()
srv._server_args = sargs
config = OmegaConf.merge(OmegaConf.load(os.path.join(srv.ROOT_DIR, "configs/default_config.yaml")),
                         OmegaConf.load(sargs.config_path))
if hasattr(config, "denoising_step_lists") and not hasattr(config, "denoising_step_list"):
    OmegaConf.update(config, "denoising_step_list", list(config.denoising_step_lists[0]))
srv._config = config
torch.manual_seed(args.seed)

timing = {}
if args.mode != "poses":
    t0 = time.perf_counter()
    srv._load_pipeline(sargs, config)
    torch.cuda.synchronize()
    timing["load_model_s"] = time.perf_counter() - t0
srv._load_scenes(sargs)
t0 = time.perf_counter()
srv._prewarm_scenes()
timing["load_scene_s"] = time.perf_counter() - t0
if args.mode != "poses":
    t0 = time.perf_counter()
    srv._preencode_prompts()
    torch.cuda.synchronize()
    timing["prompt_encode_s"] = time.perf_counter() - t0
else:
    srv._pipeline = None
    for s in srv._scenes:      # no text encoder in this mode; the session only needs the renderer
        s.cond_dict = {}
session = srv._init_scene_session("headless", args.scene)
cam = session.camera
dev, dtype = srv._device, srv._dtype
yaw0, pitch0 = cam._total_yaw, cam._total_pitch
R0 = cam.w2c[:3, :3].clone()
C0 = -(R0.T @ cam.w2c[:3, 3])
# Horizontal axes of the starting heading in world coordinates (y is down in MoVerse's frame).
c, s_ = math.cos(math.radians(yaw0)), math.sin(math.radians(yaw0))
AX_RIGHT = torch.tensor([c, 0.0, -s_], device=cam.device)
AX_UP = torch.tensor([0.0, -1.0, 0.0], device=cam.device)
AX_FWD = torch.tensor([s_, 0.0, c], device=cam.device)


def set_pose(yaw_deg, pitch_deg, pos_m):
    """Absolute pose -> the controller's w2c, using CameraController's own rotation code."""
    cam._total_yaw = yaw0 + yaw_deg
    cam._total_pitch = max(-cam.MAX_PITCH, min(cam.MAX_PITCH, pitch0 - pitch_deg))
    cam._rebuild_rotation()
    C = C0 + args.pos_scale * (pos_m[0] * AX_RIGHT + pos_m[1] * AX_UP + pos_m[2] * AX_FWD)
    cam.w2c[:3, 3] = -cam.w2c[:3, :3] @ C
    return cam.w2c


class PoseFeeder:
    """Stands in for the CameraController inside srv._run_pipeline_step: that function calls
    update_from_vectors() once per frame; here each call jumps to the next queued pose."""

    def __init__(self):
        self.translation_step = cam.translation_step
        self.rotation_step_deg = cam.rotation_step_deg
        self.intrinsics = cam.intrinsics
        self.queue = []

    @property
    def w2c(self):
        return cam.w2c

    def update_from_vectors(self, move_local, look_delta):
        return set_pose(*self.queue.pop(0))


feeder = PoseFeeder()


def render(yaw, pitch, pos):
    with torch.no_grad():
        w2c = set_pose(yaw, pitch, pos).clone()
        rgb = session.renderer.render_single(w2c, cam.intrinsics)
    return (rgb.clamp(0, 1) * 255).byte().cpu().numpy()


def to_u8(pix):                        # [1, T, 3, H, W] in [0, 1] -> list of HxWx3 uint8
    return [(f.permute(1, 2, 0).float().clamp(0, 1) * 255).byte().numpy() for f in pix[0]]


def write_mp4(path, frames, fps=16):
    h, w = frames[0].shape[:2]
    enc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
                            "-r", str(fps), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "17",
                            "-movflags", "+faststart", path], stdin=subprocess.PIPE)
    for f in frames:
        enc.stdin.write(np.ascontiguousarray(f).tobytes())
    enc.stdin.close()
    assert enc.wait() == 0, "ffmpeg failed"


def write_ffv1(path, frames, fps=16):
    """Lossless copy (FFV1, RGB: decodes to the exact pixels) for stability/warp_error.py."""
    h, w = frames[0].shape[:2]
    enc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
                            "-r", str(fps), "-i", "-", "-c:v", "ffv1", "-level", "3", "-g", "1", "-pix_fmt", "bgr0",
                            path], stdin=subprocess.PIPE)
    for f in frames:
        enc.stdin.write(np.ascontiguousarray(f).tobytes())
    enc.stdin.close()
    assert enc.wait() == 0, "ffmpeg failed"


def new_session():
    """What the server does on 'Start denoising': reset KV caches and VAE caches."""
    srv._pipeline.initialize_streaming(batch_size=1, device=dev, dtype=dtype,
                                       conditional_dict=session.cond_dict,
                                       num_frames_for_cache=getattr(config, "num_frames", 21))


def step(step_idx, poses):
    """One server step (1 frame for step 1, else 4) at the given poses; timed like the server's
    generation loop, including the copy of the frames to the CPU."""
    feeder.queue = list(poses)
    t0 = time.perf_counter()
    with srv._pipeline_lock:
        gen, rnd, tm = srv._run_pipeline_step(step_idx=step_idx, camera=feeder, renderer=session.renderer,
                                              pipeline=srv._pipeline, device=dev, dtype=dtype,
                                              per_frame_move=[0.0, 0.0, 0.0], per_frame_look=[0.0, 0.0])
    gen_cpu = gen.cpu()
    rnd_cpu = ((rnd.clamp(-1, 1) * 0.5 + 0.5)).cpu()
    wall = time.perf_counter() - t0
    assert not feeder.queue, "pose queue not consumed"
    return gen_cpu, rnd_cpu, tm, wall


def tm_dict(tm, wall):
    return {"frames": tm.frames_out, "render_ms": round(tm.render_ms, 2), "vae_enc_ms": round(tm.vae_enc_ms, 2),
            "dit_ms": round(tm.dit_ms, 2), "vae_dec_ms": round(tm.vae_dec_ms, 2), "server_total_ms": round(tm.total_ms, 2),
            "wall_ms": round(1000 * wall, 2),
            "alloc_gib": round(torch.cuda.memory_allocated() / GiB, 3),
            "reserved_gib": round(torch.cuda.memory_reserved() / GiB, 3)}


def stats(xs):
    xs = np.asarray(xs, float)
    return {"median": round(float(np.median(xs)), 4), "p95": round(float(np.percentile(xs, 95)), 4),
            "mean": round(float(xs.mean()), 4), "min": round(float(xs.min()), 4), "max": round(float(xs.max()), 4)}


startup_peak = {}


def start_session_measurement():
    """Record the peak memory of startup + warmup, then reset the counters for the session."""
    torch.cuda.synchronize()
    time.sleep(0.5)
    startup_peak.update({"torch_max_allocated_gib": round(torch.cuda.max_memory_allocated() / GiB, 3),
                         "torch_max_reserved_gib": round(torch.cuda.max_memory_reserved() / GiB, 3),
                         "nvidia_smi_max_used_mib": smi.peak})
    torch.cuda.reset_peak_memory_stats()
    smi.reset()


def session_peak():
    time.sleep(0.5)
    return {"torch_max_allocated_gib": round(torch.cuda.max_memory_allocated() / GiB, 3),
            "torch_max_reserved_gib": round(torch.cuda.max_memory_reserved() / GiB, 3),
            "nvidia_smi_max_used_mib": smi.peak,
            "startup_and_warmup": startup_peak}


def info():
    return {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "host": socket.gethostname(),
            "time": datetime.now().isoformat(timespec="seconds"), "scene": args.scene,
            "resolution": f"{session.renderer.width}x{session.renderer.height}",
            "decoder": "Wan VAE" if args.no_taehv else "TAEHV (taew2_1.pth)",
            "settings": {"config": sargs.config_path, "denoising_steps": [int(x) for x in config.denoising_step_list],
                         "local_attn_size": int(config.model_kwargs.local_attn_size), "memrope": True,
                         "render_fov_deg": sargs.render_fov_deg, "dtype": "bfloat16", "seed": args.seed,
                         "pos_scale": args.pos_scale}}


def scripted_pose(i, n):
    """Bench/smoke camera path: a slow look around (yaw ±30°, pitch ±8°) while drifting forward."""
    u = i / max(1, n)
    return (30 * math.sin(2 * math.pi * u), 8 * math.sin(4 * math.pi * u), [0.0, 0.0, 0.3 * u])


# ── modes ────────────────────────────────────────────────────────────────────────────────────
if args.mode == "poses":
    import cv2
    from PIL import Image, ImageDraw
    tests = [("start", 0, 0, [0, 0, 0]), ("yaw +10 (right)", 10, 0, [0, 0, 0]), ("yaw -10 (left)", -10, 0, [0, 0, 0]),
             ("pitch +10 (up)", 0, 10, [0, 0, 0]), ("pitch -10 (down)", 0, -10, [0, 0, 0]),
             ("yaw +30", 30, 0, [0, 0, 0]), ("pitch +30", 0, 30, [0, 0, 0]),
             ("forward 0.3 m", 0, 0, [0, 0, 0.3]), ("right 0.3 m", 0, 0, [0.3, 0, 0]), ("up 0.3 m", 0, 0, [0, 0.3, 0])]
    imgs = {name: render(y, pi, pos) for name, y, pi, pos in tests}
    gray = {k: cv2.cvtColor(v, cv2.COLOR_RGB2GRAY).astype(np.float32) for k, v in imgs.items()}
    res = {}
    for name in imgs:
        (dx, dy), resp = cv2.phaseCorrelate(gray["start"], gray[name])
        res[name] = {"image_shift_px": [round(dx, 1), round(dy, 1)], "response": round(resp, 3)}
    # Turning right moves the scene left in the image (dx < 0); looking up moves it down (dy > 0).
    # Moving right or up shifts nearby content left or down too (parallax), by less.
    checks = {"yaw + turns right": res["yaw +10 (right)"]["image_shift_px"][0] < -5,
              "yaw - turns left": res["yaw -10 (left)"]["image_shift_px"][0] > 5,
              "pitch + looks up": res["pitch +10 (up)"]["image_shift_px"][1] > 5,
              "pitch - looks down": res["pitch -10 (down)"]["image_shift_px"][1] < -5,
              "pos right moves right": res["right 0.3 m"]["image_shift_px"][0] < 0,
              "pos up moves up": res["up 0.3 m"]["image_shift_px"][1] > 0}
    W, H = 416, 240
    sheet = Image.new("RGB", (W * 5, (H + 22) * 2), (0, 0, 0))
    d = ImageDraw.Draw(sheet)
    for k, name in enumerate(imgs):
        x, y = (k % 5) * W, (k // 5) * (H + 22)
        sheet.paste(Image.fromarray(imgs[name]).resize((W, H)), (x, y + 22))
        sh = res[name]["image_shift_px"]
        d.text((x + 6, y + 4), f"{name}  shift {sh[0]:+.0f},{sh[1]:+.0f} px", fill=(255, 255, 255))
    sheet.save(os.path.join(args.out, "poses.png"))
    out = {**info(), "fx_px": round(float(cam.intrinsics[0, 0]), 1), "poses": res, "checks": checks}
    json.dump(out, open(os.path.join(args.out, "poses.json"), "w"), indent=1)
    print(json.dumps({"checks": checks, "poses": res}))
    sys.exit(0 if all(checks.values()) else 1)

if args.mode in ("smoke", "bench"):
    # Throwaway warmup session (first-use CUDA/cuDNN setup), then the measured session.
    new_session()
    for k in range(1, args.warmup + 1):
        step(k, [scripted_pose(0, 1)] * (1 if k == 1 else 4))
    start_session_measurement()
    new_session()
    gens, rnds, per_step = [], [], []
    for k in range(1, args.steps + 1):
        nf = 1 if k == 1 else 4
        poses = [scripted_pose(4 * (k - 1) + j, 4 * args.steps) for j in range(nf)]
        g, r, tm, wall = step(k, poses)
        per_step.append({"step": k, **tm_dict(tm, wall)})
        if args.mode == "smoke" or k <= 40:
            gens += to_u8(g)
            rnds += to_u8(r)
        print(f"[{args.mode}] step {k:3d}: {nf} frames in {1000 * wall:6.1f} ms "
              f"(render {tm.render_ms:.1f}, enc {tm.vae_enc_ms:.1f}, dit {tm.dit_ms:.1f}, dec {tm.vae_dec_ms:.1f})")
    chunk = [s for s in per_step if s["step"] > 1]            # 4-frame chunks
    wall = [s["wall_ms"] / 1000 for s in chunk]
    out = {"model": "MoVerse stage III (Self-Forcing Wan2.1-T2V-1.3B + Gaussian scaffold)", "variant": variant,
           **info(),
           "load_s": {k: round(v, 2) for k, v in timing.items()},
           "warmup_chunks": args.warmup, "chunks": args.steps,
           "first_step": per_step[0],
           "frames_per_chunk": 4,
           "chunk_latency_s": stats(wall),
           "frame_latency_s": stats([w / 4 for w in wall]),
           "fps": {"median": round(4 / float(np.median(wall)), 2),
                   "sustained": round(4 * len(wall) / float(np.sum(wall)), 2)},
           "stage_ms_median": {k: round(float(np.median([s[k] for s in chunk])), 2)
                               for k in ("render_ms", "vae_enc_ms", "dit_ms", "vae_dec_ms")},
           "peak_vram": session_peak(),
           "excluded": "model load, scene load and prompt encoding (one-time, before the session); the warmup "
                       "session; JPEG encoding and websocket transfer to a browser",
           "per_step": per_step}
    smi.stop()
    if args.mode == "smoke":
        write_mp4(os.path.join(args.out, "gen.mp4"), gens)
        write_mp4(os.path.join(args.out, "render.mp4"), rnds)
        fdir = os.path.join(args.out, "frames")
        os.makedirs(fdir, exist_ok=True)
        from PIL import Image
        for i in (0, len(gens) // 2, len(gens) - 1):
            Image.fromarray(np.concatenate([rnds[i], gens[i]], 1)).save(os.path.join(fdir, f"render_gen_{i:04d}.jpg"))
        name = "smoke.json"
    else:
        write_mp4(os.path.join(args.out, f"bench_{variant}_gen.mp4"), gens)
        gpu = torch.cuda.get_device_name(0).lower().replace("nvidia ", "").replace(" ", "-")
        name = f"{gpu}_{variant}.json"
    json.dump(out, open(os.path.join(args.out, name), "w"), indent=1)
    print(json.dumps({k: out[k] for k in ("variant", "gpu", "resolution", "load_s", "chunk_latency_s", "fps",
                                          "stage_ms_median", "peak_vram")}))
    sys.exit(0)

# ── head: live replay on the real clock ──────────────────────────────────────────────────────
mo = json.load(open(args.motion))
mt = np.asarray(mo["t"], float)
myaw, mpitch, mpos = np.asarray(mo["yaw_deg"], float), np.asarray(mo["pitch_deg"], float), np.asarray(mo["pos_m"], float)
T_END = float(mt[-1])


def head_pose(t):
    t = min(max(t, 0.0), T_END)
    return (float(np.interp(t, mt, myaw)), float(np.interp(t, mt, mpitch)),
            [float(np.interp(t, mt, mpos[:, i])) for i in range(3)])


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


em = Emitter(args.emit, {"model": "moverse", "mode": "streaming", "native_fps": 16,
                         "width": session.renderer.width, "height": session.renderer.height,
                         "trace": os.path.basename(os.path.dirname(os.path.abspath(args.motion))),
                         "config": os.environ.get("CONFIG", "")}) if args.emit else None

# Warmup session at the starting pose, as if the server had been running; then the live session.
new_session()
for k in range(1, args.warmup + 1):
    step(k, [head_pose(0)] * (1 if k == 1 else 4))
start_session_measurement()
new_session()

gens, rnds, per_step, head_t, ready_raw = [], [], [], [], []
clock0 = time.perf_counter()
if em:
    em.begin(clock0)
prev = 0.0
k = 0
while prev < T_END:
    k += 1
    t_start = time.perf_counter() - clock0          # input available now = head poses up to t_start
    nf = 1 if k == 1 else 4
    # The server spreads the input gathered since the last step evenly over this step's frames;
    # here each frame takes the head pose at the matching time between the two step starts.
    ts = [min(t_start, T_END)] if k == 1 else [min(prev + (j + 1) / nf * (t_start - prev), T_END) for j in range(nf)]
    g, r, tm, wall = step(k, [head_pose(t) for t in ts])
    t_done = time.perf_counter() - clock0
    new = to_u8(g)
    gens += new
    rnds += to_u8(r)
    if em:
        em.put(new, ts, t_done)
    head_t += ts
    ready_raw += [t_done] * nf
    per_step.append({"step": k, "start_s": round(t_start, 4), "done_s": round(t_done, 4),
                     "head_t_s": [round(t, 4) for t in ts], **tm_dict(tm, wall)})
    print(f"[head] step {k:3d}: head t {ts[0]:5.2f}-{ts[-1]:5.2f} s, ready at {t_done:6.2f} s ({1000 * wall:.0f} ms)")
    prev = min(t_start, T_END)
time.sleep(0.5)
if em:
    em.close()
smi.stop()

# Display times as the server's _frame_sender paces them: all frames of a step are ready together;
# frames go out at least target_interval apart, target_interval = clamp(0.85 * last_step_ms / 4,
# 40 ms, 500 ms), and a frame waits only if it would be more than 10 ms early.
shown, last_send, i = [], -1e9, 0
for s in per_step:
    ti = max(min(s["server_total_ms"] / 4 / 1000 * 0.85, 0.50), 0.04)
    for _ in range(s["frames"]):
        t = ready_raw[i]
        wait = ti - (t - last_send)
        if wait > 0.01:
            t += wait
        shown.append(t)
        last_send = t
        i += 1

write_mp4(os.path.join(args.out, "gen.mp4"), gens)
write_mp4(os.path.join(args.out, "render.mp4"), rnds)
# Every displayed frame losslessly, in display order, with its time and the pose it was made for.
write_ffv1(os.path.join(args.out, "lossless.mkv"), gens)
json.dump({"video": "lossless.mkv", "size": [gens[0].shape[1], gens[0].shape[0]],
           "native_size": [gens[0].shape[1], gens[0].shape[0]], "fps": 16,
           "notes": "generated frames in display order; t = head time the frame's pose comes from, "
                    "ready_s = display time (server pacing); pose = scaffold camera from the head trace",
           "frames": [{"t": round(ht, 4), "ready_s": round(sh, 4),
                       "pose": dict(zip(("yaw_deg", "pitch_deg"), [round(v, 3) for v in head_pose(ht)[:2]]),
                                    pos_m=[round(v, 4) for v in head_pose(ht)[2]])}
                      for ht, sh in zip(head_t, shown)]},
          open(os.path.join(args.out, "lossless.json"), "w"), indent=1)
chunk = [s for s in per_step if s["step"] > 1]
med = float(np.median([s["wall_ms"] for s in chunk])) / 1000
motion_rel = os.path.relpath(os.path.abspath(args.motion), os.path.abspath(args.out))
stream = {"model": "MoVerse",
          "label": f"{torch.cuda.get_device_name(0).replace('NVIDIA ', '')}, "
                   f"{session.renderer.width}x{session.renderer.height}, 4 frames per {med:.2f} s chunk"
                   + ("" if args.no_taehv else ", TAEHV decoder"),
          "motion": motion_rel,
          "video": "gen.mp4",
          "frame_ready_s": [round(t, 4) for t in shown],
          "frame_head_t_s": [round(t, 4) for t in head_t],
          "startup_s": round(timing["load_model_s"] + timing["load_scene_s"] + timing["prompt_encode_s"], 1),
          "notes": f"alcove scaffold; head yaw/pitch/position set the scaffold camera; frames paced as the web client"}
json.dump(stream, open(os.path.join(args.out, "stream.json"), "w"), indent=1)
lag = np.asarray(shown) - np.asarray(head_t)
out = {"model": "MoVerse stage III", "variant": f"head-{variant}", **info(), "motion": args.motion,
       "load_s": {k2: round(v, 2) for k2, v in timing.items()}, "warmup_chunks": args.warmup,
       "steps": len(per_step), "frames": len(gens),
       "chunk_latency_s": stats([s["wall_ms"] / 1000 for s in chunk]),
       "fps_while_streaming": round(len(gens) / (ready_raw[-1] - ready_raw[0]), 2),
       "first_frame_ready_s": round(shown[0], 3),
       "last_frame_ready_s": round(shown[-1], 3),
       "lag_display_minus_head_s": stats(lag),
       "peak_vram": session_peak(),
       "excluded": "model load, scene load, prompt encoding and the warmup session (before t = 0); "
                   "JPEG encoding and websocket transfer",
       "per_step": per_step}
json.dump(out, open(os.path.join(args.out, "timing.json"), "w"), indent=1)
print(json.dumps({k2: out[k2] for k2 in ("steps", "frames", "chunk_latency_s", "fps_while_streaming",
                                          "first_frame_ready_s", "last_frame_ready_s", "lag_display_minus_head_s",
                                          "peak_vram")}))
