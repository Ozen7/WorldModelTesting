"""Time Matrix-Game 2.0 streaming generation on this GPU.

Runs the upstream interactive pipeline unchanged, with a fixed action script in place
of keyboard input, and times each step: action in -> new frames decoded. Each step is
split into the diffusion model (3 denoising passes + 1 KV-cache update) and the VAE
decoder. Writing the preview mp4 (which upstream re-encodes from the start every step)
is timed separately and is not counted as generation.

Run from docker/ (the script arrives on stdin, so it needs no image rebuild):
    docker compose run --rm -T matrix-game-2 python - < matrix-game-2/benchmark.py
    Get-Content matrix-game-2/benchmark.py | docker compose run --rm -T matrix-game-2 python -
Options go after the "-", e.g. `python - --steps 19 --max-frames 60`.
Results: outputs/matrix-game-2/benchmarks/<gpu>_<time>.json
With --lossless, the final clean video (upstream's <image>.mp4 frames, no key/mouse icons) is also
written losslessly to <out>/lossless.mkv (FFV1, RGB: the exact pixels) with lossless.json (per
frame: the head time it shows and the head pose it was steered toward, from --actions) for
stability/warp_error.py. Upstream hands those frames to its writer after the timed steps, so
nothing timed changes.
"""
import argparse
import builtins
import json
import os
import platform
import re
import statistics
import subprocess
import sys
import time

import torch

sys.path.insert(0, "/app")
import inference_streaming  # noqa: E402  (upstream entry point; importing it runs nothing)
import pipeline.causal_inference as ci  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--image", default="demo_images/universal/0000.png")
p.add_argument("--steps", type=int, default=15, help="steps to generate (max = max-frames / 3)")
p.add_argument("--max-frames", type=int, default=60, help="--max_num_output_frames")
p.add_argument("--weights", default="/weights/Matrix-Game-2.0")
p.add_argument("--out", default="/outputs/benchmarks")
p.add_argument("--offload-encoders", action="store_true",
               help="move the VAE encoder + CLIP (only used for the start image) to CPU before step 1")
p.add_argument("--actions", help="actions.json (e.g. from phone/headset_to_actions.py) instead of the fixed "
                                 "script: per step, a mouse [pitch, yaw] or one [pitch, yaw] per frame, and "
                                 "a keyboard [W, S, A, D] or one per frame (values may be fractional)")
p.add_argument("--lossless", action="store_true", help="also write lossless.mkv + lossless.json (see above)")
args = p.parse_args()

# Camera key, movement key per step: walk, turn while walking, strafe, look up/down.
ACTIONS = [("u", "w"), ("u", "w"), ("l", "w"), ("l", "w"), ("j", "w"), ("j", "a"),
           ("u", "d"), ("i", "q"), ("k", "s"), ("u", "w")]
CAM = {"i": [0.1, 0], "k": [-0.1, 0], "j": [0, -0.1], "l": [0, 0.1], "u": [0, 0]}
KEY = {"w": [1, 0, 0, 0], "s": [0, 1, 0, 0], "a": [0, 0, 1, 0], "d": [0, 0, 0, 1], "q": [0, 0, 0, 0]}
if args.actions:
    with open(args.actions) as f:
        PLAN = [(s["label"], s["mouse"], s["keyboard"]) for s in json.load(f)["steps"]]
    args.steps = min(args.steps, len(PLAN)) if "--steps" in sys.argv else len(PLAN)
else:
    PLAN = [(cam.upper() + key.upper(), CAM[cam], KEY[key]) for cam, key in ACTIONS]


def now():
    torch.cuda.synchronize()
    return time.perf_counter()


steps = []          # one dict per generated step
t_mark = {}


class Timed(torch.nn.Module):
    """Wraps a submodule and adds its synchronized wall time to the current step."""

    def __init__(self, inner, field):
        super().__init__()
        self.inner, self.field = inner, field

    def forward(self, *a, **k):
        t = now()
        out = self.inner(*a, **k)
        dt = now() - t
        if steps:
            steps[-1][self.field] += dt
            steps[-1][self.field + "_calls"] += 1
            if self.field == "vae_s":
                steps[-1]["done"] = time.perf_counter()
                steps[-1]["frames"] = out[0].shape[1]
                steps[-1]["alloc_gib"] = torch.cuda.memory_allocated() / 2**30
                steps[-1]["reserved_gib"] = torch.cuda.memory_reserved() / 2**30
        return out

    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.inner, name)


def scripted_action(mode="universal"):
    i = len(steps)
    label, mouse, keyboard = PLAN[i % len(PLAN)]
    steps.append({"step": i + 1, "action": label, "start": now(),
                  "dit_s": 0.0, "dit_s_calls": 0, "vae_s": 0.0, "vae_s_calls": 0, "write_s": 0.0})
    if i == 0:
        t_mark["first_action"] = steps[-1]["start"]
        if args.offload_encoders:
            game.vae.to("cpu", game.weight_dtype)
            torch.cuda.empty_cache()
            steps[-1]["start"] = now()
    return {"mouse": torch.tensor(mouse, dtype=torch.float32).cuda(),
            "keyboard": torch.tensor(keyboard, dtype=torch.float32).cuda()}


real_cond_current = ci.cond_current


def per_frame_cond_current(conditional_dict, current_start_frame, num_frame_per_block, replace=None, mode="universal"):
    """Upstream copies one [pitch, yaw] and one [W, S, A, D] over all frames of a step; also
    accept one per frame for either (key values may be fractional)."""
    if not isinstance(replace, dict):
        return real_cond_current(conditional_dict, current_start_frame, num_frame_per_block, replace, mode)
    per_frame = {k: v for k, v in replace.items() if k in ("mouse", "keyboard") and v.dim() == 2}
    if not per_frame:
        return real_cond_current(conditional_dict, current_start_frame, num_frame_per_block, replace, mode)
    first = {k: (v[0] if k in per_frame else v) for k, v in replace.items()}
    out = real_cond_current(conditional_dict, current_start_frame, num_frame_per_block, first, mode)
    final = 1 + 4 * (current_start_frame + num_frame_per_block - 1)
    expected = 1 + 4 * (num_frame_per_block - 1) if current_start_frame == 0 else 4 * num_frame_per_block
    for k, v in per_frame.items():
        assert len(v) == expected, f"step needs {expected} per-frame {k} values, got {len(v)}"
        # the step's slice of the condition returned above is a view, so this reaches it too
        conditional_dict[f"{k}_cond"][:, final - len(v): final] = v[None].to(conditional_dict[f"{k}_cond"].dtype)
    return out


real_process_video = ci.process_video


final_video = {}


def timed_process_video(*a, **k):
    t = time.perf_counter()
    if k.get("process_icon") is False and not str(a[1]).endswith("_current.mp4"):
        final_video["frames"] = a[0]   # upstream's clean full video (a fresh uint8 copy it made for this call)
    real_process_video(*a, **k)
    if steps and "done" in steps[-1] and len(steps) <= args.steps and not t_mark.get("final"):
        steps[-1]["write_s"] += time.perf_counter() - t


def scripted_input(prompt=""):
    if "image path" in prompt:
        return args.image
    if "Continue" in prompt:
        if len(steps) >= args.steps:
            t_mark["final"] = True
            return "n"
        return ""
    return "n"


ci.get_current_action = scripted_action
ci.cond_current = per_frame_cond_current
ci.process_video = timed_process_video
builtins.input = scripted_input

cache_files = sum(len(f) for _, _, f in os.walk(os.environ.get("TORCHINDUCTOR_CACHE_DIR", "/cache/inductor")))
run_args = argparse.Namespace(
    config_path="configs/inference_yaml/inference_universal.yaml",
    checkpoint_path=f"{args.weights}/base_distilled_model/base_distill.safetensors",
    pretrained_model_path=args.weights, output_folder=args.out,
    max_num_output_frames=args.max_frames, seed=0)
os.makedirs(args.out, exist_ok=True)

t0 = time.perf_counter()
game = inference_streaming.InteractiveGameInference(run_args)
load_s = time.perf_counter() - t0
game.pipeline.generator = Timed(game.pipeline.generator, "dit_s")
game.pipeline.vae_decoder = Timed(game.pipeline.vae_decoder, "vae_s")
mode = game.config.pop("mode")

torch.cuda.reset_peak_memory_stats()
t_gen = now()
game.generate_videos(mode)
t_end = time.perf_counter()

final_write_s = t_end - steps[-1]["done"] - steps[-1]["write_s"]  # icon + full video after the loop
for s in steps:
    s["latency_s"] = s.pop("done") - s.pop("start")
    s["fps"] = s["frames"] / s["latency_s"]
    s["ms_per_dit_call"] = 1000 * s["dit_s"] / max(s["dit_s_calls"], 1)

steady = steps[2:] if len(steps) > 3 else steps[1:]
gpu = torch.cuda.get_device_name(0)
driver = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                        capture_output=True, text=True).stdout.strip()
med = lambda key, rows=steady: statistics.median(r[key] for r in rows)  # noqa: E731
summary = {
    "model": "Matrix-Game 2.0 universal distilled",
    "gpu": gpu, "driver": driver, "torch": torch.__version__, "host": platform.node(),
    "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
    "max_num_output_frames": args.max_frames, "steps": len(steps), "offload_encoders": args.offload_encoders,
    "compile_cache_files_at_start": cache_files,
    "load_s": round(load_s, 2),
    "prefill_s": round(t_mark["first_action"] - t_gen, 2),
    "first_step_latency_s": round(steps[0]["latency_s"], 3),
    "steady_state_from_step": steady[0]["step"],
    "steady_latency_s_median": round(med("latency_s"), 3),
    "steady_fps_median": round(med("fps"), 2),
    "steady_dit_s_median": round(med("dit_s"), 3),
    "steady_vae_s_median": round(med("vae_s"), 3),
    "steady_ms_per_dit_call_median": round(med("ms_per_dit_call"), 1),
    "preview_write_s_median": round(med("write_s"), 3),
    "final_video_write_s": round(final_write_s, 2),
    "peak_vram_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
    "per_step": [{k: (round(v, 4) if isinstance(v, float) else v) for k, v in s.items()} for s in steps],
}

print(f"\nMatrix-Game 2.0 on {gpu} (driver {driver}), {len(steps)} steps, "
      f"max_num_output_frames={args.max_frames}, compile cache files: {cache_files}")
print(f"model load {load_s:.1f} s | image encode + setup {summary['prefill_s']:.2f} s | "
      f"peak VRAM {summary['peak_vram_gib']} GiB")
print(f"{'step':>4} {'act':>4} {'frames':>6} {'latency s':>9} {'fps':>6} {'DiT s':>7} {'VAE s':>7} "
      f"{'mp4 s':>7} {'alloc GiB':>9} {'reserved':>8}")
for s in steps:
    print(f"{s['step']:>4} {s['action']:>4} {s['frames']:>6} {s['latency_s']:>9.3f} {s['fps']:>6.1f} "
          f"{s['dit_s']:>7.3f} {s['vae_s']:>7.3f} {s['write_s']:>7.3f} {s['alloc_gib']:>9.2f} {s['reserved_gib']:>8.2f}")
print(f"steady state (step {steady[0]['step']}+): {summary['steady_latency_s_median']:.3f} s per step, "
      f"{summary['steady_fps_median']:.1f} frames/s, DiT {summary['steady_dit_s_median']:.3f} s "
      f"({summary['steady_ms_per_dit_call_median']:.0f} ms per pass), VAE {summary['steady_vae_s_median']:.3f} s")

if args.lossless and "frames" in final_video:
    import numpy as np
    v = np.ascontiguousarray(final_video["frames"])
    n, h, w, _ = v.shape
    enc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
                            "-r", "12", "-i", "-", "-c:v", "ffv1", "-level", "3", "-g", "1", "-pix_fmt", "bgr0",
                            os.path.join(args.out, "lossless.mkv")], stdin=subprocess.PIPE)
    enc.stdin.write(v.tobytes())
    enc.stdin.close()
    assert enc.wait() == 0, "ffmpeg failed"
    head_t, head_deg, cam_deg = [], [], []
    if args.actions:
        with open(args.actions) as f:
            for st in json.load(f)["steps"][:len(steps)]:
                head_t += st.get("head_time_s", [])
                head_deg += st.get("head_deg", [])
                cam_deg += st.get("predicted_camera_deg", [])
    if len(head_t) != n:
        print(f"warning: {n} frames, {len(head_t)} head times in the actions file; poses left out", file=sys.stderr)
        head_t = head_deg = cam_deg = []
    frames_meta = []
    for i in range(n):
        m = {"t": round(head_t[i], 4) if head_t else round(i / 12, 4)}
        if head_deg:
            m["pose"] = {"head_pitch_deg": head_deg[i][0], "head_yaw_deg": head_deg[i][1],
                         "predicted_camera_pitch_deg": cam_deg[i][0], "predicted_camera_yaw_deg": cam_deg[i][1]}
        frames_meta.append(m)
    with open(os.path.join(args.out, "lossless.json"), "w") as f:
        json.dump({"video": "lossless.mkv", "size": [w, h], "native_size": [w, h], "fps": 12,
                   "notes": "generated frames in order (12 fps); t = head time the frame shows; the model has no "
                            "explicit camera, so pose is the head pose it was steered toward (and the camera "
                            "angle the calibrated mapping predicts)", "frames": frames_meta}, f, indent=1)
    summary["lossless"] = {"video": "lossless.mkv", "frames": n, "size": [w, h]}

slug = re.sub(r"[^a-z0-9]+", "-", gpu.lower()).strip("-")
path = os.path.join(args.out, f"{slug}_{time.strftime('%Y%m%d-%H%M%S')}.json")
with open(path, "w") as f:
    json.dump(summary, f, indent=2)
print(f"saved {path}")
