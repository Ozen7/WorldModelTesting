"""Run PanoWorld's generate_pano.py unchanged, with timing and memory probes around it.

Upstream code is not edited: this imports generate_pano as a module, wraps a few methods from
the outside (model construction, text encoding, each DiT forward, each scheduler step, VAE
encode/decode, SigLIP2 encoding, checkpoint loading) and samples nvidia-smi every 0.25 s. Every
probe synchronizes CUDA, which costs a little time per DiT forward. Writes a benchmark JSON, and
a lossless FFV1 copy (<name>.mkv) of every video upstream saves (after the timing ends).

    flock /bigtemp/bmz5ds/gpu.lock apptainer/run_panoworld.sh python - --variant quickstart \
        -- <generate_pano.py arguments> < apptainer/panoworld/profile_generate.py

Arguments before "--" are this script's; everything after goes to generate_pano.py.
"""
import argparse
import json
import os
import platform
import subprocess
import sys
import threading
import time

argv = sys.argv[1:]
cut = argv.index("--") if "--" in argv else len(argv)
p = argparse.ArgumentParser()
p.add_argument("--variant", required=True, help="name for the JSON, e.g. quickstart")
p.add_argument("--bench-dir", default="/outputs/benchmarks")
p.add_argument("--notes", default="")
args = p.parse_args(argv[:cut])
gen_args = argv[cut + 1:]

T0 = time.time()
sys.path.insert(0, os.getcwd())                       # /workspace: generate_pano.py and cosmos_predict2
import torch  # noqa: E402

# ---------------- nvidia-smi sampler (whole GPU; the shared lock keeps others off it) ----------------
smi = []


def sample_smi(stop):
    while not stop.is_set():
        try:
            out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True, timeout=5).stdout.split("\n")[0]
            used, util = (float(x) for x in out.split(","))
            smi.append((time.time() - T0, used, util))
        except Exception:
            pass
        stop.wait(0.25)


stop = threading.Event()
threading.Thread(target=sample_smi, args=(stop,), daemon=True).start()

events = []        # (name, phase, start_s, duration_s, extra)
phase = {"name": "setup", "i": 0}
step_marks = []    # (phase, t)
forwards = []      # (phase, duration)


def now():
    torch.cuda.synchronize()
    return time.time() - T0


def timed(name, fn, extra=None):
    def wrapper(*a, **kw):
        t = now()
        try:
            return fn(*a, **kw)
        finally:
            events.append({"name": name, "phase": phase["name"], "start_s": round(t, 3),
                           "s": round(now() - t, 3), **(extra or {})})
    return wrapper


import generate_pano  # noqa: E402
from cosmos_predict2._src.predict2.inference import video2world as v2w  # noqa: E402

V2W = v2w.Video2WorldInference
_orig_init = V2W.__init__


def init_wrapper(self, *a, **kw):
    t = now()
    torch.cuda.reset_peak_memory_stats()
    _orig_init(self, *a, **kw)
    events.append({"name": "load_pipeline", "phase": phase["name"], "start_s": round(t, 3), "s": round(now() - t, 3),
                   "experiment_opts": list(kw.get("experiment_opts") or []),
                   "offload": {k: kw.get(k) for k in ("offload_diffusion_model", "offload_text_encoder", "offload_tokenizer")},
                   "torch_peak_alloc_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2)})
    m = self.model
    m.decode = timed("vae_decode", m.decode)
    m.tokenizer.encode = timed("vae_encode", m.tokenizer.encode)
    sched = m.sample_scheduler
    _step = sched.step

    def step(*a, **kw):
        r = _step(*a, **kw)
        step_marks.append((phase["name"], now()))
        return r
    sched.step = step

    net = m.net
    st = {}

    def pre(_mod, _inp):
        st["t"] = now()

    def post(_mod, _inp, _out):
        forwards.append((phase["name"], now() - st["t"]))
    net.register_forward_pre_hook(pre)
    net.register_forward_hook(post)


V2W.__init__ = init_wrapper
V2W._get_data_batch_input = timed("text_encode_and_batch", V2W._get_data_batch_input)
_orig_gen = V2W.generate_vid2world
gen_peaks = []


def gen_wrapper(self, *a, **kw):
    phase["i"] += 1
    phase["name"] = {1: "step1_i2v_base", 2: "step5_pano"}.get(phase["i"], f"gen{phase['i']}")
    torch.cuda.reset_peak_memory_stats()
    t = now()
    step_marks.append((phase["name"] + ":start", t))
    out = _orig_gen(self, *a, **kw)
    gen_peaks.append({"phase": phase["name"], "s": round(now() - t, 2),
                      "resolution": kw.get("resolution"), "frames": kw.get("num_video_frames"), "steps": kw.get("num_steps"),
                      "torch_peak_alloc_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
                      "torch_peak_reserved_gib": round(torch.cuda.max_memory_reserved() / 2**30, 2)})
    phase["name"] = f"after_{phase['name']}"
    return out


V2W.generate_vid2world = gen_wrapper
generate_pano.encode_temporal_clip = timed("siglip2_load_and_encode", generate_pano.encode_temporal_clip)
_orig_load = torch.load


def load_wrapper(f, *a, **kw):
    t = time.time() - T0
    r = _orig_load(f, *a, **kw)
    events.append({"name": "torch_load", "phase": phase["name"], "file": str(f), "start_s": round(t, 3),
                   "s": round(time.time() - T0 - t, 3)})
    return r


torch.load = load_wrapper
generate_pano.torch.load = load_wrapper

# ---------------- config-only checkpoint lookups ----------------
# Building the model config imports every module in cosmos_predict2.experiments
# (configs/video2world/config.py: import_all_modules_from_package), and several training
# experiments there (cosmos_nemo_assets*, action, groot, multiview/waymo) call
# get_checkpoint_path() at import time only to fill in a fine-tuning `load_path`. Upstream would
# download each of those checkpoints (the pre-trained 2B, GR00T 2B and 14B, ...), none of which
# inference loads. With the weights offline, such a lookup raises; when it comes from an
# experiments module, this returns a placeholder path instead and records it. Every other
# lookup (the checkpoints the pipeline really loads) is untouched and still fails loudly.
import inspect  # noqa: E402

from cosmos_predict2._src.imaginaire.utils import checkpoint_db  # noqa: E402

_orig_get_checkpoint_path = checkpoint_db.get_checkpoint_path
config_only_lookups = []


def get_checkpoint_path(checkpoint_uri, *a, **kw):
    try:
        return _orig_get_checkpoint_path(checkpoint_uri, *a, **kw)
    except Exception as e:
        caller = inspect.stack()[1].filename
        if "/cosmos_predict2/experiments/" not in caller:
            raise
        config_only_lookups.append({"uri": checkpoint_uri, "module": caller.split("/workspace/")[-1],
                                    "error": type(e).__name__})
        print(f"[profile] config-only checkpoint not downloaded: {checkpoint_uri} ({caller.split('/workspace/')[-1]})",
              flush=True)
        return "not-downloaded:" + checkpoint_uri


checkpoint_db.get_checkpoint_path = get_checkpoint_path

# ---------------- lossless copies of the videos upstream saves ----------------
# Upstream writes its videos only as H.264 (lossy), which would add compression flicker to the
# stability metric (docs/plan.md). The wrapper keeps the exact uint8 frames upstream hands to its
# encoder (same conversion as save_img_or_video) in memory, and they are written as FFV1
# (<name>.mkv, RGB, decodes to exactly those pixels) after wall_s is taken, so no timing changes.
import numpy as np  # noqa: E402

_orig_save = generate_pano.save_img_or_video
lossless_pending = []


def save_img_or_video(sample, save_fp_wo_ext, fps=24, **kw):
    _orig_save(sample, save_fp_wo_ext, fps=fps, **kw)
    if isinstance(save_fp_wo_ext, str) and sample.ndim == 4 and sample.shape[1] > 1:
        x = sample.clamp(0, 1) if torch.is_floating_point(sample) else sample.float().div(255)
        frames = (x.cpu().float().numpy() * 255).astype(np.uint8).transpose(1, 2, 3, 0)  # T H W C, as upstream
        lossless_pending.append((save_fp_wo_ext + ".mkv", np.ascontiguousarray(frames), fps))


generate_pano.save_img_or_video = save_img_or_video


def write_lossless(path, frames, fps):
    t, h, w, _ = frames.shape
    enc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
                            "-r", str(fps), "-i", "-", "-c:v", "ffv1", "-level", "3", "-g", "1", "-pix_fmt", "bgr0",
                            path], stdin=subprocess.PIPE)
    enc.stdin.write(frames.tobytes())
    enc.stdin.close()
    assert enc.wait() == 0, f"ffmpeg failed for {path}"


# ---------------- run ----------------
sys.argv = ["generate_pano.py"] + gen_args
error = None
t_run = now()
try:
    generate_pano.main()
except BaseException as e:  # keep the partial profile (e.g. an OOM)
    error = f"{type(e).__name__}: {e}"[:2000]
    import traceback
    traceback.print_exc()
wall = time.time() - T0
stop.set()
lossless_videos = []
for path, frames, fps in lossless_pending:
    write_lossless(path, frames, fps)
    lossless_videos.append({"path": path, "frames": int(frames.shape[0]), "size": [int(frames.shape[2]), int(frames.shape[1])],
                            "fps": fps})
del lossless_pending

# ---------------- summarize ----------------
def per_step(name):
    marks = [t for ph, t in step_marks if ph == name]
    start = [t for ph, t in step_marks if ph == name + ":start"]
    fw = [d for ph, d in forwards if ph == name]
    if not marks:
        return None
    # the first step also includes moving the DiT to the GPU and preparing the batch; report it apart
    d = [b - a for a, b in zip(marks[:-1], marks[1:])]
    return {"steps": len(marks), "first_step_incl_setup_s": round(marks[0] - start[0], 3) if start else None,
            "per_step_s_median": round(sorted(d)[len(d) // 2], 3) if d else None,
            "per_step_s_mean": round(sum(d) / len(d), 3) if d else None,
            "denoise_total_s": round(marks[-1] - (start[0] if start else marks[0]), 2),
            "dit_forwards": len(fw), "dit_forward_s_median": round(sorted(fw)[len(fw) // 2], 3) if fw else None}


def smi_peak(t0=None, t1=None):
    vals = [u for t, u, _ in smi if (t0 is None or t >= t0) and (t1 is None or t <= t1)]
    return round(max(vals) / 1024, 2) if vals else None


phases = {}
for g in gen_peaks:
    ev = [e for e in events if e["phase"] == g["phase"]]
    phases[g["phase"]] = {**g, "denoise": per_step(g["phase"]),
                          "vae_decode_s": sum(e["s"] for e in ev if e["name"] == "vae_decode") or None,
                          "text_encode_and_batch_s": sum(e["s"] for e in ev if e["name"] == "text_encode_and_batch") or None}
props = torch.cuda.get_device_properties(0)


def ver(mod):
    try:
        return __import__(mod).__version__
    except Exception:
        return None


try:
    driver = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                            capture_output=True, text=True, timeout=10).stdout.strip()
except Exception:
    driver = None
result = {
    "model": "PanoWorld (panoworld_main, model_ema_bf16.pt) on Cosmos-Predict2.5-2B",
    "driver": driver,
    "variant": args.variant,
    "date": time.strftime("%Y-%m-%d %H:%M"),
    "gpu": props.name, "gpu_total_gib": round(props.total_memory / 2**30, 1),
    "host": platform.node(),
    "versions": {m: ver(m) for m in ("torch", "flash_attn", "transformers", "transformer_engine")},
    "generate_pano_args": gen_args,
    "error": error,
    "config_only_checkpoints_not_downloaded": config_only_lookups,
    "lossless_videos": lossless_videos,
    "wall_s": round(wall, 1),
    "wall_s_note": "process wall time from the profiler's start (imports, model loads, both diffusion passes, saving)",
    "phases": phases,
    "loads": [e for e in events if e["name"] in ("load_pipeline", "torch_load", "siglip2_load_and_encode")],
    "vae_encode_s": [e["s"] for e in events if e["name"] == "vae_encode"],
    "vae_decode_s": [e["s"] for e in events if e["name"] == "vae_decode"],
    "peak_vram_gib": {"nvidia_smi_whole_gpu": smi_peak(), "torch_max_allocated_by_phase": {k: v["torch_peak_alloc_gib"] for k, v in phases.items()},
                      "torch_max_reserved_by_phase": {k: v["torch_peak_reserved_gib"] for k, v in phases.items()}},
    "smi_trace_gib": [(round(t, 1), round(u / 1024, 2), int(z)) for t, u, z in smi[::4]],
    "notes": args.notes,
}
# generate_pano's own JSON (total_time_s, pano_gen_time_s) next to the video, if it got that far
out_dir = None
for i, a in enumerate(gen_args):
    if a == "--output_dir":
        out_dir = gen_args[i + 1]
if out_dir and os.path.isdir(out_dir):
    for f in sorted(os.listdir(out_dir)):
        if f.startswith("pano_v3_") and f.endswith(".json"):
            j = json.load(open(os.path.join(out_dir, f)))
            result["generate_pano_json"] = {k: j.get(k) for k in ("total_time_s", "pano_gen_time_s")}
            result["video"] = os.path.join(out_dir, f[:-5] + ".mp4")
os.makedirs(args.bench_dir, exist_ok=True)
gpu_tag = props.name.replace("NVIDIA ", "").replace(" ", "-").lower()
path = os.path.join(args.bench_dir, f"panoworld_{args.variant}_{gpu_tag}.json")
json.dump(result, open(path, "w"), indent=1)
print("[profile]", json.dumps({k: result[k] for k in ("variant", "error", "wall_s", "peak_vram_gib")}))
print("[profile] wrote", path)
sys.exit(1 if error else 0)
