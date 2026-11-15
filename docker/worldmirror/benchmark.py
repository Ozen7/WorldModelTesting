"""Time WorldMirror 2.0 on this GPU: model load, model inference across view counts and
resolutions, and the Gradio app's full request (sky/edge masks, GLB and .ply export).

Run from docker/ with the service up (`docker compose up -d worldmirror`):
    docker compose exec -T worldmirror python - < worldmirror/benchmark.py
    Get-Content worldmirror/benchmark.py | docker compose exec -T worldmirror python -
Options go after the "-", e.g. `python - --bf16 --views 1,8,32`.
Results: outputs/worldmirror/benchmarks/<gpu>_<precision>_<time>.json
"""
import argparse
import contextlib
import glob
import io
import json
import os
import platform
import re
import statistics
import subprocess
import time

import torch

from hyworld2.worldrecon import gradio_app as app
from hyworld2.worldrecon.pipeline import WorldMirrorPipeline

p = argparse.ArgumentParser()
p.add_argument("--scene", default="examples/worldrecon/realistic/Messy_Room", help="folder of frames")
p.add_argument("--views", default="1,2,4,8,16,32")
p.add_argument("--sizes", default="518,952", help="max image edge; the app uses 952")
p.add_argument("--repeats", type=int, default=3)
p.add_argument("--app-views", default="2,8,32", help="view counts for the full app request")
p.add_argument("--bf16", action="store_true", help="bf16 weights (the app's --enable_bf16)")
p.add_argument("--weights", default="/weights/HY-World-2.0")
p.add_argument("--out", default="gradio_demo_output/benchmarks")
args = p.parse_args()

torch.set_grad_enabled(False)  # the app runs the model under torch.no_grad()
frames = sorted(glob.glob(os.path.join(args.scene, "*")))


def subset(n):
    """n frames spread evenly over the sequence."""
    return [frames[round(i * (len(frames) - 1) / max(n - 1, 1))] for i in range(n)] if n > 1 else frames[:1]


def quiet(fn, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*a, **k)


def sync_time(fn):
    torch.cuda.synchronize()
    t = time.perf_counter()
    out = fn()
    torch.cuda.synchronize()
    return out, time.perf_counter() - t


t0 = time.perf_counter()
pipe = quiet(WorldMirrorPipeline.from_pretrained, pretrained_model_name_or_path=args.weights,
             enable_bf16=args.bf16)
load_s = time.perf_counter() - t0
quiet(pipe._run_inference, subset(2), 518, None, None)  # warm-up

ints = lambda s: [int(x) for x in s.split(",") if x.strip()]  # noqa: E731
rows, broken = [], False
for size in ints(args.sizes):
    for n in ints(args.views):
        if n > len(frames) or broken:
            continue
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        times, hw = [], None
        try:
            for _ in range(args.repeats):
                (pred, imgs, _), dt = sync_time(lambda: quiet(pipe._run_inference, subset(n), size, None, None))
                hw = tuple(imgs.shape[-2:])
                times.append(dt)
                del pred, imgs
            med = statistics.median(times)
            row = {"size": size, "views": n, "resolution": f"{hw[1]}x{hw[0]}", "median_s": round(med, 3),
                   "min_s": round(min(times), 3), "views_per_s": round(n / med, 2),
                   "peak_vram_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2)}
        except RuntimeError as e:
            # Over 16 GB, Windows (WDDM) often fails with "CUDA driver error: device not
            # ready" instead of a clean OOM, and the CUDA context is unusable afterwards.
            row = {"size": size, "views": n, "error": f"did not fit: {str(e).splitlines()[0][:70]}"}
            # A clean out-of-memory error (Linux) leaves the context usable; WDDM's does not.
            broken = broken or "out of memory" not in str(e)
            torch.cuda.empty_cache()
        rows.append(row)
        print(row, flush=True)

# The app's full request on the already-loaded model (so no load time is included).
app._init_pipeline_args(pretrained_model_name_or_path=args.weights, enable_bf16=args.bf16)
app._pipeline = pipe
app_rows = []
real_run_inference = pipe._run_inference
for n in ints(args.app_views):
    if n > len(frames) or broken:
        continue
    infer = {}

    def timed_run_inference(*a, **k):
        out, infer["s"] = sync_time(lambda: real_run_inference(*a, **k))
        return out

    pipe._run_inference = timed_run_inference
    target_dir, _ = quiet(app.process_uploaded_files, subset(n))
    try:
        result, total = sync_time(lambda: quiet(app.gradio_demo, target_dir))
    except RuntimeError as e:
        app_rows.append({"views": n, "error": f"did not fit: {str(e).splitlines()[0][:70]}"})
        print(app_rows[-1], flush=True)
        broken = "out of memory" not in str(e)
        pipe._run_inference = real_run_inference
        torch.cuda.empty_cache()
        continue
    pipe._run_inference = real_run_inference
    gs = os.path.join(target_dir, "gaussians.ply")
    app_rows.append({"views": n, "total_s": round(total, 2), "inference_s": round(infer.get("s", 0), 2),
                     "postprocess_s": round(total - infer.get("s", 0), 2),
                     "ply_mib": round(os.path.getsize(gs) / 2**20, 1) if os.path.exists(gs) else None,
                     "status": str(result[1])[:80]})
    print(app_rows[-1], flush=True)

gpu = torch.cuda.get_device_name(0)
driver = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                        capture_output=True, text=True).stdout.strip()
precision = "bf16-weights" if args.bf16 else "fp32-weights+bf16-autocast"
summary = {"model": "WorldMirror 2.0", "gpu": gpu, "driver": driver, "torch": torch.__version__,
           "host": platform.node(), "time": time.strftime("%Y-%m-%dT%H:%M:%S"), "precision": precision,
           "scene": args.scene, "load_s": round(load_s, 2), "inference": rows, "app_request": app_rows}

print(f"\nWorldMirror 2.0 on {gpu} (driver {driver}), {precision}, model load {load_s:.1f} s")
print(f"{'max edge':>8} {'views':>5} {'resolution':>10} {'median s':>9} {'views/s':>8} {'peak GiB':>8}")
for r in rows:
    if "error" in r:
        print(f"{r['size']:>8} {r['views']:>5} {'':>10} {r['error']}")
    else:
        print(f"{r['size']:>8} {r['views']:>5} {r['resolution']:>10} {r['median_s']:>9.3f} "
              f"{r['views_per_s']:>8.2f} {r['peak_vram_gib']:>8.2f}")
print(f"\nfull app request (max edge 952): {'views':>5} {'total s':>8} {'model s':>8} {'post s':>7}")
for r in app_rows:
    if "error" in r:
        print(f"{'':>33}{r['views']:>5} {r['error']}")
    else:
        print(f"{'':>33}{r['views']:>5} {r['total_s']:>8.2f} {r['inference_s']:>8.2f} {r['postprocess_s']:>7.2f}")

os.makedirs(args.out, exist_ok=True)
slug = re.sub(r"[^a-z0-9]+", "-", gpu.lower()).strip("-")
path = os.path.join(args.out, f"{slug}_{'bf16' if args.bf16 else 'amp'}_{time.strftime('%Y%m%d-%H%M%S')}.json")
with open(path, "w") as f:
    json.dump(summary, f, indent=2)
print(f"saved {path}")
