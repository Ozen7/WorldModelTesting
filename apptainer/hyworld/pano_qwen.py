"""HY-Pano 2.0 with the Qwen-Image-Edit backend on one GPU, timed.

Runs upstream's pipeline_with_qwen_image.HunyuanPanoPipeline (same prompts, defaults and
edge blending) but places the models with a memory mode that fits a 40 GB GPU, instead of
upstream's `.to("cuda")` (which needs ~58 GB: a 20B transformer and a 7B text encoder in bf16):

  none        upstream placement, everything on the GPU (for reference; OOMs on 40 GB)
  model       diffusers enable_model_cpu_offload (one whole model on the GPU at a time)
  group       text encoder + VAE on the GPU; the transformer stays in pinned CPU memory and
              its blocks are streamed in (diffusers group offloading, block level, CUDA stream)
  sequential  diffusers enable_sequential_cpu_offload (per layer; slowest)

Instruments only (no upstream file is changed): times model load, LoRA load, placement,
prompt encoding, image latents, every denoising step (both CFG passes), VAE decode, and
records peak GPU memory (torch allocator and nvidia-smi, sampled every 0.2 s).

  apptainer/hyworld/run.sh hyworld-pano python /work/pano_qwen.py \
      --image /data/messy_room/input.png --save /data/messy_room/panorama.png --offload none     # the study: upstream placement
"""
import argparse
import json
import os
import platform
import resource
import subprocess
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, "/app/hyworld2/panogen")
import torch  # noqa: E402

from pipeline_with_qwen_image import HunyuanPanoPipeline, set_reproducibility  # noqa: E402
from qwen_image import PanoDiffusionPipeline  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--image", required=True)
p.add_argument("--save", required=True)
p.add_argument("--json", help="timing JSON (default: next to --save)")
p.add_argument("--offload", default="group", choices=["none", "model", "group", "sequential"])
p.add_argument("--blocks-per-group", type=int, default=1, help="group mode: transformer blocks per transfer")
p.add_argument("--prompt", default="")
p.add_argument("--seed", type=int, default=42)
p.add_argument("--height", type=int, default=960)
p.add_argument("--width", type=int, default=1952)
p.add_argument("--steps", type=int, default=40)
p.add_argument("--true-cfg-scale", type=float, default=7.5)
p.add_argument("--reproduce", action="store_true")
p.add_argument("--model", default=HunyuanPanoPipeline.DEFAULT_MODEL_ID)
p.add_argument("--lora-path", default=HunyuanPanoPipeline.DEFAULT_LORA_PATH)
p.add_argument("--lora-subfolder", default=HunyuanPanoPipeline.DEFAULT_LORA_SUBFOLDER)
args = p.parse_args()
dev = torch.device("cuda")
GiB = 2**30


class SmiPeak(threading.Thread):
    """Peak whole-GPU memory from nvidia-smi (includes the CUDA context)."""

    def __init__(self):
        super().__init__(daemon=True)
        self.peak_mib, self.stop = 0, False

    def run(self):
        while not self.stop:
            try:
                out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits",
                                      "-i", "0"], capture_output=True, text=True, timeout=5).stdout
                self.peak_mib = max(self.peak_mib, int(out.split()[0]))
            except Exception:
                pass
            time.sleep(0.2)


def sync():
    torch.cuda.synchronize()
    return time.perf_counter()


def timed(obj, name, log):
    """Wrap obj.name so every call's GPU-synchronised duration is appended to log."""
    orig = getattr(obj, name)

    def wrapper(*a, **k):
        t = sync()
        r = orig(*a, **k)
        log.append(sync() - t)
        return r
    setattr(obj, name, wrapper)


smi = SmiPeak()
smi.start()
if args.reproduce:
    set_reproducibility(True, global_seed=args.seed)
torch.cuda.init()
t_start = sync()

# --- load (CPU), as upstream's from_pretrained does before .to("cuda") ---
t = time.perf_counter()
pipe = PanoDiffusionPipeline.from_pretrained(args.model, torch_dtype=torch.bfloat16)
load_s = time.perf_counter() - t
t = time.perf_counter()
pipe.load_lora_weights(args.lora_path, subfolder=args.lora_subfolder,
                       weight_name="pytorch_lora_weights.safetensors", torch_dtype=torch.bfloat16)
lora_s = time.perf_counter() - t
params = {n: sum(p.numel() for p in getattr(pipe, n).parameters()) for n in ("transformer", "text_encoder", "vae")}


def fail(stage, err):
    """Record an out-of-memory (or other) failure as a result, then exit non-zero."""
    smi.stop = True
    res = {"model": "HY-Pano 2.0, Qwen-Image-Edit-2509 backend (pipeline_with_qwen_image.py)",
           "gpu": torch.cuda.get_device_name(0), "status": "failed", "failed_at": stage,
           "error": f"{type(err).__name__}: {str(err).splitlines()[0][:300]}",
           "settings": {"offload": args.offload, "height": args.height, "width": args.width,
                        "steps": args.steps, "true_cfg_scale": args.true_cfg_scale, "dtype": "bfloat16"},
           "params_b": {k: round(v / 1e9, 2) for k, v in params.items()},
           "times_s": {"load_cpu": round(load_s, 2), "lora": round(lora_s, 2)},
           "memory": {"torch_peak_allocated_gib": round(torch.cuda.max_memory_allocated() / GiB, 2),
                      "torch_peak_reserved_gib": round(torch.cuda.max_memory_reserved() / GiB, 2),
                      "nvidia_smi_peak_gib": round(smi.peak_mib / 1024, 2)},
           "date": time.strftime("%Y-%m-%d %H:%M:%S")}
    out = args.json or os.path.splitext(args.save)[0] + f"_timing_{args.offload}.json"
    json.dump(res, open(out, "w"), indent=2)
    print(json.dumps(res, indent=2))
    sys.exit(1)


# --- placement ---
t = sync()
try:
    if args.offload == "none":
        pipe.to(dev)
    elif args.offload == "model":
        pipe.enable_model_cpu_offload()
    elif args.offload == "sequential":
        pipe.enable_sequential_cpu_offload()
    else:
        pipe.text_encoder.to(dev)
        pipe.vae.to(dev)
        pipe.transformer.enable_group_offload(onload_device=dev, offload_device=torch.device("cpu"),
                                              offload_type="block_level",
                                              num_blocks_per_group=args.blocks_per_group, use_stream=True)
except torch.cuda.OutOfMemoryError as e:
    fail("placement", e)
place_s = sync() - t
after_place_gib = torch.cuda.memory_allocated() / GiB

# --- instrumentation (wrappers on this pipeline instance only) ---
enc, lat, dec, steps = [], [], [], []
timed(pipe, "encode_prompt", enc)
timed(pipe, "prepare_latents", lat)
timed(pipe.vae, "decode", dec)
step_marks = []
orig_step = pipe.scheduler.step


def step(*a, **k):
    step_marks.append(sync())
    return orig_step(*a, **k)


pipe.scheduler.step = step
first_tf = []
pipe.transformer.register_forward_pre_hook(lambda *_: first_tf.append(sync()) if not first_tf else None)

torch.cuda.reset_peak_memory_stats()
t_call = sync()
try:
    image = HunyuanPanoPipeline(pipe)(args.image, prompt=args.prompt, seed=args.seed, height=args.height,
                                      width=args.width, num_inference_steps=args.steps,
                                      true_cfg_scale=args.true_cfg_scale)
except torch.cuda.OutOfMemoryError as e:
    fail(f"generation (after {len(step_marks)} denoising steps)", e)
t_end = sync()
smi.stop = True
Path(args.save).parent.mkdir(parents=True, exist_ok=True)
image.save(args.save)

marks = [first_tf[0]] + step_marks
steps = [b - a for a, b in zip(marks[:-1], marks[1:])]
res = {
    "status": "ok",
    "model": "HY-Pano 2.0, Qwen-Image-Edit-2509 backend (pipeline_with_qwen_image.py)",
    "weights": {"base": f"{args.model}@d3968ef930", "lora": f"{args.lora_path}/{args.lora_subfolder}@d78a16c91c"},
    "gpu": torch.cuda.get_device_name(0),
    "gpu_total_gib": round(torch.cuda.get_device_properties(0).total_memory / GiB, 2),
    "host": platform.node(),
    "versions": {"torch": torch.__version__, "cuda": torch.version.cuda,
                 "diffusers": __import__("diffusers").__version__,
                 "transformers": __import__("transformers").__version__},
    "input": args.image, "output": args.save, "output_size": list(image.size),
    "settings": {"offload": args.offload, "blocks_per_group": args.blocks_per_group if args.offload == "group" else None,
                 "dtype": "bfloat16", "height": args.height, "width": args.width, "steps": args.steps,
                 "true_cfg_scale": args.true_cfg_scale, "transformer_passes_per_step": 2 if args.true_cfg_scale > 1 else 1,
                 "seed": args.seed, "prompt": args.prompt, "reproduce": args.reproduce},
    "params_b": {k: round(v / 1e9, 2) for k, v in params.items()},
    "times_s": {
        "load_cpu": round(load_s, 2), "lora": round(lora_s, 2), "placement": round(place_s, 2),
        "encode_prompt": [round(x, 3) for x in enc], "prepare_latents": [round(x, 3) for x in lat],
        "denoise_total": round(sum(steps), 2), "denoise_step_mean": round(sum(steps) / len(steps), 3),
        "denoise_step_first": round(steps[0], 3), "denoise_step_min": round(min(steps), 3),
        "denoise_step_max": round(max(steps), 3), "vae_decode": [round(x, 3) for x in dec],
        "generation": round(t_end - t_call, 2), "end_to_end_incl_load": round(t_end - t_start, 2),
        "note": "generation = encode_prompt + prepare_latents + denoise + vae_decode + edge blend",
    },
    "denoise_steps_s": [round(x, 3) for x in steps],
    "memory": {"torch_peak_allocated_gib": round(torch.cuda.max_memory_allocated() / GiB, 2),
               "torch_peak_reserved_gib": round(torch.cuda.max_memory_reserved() / GiB, 2),
               "allocated_after_placement_gib": round(after_place_gib, 2),
               "nvidia_smi_peak_gib": round(smi.peak_mib / 1024, 2),
               "host_rss_peak_gib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 1)},
    "date": time.strftime("%Y-%m-%d %H:%M:%S"),
}
out = args.json or os.path.splitext(args.save)[0] + f"_timing_{args.offload}.json"
json.dump(res, open(out, "w"), indent=2)
print(json.dumps(res, indent=2))
