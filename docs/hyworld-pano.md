# HY-Pano 2.0 (HY-World 2.0 panorama, Qwen backend)

HY-World 2.0 turns one image or text prompt into a navigable 3D Gaussian-splat world by chaining
five model families:

> **HY-Pano 2.0** (image/text → 360° panorama) → **WorldNav** (VLM-guided camera
> trajectories) → **WorldStereo 2.0** (generate new views along them) →
> **WorldMirror 2.0 + 3DGS training** (fuse into one splat/mesh world)

The study runs two of them on their own: the panorama stage, described here, and
[WorldMirror 2.0](worldmirror.md) reconstruction. The panorama is made once from one photo with
the **Qwen-Image-Edit-2509 backend** (`pipeline_with_qwen_image.py`, a 20B model plus the
HY-Pano 2.0 LoRA), and a headset then looks around inside it. The user approved going over the
20 GB weight cap for this backend on 2026-11-07.

**World generation (the other four stages) is out of scope and not run** (user's choice,
2026-11-07). It would need about 154 GB more weights (Qwen3-VL-8B, sam3, MoGe, ZIM, Grounding
DINO, WorldStereo, Wan2.1-I2V-14B, DINOv2). Upstream asks for at least 4 GPUs and tested on 8× H20.
`facebook/sam3` is gated, and the *plan* and *expand* stages load it unconditionally, so without
access nothing after the panorama can start. The other panorama backend, HunyuanImage-3 (~80B
MoE, 169 GB), is not run either.

- Code: `HY-World-2.0/` (submodule, never edited; the image copies `hyworld2/panogen`)
- Image: `$SIF_DIR/hyworld-pano.sif`, built from `apptainer/hyworld/hyworld-pano.def`
- Weights: `$WEIGHTS_DIR/hyworld-hf-cache` (58.6 GB, a Hugging Face cache, mode 700)
- SLURM job: `slurm/hyworld-pano.sbatch` (`bash slurm/submit.sh hyworld-pano <config>`)
- Results: [results.md](results.md); raw numbers in `results/<gpu>/hyworld-qwen_*.json`

## Files

| File | What it is |
|---|---|
| `apptainer/hyworld/hyworld-pano.def` | The image: Python 3.10, PyTorch 2.7.1 (CUDA 12.8 build), upstream's `hyworld2/panogen/requirements.txt` held to `requirements.lock.txt`. |
| `apptainer/hyworld/build.sh` | Builds `$SIF_DIR/hyworld-pano.sif` from a staged copy (`FAKEROOT=1`, no sudo). |
| `apptainer/hyworld/run.sh` | Runs the image: HF cache, `outputs/hyworld` at `/data`, `outputs/phone` at `/phone`, `apptainer/hyworld/` at `/work`, offline. |
| `apptainer/hyworld/download_weights.py` | Downloads the pinned weights into the HF cache and checks every file's size against the Hugging Face API. |
| `apptainer/hyworld/pano_qwen.py` | Runs upstream's `HunyuanPanoPipeline` and times it (see Placement). |
| `apptainer/hyworld/pano_look_around.py` | 3DoF head-motion view of a panorama (runs in `worldmirror.sif`). |

Weights: `Qwen/Qwen-Image-Edit-2509` @ `d3968ef930e8` (57.7 GB, every subfolder the pipeline
loads) and only `HY-Pano-2.0/pytorch_lora_weights.safetensors` (0.85 GB) from
`tencent/HY-World-2.0` @ `d78a16c91c7a`.

```bash
FAKEROOT=1 bash apptainer/hyworld/build.sh hyworld-pano    # or: sbatch slurm/build.sbatch hyworld-pano
bash apptainer/hyworld/run.sh download pano                # 58.6 GB
bash slurm/submit.sh hyworld-pano <RTX-5080|A100-40GB|A100-80GB|H100-NVL|all>   # from portal
```

The job copies `HY-World-2.0/examples/worldrecon/realistic/Messy_Room/frame_0000.png` to
`outputs/hyworld/messy_room/input.png`, generates the panorama, cuts the head-motion views, writes
the real-time replay and runs the stability metric.

## Placement

Upstream's script puts the whole pipeline on the GPU (`.to("cuda")`): the 20.4B transformer
(38 GiB in bf16), the 8.3B Qwen2.5-VL text encoder (15.4 GiB) and the VAE, about 54 GiB before
activations. `pano_qwen.py` keeps upstream's prompts, defaults (40 steps, 960 × 1952, true CFG 7.5,
so two transformer passes per step) and edge blending. It also has offload modes (`group`,
`model`, `sequential`), but the study always runs `--offload none`, upstream's placement: the run
rules exclude offloading to make a model fit (`docs/plan.md`). Below ~62 GiB of GPU memory the
panorama is INFEASIBLE.

## Baseline: A100-SXM4-80GB (SLURM job 6938316, 2026-11-16)

Input: `Messy_Room/frame_0000.png`; upstream's defaults (40 steps, true CFG 7.5, seed 42);
`--offload none`. Output: a 1920×960 equirectangular panorama with the photo at its centre.
Raw numbers: `results/a100-sxm4-80gb/hyworld-qwen_panorama.json`. The study's runs on all
four configurations are in [results.md](results.md).

| | Time |
|---|---|
| Denoising, 40 steps (two 20.9B-transformer passes each, for true CFG) | **129 s** (3.23 s per step) |
| Generation in total (prompt encoding, latents, denoising, VAE decode) | **147 s** |
| Weights onto the GPU (`.to("cuda")`, 54.6 GiB) | 705 s |
| Loading the pipeline on the CPU, LoRA | 45 s, 13 s |

Peak GPU memory: **62.0 GiB** allocated, 63.8 GiB for the whole GPU (54.6 GiB of weights
plus activations), so it does not fit a 40 GB GPU without offloading. The 705 s placement is
really reading the weights: the pipeline maps the safetensors files lazily, so they are read
from `/bigtemp` (NFS) only when they move to the GPU. That is a one-time startup cost; a
server that keeps the model loaded pays only the 147 s per panorama.

### Head-motion view (3DoF)

`pano_look_around.py` cuts a 640×480 view with a 90° horizontal FOV out of the panorama at
the head's yaw and pitch for each of the trace's 301 samples (position cannot apply: a
panorama has no depth). Raw numbers: `results/a100-sxm4-80gb/hyworld-qwen_look-around.json`.

| Per view | Median (p95) |
|---|---|
| GPU (`torch` `grid_sample`, what a headset renderer would do) | **0.76 ms** (0.78 ms); 1.0 ms with readback to the CPU |
| CPU (OpenCV `remap`, maps rebuilt per view, 16 threads) | 15.8 ms (16.6 ms) |

The two paths agree to 0.04 grey levels on average. The views follow the head: looking down
and slightly left at the start shows the guitars and coffee table of the input photo; at
−94° yaw the view faces the door that the model added to the left of the room.

### What was not verified

- Any offload mode: not run, and not part of the study (`docs/plan.md`).
- Image quality beyond looking at it: no metrics, one input photo, one seed.

## Changes from upstream

The HY-World source is not edited. Differences from following `hyworld2/panogen/README.md`:

- **CUDA 12.8 build of torch, rebuilt 2026-11-16** (SLURM job 6942655, 31 min on a CPU node,
  user-approved): upstream uses the CUDA 11.8 build of torch 2.7.1, which has no kernels for the
  RTX 5080 (sm_120). The image uses the CUDA 12.8 build of the same torch/torchvision/torchaudio
  2.7.1. Only the `nvidia-*` CUDA libraries changed (`apptainer/hyworld/requirements.lock.txt`);
  every other package is the same version. The previous image is kept as
  `hyworld-pano-2026-11-08.sif`; the A100-SXM4-80GB baseline (job 6938316) ran on it.
- Python packages are frozen in `apptainer/hyworld/requirements.lock.txt`.
- `peft==0.18.1` is added (2026-11-07). diffusers' `load_lora_weights`, which loads the HY-Pano
  2.0 LoRA in the Qwen backend, needs it, but `hyworld2/panogen/requirements.txt` does not list
  it; it shows up only when the LoRA is loaded.
- The Qwen backend runs through `apptainer/hyworld/pano_qwen.py`, which wraps upstream's pipeline
  class to time it (see Placement).
