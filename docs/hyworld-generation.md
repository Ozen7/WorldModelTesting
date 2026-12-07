# HY-World 2.0 world generation (full pipeline)

HY-World 2.0's headline feature turns one image or text prompt into a navigable 3D
Gaussian-splat world. It chains five model families:

> **HY-Pano 2.0** (image/text → 360° panorama) → **WorldNav** (VLM-guided camera
> trajectories) → **WorldStereo 2.0** (generate new views along them) →
> **WorldMirror 2.0 + 3DGS training** (fuse into one splat/mesh world)

The containers here are complete and checked, but the full pipeline **has not been run**.
It needs far more GPU memory and disk than the RTX 4070 Ti Super (16 GB) test machine
has, and its weights are well over the study's 20 GB limit. Use these instructions on a
multi-GPU server. [WorldMirror 2.0](worldmirror.md) alone does run on 16 GB.

**Only the first stage has run:** on the A100 40 GB machine, HY-Pano 2.0 with the
Qwen-Image-Edit backend turned one photo into a 360° panorama, which was then viewed
along a recorded VR head trace. World generation (the other four stages) was not run
there, by the user's choice. See [A100 40 GB (Apptainer)](#a100-40-gb-apptainer-the-qwen-panorama-only).

## Why it does not run on a 16 GB GPU

Upstream asks for **≥ 4 GPUs** and tested on **8× H20** (96 GB each). These are the
weights the code downloads on first use (sizes from the Hugging Face listings,
2026-10-25):

| Stage | Model (Hugging Face) | Size |
|---|---|---|
| Panorama, backend A | `tencent/HY-World-2.0` → `HY-Pano-2.0/` (HunyuanImage-3, ~80B MoE) | 169 GB |
| Panorama, backend B | `Qwen/Qwen-Image-Edit-2509` (20B) + `HY-Pano-2.0` LoRA | 58 GB |
| Plan + render | `Qwen/Qwen3-VL-8B-Instruct`, served by vLLM | 17.6 GB |
| Plan, render, expand | `facebook/sam3` (**gated**: request access, then set `HF_TOKEN`) | 6.9 GB |
| Plan, expand, GS data | `Ruicheng/moge-2-vitl-normal` | 1.3 GB |
| Plan | `naver-iv/zim-anything-vitl`, `IDEA-Research/grounding-dino-tiny` | 2.6 GB |
| Expand | `hanshanxue/WorldStereo` → `worldstereo-memory-dmd/` | 34.9 GB |
| Expand | `Wan-AI/Wan2.1-I2V-14B-480P-Diffusers` (WorldStereo's backbone) | 90.1 GB |
| Expand | `facebook/dinov2-base` (memory retrieval) | 0.7 GB |
| Reconstruction | `tencent/HY-World-2.0` → `HY-WorldMirror-2.0/` | 5.1 GB |

That is **~160 GB** for world generation from the bundled panoramas, plus 58 or 169 GB
for panorama generation. The 14B video backbone alone is ~28 GB in bf16, more than a
16 GB card holds, and the stages are written for `torchrun` with FSDP across GPUs.

## What is set up

Three Compose services under the `hyworld` profile (they are left out of plain
`docker compose build`/`up`):

| Service | Image | Contents |
|---|---|---|
| `hyworld` | `worldmodels/hyworld` (`docker/hyworld/Dockerfile`) | The shared worldgen + worldrecon environment from upstream's README: Python 3.11, PyTorch 2.7.1/CUDA 12.8, FlashAttention-2, requirements + `requirements_git.txt` (nerfview, fused-ssim, spz, pytorch3d, MoGe), the MaskGaussian gsplat build, and the Recast navmesh extension. Includes the `run_worldgen` stage runner. |
| `hyworld-pano` | `worldmodels/hyworld-pano` (`docker/hyworld-pano/Dockerfile`) | HY-Pano 2.0's separate environment from `hyworld2/panogen/README.md`: Python 3.10, PyTorch 2.7.1/CUDA 11.8 as upstream specifies (the study's `hyworld-pano.sif` was rebuilt with the CUDA 12.8 build on 2026-11-16, see below). Separate because its pins conflict with worldgen's (transformers 4.57 vs 5.2, numpy 2.2 vs 1.26). |
| `vllm` | `vllm/vllm-openai:v0.11.2` (upstream image) | Serves Qwen3-VL-8B for the *plan* and *render* stages. |

All three mount `HF_CACHE_DIR` (default `E:\weights\hf-cache`) as the Hugging Face cache,
so each model downloads once. `hyworld` and `hyworld-pano` mount `outputs/hyworld/`
at `/data`.

CUDA extensions are compiled for compute capability 8.0, 8.6, 8.9 and 9.0 (A100, RTX
30/40, H100/H20). For other GPUs, rebuild with `--build-arg TORCH_CUDA_ARCH_LIST=…`.

## Running it on a multi-GPU machine

Requirements: Linux with NVIDIA driver ≥ 570, Docker + Compose + NVIDIA Container
Toolkit, 4–8 GPUs with 80 GB+ each, ~350 GB of disk for the model cache, and a Hugging
Face token with access to `facebook/sam3`.

```bash
git clone --recurse-submodules https://github.com/Ozen7/WorldModelTesting.git
cd WorldModelTesting/docker
cat > .env <<'EOF'
HF_CACHE_DIR=/data/hf-cache
HF_TOKEN=hf_...
EOF
docker compose --profile hyworld build hyworld hyworld-pano
```

### 1. Panorama (optional: the repo ships two)

`examples/worldgen/case000` and `case001` already contain a `panorama.png`. To make
one from your own image with the lighter Qwen backend:

```bash
mkdir -p ../outputs/hyworld/myscene && cp my_photo.png ../outputs/hyworld/
docker compose --profile hyworld run --rm hyworld-pano \
  python pipeline_with_qwen_image.py --image /data/my_photo.png --save /data/myscene/panorama.png
```

The HunyuanImage-3 backend (`python pipeline.py --image … --save …`) is the full
reasoning model and needs several 80 GB GPUs. See `hyworld2/panogen/README.md` for
its options.

### 2. World generation

```bash
# Copy a bundled panorama scene to outputs/hyworld/case000
docker compose --profile hyworld run --rm hyworld run_worldgen example case000

# Stages 1-2 need the VLM server. VLLM_TP = number of GPUs to shard it over.
VLLM_TP=8 docker compose --profile hyworld up -d vllm
docker compose --profile hyworld logs -f vllm            # wait for "Application startup complete"
docker compose --profile hyworld run --rm hyworld run_worldgen run /data/case000 plan render
docker compose --profile hyworld stop vllm               # free the GPUs

# Stages 3-5: WorldStereo expansion, GS data, 3DGS training
docker compose --profile hyworld run --rm hyworld run_worldgen run /data/case000 expand gsdata train
```

`run_worldgen run` runs upstream's commands from `hyworld2/worldgen/README.md`
unchanged, with two exceptions. `NUM_GPUS` (default: all visible) replaces the
hard-coded 8 in the `torchrun` stages. For the 3DGS stage, upstream's README says to
raise the step counts on fewer GPUs: 1500 steps on 8 GPUs, 2000 on 4, 4000 on 2, 8000
on 1. The script picks the step count from that table and scales the densification
iterations by the same factor. Override with `MAX_STEPS=…`.

### 3. Look at the result

```bash
docker compose --profile hyworld run --rm --service-ports hyworld \
  run_worldgen view /data/case000/gs_result
```

Open http://localhost:8082. On a remote server, tunnel first with
`ssh -L 8082:localhost:8082 server`. The trained world is also exported to
`outputs/hyworld/case000/gs_result/` as `.ply`, `.spz` and a mesh.

## Checks run on the 16 GB machine

`docker/hyworld/check_env.py` needs no weights. It runs a tiny GPU operation through
each compiled extension, imports every worldgen module, and calls `--help` on each
stage script:

```bash
docker compose --profile hyworld run --rm -T hyworld python - < hyworld/check_env.py
```

Result on the RTX 4070 Ti Super: **34/34 checks pass**. That covers PyTorch 2.7.1 + CUDA
on the GPU; FlashAttention-2, the MaskGaussian gsplat rasterizer, pytorch3d, fused-ssim
and cupy each running a small GPU operation; imports of Recast, spz, nerfview, viser,
MoGe, open3d, pymeshlab, ZIM, decord, SAM3 (transformers), WorldStereo, the memory
bank, navigation and panorama utilities, and WorldMirror; and `--help` from all six
stage scripts (`traj_generate`, `traj_render`, `video_gen`, `gen_gs_data`,
`world_gs_trainer`, `show_gs`).

The panorama image was checked the same way: PyTorch 2.7.1+cu118 sees the GPU, the
HunyuanImage-3 and Qwen-Image pipeline modules import, and both CLIs print their help.

No pipeline stage has run end to end, because each needs weights that are over the
limit. Expect first-run issues on the target machine: network access to Hugging Face,
GPU memory per stage, and NCCL/FSDP settings.

On Windows Git Bash, prefix the `docker compose … run` commands with
`MSYS_NO_PATHCONV=1`. Otherwise Git Bash rewrites `/data/...` into a Windows path.
PowerShell and Linux shells do not need this.

## A100 40 GB (Apptainer): the Qwen panorama only

On cougar01 (one A100-PCIE 40 GB, sm_80, 251 GB RAM, Apptainer, no Docker) only the
panorama stage was run: HY-Pano 2.0 with the Qwen-Image-Edit-2509 backend
(`pipeline_with_qwen_image.py`). The user approved going over the 20 GB weight cap for it
on 2026-11-07.

**World generation was not run on this machine, by the user's choice (2026-11-07).** It
would need about 154 GB more weights (Qwen3-VL-8B, sam3, MoGe, ZIM, Grounding DINO,
WorldStereo, Wan2.1-I2V-14B, DINOv2; table above). `facebook/sam3` is gated, and the
*plan* and *expand* stages load it unconditionally (`traj_generate.py`, `video_gen.py`,
`src/retrieval_wm.py`), so without access nothing after the panorama can start. The
*expand* stage would most likely not fit in 40 GB either: as written it puts the 14B
WorldStereo transformer in bf16 (~30 GB), the UMT5-XXL text encoder in fp32 (~23 GB), CLIP
and the VAE on one GPU at once, and its only memory-saving option is FSDP sharding across
GPUs (no CPU offload). That estimate is from reading the code, not measured.
`apptainer/` has no image for the worldgen stages; the Docker setup above is unchanged.

### Setup

| File | What it is |
|---|---|
| `apptainer/hyworld-pano.def` | Repeats `docker/hyworld-pano/Dockerfile` step for step (plus `curl` to fetch uv). When one changes, change the other. |
| `apptainer/build_hyworld.sh` | Builds `$SIF_DIR/hyworld-pano.sif` from a staged copy (`FAKEROOT=1` works without sudo). |
| `apptainer/run_hyworld.sh` | Runs the image like `apptainer/run.sh`: HF cache, `outputs/hyworld` at `/data`, `outputs/phone` at `/phone`, `apptainer/hyworld/` at `/work`, offline. |
| `apptainer/hyworld/download_weights.py` | Downloads the pinned weights into the HF cache and checks every file's size against the Hugging Face API. |
| `apptainer/hyworld/pano_qwen.py` | Runs upstream's `HunyuanPanoPipeline` with a memory mode that fits 40 GB, and times it. |
| `apptainer/hyworld/pano_look_around.py` | 3DoF head-motion view of a panorama (runs in `worldmirror.sif`). |

The private Docker Hub images (`nozer7/hyworld:pano-2026-10-25`) could not be pulled here
(no Docker Hub login on the machine), so the image was built from the `.def`. Weights
(58.6 GB) are in a Hugging Face cache at `$WEIGHTS_DIR/hyworld-hf-cache`, mode 700:
`Qwen/Qwen-Image-Edit-2509` @ `d3968ef930e8` (57.7 GB, every subfolder the pipeline loads)
and only `HY-Pano-2.0/pytorch_lora_weights.safetensors` (0.85 GB) from
`tencent/HY-World-2.0` @ `d78a16c91c7a`, not the 169 GB HunyuanImage-3 model.

```bash
FAKEROOT=1 bash apptainer/build_hyworld.sh hyworld-pano      # built 2026-11-08 on cougar01 (build time not recorded)
bash apptainer/run_hyworld.sh download pano                  # 58.6 GB
mkdir -p outputs/hyworld/messy_room
cp HY-World-2.0/examples/worldrecon/realistic/Messy_Room/frame_0000.png outputs/hyworld/messy_room/input.png
flock /bigtemp/bmz5ds/gpu.lock apptainer/run_hyworld.sh hyworld-pano python /work/pano_qwen.py \
  --image /data/messy_room/input.png --save /data/messy_room/panorama.png --offload none
```

### Fitting a 20B model into 40 GB

Upstream's script puts the whole pipeline on the GPU (`.to("cuda")`): the 20.4B
transformer (38 GiB in bf16), the 8.3B Qwen2.5-VL text encoder (15.4 GiB) and the VAE,
about 54 GiB before activations. `pano_qwen.py` keeps upstream's prompts, defaults
(40 steps, 960 × 1952, true CFG 7.5, so two transformer passes per step) and edge blending,
and only changes where the weights live:

| `--offload` | Where the weights live | Tested |
|---|---|---|
| `none` | everything on the GPU, as upstream | **A100-SXM4-80GB (SLURM job 6938316): fits, peak 62 GiB** |
| `group` | transformer blocks streamed from CPU memory one group at a time (diffusers group offloading) | not run |
| `model` | each whole model moved to the GPU only while it runs | not run; the 38 GiB transformer alone leaves little room on 40 GB |
| `sequential` | diffusers' per-layer CPU offload | not run (slowest) |

The study runs `none` (upstream's placement) on every GPU configuration; the offload modes are
not used, because the plan excludes offloading to make a model fit (`docs/plan.md`). Below
~62 GiB of GPU memory the panorama is recorded as INFEASIBLE.

### Results (Messy_Room frame, A100-SXM4-80GB, SLURM job 6938316, 2026-11-16)

Input: `Messy_Room/frame_0000.png`; upstream's defaults (40 steps, true CFG 7.5, seed 42);
`--offload none`. Output: a 1920×960 equirectangular panorama with the photo at its centre.
Raw numbers: `benchmarks/a100-sxm4-80gb/hyworld-qwen_panorama.json`.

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
panorama has no depth). Raw numbers: `benchmarks/a100-sxm4-80gb/hyworld-qwen_look-around.json`;
video: `outputs/phone/a100-sxm4-80gb/alyx-p43-0500/hyworld-qwen/realtime.mp4`.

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
- World generation (planning, WorldStereo, 3DGS training): not run, by the user's choice.

## Changes from upstream

The HY-World source is not edited. Differences from following its README by hand:

- `cupy==13.6.0` builds from source; the image installs `cupy-cuda12x==13.6.0`, the
  same release as a prebuilt CUDA 12 wheel.
- `tensorly` and `scikit-learn` are imported by worldgen but missing from
  `requirements.txt`, so they are added.
- `pytorch3d` is unpinned upstream; it is pinned to commit `204fe58`.
- `spz` v3.0.0 (from `requirements_git.txt`) needs CMake. With no system zlib it also
  downloads `zlib-1.3.1.tar.gz` from zlib.net, which now returns 404 because only the
  latest release is kept there. The image installs `cmake` and the system `zlib1g-dev`,
  so that download never happens.
- The `recastnavigation` submodule (commit `9f4ce64`) and gsplat's GLM headers are
  fetched at build time instead of relying on submodule checkouts.
- FlashAttention-2 (prebuilt wheel) is used instead of FlashAttention-3, which upstream
  recommends only for Hopper. On H100/H20, building FA3 into the image may be faster.
- **Panorama image (`hyworld-pano.sif`), rebuilt 2026-11-16** (SLURM job 6942655, 31 min on a
  CPU node, user-approved): upstream's panogen README uses the CUDA 11.8 build of torch 2.7.1,
  which has no kernels for the RTX 5080 (sm_120). The image now uses the CUDA 12.8 build of the
  same torch/torchvision/torchaudio 2.7.1 (`apptainer/hyworld-pano.def`,
  `docker/hyworld-pano/Dockerfile`). Only the `nvidia-*` CUDA libraries changed
  (`docker/hyworld-pano/requirements.lock.txt`); every other package is the same version. The
  previous image is kept as `hyworld-pano-2026-11-08.sif`; the A100-SXM4-80GB baseline (job
  6938316) ran on it.
- Python packages are frozen in `docker/hyworld*/requirements.lock.txt`.
- `peft==0.18.1` is added to the panorama image (Dockerfile, `.def` and lock file, 2026-11-07). diffusers' `load_lora_weights`, which loads the HY-Pano 2.0 LoRA in the Qwen backend, needs it, but `hyworld2/panogen/requirements.txt` does not list it. The import and `--help` checks above did not catch this; it shows up only when the LoRA is loaded.
- On a 40 GB GPU the Qwen backend runs through `apptainer/hyworld/pano_qwen.py`, which wraps upstream's pipeline class and only changes where the weights live (see the A100 section).
