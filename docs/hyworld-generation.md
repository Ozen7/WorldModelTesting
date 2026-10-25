# HY-World 2.0 world generation (full pipeline)

HY-World 2.0's headline feature turns one image or text prompt into a navigable 3D
Gaussian-splat world. It chains five model families:

> **HY-Pano 2.0** (image/text → 360° panorama) → **WorldNav** (VLM-guided camera
> trajectories) → **WorldStereo 2.0** (generate new views along them) →
> **WorldMirror 2.0 + 3DGS training** (fuse into one splat/mesh world)

The containers here are complete and checked, but the pipeline **has not been run**.
It needs far more GPU memory and disk than the RTX 4070 Ti Super (16 GB) test machine
has, and its weights are well over the study's 20 GB limit. Use these instructions on a
multi-GPU server. [WorldMirror 2.0](worldmirror.md) alone does run on 16 GB.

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
| `hyworld-pano` | `worldmodels/hyworld-pano` (`docker/hyworld-pano/Dockerfile`) | HY-Pano 2.0's separate environment from `hyworld2/panogen/README.md`: Python 3.10, PyTorch 2.7.1/CUDA 11.8. Separate because its pins conflict with worldgen's (transformers 4.57 vs 5.2, numpy 2.2 vs 1.26). |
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
- Python packages are frozen in `docker/hyworld*/requirements.lock.txt`.
