# Setup: host, source, and weights

Everything runs in Docker. The host needs an NVIDIA GPU, a recent driver, and
Docker with GPU support. These steps were tested on Windows 11 with an RTX 4070 Ti
Super (16 GB, driver 617.42), 64 GB RAM, and Docker Desktop 4.37.1 on WSL2.

## 1. Host

### Windows 11

1. Install WSL2 from an **administrator** PowerShell, then reboot:
   ```powershell
   wsl --install --no-distribution
   ```
   Docker Desktop brings its own Linux distro, so no Ubuntu install is needed.
2. Install and start [Docker Desktop](https://www.docker.com/products/docker-desktop/).
   Keep *Settings → General → Use the WSL 2 based engine* on. If it asks to update
   WSL, run `wsl --update` and restart Docker Desktop.
   - Optional: the images take about 50 GB, which lands on C: by default. To keep it
     off C:, change *Settings → Resources → Advanced → Disk image location*.
3. Check that containers can see the GPU:
   ```powershell
   docker run --rm --gpus all nvidia/cuda:12.8.1-base-ubuntu22.04 nvidia-smi
   ```
   You should get a table with your GPU in it.

Do not install an NVIDIA driver inside WSL. The Windows driver is shared with it.

### Linux

Install the NVIDIA driver, Docker Engine with the Compose plugin, and the
[NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html).
Then run the same `nvidia-smi` check as above.

### Linux without Docker (Apptainer)

On a machine with Apptainer instead of Docker, such as the A100 40 GB server, follow
[apptainer.md](apptainer.md). It uses the same images, weights and scripts.

## 2. Source

```bash
git clone --recurse-submodules https://github.com/Ozen7/WorldModelTesting.git
cd WorldModelTesting
```

The model repos are git submodules pinned to the commits that were tested:

| Submodule | Upstream | Commit | Used for |
|---|---|---|---|
| `HY-World-2.0` | [Tencent-Hunyuan/HY-World-2.0](https://github.com/Tencent-Hunyuan/HY-World-2.0) | `df9988e` | WorldMirror 2.0 image |
| `Matrix-Game` | [SkyworkAI/Matrix-Game](https://github.com/SkyworkAI/Matrix-Game) | `c7a88bf` | Matrix-Game 2.0 image (and 4.0 notes) |
| `MoVerse` | [Orange-3DV-Team/MoVerse](https://github.com/Orange-3DV-Team/MoVerse) | `ae14630` | Notes only |
| `PanoWorld` | [ostadabbas/PanoWorld](https://github.com/ostadabbas/PanoWorld) | `24ad5b0` | PanoWorld image |

If you cloned without `--recurse-submodules`, run `git submodule update --init`. To
fetch only what the two images need, run
`git submodule update --init HY-World-2.0 Matrix-Game`.

The Docker builds read the submodules as they are. Nothing in them is modified.

## 3. Weights

Weights are kept out of the images and mounted read-only at run time. Download them
with the pinned script from the repo root in Git Bash (Windows) or any Linux shell:

```bash
bash docker/download_weights.sh all          # or: worldmirror | matrix-game-2
```

- **Location:** `WEIGHTS_DIR` sets it (default `/e/weights`, i.e. `E:\weights`). For
  another location, set the same path for both the download script and Docker Compose:
  ```bash
  WEIGHTS_DIR=$HOME/weights bash docker/download_weights.sh all
  echo "WEIGHTS_DIR=$HOME/weights" > docker/.env   # Compose reads this
  ```
- **Integrity:** Hugging Face revisions are pinned, sizes are checked, and large files
  are SHA256-verified after download. Re-running skips complete files, `VERIFY=1`
  re-hashes them, and interrupted downloads resume.

Here is what gets downloaded (all public, no Hugging Face token needed):

| Model | Source (pinned revision) | Files | Size |
|---|---|---|---|
| WorldMirror 2.0 | [`tencent/HY-World-2.0`](https://huggingface.co/tencent/HY-World-2.0) @ `d78a16c` | `HY-WorldMirror-2.0/{model.safetensors, config.json}` | 5.05 GB |
| | [`JianyuanWang/skyseg`](https://huggingface.co/JianyuanWang/skyseg) @ `3ba8c6d` | `skyseg.onnx` (sky masking) | 0.18 GB |
| Matrix-Game 2.0 | [`Skywork/Matrix-Game-2.0`](https://huggingface.co/Skywork/Matrix-Game-2.0) @ `08c42d1` | `base_distilled_model/` (universal distilled DiT) | 6.48 GB |
| | | `models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth` + `xlm-roberta-large/` tokenizer | 4.79 GB |
| | | `Wan2.1_VAE.pth` | 0.51 GB |

The script skips the other checkpoints in those repos: Matrix-Game's other scene
models, and HY-World's panorama and WorldStereo generation models.
Resulting layout:

```
<WEIGHTS_DIR>/
├── HY-World-2.0/
│   ├── HY-WorldMirror-2.0/{model.safetensors,config.json,README.md}
│   └── skyseg.onnx
└── Matrix-Game-2.0/
    ├── base_distilled_model/{base_distill.safetensors,config.json}
    ├── models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth
    ├── xlm-roberta-large/…
    ├── Wan2.1_VAE.pth
    └── model_index.json
```

## 4. Prebuilt image (optional)

Matrix-Game 2.0 is published on Docker Hub, so you can skip building it:

```bash
docker pull nozer7/matrix-game-2:2026-10-25
docker tag nozer7/matrix-game-2:2026-10-25 worldmodels/matrix-game-2:latest
```

The tag makes Compose use the pulled image. It is the same image as building from
this repo at the matching commit, with no weights included.

The HY-World images are in the **private** repo `nozer7/hyworld` (the HY-World license
restricts where they may be distributed), so pulling them needs `docker login` with
access to that repo:

| Tag | Retag as | Size (compressed) |
|---|---|---|
| `nozer7/hyworld:worldmirror-2026-10-25` | `worldmodels/worldmirror:latest` | 10.0 GB |
| `nozer7/hyworld:worldgen-2026-10-25` | `worldmodels/hyworld:latest` | 11.1 GB |
| `nozer7/hyworld:pano-2026-10-25` | `worldmodels/hyworld-pano:latest` | 8.3 GB |

The WorldMirror image's gsplat kernels were compiled for the RTX 40 series (sm_89) only,
so it does not run on an A100 or other GPU generations. Build it instead (the Dockerfile
now compiles for 8.0 and 8.9). The worldgen and pano images cover 8.0, 8.6, 8.9 and 9.0.

## 5. Build the images

```bash
cd docker
docker compose build worldmirror matrix-game-2
```

The first build takes about 15 minutes, mostly downloading CUDA and PyTorch and
compiling gsplat's CUDA kernels. Python packages are pinned by
`docker/*/requirements.lock.txt`, so rebuilds install the tested versions.
WorldMirror compiles gsplat for `TORCH_CUDA_ARCH_LIST="8.0;8.9"` (A100 and RTX 40). For a
different GPU, build with e.g. `--build-arg TORCH_CUDA_ARCH_LIST="8.6;8.9"`.

Then follow [worldmirror.md](worldmirror.md) or [matrix-game-2.md](matrix-game-2.md).
