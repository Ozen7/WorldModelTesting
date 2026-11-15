# PanoWorld (Northeastern University, NeurIPS 2026)

PanoWorld generates a 5-second 360° equirectangular (ERP) video from one perspective image
and two text prompts ([paper](https://arxiv.org/abs/2605.15391),
[code](https://github.com/ostadabbas/PanoWorld)). It is a fine-tune of NVIDIA
Cosmos-Predict2.5-2B with equirectangular position embeddings and depth and motion
supervision. The single-shot `--v3` pipeline used here runs two diffusion passes: the base
Cosmos-Predict2.5-2B model first turns the image into a 480×640 perspective video, and the
PanoWorld weights then generate the 512×1024 panorama around it, conditioned on that video
projected into the panorama and on SigLIP2 features of its frames.

It is an offline generator, not an interactive world model: the whole clip is generated
first, and a headset then looks around inside it. Upstream states one H100 or A100 80 GB
and about 7 minutes per 5 s clip.

- Code: `PanoWorld/` (git-ignored clone of upstream, commit
  `24ad5b0630eac4a86f193802bd0cebd6efc7566e`, 2026-05-28; never edited)
- Image: `$SIF_DIR/panoworld.sif`, built from `apptainer/panoworld.def`
- Weights: `$WEIGHTS_DIR/PanoWorld/` (30.4 GB in total, see below)
- Output: `outputs/panoworld/`; head-motion run in `outputs/phone/a100/alyx-p43-0500/panoworld/`
- Scripts: `apptainer/run_panoworld.sh`, `apptainer/panoworld/`

RESULTS_PLACEHOLDER

## Weights

Only what `generate_pano.py --v3` loads, found by reading the code
(`cosmos_predict2/_src/imaginaire/utils/checkpoint_db.py` maps every checkpoint the code
asks for to a Hugging Face repo and revision):

| File | Size | Source | Loaded by |
|---|---|---|---|
| `panoworld_main/model_ema_bf16.pt` | 4.59 GB | Google Drive, one member of `panoworld_main.tar` (26 GB) | `--finetune_checkpoint` |
| `nvidia/Cosmos-Reason1-7B` @ `3210bec0` (all 11 files) | 16.59 GB | Hugging Face, open | text encoder (Qwen2.5-VL-7B), both passes |
| `google/siglip2-so400m-patch14-384` @ `e8e48729` (`config.json`, `model.safetensors`) | 4.54 GB | Hugging Face, open | image features of the perspective frames |
| `nvidia/Cosmos-Predict2.5-2B` @ `15a82a2e`: `base/post-trained/81edfebe-…_ema_bf16.pt` | 4.12 GB | Hugging Face, **gated** (license click-through) | base DiT (pass 1; pass 2 overlays PanoWorld's weights on it) |
| `nvidia/Cosmos-Predict2.5-2B` @ `15a82a2e`: `tokenizer.pth` | 0.51 GB | Hugging Face, **gated** | Wan2.1 VAE, both passes |

Not downloaded: the other two files in the tar (`model.pt` 13.8 GB, `model_ema_fp32.pt`
9.2 GB), the 14 GB evaluation set, the guardrail models (`generate_pano.py` never builds
them), the DAP depth and CoTracker3 weights (only for building training annotations).

Two details:

- The Drive tar is not downloaded. Drive serves byte ranges, so
  `apptainer/panoworld/fetch_checkpoint.sh` reads the tar headers with small range
  requests and downloads only the bytes of `model_ema_bf16.pt` (4.6 GB instead of 26 GB).
  Upstream publishes no checksum; the script pins the SHA256 of the first download
  (`a283d83d…e250f`, 2026-11-07).
- `checkpoint_db.py` pins `tokenizer.pth` to revision `6787e176`, which no longer exists on
  the Hub ("Invalid rev id"). Upstream's own fallback for a failed download is
  `$COSMOS_LOCAL_CHECKPOINTS/tokenizer.pth`, so the same file is fetched from revision
  `15a82a2e` (the base DiT's commit, same size as on `main`) into
  `$WEIGHTS_DIR/PanoWorld/local_checkpoints/`, and the image sets `COSMOS_LOCAL_CHECKPOINTS`.

SigLIP2 is loaded without a revision (`from_pretrained("google/siglip2-so400m-patch14-384")`),
so the fetch script writes `refs/main` in the cache to pin it to `e8e48729`. The image sets
`HF_HUB_OFFLINE=1`, so nothing is downloaded or looked up at run time and no token is needed
after the fetch.

## Rebuild and rerun

Everything runs from the repo root on cougar01. Paths come from `apptainer/config.env`
(everything under `/bigtemp/bmz5ds`). GPU commands take the shared lock.

```bash
# 1. Code (git-ignored), at the tested commit
git clone https://github.com/ostadabbas/PanoWorld.git PanoWorld
git -C PanoWorld checkout 24ad5b0630eac4a86f193802bd0cebd6efc7566e

# 2. Image -> $SIF_DIR/panoworld.sif (no root)
FAKEROOT=1 bash apptainer/panoworld/build.sh

# 3. Weights -> $WEIGHTS_DIR/PanoWorld. The gated files need $DATA_DIR/hf_token (chmod 600) from
#    an account that accepted the license on huggingface.co/nvidia/Cosmos-Predict2.5-2B.
bash apptainer/panoworld/fetch_weights.sh

# 4. Upstream's quick-start (lobby demo), with timing and memory probes
GEN_PLACEHOLDER

# 5. Head-motion showcase (CPU only), then the real-time replay (worldmirror.sif, CPU only)
VIEW_PLACEHOLDER
```

## Differences from upstream

Upstream's repo is not edited. Everything else is in `apptainer/`:

- **Image instead of conda.** `apptainer/panoworld.def` follows upstream's `Dockerfile`
  (uv 0.8.12, CUDA 12.8.1 + cuDNN on Ubuntu 24.04, Python 3.10, `uv sync --extra=cu128`,
  NVIDIA's prebuilt wheels for flash-attn 2.7.3, transformer-engine 2.2, natten 0.21.0 and
  decord), with these changes:
  - base `nvidia/cuda:12.8.1-cudnn-runtime-ubuntu24.04` instead of `…-cudnn-devel-…`:
    nothing is compiled, so nvcc and the CUDA headers are not needed (gcc is added for
    Triton);
  - upstream ships no `uv.lock`, so its `uv sync --locked` cannot run.
    `apptainer/panoworld/uv.lock` was resolved by uv 0.8.12 from upstream's unmodified
    `pyproject.toml` files (LOCK_PLACEHOLDER);
  - the repo is copied into the image and installed with `uv sync --locked --extra=cu128
    --no-dev`; upstream's `just install` needs a justfile the repo does not have, and the
    dev tools (pytest, ruff, pyrefly) are left out;
  - Python 3.10.18 (the build uv would fetch) is downloaded to a file and checksum-checked
    first: streaming it onto the congested NFS build disk failed once;
  - `install.sh`'s step 4b (CoTracker3, headless OpenCV, numpy < 2) is skipped: it is only for
    building training annotations, and the Dockerfile skips it too.
- **Weights outside the image, offline at run time.** `HF_HOME`, `HF_HUB_OFFLINE=1` and
  `COSMOS_LOCAL_CHECKPOINTS` point at `$WEIGHTS_DIR/PanoWorld`; see Weights for the
  `tokenizer.pth` revision and the SigLIP2 `refs/main` pin.
- **Profiling from the outside.** `apptainer/panoworld/profile_generate.py` imports
  `generate_pano.py` unchanged and wraps methods (model construction, text encoding, each DiT
  forward and scheduler step, VAE encode and decode, SigLIP2, `torch.load`) with timers that
  synchronize CUDA, and samples `nvidia-smi` every 0.25 s.
- **Head-motion viewer.** `apptainer/panoworld/head_views.py` is new (upstream has no viewer).
