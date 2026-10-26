# Matrix-Game 2.0 (Skywork)

Matrix-Game 2.0 is an interactive world model. It starts from a single image, and
each step generates the next video frames from the camera and movement keys you
choose. It is an auto-regressive, few-step distilled video diffusion model (Wan2.1
architecture, about 1.8B parameters) that keeps a rolling KV cache, so a session can
continue step after step. This setup uses the *universal* distilled model, which
works on arbitrary scenes.

- Image: `worldmodels/matrix-game-2` (built from `docker/matrix-game-2/Dockerfile`)
- Weights: `<WEIGHTS_DIR>/Matrix-Game-2.0` (11.8 GB, see [setup.md](setup.md#3-weights))
- Output: `outputs/matrix-game-2/`

## Play it

From `docker/`, in PowerShell, Windows Terminal, or a Linux shell:

```bash
docker compose run --rm matrix-game-2
```

(From Git Bash/mintty, prefix it with `winpty` to get a working terminal.)

1. At `Please input the image path:` enter a start frame. The repo ships demo images
   `demo_images/universal/0000.png` … `0009.png`. To use your own image, put it in
   `outputs/matrix-game-2/` and enter `/outputs/<name>.png`.
2. Each step asks for two keys, each followed by Enter:
   - **camera:** `I` up, `K` down, `J` left, `L` right, `U` none
   - **movement:** `W` forward, `S` back, `A` left, `D` right, `Q` none
3. After each step, `outputs/matrix-game-2/<image>_current.mp4` is rewritten with the
   world so far. Keep it open in a player that reloads the file, or reopen it after
   each step.
4. At `Continue?` press Enter to take another step, or `n` to finish. The whole
   session is saved as `<image>.mp4`, and `<image>_icon.mp4` adds a key/mouse overlay.
   Then press `n` to quit, or anything else to start over with a new image.

A session holds at most about 19 steps (`--max_num_output_frames 60`, see below).

### Scripted run

`docker/matrix-game-2/demo_actions.txt` holds a fixed three-step sequence: walk
forward, turn right while walking, then strafe right. It's useful as a smoke test:

```bash
# Git Bash / Linux
docker compose run --rm -T matrix-game-2 < matrix-game-2/demo_actions.txt
```
```powershell
# PowerShell
Get-Content matrix-game-2/demo_actions.txt | docker compose run --rm -T matrix-game-2
```

It writes `outputs/matrix-game-2/0000.png.mp4`: 33 frames at 640×352, 12 fps.

## First run is slow (one time)

The VAE decoder is wrapped in `torch.compile(mode="max-autotune-no-cudagraphs")`. On
the first steps of the first session, PyTorch compiles and benchmarks GPU kernels,
which took about **15 minutes** here. The console shows `AUTOTUNE …` lines while this
happens, and the GPU sits near 100% utilization. The results are stored in the
`mg2-cache` Docker volume, so later sessions start in about a minute.
`docker volume rm worldmodels_mg2-cache` forces a full recompile.

## Measured on the RTX 4070 Ti Super (16 GB)

| | |
|---|---|
| Startup to first prompt (11.8 GB of weights from `E:`) | ~45 s |
| First session (includes one-time compile) | 3 steps in 17 min |
| Warm session: steps 3–6 (12 new frames each) | ~1.6 s per step, about 7.6 frames/s |
| Warm session: step 7 onward | 4–78 s per step: GPU memory is full and Windows pages it |
| Peak VRAM (PyTorch allocated / reserved) | 14.0 / 14.5 GiB |

The slowdown after step 6 comes from memory. The interactive container keeps the VAE
encoder and CLIP (~2.4 GB) on the GPU for the whole session, although they are only
used for the start image. Moving them to the CPU after encoding gives a steady 1.54 s
per step (7.8 frames/s) for all 19 steps at 11.8 GiB. That is measured with
`benchmark.py --offload-encoders`; the interactive container does not do it yet. Full
numbers and the benchmark script are in [benchmarks.md](benchmarks.md). Upstream
reports real-time 25 fps on A100/H100.

Windows itself keeps about 1.3 GB of VRAM, which leaves little headroom on a 16 GB card.
Close other GPU-heavy apps (games, browsers playing video) before a session.

## Changes from upstream

Nothing in the Matrix-Game source is edited. The image:

- installs the official `requirements.txt` except TensorRT/pycuda (only used by the
  optional VAE-to-TensorRT export tool) and `openai/CLIP` (never imported), pinned in
  `docker/matrix-game-2/requirements.lock.txt`;
- holds `torchao` at 0.11.0. The unpinned latest (0.18) needs PyTorch ≥ 2.8 and breaks
  the `diffusers` import with `cannot import name 'ScalingType'`;
- uses PyTorch 2.7.1 + CUDA 12.8 with a prebuilt flash-attn 2.8.3 wheel;
- runs with `--max_num_output_frames 60` instead of the default 360, and sets
  `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`. With the defaults, VRAM filled
  up (15.9 of 16 GB) on the first step and generation stalled, with no output after
  22 minutes. The upstream code encodes a conditioning video for the whole session up
  front, so the frame count drives memory. With both changes the run completes. 60
  latent frames is about 19 steps;
- copies the repo's MIT `LICENSE` into the image.

To allow a longer session, append a different value, e.g.
`docker compose run --rm matrix-game-2 python inference_streaming.py … --max_num_output_frames 120`
(copy the full command from the Dockerfile `CMD`). Values above 60 are untested on 16 GB.
