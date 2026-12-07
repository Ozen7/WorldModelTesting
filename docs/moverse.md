# MoVerse (Orange-3DV-Team)

MoVerse builds a world you can walk through from a single image, in three stages:
(I) FLUX.1-Fill-dev expands the image to a 360° panorama, (II) Depth-Anything-3 and a
feed-forward predictor lift the panorama to a 3D Gaussian scaffold, and (III) a
Self-Forcing Wan2.1-T2V-1.3B video model turns renders of that scaffold, taken along the
camera path you steer, into photoreal video in real time. Only stage III is set up here:
live roaming of the bundled `alcove` scaffold (`examples/alcove/input_pano.ply`, already
listed in `world_engine/scenes_gs.yaml`). Stages I-II need FLUX (gated, ≥ 24 GB) and DA3,
which stay out of scope (see [larger-models.md](larger-models.md#moverse)).

- Image: `$SIF_DIR/moverse.sif`, built from `apptainer/moverse.def` (Apptainer only; there
  is no Docker image)
- Weights: `$WEIGHTS_DIR/MoVerse` (23.3 GB as shipped, over the 20 GB cap: exception
  approved by the user on 2026-11-05), mounted at `/app/checkpoints`
- Port: 127.0.0.1:8889, web client at `/moverse/`
- Output: `outputs/moverse/` (`/outputs` in the container), head-motion runs in
  `outputs/phone/<gpu>/<run>/moverse/`

MoVerse's repository has no license file. The image and weights stay on this machine.

## How stage III works

Each step renders the scaffold with gsplat at the camera poses of its frames (832×480,
85° horizontal FOV), encodes the renders with the Wan VAE encoder into one latent frame,
denoises one latent frame with the causal DiT (2 denoising steps plus one pass to update
the KV cache; MemRoPE keeps a fixed-size cache, so a session can run indefinitely), and
decodes it with TAEHV (upstream's script passes `--taehv`). The first step of a session
makes 1 frame, every later step 4. The browser sends WASD/mouse deltas every 42 ms; the
server adds them up and spreads them evenly over the next step's frames. The T5 text
encoder runs once per scene at startup and then moves to the CPU.

## Setup (once)

```bash
bash apptainer/moverse/download.sh          # 23.3 GB, pinned revisions, SHA256-checked
bash apptainer/moverse/build.sh             # moverse.sif, unprivileged --fakeroot build
```

`download.sh` fetches only `self_forcing_video.pt` and `taew2_1.pth` from
Orange-3DV-Team/MoVerse (revision `00cd8e48`) and the Wan2.1-T2V-1.3B files from
Wan-AI/Wan2.1-T2V-1.3B (revision `37ec5126`, 17.6 GB: DiT, umT5-XXL text encoder, VAE,
tokenizer, config). Sizes and hashes are from the Hugging Face tree API (checked
2026-11-07). `SKIP_VERIFY=1` checks only sizes, `VERIFY=1` re-hashes everything.

## Run the web app

```bash
flock /bigtemp/bmz5ds/gpu.lock apptainer/run_moverse.sh
# from your laptop: ssh -L 8889:localhost:8889 cougar01, then open http://localhost:8889/moverse/
```

Pick *Alcove*, move with WASD and the mouse (the render shows at once), then click
*Start denoising* to switch to the video model. Ctrl-C stops the server. *Create New
Scene* does not work: its weights are not downloaded. The web client was not tried
in a browser (untested); the headless driver below calls the same server code.

## Headless driver

`apptainer/moverse/headless.py` imports `world_engine/server_pano_gs.py`, loads model and
scene exactly as the server's `main()` does (same arguments as
`run_sh/run_web_server_pano_gs.sh`), and calls the server's own step function. Only the
camera input differs: each frame gets an absolute pose instead of the browser's deltas.

```bash
S=apptainer/moverse/headless.py
L="flock /bigtemp/bmz5ds/gpu.lock apptainer/run_moverse.sh python -"
$L poses --out /outputs/poses < $S                  # pose-convention check, render only
$L smoke --steps 12 --out /outputs/smoke < $S       # short session: gen.mp4, render.mp4
$L bench --steps 120 --out /outputs/bench < $S      # benchmark JSON (TAEHV)
$L bench --steps 120 --no-taehv --out /outputs/bench < $S   # full Wan VAE decoder
```

## Results: A100-SXM4-80GB (SLURM job 6938315, cheetah04, 2026-11-16)

Bundled `alcove` scene, 832×480, upstream's settings (`cond_inference_multi.yaml`, two
denoising steps [1000, 800], local attention 6, MemRoPE, bf16, 85° render FOV). Each chunk is 4
frames. Benchmarks: 120 chunks after a 6-chunk warm-up session along a scripted camera path.
Raw numbers in `benchmarks/a100-sxm4-80gb/moverse_*.json`.

| | TAEHV decoder (`--taehv`, upstream's web default) | Full Wan VAE decoder |
|---|---|---|
| Sustained frame rate | **6.96 fps** | 5.80 fps |
| One chunk of 4 frames, median (p95) | 573 ms (591 ms) | 692 ms (695 ms) |
| ... scaffold render / VAE encode / DiT / VAE decode | 1.6 / 81.6 / 449 / 34.9 ms | 1.6 / 81.7 / 450 / 155 ms |
| Peak GPU memory (whole GPU) | 13.9 GiB (14.5 GiB during warm-up) | 17.3 GiB |
| One-time startup | model load 78 s + prompt encoding 8.5 s | 77 s + 8.7 s |

The DiT is ~78% of each chunk; rendering the Gaussian scaffold takes 1.6 ms. For comparison,
the MoVerse paper reports 8 fps on an RTX 4090 (not run here). The peak of 14–18 GB fits a
40 GB A100 easily (it ran there: job 6942754 on cheetah01; see [results.md](results.md)).

Pose check (`poses`): with the 454 px focal length at 832 px width, turning right by 10° moves
the scaffold render 79.8 px left and turning left 10° moves it right, as the convention in
`headless.py` says.

### Head motion (same job)

`headless.py head` replays the Who Is Alyx trace on the real clock: each chunk uses the head
poses (yaw, pitch and position) up to the moment it starts, as the server's control
accumulator would. 77 frames in 20 chunks over the 10 s trace, 7.2 fps while streaming
(`benchmarks/a100-sxm4-80gb/moverse_head-alyx-p43-0500.json`, video
`outputs/phone/a100-sxm4-80gb/alyx-p43-0500/moverse/realtime.mp4`):

| | Measured |
|---|---|
| Displayed frame behind the head, median (p95, max) | **0.96 s** (1.03 s, 1.43 s) |
| First frame ready | 0.31 s after the trace starts |
| Chunk latency, median (p95) | 573 ms (581 ms) |

The view follows the head's turns, tilt and position, because the scaffold camera is set
directly from the pose. Where the head turns beyond the alcove (about −90° yaw near the end),
the frames turn into a blurrier white wall. The lag is a chunk's input window plus its 0.57 s
generation time.

The job log shows three `OSError: [Errno 116] Stale file handle` messages at the start of the
smoke session. They came from PyTorch Inductor's background compile workers (paths inside the
image and in the job's `/tmp` on `/bigtemp`) and were not fatal: every step finished. Probably a
transient NFS issue on cheetah04; not seen in the other jobs.

### Rerun

```bash
sbatch slurm/moverse.sbatch                            # from portal; any A100 (gsplat is built for sm_80)
sbatch --constraint=a100_80gb slurm/moverse.sbatch     # the GPU these numbers come from
```

## Differences from upstream

Nothing in the MoVerse submodule is edited. The image and scripts:

- install upstream's `requirements.txt`, resolved once and pinned in
  `apptainer/moverse/requirements.lock.txt`, **except torch** (see below);
- add the prebuilt flash-attn wheel (upstream: "install separately"); the KV-cache attention
  uses it when present, otherwise PyTorch SDPA;
- build gsplat 1.5.3 from its source release with CUDA kernels at image build time (PyPI's
  wheel compiles them on first use);
- build the Vue web client with pnpm from upstream's `pnpm-lock.yaml` (upstream: `npm
  install`, no npm lock file) and drop Node afterwards;
- skip Depth-Anything-3, FLUX, gimbal360 and the Gaussian predictor (stages I-II);
- start the server with `--host 127.0.0.1` (upstream: 0.0.0.0) and without the stage I-II
  paths, which are the defaults anyway;
- create `world_engine/generated/` in the image: the server makes it at import, and the
  image is read-only;
- keep every write in bound folders (`--contain`; caches in `$CACHE_DIR/moverse`, `/tmp`
  in `$TMP_DIR`).

**Rebuilt 2026-11-16 for the study's GPUs** (user-approved; SLURM job 6942669, 32 min on a
CPU node). Upstream pins torch 2.6.0, whose PyPI build (CUDA 12.4) has no kernels for the RTX
5080 (sm_120), and the first image compiled gsplat for the A100 (sm_80) only, so it could not
run on the H100 either. The image now has torch 2.7.1 + torchvision 0.22.1 with CUDA 12.8
(from download.pytorch.org, on a CUDA 12.8 base image), triton 3.3.1, sympy 1.14.0, the
CUDA 12.8 `nvidia-*` libraries, flash-attn 2.8.3 (the torch 2.7 wheel; was 2.7.4.post1) and
gsplat kernels for 8.0, 8.9, 9.0 and 12.0. Every other package is the same version (compared
package by package with the old image), installed with `--no-deps` from the lock, and
`uv pip check` passes. The previous image is kept as `moverse-2026-11-08.sif`; the
A100-SXM4-80GB baseline (job 6938315) ran on it, so differences between the baseline and new
A100-80GB runs can come from the torch upgrade.

The headless driver (`apptainer/moverse/headless.py`) is new code. It reuses the server's
loading and step functions; its only stand-in is a camera object that hands
`_run_pipeline_step()` absolute poses.
