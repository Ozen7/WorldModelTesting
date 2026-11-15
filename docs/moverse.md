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

RESULTS_PLACEHOLDER

## Differences from upstream

Nothing in the MoVerse submodule is edited. The image and scripts:

- install upstream's `requirements.txt` unchanged, resolved once and pinned in
  `apptainer/moverse/requirements.lock.txt` (torch 2.6.0 from PyPI is the CUDA 12.4 build);
- add the prebuilt flash-attn 2.7.4.post1 wheel for torch 2.6 (upstream: "install
  separately"); the KV-cache attention uses it when present, otherwise PyTorch SDPA;
- build gsplat 1.5.3 from its source release with CUDA kernels for sm_80 at image build
  time (PyPI's wheel compiles them on first use);
- build the Vue web client with pnpm from upstream's `pnpm-lock.yaml` (upstream: `npm
  install`, no npm lock file) and drop Node afterwards;
- skip Depth-Anything-3, FLUX, gimbal360 and the Gaussian predictor (stages I-II);
- start the server with `--host 127.0.0.1` (upstream: 0.0.0.0) and without the stage I-II
  paths, which are the defaults anyway;
- create `world_engine/generated/` in the image: the server makes it at import, and the
  image is read-only;
- keep every write in bound folders (`--contain`; caches in `$CACHE_DIR/moverse`, `/tmp`
  in `$TMP_DIR`).

The headless driver (`apptainer/moverse/headless.py`) is new code. It reuses the server's
loading and step functions; its only stand-in is a camera object that hands
`_run_pipeline_step()` absolute poses.
