# Matrix-Game 2.0 (Skywork)

Matrix-Game 2.0 is an interactive world model. It starts from a single image, and each step
generates the next video frames from the camera and movement keys. It is an auto-regressive,
few-step distilled video diffusion model (Wan2.1 architecture, about 1.8B parameters) that keeps
a rolling KV cache, so a session can continue step after step. This setup uses the *universal*
distilled model, which works on arbitrary scenes. Upstream reports real-time 25 fps on
A100/H100.

- Code: `Matrix-Game/Matrix-Game-2` (submodule, never edited)
- Image: `$SIF_DIR/matrix-game-2.sif`, pulled by `apptainer/setup.sh` from the public image
  `nozer7/matrix-game-2:2026-10-25` (MIT). Its recipe is `apptainer/matrix-game-2/Dockerfile`.
- Weights: `$WEIGHTS_DIR/Matrix-Game-2.0` (11.8 GB, pinned and SHA256-checked by
  `apptainer/download_weights.sh`, which `apptainer/setup.sh` runs)
- Runner: `apptainer/matrix-game-2/benchmark.py` (piped into the image by `apptainer/run.sh matrix-game-2`)
- SLURM job: `slurm/matrix-game-2.sbatch` (`bash slurm/submit.sh matrix-game-2 <config>`)
- Results: [results.md](results.md); raw numbers in `results/<gpu>/matrix-game-2_*.json`

## In the study

The job runs upstream's default session of 360 output frames, without offloading:

1. a 30-step benchmark on a fixed action script (`--steps 30 --max-frames 360`);
2. the head trace (the calibrated mapping of `actions.json`, [motion-input.md](motion-input.md))
   replayed live on the real clock after a throwaway warm-up session (`--live`, since
   2026-11-29), with every frame kept losslessly (`--lossless`);
3. the real-time replay (`scripts/make_stream.py`, `scripts/realtime_video.py`) and the stability
   metric.

The first session on a new GPU type compiles and tunes the VAE decoder
(`torch.compile(mode="max-autotune-no-cudagraphs")`, `AUTOTUNE` lines in the log, about 9–15
minutes). The result is cached in `$CACHE_DIR/matrix-game-2`, and later sessions start in about a
minute.

On the RTX 5080 the 360-frame session runs out of memory (INFEASIBLE). Upstream keeps the VAE
encoder and CLIP (~2.4 GB) on the GPU for the whole session, although only the start image uses
them. `OFFLOAD=1` (`benchmark.py --offload-encoders`: the one line `self.vae.to("cpu")` after
encoding the start image) moves them to the CPU. That is the user's exception of 2026-12-04, a
labeled datapoint only; the cell stays INFEASIBLE (footnote 5 in [results.md](results.md)).

## Changes from upstream

Nothing in the Matrix-Game source is edited. The image:

- installs the official `requirements.txt` except TensorRT/pycuda (only used by the
  optional VAE-to-TensorRT export tool) and `openai/CLIP` (never imported), pinned in
  `apptainer/matrix-game-2/requirements.lock.txt`;
- holds `torchao` at 0.11.0. The unpinned latest (0.18) needs PyTorch ≥ 2.8 and breaks
  the `diffusers` import with `cannot import name 'ScalingType'`;
- uses PyTorch 2.7.1 + CUDA 12.8 with a prebuilt flash-attn 2.8.3 wheel;
- sets `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`;
- has an interactive default command with `--max_num_output_frames 60` instead of upstream's 360
  (the study does not use it: `benchmark.py --max-frames 360` runs upstream's session length);
- copies the repo's MIT `LICENSE` into the image.

`benchmark.py` runs upstream's `inference_streaming.py` pipeline unchanged, with a fixed action
script or the head trace in place of keyboard input. It times each step (action in → new frames
decoded), split into the diffusion model (3 denoising passes + 1 KV-cache update) and the VAE
decoder; upstream's per-step preview mp4 is not counted as generation.
