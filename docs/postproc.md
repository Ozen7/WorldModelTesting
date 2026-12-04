# Upscaling and interpolation (post-processing on the local device)

The world model runs on a server GPU; the user's own device upscales and/or interpolates its frames
before they go on screen. The RTX 5080 stands in for that device (user, 2026-11-26/29). Plan and
decisions: [`plan.md`](plan.md), "Order of work". Results: [`results.md`](results.md).

## Tools (released defaults, user 2026-11-29)

| | Real-ESRGAN `x2plus` | RIFE 4.25 (Practical-RIFE) |
|---|---|---|
| Source | GitHub release v0.2.1 (`RealESRGAN_x2plus.pth`, BSD-3-Clause) | the author's Google Drive archive (`flownet.pkl`, `IFNet_HDv3.py`) + `model/warplayer.py`, `model/pytorch_msssim/__init__.py` at commit `bbfd2ea` (MIT) |
| Size | 67 MB | 25 MB |
| Settings | as `inference_realesrgan.py` runs it: half precision, no tiling, `pre_pad` 0, reflect padding to an even size; output scale = the model's own 2× | as `inference_video.py` runs it: full precision, scale 1.0 (`scale_list` 16, 8, 4, 2, 1), padding to a multiple of 128, arbitrary timesteps, scene cut at SSIM < 0.2 (the in-between frames repeat the first) |

Weights: `bash apptainer/postproc/download.sh` (no account or token; SHA256-checked) into
`$WEIGHTS_DIR/postproc`. Image: `postproc.sif` (`apptainer/postproc.def` = `docker/postproc/Dockerfile`;
torch 2.7.1 + CUDA 12.8, torchvision 0.22.1, spandrel 0.4.2 to load the RRDBNet checkpoint;
`sbatch slurm/build.sbatch postproc`). `apptainer/run.sh postproc` mounts the weights read-only at
`/weights/postproc` and `/bigtemp/bmz5ds/postproc` at `/pp` for the large outputs.

## What differs from upstream

- Neither tool's own script is run: `apptainer/postproc/postprocess.py` calls the same models with the
  same settings on frames that arrive one by one (upstream reads a whole image or video file).
- Real-ESRGAN is loaded with spandrel instead of basicsr (basicsr's import of
  `torchvision.transforms.functional_tensor` fails on torchvision ≥ 0.17); same weights, same network.
- RIFE's `inference_video.py` also skips near-duplicate input frames (SSIM > 0.996): not applied,
  since it drops frames of a video file and has no place in a live stream.
- The RIFE 4.25 state dict is loaded the way `inference_video.py` does (`load_model(path, -1)`:
  "module." prefixes stripped, non-strict); the result records missing/unexpected key counts.

## Variants

- `up2x`: every frame upscaled 2×, shown at the model's own frame rate.
- `interp60`, `interp90` (streaming models only): a 60/90 fps grid in head time, g_k = h_0 + k/F;
  each output frame is interpolated from the two received frames around its head time (a frame
  exactly on the grid is shown as it is). An output can only be made once the frame after it has
  arrived, which adds latency, mostly at chunk boundaries.
- `up2x+interp60/90`: upscale each frame, then interpolate at the upscaled size (the order of
  DLSS-style pipelines).

## How it is measured

- **Server → local (replay)**, `slurm/postproc-replay.sbatch` on the 5080: a run's saved frames
  (`lossless.mkv`) are handed to the post-processing at the times the run recorded them ready, so
  the model's rate and chunk bursts are kept. Every output frame is timed (synchronized). The
  transfer from server to device is not included; it is a separate term to add.
- **Same GPU (live)**, `slurm/postproc-live.sbatch` on the 5080, for the models that run there
  (MoVerse, Matrix-Game 4.0 with the authors' 8-bit `rtx5080` preset, WorldMirror): the
  post-processing loads and warms up, then the model's head run starts with `--emit <fifo>` and
  hands it each frame as it is made (one JSON header with the head-clock origin, then per frame
  index, head time, ready time and RGB bytes; both processes read the same monotonic clock). Both
  compete for the GPU; out of memory in either is INFEASIBLE. WorldMirror renders each view at its
  trace time (`--realtime`).
- Per output frame: latency = on screen − the head time it shows, under the common display rule at
  the output rate (shown = max(ready, previous shown + 1/F)); effective fps = (N − 1) / (last shown −
  first shown), against the output rate as the cap. No frame is dropped, so when the post-processing
  is slower than its input the queue, and the latency, grow for the whole run.
- Stability: `stability/warp_error.py` on the frame on screen every 0.1 s (10 Hz), as for the models;
  since 2026-12-02 also every 0.2 s (5 Hz, `slurm/display5hz.sbatch`: every other 10 Hz frame) and on
  every output frame (`slurm/postproc-every-frame.sbatch`, below).
- Peak memory: PyTorch's peak in the post-processing process.

Outputs: `/bigtemp/bmz5ds/postproc/<config>/<run>/<model>/<variant>/` (`result.json`, `display10hz/`),
with `result.json` and the stability summary copied to `outputs/phone/runs/<config>/<run>/<model>/postproc/<variant>/`.

### Every output frame (untimed regeneration)

The timed runs copy only the 10 Hz frames off the GPU (copying every frame would slow the pipeline
being timed), so the full-rate output was never saved. `postprocess.py --every-frame` rebuilds it
without the clock: the same input frames, head times and order (`--like` the timed `result.json`,
which for a same-GPU run limits the inputs to those the model handed over: the trace's frames), so
the same output frames, since they depend on nothing else. `--check` compares each frame the timed
run kept with the regenerated one of the same output index (`regen.json`). A test on a Quadro RTX
4000 (another GPU than the timed runs') differed by a mean 0.004-0.036 of 255; the job runs on an
RTX 5080, as the timed runs did. Writes `<variant>/every_frame/` under `/bigtemp/bmz5ds/postproc/`:
`lossless.mkv` + `lossless.json` (the stability input), `view.mp4` (H.264, CRF 16, at the output
rate, to watch), `regen.json`, `stability/`. No timing is recorded.

`/bigtemp` is volatile. Everything there can be regenerated (the frame videos with
`slurm/postproc-every-frame.sbatch`, the 10/5 Hz frames from them); the per-pair stability CSVs of
every variant and sampling, the per-frame timing and the summaries are kept in git as CSV in
`benchmarks/csv/` (`python3 docker/phone/export_csv.py benchmarks/csv`).

To copy the videos to another machine (one `view.mp4` per variant, the folder names give the server
configuration, run, model and variant):

```bash
rsync -avm --include='*/' --include='view.mp4' --exclude='*' \
  bmz5ds@portal.cs.virginia.edu:/bigtemp/bmz5ds/postproc/ ./postproc-videos/
```
