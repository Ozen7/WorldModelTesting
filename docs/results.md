# Results: six models × four GPU configurations

Plan and definitions: [plan.md](plan.md). Each configuration is reported on its own; nothing
is pooled across GPUs. Status: OK, INFEASIBLE (out of memory with the released
configuration) or FAILED (any other reason). "Not run" cells have not been attempted under
the current plan yet.

## Summary (2026-11-17)

All 24 cells were attempted, every one pinned to its node (`slurm/submit.sh`), one GPU per job.

| Model | RTX-5080 | A100-40GB | A100-80GB | H100-NVL |
|---|---|---|---|---|
| PanoWorld | INFEASIBLE | OK | OK | OK |
| HY-Pano 2.0 | INFEASIBLE | INFEASIBLE | OK | OK |
| WorldMirror 2.0 | OK | OK | OK | OK |
| MoVerse | OK | OK | OK | OK |
| Matrix-Game 2.0 | INFEASIBLE (feasible with a one-line change, datapoint only⁵) | OK | OK | OK |
| Matrix-Game 4.0 | INFEASIBLE (bf16) → OK (8-bit, authors' `rtx5080` preset) | OK | OK | OK |

- **RTX 5080: available.** nekomata01 and nekomata02 (partition `gpu`, GRES
  `gpu:nvidia_geforce_rtx_5080:2`, 22 CPUs and 125 GB RAM each; not down, drained or reserved; the
  account `bmz5ds_base` can submit). Test job 6942341 on nekomata01 waited 10 min 41 s and read
  `NVIDIA GeForce RTX 5080`, 16303 MiB, compute capability 12.0, driver 580.159.04, 360 W. No
  fallback to the RTX 4070 Ti Super was needed.
- **INFEASIBLE** (out of GPU memory with the released configuration; errors below): Matrix-Game 2.0,
  HY-Pano and PanoWorld on the RTX-5080, HY-Pano on the A100-40GB, Matrix-Game 4.0's bf16 preset on
  the RTX-5080 (its authors' 8-bit preset then runs). Without an authors' lower-precision
  configuration INFEASIBLE is final (no self-applied quantization, user, 2026-11-16). MoVerse's
  extra Wan-VAE benchmark (not its default) is INFEASIBLE on the RTX-5080 too.
- **FAILED: none.** Before the image rebuilds (approved 2026-11-16, documented in each guide),
  MoVerse and WorldMirror could not run on the H100 or the RTX 5080 (gsplat compiled for sm_80 and
  8.9 only) and HY-Pano and MoVerse had no RTX 5080 kernels (torch CUDA 11.8 / 12.4). After the
  rebuilds every image passed `check.sbatch` on all four nodes (torch, gsplat, flash-attn 2.8.3).
- **Baseline results rerun.** Matrix-Game 2.0 and WorldMirror's A100 numbers came from cougar01,
  which is not one of the four nodes: both now ran on cheetah01. The four baselines on cheetah04
  and serval08 had only H.264 video, so they were rerun for lossless frames; both versions are kept
  (see "Rerun vs baseline"): HY-Pano and PanoWorld per step match, Matrix-Game 4.0 is 6-8% slower
  on the rerun (same software; node load suspected), MoVerse 7% slower (torch 2.6 → 2.7.1 rebuild,
  or node load).
- **Sanity checks** (`stability/README.md`): identical frames 0.00016, a 3×2 px translation
  0.00069 (flow 3.62 px vs 3.61 true), independent noise 0.296, but on 2 unmasked pixels: the
  consistency check masks 99.9996% of a noise frame.
- **Cross-GPU stability** (datapoints, see "Cross-configuration notes"): identical to four
  decimals for WorldMirror on all four GPUs and nearly so for HY-Pano and PanoWorld (pre-built
  content, the same poses); Matrix-Game 2.0 generates different videos on the two A100s
  (0.0322-0.0339; its runs are not seeded, so each draws different noise); MoVerse and Matrix-Game 4.0 make more frames on faster GPUs
  and their warping error falls with speed (MoVerse 0.0334 → 0.0245, Matrix-Game 4.0 0.0164 →
  0.0142).
- **Hard to compare:**
  - HY-Pano (0.0021-0.0022), WorldMirror (0.0026) and PanoWorld (0.0045-0.0047) show pre-built
    content: their error measures how stable a view of a fixed asset is, not generation.
    HY-Pano's views come from one still image; PanoWorld's 854×480 views are cut from a 1024-wide
    360° frame (256 source pixels across 90°), which is soft and lowers the error; WorldMirror
    renders at 518×350 and is upscaled to the 512 px evaluation height.
  - Frame counts differ a lot: MoVerse 48-108 pairs, Matrix-Game 2.0 116 (12 fps, 640×352),
    Matrix-Game 4.0 276-405, the pre-generated ones 300 (the trace's 30 Hz).
  - MoVerse masks 11-20% of pixels as occluded (fast turns at low frame rates), against 0.2-8% for
    the others, so its error averages over fewer pixels.
  - The RTX-5080 Matrix-Game 4.0 result is 8-bit (FP8 linear layers); the other three are bf16.

Per-pair warping errors: `benchmarks/<gpu>/<model>_stability_<job>_per_pair.csv` (with
`_stability_<job>.json` summaries and each run's timing JSONs next to them; `<gpu>` is
`rtx-5080`, `a100-pcie-40gb`, `a100-sxm4-80gb`, `h100-nvl`). Everything a run wrote, including
`lossless.mkv`, is in `outputs/phone/runs/<config>/<job>-<id>/<model>/`.

## Comparable measurements (step 5, 2026-11-29/30)

One definition per metric for every model, taken from the end user's side (user, 2026-11-29;
[`plan.md`](plan.md) step 5), computed by `docker/phone/comparable.py` from what each run saved. The
table under "Results" stays as measured; where the two differ, this one is the comparable number.

- **Latency** = when a frame is on screen minus the head time of the pose it shows. One display
  rule for the streaming models: a frame appears once it is ready, at most one frame per interval of
  the model's own frame rate (Matrix-Game 2.0 12 fps, Matrix-Game 4.0 40 fps, MoVerse 16 fps), and
  the last frame stays on screen while the next is late; no frame is dropped. Pre-generated models:
  the GPU time to compute the view for a head pose.
- **Effective fps** (streaming) = (frames shown − 1) / (last shown − first shown), against the
  model's frame-rate cap ("at the cap" from 95% of it).
- **Generation** (pre-generated) = time to make the asset once, model loading left out.
- **Peak memory** = PyTorch's peak allocation over the run (only says whether a model fits).
- **Stability** = temporal warping error on the frame on screen every 0.1 s (10 Hz).

| Model | Config | Run | Latency: median (p95) | Effective fps (cap) | Generation | Peak memory (PyTorch) | Warp error at 10 Hz: mean / median / p95 (pairs showing a held frame) |
|---|---|---|---|---|---|---|---|
| PanoWorld | A100-40GB | 6942866 | 0.39 ms (0.53) per view | — | 674 s | 32.4 GiB | 0.0086 / 0.0078 / 0.0137 (0%) |
| PanoWorld | A100-80GB | 6942867 | 0.36 ms (0.60) per view | — | 550 s | 32.4 GiB | 0.0085 / 0.0076 / 0.0147 (0%) |
| PanoWorld | H100-NVL | 6942868 | 0.24 ms (0.39) per view | — | 303 s | 31.9 GiB | 0.0086 / 0.0076 / 0.0132 (0%) |
| HY-Pano 2.0 | A100-80GB | 6942759 | 0.74 ms (0.83) per view | — | 144 s | 62.0 GiB | 0.0025 / 0.0025 / 0.0034 (0%) |
| HY-Pano 2.0 | H100-NVL | 6942760 | 0.34 ms (0.37) per view | — | 99 s | 62.0 GiB | 0.0025 / 0.0025 / 0.0035 (0%) |
| WorldMirror 2.0 | RTX-5080 | 6942739 | 2.89 ms (3.01) per view | — | 10.1 s | 12.2 GiB | 0.0037 / 0.0028 / 0.0086 (0%) |
| WorldMirror 2.0 | A100-40GB | 6942742 | 3.54 ms (5.69) per view | — | 9.3 s | 12.2 GiB | 0.0037 / 0.0028 / 0.0085 (0%) |
| WorldMirror 2.0 | A100-80GB | 6942743 | 3.43 ms (3.74) per view | — | 9.4 s | 12.2 GiB | 0.0037 / 0.0028 / 0.0085 (0%) |
| WorldMirror 2.0 | H100-NVL | 6942744 | 2.44 ms (2.60) per view | — | 8.6 s | 14.9 GiB | 0.0037 / 0.0028 / 0.0086 (0%) |
| MoVerse | RTX-5080 | 6942753 | 1.30 s (1.65) | 4.4 of 16 (below) | — | 13.8 GiB | 0.0117 / 0.0001 / 0.0509 (69%) |
| MoVerse | A100-40GB | 6942754 | 1.00 s (1.30) | 5.7 of 16 (below) | — | 13.8 GiB | 0.0140 / 0.0001 / 0.0664 (59%) |
| MoVerse | A100-80GB | 6942755 | 0.91 s (1.11) | 6.4 of 16 (below) | — | 13.8 GiB | 0.0130 / 0.0001 / 0.0405 (56%) |
| MoVerse | H100-NVL | 6942756 | 0.62 s (0.69) | 10.2 of 16 (below) | — | 13.8 GiB | 0.0196 / 0.0159 / 0.0529 (28%) |
| Matrix-Game 2.0 | A100-40GB | 7031990 (live) | 1.82 s (1.82) | 11.7 of 12 (at the cap) | — | 15.6 GiB | 0.0339 / 0.0359 / 0.0559 (3%) |
| Matrix-Game 2.0 | A100-80GB | 7031991 (live) | 1.72 s (1.72) | 11.6 of 12 (at the cap) | — | 15.6 GiB | 0.0342 / 0.0346 / 0.0583 (3%) |
| Matrix-Game 2.0 | H100-NVL | 7031992 (live) | 1.67 s (1.67) | 11.3 of 12 (below) | — | 15.7 GiB | 0.0321 / 0.0338 / 0.0543 (6%) |
| Matrix-Game 4.0 (8-bit) | RTX-5080 | 6942810 | 0.16 s (0.18) | 32.0 of 40 (below) | — | 10.8 GiB | 0.0210 / 0.0181 / 0.0398 (0%) |
| Matrix-Game 4.0 | A100-40GB | 6942750 | 0.21 s (0.24) | 26.4 of 40 (below) | — | 20.1 GiB | 0.0212 / 0.0173 / 0.0410 (1%) |
| Matrix-Game 4.0 | A100-80GB | 6942751 | 0.19 s (0.23) | 29.1 of 40 (below) | — | 20.1 GiB | 0.0207 / 0.0172 / 0.0394 (0%) |
| Matrix-Game 4.0 | H100-NVL | 6942752 | 0.14 s (0.14) | 39.8 of 40 (at the cap) | — | 20.2 GiB | 0.0199 / 0.0174 / 0.0356 (0%) |

The four INFEASIBLE cells, and Matrix-Game 4.0's bf16 attempt on the RTX-5080, stay INFEASIBLE
(below). Notes:

- **Matrix-Game 2.0 is now measured live** (`benchmark.py --live`, the way Matrix-Game 4.0 is): a
  throwaway warm-up session, then each step starts once its 1 s of head motion has passed and the
  previous step is done, on the real clock. The old rows reconstructed this after the run (1.82, 2.06
  and 1.41 s on the A100-40GB, A100-80GB and H100-NVL); live: 1.82, 1.72 and 1.67 s. On the H100 one step took 0.75 s instead of 0.47 s; since
  Matrix-Game 2.0 shows 12 fps of 12 fps content, that delay stays in every later frame, so its
  latency (1.67 s) is close to the A100-40GB's.
- **The common display rule changes the other two a little**: Matrix-Game 4.0 on the H100 121 → 140
  ms (its upstream player dropped frames from a 4-frame queue; this rule shows them all), MoVerse on
  the H100 646 → 615 ms (16 fps pacing instead of the web player's slower adaptive one).
- **The 10 Hz stability rewards held frames.** When a model makes fewer than 10 frames per second,
  several 0.1 s pairs show the same frame (zero error), so the slower the GPU, the lower MoVerse's
  number (0.0117 on the RTX-5080, 69% of pairs held, vs 0.0196 on the H100-NVL, 28% held), the
  reverse of the native-rate metric. The held share is given so this stays visible.
- **PanoWorld's view times are now GPU times** (`apptainer/panoworld/views_gpu.py`, HY-Pano's method
  with PanoWorld's own projection; the same pixels as before, mean difference 0.0). The CPU times
  in the table below are discarded (user, 2026-11-29). Its generation time leaves out the start-up
  and the model loading (`wall_s` minus both).
- Peak memory is PyTorch's allocation, which is less than the whole GPU's use (the INFEASIBLE errors
  below give both).
- **WorldMirror runs below upstream's defaults** (user's decision, 2026-12-04): it reconstructs
  Messy_Room from 16 of its 32 images at `--target-size 518` (518×350); upstream's defaults are 952
  px and all images. Input size is treated as a serving choice. At 952 px, 16 images need 25.8 GiB
  and 32 do not fit in 40 GB (`benchmarks/a100-40gb/worldmirror_amp.json`, cougar01), so at
  upstream's defaults the RTX-5080 and A100-40GB cells would not fit.
- **Matrix-Game 4.0's camera trails the head in fast turns; this is not in its latency** (noted, not
  added; user, 2026-12-02: the latency is head → output). Its latency starts at the game's capture
  time, but the game turns its camera at most 90° per simulation second (upstream's
  `MaxDegreesPerSecond` in `game/src/CameraInput.h`, discarding the excess), and less in wall-clock
  time when the game slows down for the model. How long ago the head was at the camera's yaw,
  estimated from the recorded camera yaw against the head target: median 7 / 9 / 12 ms, while
  turning faster than 20°/s 15 / 76 / 87 ms, p95 0.40 / 1.10 / 0.76 s (H100-NVL / A100-80GB /
  A100-40GB; RTX-5080 8-bit: 8 ms, 73 ms, 1.12 s; movement trace on the H100: 10 ms, 36 ms,
  0.86 s). Yaw RMS 6.9-10.5° (max 31-41°). MoVerse and the pre-generated models set their camera
  from the head pose itself, so they have none; Matrix-Game 2.0's camera (mouse capped at ~16°/s)
  likely trails too but its pose is not recorded (not computed).

## Movement trace (H100-NVL, 2026-11-26/29)

The 30 s trace `alyx-p43-0602-30s` ([`plan.md`](plan.md)): real head rotation from the Alyx
recording (pitch −50° to +56°, yaw −71° to +130°) plus a seeded move/stop walk (9 moves, 20.5 s
moving, 24.8 m, ending 9.4 m from the start). Same definitions as above.

| Model | Run | Takes | Latency: median (p95) | Effective fps (cap) | Generation | Warp error at 10 Hz: mean (held) |
|---|---|---|---|---|---|---|
| PanoWorld | 7031999 | rotation only | 0.24 ms (0.26) per view | — | 309 s | 0.0070 (0%) |
| HY-Pano 2.0 | 7031998 | rotation only | 0.34 ms (0.38) per view | — | 96 s | 0.0023 (0%) |
| WorldMirror 2.0 | 7031997 | rotation + position | 0.97 ms (58.5) per view | — | 6.1 s | 0.0038 (0%; mostly empty frames) |
| MoVerse | 7006793 | rotation + position | 0.62 s (0.68) | 10.3 of 16 (below) | — | 0.0328 (27%) |
| Matrix-Game 2.0 | 7034117 (live) | rotation + W/S/A/D | 1.40 s (1.40) | 11.9 of 12 (at the cap) | — | 0.0308 (1%) |
| Matrix-Game 4.0 | 7031996 | rotation + forward/right | 0.14 s (0.15) | 38.8 of 40 (at the cap) | — | 0.0276 (0%) |

- Latency and frame rate do not change with the trace; stability gets worse with the bigger head
  motion (Matrix-Game 4.0 0.0199 → 0.0276, MoVerse 0.0196 → 0.0328 at 10 Hz).
- **MoVerse leaves its scene.** The alcove scaffold covers one room; after 2-3 m of walking (by
  t ≈ 6 s) the scaffold render is mostly black and MoVerse invents the surroundings (new rooms, a
  corridor), so most of the 30 s shows MoVerse outside its scene.
- **WorldMirror shows mostly empty space; its walk numbers are not used (user, 2026-12-02).** At 1
  scene unit per metre (the same as MoVerse's `--pos-scale 1.0`), the camera leaves the
  reconstruction within the first second: 93.6% of the pixels are empty on average. The
  reconstruction is not in metres (the start view's median depth is 0.38 units). The run is kept
  as data; WorldMirror is evaluated on its reconstruction without movement (the default trace).
- Matrix-Game 2.0 (live, job 7034117, serval08): 357 frames, PyTorch peak 16.3 GiB; its latency is
  lower than on the default trace (1.67 s) because no step was slow in this run (see the note on the
  H100 above).

## Upscaling and interpolation on the local RTX 5080 (2026-11-30)

Real-ESRGAN x2plus and RIFE 4.25 at their released defaults ([`postproc.md`](postproc.md)). **Server
→ local**: each run's frames replayed into the post-processing on an RTX 5080 (nekomata01) at the
times they left the server; transfer not included. Each cell: latency median · effective fps, same
definitions as above (output rate 60 or 90 fps for interpolation; no frames dropped, so a
post-processing slower than its input builds a queue that grows for the whole run).

| Model | Server | Before (server only) | up2x | interp60 | interp90 | up2x+interp60 | up2x+interp90 |
|---|---|---|---|---|---|---|---|
| HY-Pano 2.0 | A100-80GB | 0.74 ms per view | 4.40 s · 16 fps | — | — | — | — |
| HY-Pano 2.0 | H100-NVL | 0.34 ms per view | 4.44 s · 16 fps | — | — | — | — |
| WorldMirror 2.0 | A100-40GB | 3.54 ms per view | 0.89 s · 26 fps | — | — | — | — |
| WorldMirror 2.0 | A100-80GB | 3.43 ms per view | 0.90 s · 26 fps | — | — | — | — |
| WorldMirror 2.0 | H100-NVL | 2.44 ms per view | 0.90 s · 26 fps | — | — | — | — |
| MoVerse | A100-40GB | 1.00 s · 6 fps | 1.14 s · 6 fps | 1.42 s · 54 fps | 1.43 s · 81 fps | 3.56 s · 39 fps | 5.87 s · 45 fps |
| MoVerse | A100-80GB | 0.91 s · 6 fps | 1.04 s · 6 fps | 1.27 s · 55 fps | 1.28 s · 82 fps | 3.68 s · 38 fps | 6.07 s · 44 fps |
| PanoWorld | A100-40GB | 0.39 ms per view | 8.60 s · 11 fps | — | — | — | — |
| PanoWorld | A100-80GB | 0.36 ms per view | 8.60 s · 11 fps | — | — | — | — |
| PanoWorld | H100-NVL | 0.24 ms per view | 8.60 s · 11 fps | — | — | — | — |
| MoVerse | H100-NVL | 0.62 s · 10 fps | 0.76 s · 10 fps | 0.79 s · 56 fps | 0.80 s · 85 fps | 5.02 s · 32 fps | 7.40 s · 38 fps |
| Matrix-Game 2.0 | A100-40GB | 1.82 s · 12 fps | 1.87 s · 12 fps | 1.90 s · 58 fps | 1.91 s · 87 fps | 2.15 s · 55 fps | 3.61 s · 65 fps |
| Matrix-Game 2.0 | A100-80GB | 1.72 s · 12 fps | 1.77 s · 12 fps | 1.80 s · 58 fps | 1.80 s · 87 fps | 2.05 s · 55 fps | 3.27 s · 67 fps |
| Matrix-Game 2.0 | H100-NVL | 1.67 s · 11 fps | 1.71 s · 11 fps | 1.74 s · 56 fps | 1.75 s · 84 fps | 1.95 s · 54 fps | 2.94 s · 67 fps |
| Matrix-Game 4.0 | A100-40GB | 0.21 s · 26 fps | 7.76 s · 11 fps | 0.42 s · 58 fps | 0.36 s · 88 fps | 13.09 s · 17 fps | 15.80 s · 23 fps |
| Matrix-Game 4.0 | A100-80GB | 0.19 s · 29 fps | 8.79 s · 11 fps | 0.30 s · 59 fps | 0.30 s · 89 fps | 14.15 s · 16 fps | 16.73 s · 22 fps |
| Matrix-Game 4.0 | H100-NVL | 0.14 s · 40 fps | 13.47 s · 11 fps | 0.24 s · 59 fps | 0.21 s · 89 fps | 18.51 s · 13 fps | 21.14 s · 18 fps |

- **Interpolation keeps up everywhere**: RIFE takes 6.5-7.2 ms per output frame at 640-864 px
  wide, and 54-89 fps reach the screen. It adds latency (+0.07-0.21 s for Matrix-Game 4.0,
  +0.18-0.42 s for MoVerse, +0.08 s for Matrix-Game 2.0) for two reasons, not RIFE's compute:
  - An in-between frame needs the next input frame, and the models deliver frames in chunks (4
    at a time): the frames after a chunk's last one wait for the whole next chunk (MoVerse on the
    H100: frames 97 ms apart in head time, chunks every ~390 ms).
  - The output shows head time in steps of exactly 1/F at most one frame per 1/F, with no frame
    dropped, so it can never catch up: every output frame has at least the latency of the one
    before it, and the worst wait of the run holds for the rest of it (median ≈ p95 ≈ max).
    MoVerse H100 interp60: 0.794 s = its worst next-chunk wait (0.798 s, at 3.4 s). Matrix-Game
    4.0 H100 interp60: 0.238 s on every output frame from the third on, set by one post-processing
    delay at the start (an in-between frame ready 85 ms after its input arrived; RIFE's first calls
    16.6 ms instead of ~7, although both tools are warmed up 3 times before every run; the rest of
    the delay is not explained). Without it the worst next-frame wait is 0.166 s.
  Without interpolation MoVerse catches up after a chunk (16 fps display cap, ~10 fps content), so
  its base latency is lower than the interpolated output's. Kept as measured (user, 2026-12-02).
- **Upscaling does not keep up with more than ~11 fps on the 5080**: Real-ESRGAN takes 83-88 ms per
  832-864×480 frame (60 ms per 640×480 HY-Pano view, 37 ms per 518×350 WorldMirror view). Inputs
  faster than that queue up: Matrix-Game 4.0 up2x shows 11 fps of 40 with 7.8-13.5 s latency, and
  the faster the server, the longer the queue. MoVerse (6-10 fps in) just keeps up. PanoWorld's
  854×480 views take 87 ms each: 11 of 30 fps, 8.6 s median latency on all three servers (the
  views arrive at the trace's 30 Hz whatever the server). Matrix-Game 2.0 (12 fps at 640×352, 44 ms
  per frame) keeps up: +0.04-0.05 s.
- Upscale + interpolate (RIFE then at 1664-1728×960, 15-17 ms per frame) cannot keep up with
  MoVerse or Matrix-Game 4.0. Matrix-Game 2.0's smaller frames (1280×704, 8.9 ms per frame) keep
  up at 60 fps (+0.25-0.33 s) but not at 90 fps (2.9-3.6 s).
- The post-processing itself needs at most 1.6 GiB (PyTorch).
- Replays: jobs 7034113, 7035548 (nekomata01) and 7032315 (the first test).

### Same GPU: model and post-processing on one RTX 5080

The models that run on the 5080, live with the post-processing next to them (`slurm/postproc-live.sbatch`).

| Model | Alone on the 5080 | up2x | interp60 | interp90 | up2x+interp60 | up2x+interp90 |
|---|---|---|---|---|---|---|
| MoVerse | 1.30 s · 4 fps | **INFEASIBLE** | 2.64 s · 49 fps | 3.18 s · 69 fps | **INFEASIBLE** | **INFEASIBLE** |
| Matrix-Game 4.0 (8-bit) | 0.16 s · 32 fps | 8.53 s · 9 fps | 1.00 s · 53 fps | 3.41 s · 64 fps | 15.44 s · 17 fps | 17.82 s · 23 fps |
| WorldMirror 2.0 | 2.89 ms per view | 1.60 s · 24 fps | — | — | — | — |

- **MoVerse does not fit next to Real-ESRGAN**: "CUDA out of memory. Tried to allocate 80.00 MiB ...
  total capacity 15.47 GiB of which 58.38 MiB is free"; MoVerse had 13.91 GiB in use and the
  post-processing 1.49 GiB (up2x; with up2x+interp 13.19 and 2.26 GiB).
- Sharing the GPU slows both sides: RIFE takes 11-12 ms per frame instead of 6.6 (its scene check 9
  ms instead of 0.7); Matrix-Game 4.0 itself drops from 32 to 26 fps next to interpolation and to
  19-20 fps next to upscaling (0.16 → 0.21-0.29 s), MoVerse from 4.4 to 2.9-3.3 fps.
- WorldMirror fits next to Real-ESRGAN (job 7035547, nekomata01): 41 ms per 518×350 view while
  sharing the GPU (37 ms in the replays), 24 of 30 fps, 1.60 s median latency (p95 2.54 s; the
  queue grows).

### Stability per frame, at 10 Hz and at 5 Hz (2026-12-02)

User, 2026-12-02: the warping error on three samplings, side by side, since the 10 Hz one rewards
held frames. **Per frame**: every frame the model made, in order (the native metric, already
computed for every run); for a post-processed variant every output frame (60/90 fps for
interpolation), regenerated untimed on an RTX 5080 from the same inputs (`postprocess.py
--every-frame`, checked against the frames the timed run kept), because the timed runs kept only the
10 Hz frames. **10 Hz / 5 Hz**: the frame on screen every 0.1 / 0.2 s (5 Hz = every other 10 Hz
frame); a held frame repeats, and the share of pairs showing one is given. Per frame compares frames
1/fps apart, so it favours fast models; 10 Hz and 5 Hz compare every model over the same interval.
The "rate" in the per-frame column is 1 / the median gap between consecutive frames' times
(`stability/warp_error.py`), which for a model that delivers in chunks is the rate within a chunk,
not its average: Matrix-Game 4.0 on the A100-40GB shows 38.6 fps there but averages 26.7 fps (its
effective fps in the comparable table is 26.4).

Jobs 7042657 (5 Hz, adriatic02) and 7042658 (every output frame, nekomata01, RTX 5080), all 87 rc=0. The regenerated frames match the timed runs' saved frames: all 19 up2x variants bit for bit; the replayed interpolation variants within 1-4 of 255 (mean ≤ 0.002; RIFE in fp32 is not bit-reproducible); the same-GPU interpolation variants mean 0.006-0.025 of 255 with a few pixels up to 91 (their head times came over the FIFO at full precision, the regeneration uses the 4-decimal ones of comparable.json). Held frames at 5 Hz remain where a model delivers in bursts: MoVerse on the RTX-5080 (4 frames every ~0.9 s) 59% held.

| Model | Config | Run | Variant | Per frame: mean / median / p95 (pairs, rate) | 10 Hz: mean / median / p95 (held) | 5 Hz: mean / median / p95 (held) |
|---|---|---|---|---|---|---|
| panoworld | A100-40GB | panoworld-6942866 | — | 0.0046 / 0.0051 / 0.0099 (300, 30.0 fps) | 0.0086 / 0.0078 / 0.0137 (0%) | 0.0151 / 0.0121 / 0.0230 (0%) |
| panoworld | A100-40GB | panoworld-6942866 | up2x | 0.0081 / 0.0082 / 0.0132 (300, 30.0 fps) | 0.0084 / 0.0086 / 0.0135 (0%) | 0.0112 / 0.0101 / 0.0165 (0%) |
| panoworld | A100-80GB | panoworld-6942867 | — | 0.0045 / 0.0050 / 0.0097 (300, 30.0 fps) | 0.0085 / 0.0076 / 0.0147 (0%) | 0.0137 / 0.0118 / 0.0232 (0%) |
| panoworld | A100-80GB | panoworld-6942867 | up2x | 0.0078 / 0.0078 / 0.0130 (300, 30.0 fps) | 0.0081 / 0.0083 / 0.0131 (0%) | 0.0108 / 0.0097 / 0.0160 (0%) |
| panoworld | H100-NVL | panoworld-6942868 | — | 0.0047 / 0.0051 / 0.0098 (300, 30.0 fps) | 0.0086 / 0.0076 / 0.0132 (0%) | 0.0144 / 0.0119 / 0.0248 (0%) |
| panoworld | H100-NVL | panoworld-6942868 | up2x | 0.0081 / 0.0082 / 0.0133 (300, 30.0 fps) | 0.0084 / 0.0087 / 0.0135 (0%) | 0.0113 / 0.0102 / 0.0160 (0%) |
| panoworld | H100-NVL | panoworld-alyx-p43-0602-30s-7031999 | — | 0.0037 / 0.0029 / 0.0086 (900, 30.0 fps) | 0.0070 / 0.0065 / 0.0113 (0%) | 0.0139 / 0.0101 / 0.0288 (0%) |
| hyworld-qwen | A100-80GB | hyworld-pano-6942759 | — | 0.0021 / 0.0022 / 0.0027 (300, 30.0 fps) | 0.0025 / 0.0025 / 0.0034 (0%) | 0.0029 / 0.0027 / 0.0044 (0%) |
| hyworld-qwen | A100-80GB | hyworld-pano-6942759 | up2x | 0.0037 / 0.0039 / 0.0046 (300, 30.0 fps) | 0.0039 / 0.0040 / 0.0047 (1%) | 0.0043 / 0.0042 / 0.0062 (0%) |
| hyworld-qwen | H100-NVL | hyworld-pano-6942760 | — | 0.0022 / 0.0023 / 0.0028 (300, 30.0 fps) | 0.0025 / 0.0025 / 0.0035 (0%) | 0.0030 / 0.0028 / 0.0049 (0%) |
| hyworld-qwen | H100-NVL | hyworld-pano-6942760 | up2x | 0.0038 / 0.0041 / 0.0047 (300, 30.0 fps) | 0.0040 / 0.0042 / 0.0050 (1%) | 0.0045 / 0.0043 / 0.0062 (0%) |
| hyworld-qwen | H100-NVL | hyworld-pano-alyx-p43-0602-30s-7031998 | — | 0.0019 / 0.0021 / 0.0028 (900, 30.0 fps) | 0.0023 / 0.0023 / 0.0041 (0%) | 0.0042 / 0.0025 / 0.0065 (0%) |
| worldmirror | RTX-5080 | worldmirror-6942739 | — | 0.0026 / 0.0025 / 0.0041 (300, 30.0 fps) | 0.0037 / 0.0028 / 0.0086 (0%) | 0.0054 / 0.0033 / 0.0137 (0%) |
| worldmirror | A100-40GB | worldmirror-6942742 | — | 0.0026 / 0.0025 / 0.0040 (300, 30.0 fps) | 0.0037 / 0.0028 / 0.0085 (0%) | 0.0054 / 0.0032 / 0.0135 (0%) |
| worldmirror | A100-40GB | worldmirror-6942742 | up2x | 0.0051 / 0.0054 / 0.0065 (300, 30.0 fps) | 0.0063 / 0.0059 / 0.0112 (0%) | 0.0080 / 0.0062 / 0.0181 (0%) |
| worldmirror | A100-80GB | worldmirror-6942743 | — | 0.0026 / 0.0025 / 0.0040 (300, 30.0 fps) | 0.0037 / 0.0028 / 0.0085 (0%) | 0.0054 / 0.0032 / 0.0135 (0%) |
| worldmirror | A100-80GB | worldmirror-6942743 | up2x | 0.0051 / 0.0054 / 0.0065 (300, 30.0 fps) | 0.0063 / 0.0059 / 0.0111 (0%) | 0.0080 / 0.0062 / 0.0181 (0%) |
| worldmirror | H100-NVL | worldmirror-6942744 | — | 0.0026 / 0.0025 / 0.0041 (300, 30.0 fps) | 0.0037 / 0.0028 / 0.0086 (0%) | 0.0055 / 0.0033 / 0.0135 (0%) |
| worldmirror | H100-NVL | worldmirror-6942744 | up2x | 0.0051 / 0.0054 / 0.0065 (300, 30.0 fps) | 0.0063 / 0.0059 / 0.0104 (0%) | 0.0080 / 0.0061 / 0.0176 (0%) |
| worldmirror | H100-NVL | worldmirror-alyx-p43-0602-30s-7031997 | — | 0.0024 / 0.0000 / 0.0113 (900, 30.0 fps) | 0.0038 / 0.0000 / 0.0168 (0%) | 0.0066 / 0.0000 / 0.0240 (0%) |
| worldmirror | same GPU | postproc-live-7035547 (live) | up2x | 0.0052 / 0.0055 / 0.0065 (300, 30.0 fps) | 0.0063 / 0.0060 / 0.0097 (0%) | 0.0079 / 0.0062 / 0.0159 (0%) |
| moverse | RTX-5080 | moverse-6942753 | — | 0.0334 / 0.0282 / 0.0866 (48, 4.2 fps) | 0.0117 / 0.0001 / 0.0509 (69%) | 0.0135 / 0.0001 / 0.0502 (59%) |
| moverse | A100-40GB | moverse-6942754 | — | 0.0307 / 0.0258 / 0.0710 (64, 5.6 fps) | 0.0140 / 0.0001 / 0.0664 (59%) | 0.0208 / 0.0162 / 0.0732 (45%) |
| moverse | A100-40GB | moverse-6942754 | up2x | 0.0338 / 0.0282 / 0.0716 (64, 5.6 fps) | 0.0186 / 0.0079 / 0.0586 (50%) | 0.0256 / 0.0234 / 0.0769 (35%) |
| moverse | A100-40GB | moverse-6942754 | interp60 | 0.0047 / 0.0038 / 0.0114 (600, 59.9 fps) | 0.0170 / 0.0138 / 0.0428 (6%) | 0.0274 / 0.0228 / 0.0719 (4%) |
| moverse | A100-40GB | moverse-6942754 | interp90 | 0.0035 / 0.0030 / 0.0088 (900, 90.1 fps) | 0.0168 / 0.0136 / 0.0469 (7%) | 0.0265 / 0.0228 / 0.0709 (4%) |
| moverse | A100-40GB | moverse-6942754 | up2x+interp60 | 0.0052 / 0.0042 / 0.0125 (600, 59.9 fps) | 0.0147 / 0.0111 / 0.0385 (3%) | 0.0245 / 0.0225 / 0.0564 (3%) |
| moverse | A100-40GB | moverse-6942754 | up2x+interp90 | 0.0040 / 0.0034 / 0.0092 (900, 90.1 fps) | 0.0119 / 0.0090 / 0.0317 (3%) | 0.0214 / 0.0176 / 0.0470 (2%) |
| moverse | A100-80GB | moverse-6942755 | — | 0.0268 / 0.0251 / 0.0459 (68, 6.3 fps) | 0.0130 / 0.0001 / 0.0405 (56%) | 0.0184 / 0.0136 / 0.0533 (43%) |
| moverse | A100-80GB | moverse-6942755 | up2x | 0.0294 / 0.0279 / 0.0478 (68, 6.3 fps) | 0.0168 / 0.0123 / 0.0458 (44%) | 0.0261 / 0.0245 / 0.0549 (28%) |
| moverse | A100-80GB | moverse-6942755 | interp60 | 0.0042 / 0.0037 / 0.0097 (600, 59.9 fps) | 0.0155 / 0.0137 / 0.0351 (6%) | 0.0240 / 0.0224 / 0.0429 (4%) |
| moverse | A100-80GB | moverse-6942755 | interp90 | 0.0032 / 0.0030 / 0.0070 (900, 90.1 fps) | 0.0158 / 0.0139 / 0.0349 (5%) | 0.0241 / 0.0223 / 0.0434 (4%) |
| moverse | A100-80GB | moverse-6942755 | up2x+interp60 | 0.0049 / 0.0043 / 0.0106 (600, 59.9 fps) | 0.0136 / 0.0095 / 0.0377 (3%) | 0.0236 / 0.0215 / 0.0445 (3%) |
| moverse | A100-80GB | moverse-6942755 | up2x+interp90 | 0.0037 / 0.0034 / 0.0079 (900, 90.1 fps) | 0.0111 / 0.0082 / 0.0275 (2%) | 0.0195 / 0.0167 / 0.0429 (2%) |
| moverse | H100-NVL | moverse-6942756 | — | 0.0245 / 0.0229 / 0.0511 (108, 10.3 fps) | 0.0196 / 0.0159 / 0.0529 (28%) | 0.0288 / 0.0244 / 0.0677 (4%) |
| moverse | H100-NVL | moverse-6942756 | up2x | 0.0276 / 0.0255 / 0.0568 (108, 10.3 fps) | 0.0235 / 0.0235 / 0.0486 (12%) | 0.0300 / 0.0275 / 0.0598 (2%) |
| moverse | H100-NVL | moverse-6942756 | interp60 | 0.0055 / 0.0043 / 0.0128 (600, 59.9 fps) | 0.0211 / 0.0178 / 0.0513 (3%) | 0.0248 / 0.0199 / 0.0479 (2%) |
| moverse | H100-NVL | moverse-6942756 | interp90 | 0.0041 / 0.0035 / 0.0096 (900, 90.1 fps) | 0.0209 / 0.0182 / 0.0509 (3%) | 0.0250 / 0.0199 / 0.0487 (2%) |
| moverse | H100-NVL | moverse-6942756 | up2x+interp60 | 0.0064 / 0.0053 / 0.0142 (600, 59.9 fps) | 0.0158 / 0.0120 / 0.0394 (1%) | 0.0251 / 0.0224 / 0.0502 (1%) |
| moverse | H100-NVL | moverse-6942756 | up2x+interp90 | 0.0048 / 0.0042 / 0.0106 (900, 90.1 fps) | 0.0133 / 0.0101 / 0.0348 (1%) | 0.0232 / 0.0210 / 0.0485 (1%) |
| moverse | H100-NVL | moverse-alyx-p43-0602-30s-7006793 | — | 0.0419 / 0.0392 / 0.0779 (316, 10.3 fps) | 0.0328 / 0.0351 / 0.0774 (27%) | 0.0471 / 0.0417 / 0.0976 (3%) |
| moverse | same GPU | postproc-live-7034114 (live) | interp90 | 0.0028 / 0.0025 / 0.0063 (900, 90.1 fps) | 0.0109 / 0.0086 / 0.0280 (14%) | 0.0186 / 0.0168 / 0.0491 (9%) |
| moverse | same GPU | postproc-live-7034539 (live) | interp60 | 0.0040 / 0.0032 / 0.0097 (600, 59.9 fps) | 0.0129 / 0.0100 / 0.0333 (14%) | 0.0223 / 0.0180 / 0.0698 (10%) |
| matrix-game-2 | A100-40GB | matrix-game-2-7031990 | — | 0.0330 / 0.0353 / 0.0560 (116, 12.0 fps) | 0.0339 / 0.0359 / 0.0559 (3%) | 0.0422 / 0.0463 / 0.0567 (2%) |
| matrix-game-2 | A100-40GB | matrix-game-2-7031990 | up2x | 0.0358 / 0.0367 / 0.0586 (116, 12.0 fps) | 0.0364 / 0.0380 / 0.0620 (2%) | 0.0448 / 0.0476 / 0.0646 (0%) |
| matrix-game-2 | A100-40GB | matrix-game-2-7031990 | interp60 | 0.0101 / 0.0078 / 0.0254 (580, 59.9 fps) | 0.0302 / 0.0319 / 0.0495 (2%) | 0.0385 / 0.0421 / 0.0521 (2%) |
| matrix-game-2 | A100-40GB | matrix-game-2-7031990 | interp90 | 0.0081 / 0.0071 / 0.0204 (870, 90.1 fps) | 0.0300 / 0.0322 / 0.0500 (1%) | 0.0386 / 0.0421 / 0.0519 (0%) |
| matrix-game-2 | A100-40GB | matrix-game-2-7031990 | up2x+interp60 | 0.0101 / 0.0094 / 0.0201 (580, 59.9 fps) | 0.0311 / 0.0314 / 0.0502 (1%) | 0.0397 / 0.0424 / 0.0533 (0%) |
| matrix-game-2 | A100-40GB | matrix-game-2-7031990 | up2x+interp90 | 0.0078 / 0.0076 / 0.0147 (870, 90.1 fps) | 0.0290 / 0.0283 / 0.0515 (0%) | 0.0387 / 0.0397 / 0.0566 (0%) |
| matrix-game-2 | A100-80GB | matrix-game-2-7031991 | — | 0.0335 / 0.0336 / 0.0575 (116, 12.0 fps) | 0.0342 / 0.0346 / 0.0583 (3%) | 0.0435 / 0.0489 / 0.0591 (2%) |
| matrix-game-2 | A100-80GB | matrix-game-2-7031991 | up2x | 0.0366 / 0.0359 / 0.0607 (116, 12.0 fps) | 0.0368 / 0.0371 / 0.0606 (2%) | 0.0458 / 0.0484 / 0.0637 (0%) |
| matrix-game-2 | A100-80GB | matrix-game-2-7031991 | interp60 | 0.0103 / 0.0082 / 0.0264 (580, 59.9 fps) | 0.0309 / 0.0318 / 0.0523 (2%) | 0.0392 / 0.0424 / 0.0521 (2%) |
| matrix-game-2 | A100-80GB | matrix-game-2-7031991 | interp90 | 0.0083 / 0.0073 / 0.0197 (870, 90.1 fps) | 0.0309 / 0.0318 / 0.0523 (2%) | 0.0392 / 0.0424 / 0.0521 (2%) |
| matrix-game-2 | A100-80GB | matrix-game-2-7031991 | up2x+interp60 | 0.0103 / 0.0094 / 0.0206 (580, 59.9 fps) | 0.0311 / 0.0303 / 0.0553 (1%) | 0.0404 / 0.0416 / 0.0566 (0%) |
| matrix-game-2 | A100-80GB | matrix-game-2-7031991 | up2x+interp90 | 0.0080 / 0.0075 / 0.0151 (870, 90.1 fps) | 0.0298 / 0.0259 / 0.0546 (0%) | 0.0400 / 0.0409 / 0.0595 (0%) |
| matrix-game-2 | H100-NVL | matrix-game-2-7031992 | — | 0.0326 / 0.0331 / 0.0537 (116, 12.0 fps) | 0.0321 / 0.0338 / 0.0543 (6%) | 0.0397 / 0.0429 / 0.0555 (4%) |
| matrix-game-2 | H100-NVL | matrix-game-2-7031992 | up2x | 0.0350 / 0.0348 / 0.0601 (116, 12.0 fps) | 0.0348 / 0.0348 / 0.0627 (5%) | 0.0446 / 0.0467 / 0.0645 (2%) |
| matrix-game-2 | H100-NVL | matrix-game-2-7031992 | interp60 | 0.0101 / 0.0079 / 0.0254 (580, 59.9 fps) | 0.0293 / 0.0311 / 0.0502 (4%) | 0.0370 / 0.0394 / 0.0511 (2%) |
| matrix-game-2 | H100-NVL | matrix-game-2-7031992 | interp90 | 0.0081 / 0.0072 / 0.0189 (870, 90.1 fps) | 0.0291 / 0.0303 / 0.0501 (3%) | 0.0374 / 0.0403 / 0.0518 (0%) |
| matrix-game-2 | H100-NVL | matrix-game-2-7031992 | up2x+interp60 | 0.0098 / 0.0090 / 0.0196 (580, 59.9 fps) | 0.0299 / 0.0304 / 0.0528 (3%) | 0.0385 / 0.0384 / 0.0537 (0%) |
| matrix-game-2 | H100-NVL | matrix-game-2-7031992 | up2x+interp90 | 0.0076 / 0.0073 / 0.0144 (870, 90.1 fps) | 0.0281 / 0.0265 / 0.0535 (0%) | 0.0377 / 0.0383 / 0.0560 (0%) |
| matrix-game-2 | H100-NVL | matrix-game-2-alyx-p43-0602-30s-7034117 | — | 0.0302 / 0.0295 / 0.0508 (356, 12.0 fps) | 0.0308 / 0.0306 / 0.0518 (1%) | 0.0364 / 0.0380 / 0.0545 (1%) |
| matrix-game-4 | RTX-5080 | matrix-game-4-rtx5080-6942810 | — | 0.0152 / 0.0117 / 0.0326 (329, 39.3 fps) | 0.0210 / 0.0181 / 0.0398 (0%) | 0.0249 / 0.0211 / 0.0466 (0%) |
| matrix-game-4 | A100-40GB | matrix-game-4-6942750 | — | 0.0164 / 0.0121 / 0.0389 (276, 38.6 fps) | 0.0212 / 0.0173 / 0.0410 (1%) | 0.0254 / 0.0205 / 0.0516 (0%) |
| matrix-game-4 | A100-40GB | matrix-game-4-6942750 | up2x | 0.0168 / 0.0129 / 0.0380 (276, 38.6 fps) | 0.0170 / 0.0130 / 0.0380 (0%) | 0.0205 / 0.0172 / 0.0401 (0%) |
| matrix-game-4 | A100-40GB | matrix-game-4-6942750 | interp60 | 0.0080 / 0.0057 / 0.0241 (620, 59.9 fps) | 0.0194 / 0.0156 / 0.0399 (2%) | 0.0238 / 0.0188 / 0.0488 (0%) |
| matrix-game-4 | A100-40GB | matrix-game-4-6942750 | interp90 | 0.0058 / 0.0041 / 0.0192 (930, 90.1 fps) | 0.0197 / 0.0156 / 0.0426 (1%) | 0.0229 / 0.0176 / 0.0489 (0%) |
| matrix-game-4 | A100-40GB | matrix-game-4-6942750 | up2x+interp60 | 0.0082 / 0.0060 / 0.0237 (620, 59.9 fps) | 0.0116 / 0.0092 / 0.0292 (5%) | 0.0167 / 0.0131 / 0.0339 (0%) |
| matrix-game-4 | A100-40GB | matrix-game-4-6942750 | up2x+interp90 | 0.0061 / 0.0044 / 0.0182 (930, 90.1 fps) | 0.0110 / 0.0083 / 0.0278 (2%) | 0.0167 / 0.0132 / 0.0363 (0%) |
| matrix-game-4 | A100-80GB | matrix-game-4-6942751 | — | 0.0155 / 0.0118 / 0.0349 (299, 38.9 fps) | 0.0207 / 0.0172 / 0.0394 (0%) | 0.0247 / 0.0212 / 0.0459 (0%) |
| matrix-game-4 | A100-80GB | matrix-game-4-6942751 | up2x | 0.0157 / 0.0125 / 0.0336 (299, 38.9 fps) | 0.0161 / 0.0126 / 0.0345 (0%) | 0.0195 / 0.0158 / 0.0363 (0%) |
| matrix-game-4 | A100-80GB | matrix-game-4-6942751 | interp60 | 0.0079 / 0.0060 / 0.0236 (616, 59.9 fps) | 0.0191 / 0.0157 / 0.0377 (0%) | 0.0231 / 0.0195 / 0.0413 (0%) |
| matrix-game-4 | A100-80GB | matrix-game-4-6942751 | interp90 | 0.0058 / 0.0043 / 0.0177 (924, 90.1 fps) | 0.0191 / 0.0157 / 0.0376 (0%) | 0.0231 / 0.0193 / 0.0414 (0%) |
| matrix-game-4 | A100-80GB | matrix-game-4-6942751 | up2x+interp60 | 0.0081 / 0.0063 / 0.0223 (616, 59.9 fps) | 0.0108 / 0.0089 / 0.0257 (5%) | 0.0162 / 0.0133 / 0.0312 (0%) |
| matrix-game-4 | A100-80GB | matrix-game-4-6942751 | up2x+interp90 | 0.0059 / 0.0046 / 0.0173 (924, 90.1 fps) | 0.0104 / 0.0080 / 0.0263 (3%) | 0.0156 / 0.0127 / 0.0318 (0%) |
| matrix-game-4 | H100-NVL | matrix-game-4-6942752 | — | 0.0142 / 0.0102 / 0.0343 (405, 40.0 fps) | 0.0199 / 0.0174 / 0.0356 (0%) | 0.0238 / 0.0202 / 0.0441 (0%) |
| matrix-game-4 | H100-NVL | matrix-game-4-6942752 | up2x | 0.0148 / 0.0112 / 0.0324 (405, 40.0 fps) | 0.0152 / 0.0118 / 0.0327 (0%) | 0.0185 / 0.0152 / 0.0366 (0%) |
| matrix-game-4 | H100-NVL | matrix-game-4-6942752 | interp60 | 0.0095 / 0.0072 / 0.0260 (607, 59.9 fps) | 0.0185 / 0.0158 / 0.0336 (0%) | 0.0223 / 0.0192 / 0.0411 (0%) |
| matrix-game-4 | H100-NVL | matrix-game-4-6942752 | interp90 | 0.0069 / 0.0053 / 0.0202 (911, 90.1 fps) | 0.0189 / 0.0149 / 0.0360 (0%) | 0.0236 / 0.0188 / 0.0449 (0%) |
| matrix-game-4 | H100-NVL | matrix-game-4-6942752 | up2x+interp60 | 0.0099 / 0.0078 / 0.0250 (607, 59.9 fps) | 0.0110 / 0.0090 / 0.0271 (4%) | 0.0158 / 0.0130 / 0.0325 (0%) |
| matrix-game-4 | H100-NVL | matrix-game-4-6942752 | up2x+interp90 | 0.0072 / 0.0056 / 0.0192 (911, 90.1 fps) | 0.0107 / 0.0086 / 0.0276 (6%) | 0.0152 / 0.0123 / 0.0319 (0%) |
| matrix-game-4 | H100-NVL | matrix-game-4-alyx-p43-0602-30s-7031996 | — | 0.0213 / 0.0195 / 0.0394 (1174, 40.0 fps) | 0.0276 / 0.0244 / 0.0450 (0%) | 0.0353 / 0.0306 / 0.0571 (0%) |
| matrix-game-4 | same GPU | postproc-live-7034540 (live) | up2x | 0.0186 / 0.0165 / 0.0352 (187, 37.9 fps) | 0.0150 / 0.0132 / 0.0350 (20%) | 0.0204 / 0.0184 / 0.0381 (0%) |
| matrix-game-4 | same GPU | postproc-live-7034540 (live) | interp60 | 0.0074 / 0.0056 / 0.0214 (597, 59.9 fps) | 0.0179 / 0.0151 / 0.0349 (0%) | 0.0218 / 0.0194 / 0.0365 (0%) |
| matrix-game-4 | same GPU | postproc-live-7034540 (live) | interp90 | 0.0054 / 0.0041 / 0.0161 (890, 90.1 fps) | 0.0172 / 0.0133 / 0.0369 (0%) | 0.0211 / 0.0167 / 0.0406 (0%) |
| matrix-game-4 | same GPU | postproc-live-7034540 (live) | up2x+interp60 | 0.0068 / 0.0049 / 0.0203 (596, 59.9 fps) | 0.0096 / 0.0080 / 0.0265 (16%) | 0.0152 / 0.0126 / 0.0331 (3%) |
| matrix-game-4 | same GPU | postproc-live-7034540 (live) | up2x+interp90 | 0.0048 / 0.0035 / 0.0147 (892, 90.1 fps) | 0.0090 / 0.0075 / 0.0232 (12%) | 0.0146 / 0.0139 / 0.0287 (3%) |

Printed by `python3 docker/phone/comparable.py --stability-table $(ls outputs/phone/runs/*/*/*/comparable.json | grep -v /postproc-live-) outputs/phone/runs/*/*/*/postproc/*/result.json outputs/phone/runs/RTX-5080/postproc-live-*/*/postproc_result.json`. The full-rate post-processed videos: `/bigtemp/bmz5ds/postproc/<config>/<run>/<model>/<variant>/every_frame/view.mp4` (all 61 in `/bigtemp/bmz5ds/wmt-postproc-videos.tar`).

## Results

Latency and throughput mean different things for the two modes, measured as in each guide:

- **Streaming** (MoVerse, Matrix-Game 2.0/4.0): latency = head pose → displayed frame while
  replaying the head trace in real time; throughput = generated frames per second, sustained.
- **Pre-generated** (PanoWorld, HY-Pano, WorldMirror): latency = time to show a new head pose
  (one view); throughput = time to generate (or reconstruct) the asset once.

Stability: temporal warping error (`stability/warp_error.py`) on each run's lossless frames,
evaluated at 512 px height; "occluded" is the mean fraction of pixels the forward-backward check
masks. The four baseline rows wrote only H.264 video, so they are rerun for it; their own numbers
stay as measured (their image versions are in each guide). Each new run's files:
`outputs/phone/runs/<config>/<job>-<id>/<model>/`.

| Model | Config | GPU (nvidia-smi) | Node, job | Status | Latency | Throughput | Peak memory | Warp error mean / median / p95 | Occluded |
|---|---|---|---|---|---|---|---|---|---|
| PanoWorld | RTX-5080 | NVIDIA GeForce RTX 5080 | nekomata01, 6942865 | **INFEASIBLE** | | | 15.21 GiB in use at the failure (14.72 GiB allocated by PyTorch, of 15.47 GiB) | | |
| PanoWorld | A100-40GB | NVIDIA A100-PCIE-40GB | cheetah01, 6942866 | OK | 47.8 ms per view (CPU, 4 threads; p95 99.7) | 1146 s per 5.8 s clip (pass 1 denoise 147 s at 3.58 s/step, pass 2 483 s at 13.35 s/step; the rest loading from /bigtemp) | 38.9 GiB (nvidia-smi, of 39.5) | 0.0046 / 0.0051 / 0.0099 | 0.4% |
| PanoWorld | A100-80GB | NVIDIA A100-SXM4-80GB | cheetah04, 6942867 | OK | 23.6 ms per view (CPU, 4 threads; p95 24.4) | 925 s per 5.8 s clip (pass 1 denoise 121 s at 2.91 s/step, pass 2 394 s at 10.85 s/step; the rest loading from /bigtemp) | 46.1 GiB (nvidia-smi) | 0.0045 / 0.0050 / 0.0097 | 0.4% |
| PanoWorld | H100-NVL | NVIDIA H100 NVL | serval08, 6938469 | OK (baseline) | 8.1 ms per view (CPU, 4 threads) | 679 s per 5.8 s clip (process wall time, as the other rows; `generate_pano.py`'s own count 655 s)² | 38.2 GiB | — (H.264 only; see the rerun below) | — |
| PanoWorld | H100-NVL | NVIDIA H100 NVL | serval08, 6942868 | OK | 7.6 ms per view (CPU, 4 threads; p95 7.6) | 407 s per 5.8 s clip (pass 1 denoise 67 s at 1.64 s/step, pass 2 214 s at 5.88 s/step; the rest loading) | 38.2 GiB (nvidia-smi) | 0.0047 / 0.0051 / 0.0098 | 0.4% |
| HY-Pano 2.0 | RTX-5080 | NVIDIA GeForce RTX 5080 | nekomata01, 6942757 | **INFEASIBLE** | | | 14.93 GiB in use at the failure (14.48 GiB allocated by PyTorch, of 15.47 GiB) | | |
| HY-Pano 2.0 | A100-40GB | NVIDIA A100-PCIE-40GB | cheetah01, 6942758 | **INFEASIBLE** | | | 39.47 GiB in use at the failure (39.05 GiB allocated by PyTorch, of 39.49 GiB) | | |
| HY-Pano 2.0 | A100-80GB | NVIDIA A100-SXM4-80GB | cheetah04, 6938316 | OK (baseline) | 0.76 ms per view (GPU) | 147 s per panorama | 62.0 GiB | — (H.264 only; see the rerun below) | — |
| HY-Pano 2.0 | A100-80GB | NVIDIA A100-SXM4-80GB | cheetah04, 6942759 | OK | 0.74 ms per view (GPU, p95 0.83; CPU 15.9 ms, 8 threads) | 144 s per 1920×960 panorama (40 steps × 3.26 s) | 62.0 GiB (torch; 63.8 nvidia-smi) | 0.0021 / 0.0022 / 0.0027 | 0.2% |
| HY-Pano 2.0 | H100-NVL | NVIDIA H100 NVL | serval08, 6942760 | OK | 0.34 ms per view (GPU, p95 0.37; CPU 6.8 ms, 8 threads) | 99 s per 1920×960 panorama (40 steps × 2.12 s); 583 s placing the weights (cold reads from /bigtemp) | 62.1 GiB (torch; 64.0 nvidia-smi) | 0.0022 / 0.0023 / 0.0028 | 0.2% |
| WorldMirror 2.0 | RTX-5080 | NVIDIA GeForce RTX 5080 | nekomata01, 6942739 | OK | 2.89 ms per view (p95 3.01) | 10.1 s to reconstruct (16 frames, 518×350) | 12.2 GiB (torch) | 0.0026 / 0.0025 / 0.0041 | 2.4% |
| WorldMirror 2.0 | A100-40GB | NVIDIA A100-PCIE-40GB | cheetah01, 6942742 | OK | 3.54 ms per view (p95 5.69) | 9.3 s to reconstruct (16 frames, 518×350) | 12.2 GiB (torch) | 0.0026 / 0.0025 / 0.0040 | 2.3% |
| WorldMirror 2.0 | A100-80GB | NVIDIA A100-SXM4-80GB | cheetah04, 6942743 | OK | 3.43 ms per view (p95 3.74) | 9.4 s to reconstruct (16 frames, 518×350) | 12.2 GiB (torch) | 0.0026 / 0.0025 / 0.0040 | 2.3% |
| WorldMirror 2.0 | H100-NVL | NVIDIA H100 NVL | serval08, 6942744 | OK | 2.44 ms per view (p95 2.60) | 8.6 s to reconstruct (16 frames, 518×350) | 15.0 GiB (torch; 12.2 on the other three) | 0.0026 / 0.0025 / 0.0041 | 2.4% |
| MoVerse | RTX-5080 | NVIDIA GeForce RTX 5080 | nekomata01, 6942753 | OK (TAEHV, upstream's default; the extra Wan-VAE benchmark INFEASIBLE) | 1.57 s head → display (p95 1.65) | 4.27 fps (0.937 s per 4-frame chunk; DiT 753 ms) | 14.0 GiB (nvidia-smi; 14.3 at startup)¹ | 0.0334 / 0.0282 / 0.0866 (48 pairs) | 19.5% |
| MoVerse | A100-40GB | NVIDIA A100-PCIE-40GB | cheetah01, 6942754 | OK (TAEHV; Wan VAE also fits: 4.65 fps, 17.3 GiB¹) | 1.17 s head → display (p95 1.30) | 5.65 fps (0.708 s per 4-frame chunk; DiT 526 ms) | 14.5 GiB (nvidia-smi, at startup)¹ | 0.0307 / 0.0258 / 0.0710 (64 pairs) | 16.9% |
| MoVerse | A100-80GB | NVIDIA A100-SXM4-80GB | cheetah04, 6938315 | OK (baseline) | 0.96 s (p95 1.03 s) | 6.99 fps (TAEHV; median of the chunk rates, as the other rows)³ | 13.9 GiB (nvidia-smi)¹ | — (H.264 only; see the rerun below) | — |
| MoVerse | A100-80GB | NVIDIA A100-SXM4-80GB | cheetah04, 6942755 | OK (TAEHV; Wan VAE 5.39 fps) | 1.04 s head → display (p95 1.11) | 6.49 fps (0.617 s per 4-frame chunk; DiT 461 ms) | 14.5 GiB (nvidia-smi, at startup)¹ | 0.0268 / 0.0251 / 0.0459 (68 pairs) | 12.8% |
| MoVerse | H100-NVL | NVIDIA H100 NVL | serval08, 6942756 | OK (TAEHV; Wan VAE 8.46 fps; needed the sm_90 rebuild) | 0.65 s head → display (p95 0.69) | 10.4 fps (0.386 s per 4-frame chunk; DiT 295 ms) | 14.7 GiB (nvidia-smi, at startup)¹ | 0.0245 / 0.0229 / 0.0511 (108 pairs) | 11.0% |
| Matrix-Game 2.0 | RTX-5080 | NVIDIA GeForce RTX 5080 | nekomata01, 6942745 | **INFEASIBLE** | | | 15.39 GiB in use at the failure (14.83 GiB allocated by PyTorch, of 15.47 GiB) | | |
| Matrix-Game 2.0 | A100-40GB | NVIDIA A100-PCIE-40GB | cheetah01, 6942746 | OK | 1.82 s head → display (p95 1.84) | 13.4 fps (0.894 s per 12-frame step; 30 steps, 360-frame session) | 16.2 GiB (torch, benchmark) | 0.0339 / 0.0336 / 0.0591⁴ | 3.6% |
| Matrix-Game 2.0 | A100-80GB | NVIDIA A100-SXM4-80GB | cheetah04, 6942747 | OK | 2.06 s head → display (p95 2.06; step 3 took 1.14 s) | 14.5 fps (0.830 s per 12-frame step; 30 steps, 360-frame session) | 16.2 GiB (torch, benchmark) | 0.0322 / 0.0306 / 0.0544 | 1.6% |
| Matrix-Game 2.0 | H100-NVL | NVIDIA H100 NVL | serval08, 6942748 | OK | 1.41 s head → display (p95 1.43) | 24.3 fps (0.493 s per 12-frame step; 30 steps, 360-frame session) | 16.3 GiB (torch, benchmark) | 0.0325 / 0.0328 / 0.0541⁴ | 1.7% |
| Matrix-Game 4.0 | RTX-5080 | NVIDIA GeForce RTX 5080 | nekomata01, 6942749 | **INFEASIBLE** (preset `realtime`) | | | 15.42 GiB in use at the failure (15.15 GiB allocated by PyTorch, of 15.47 GiB) | | |
| Matrix-Game 4.0 (8-bit: upstream preset `rtx5080`) | RTX-5080 | NVIDIA GeForce RTX 5080 | nekomata01, 6942810 | **OK (8-bit)** | 161 ms head → display (p95 175) | 39.5 fps model (100.3 ms per 4-frame block); 31.4 fps online at 40 fps capture | 10.9 GiB at load (torch), 9.0 GiB reserved while streaming | 0.0152 / 0.0117 / 0.0326 | 7.6% |
| Matrix-Game 4.0 | A100-40GB | NVIDIA A100-PCIE-40GB | cheetah01, 6942750 | OK | 213 ms head → display (p95 236) | 28.4 fps model (140.5 ms per 4-frame block); 27.6 fps online at 40 fps capture | 20.1 GiB at load (torch), 13.3 GiB reserved while streaming | 0.0164 / 0.0121 / 0.0389 | 8.1% |
| Matrix-Game 4.0 | A100-80GB | NVIDIA A100-SXM4-80GB | cheetah04, 6938314 | OK (baseline) | 176 ms (p95 188 ms) | 34.1 fps (model) | 20.7 GiB (nvidia-smi, whole GPU)¹ | — (H.264 only; see the rerun below) | — |
| Matrix-Game 4.0 | A100-80GB | NVIDIA A100-SXM4-80GB | cheetah04, 6942751 | OK | 192 ms head → display (p95 232) | 32.0 fps model (125.8 ms per 4-frame block); 29.9 fps online at 40 fps capture | 20.1 GiB at load (torch), 13.3 GiB reserved while streaming | 0.0155 / 0.0118 / 0.0349 | 8.1% |
| Matrix-Game 4.0 | H100-NVL | NVIDIA H100 NVL | serval08, 6942752 | OK | 121 ms head → display (p95 134) | 61.3 fps model (65.1 ms per 4-frame block); 40.0 fps online (the full 40 fps capture) | 20.2 GiB at load (torch), 13.3 GiB reserved while streaming | 0.0142 / 0.0102 / 0.0343 | 6.2% |

Corrected on 2026-11-29 after checking every number in this table against its JSON (all other
values match their sources; the INFEASIBLE error messages match the job logs):
¹ nvidia-smi reports MiB; these had been divided by 1000 and labeled GiB or GB. Were: MoVerse
RTX-5080 14.3 GiB (14.7 at startup), A100-40GB 14.9 GiB (Wan VAE 17.8), A100-80GB baseline 14.3 GB,
A100-80GB 14.9 GiB, H100-NVL 15.1 GiB; Matrix-Game 4.0 A100-80GB baseline 21.2 GB. ² Was 655 s, `generate_pano.py`'s own count, while the other PanoWorld rows
give the process wall time (`wall_s`). ³ Was 6.96 fps, MoVerse's `fps.sustained`; the other MoVerse
rows give `fps.median`. ⁴ Last digit: were 0.0337 and 0.0542.

Raw numbers for the baseline rows: `benchmarks/a100-sxm4-80gb/` and `benchmarks/h100-nvl/`.
Older results from cougar01 (`benchmarks/a100-40gb/`) and the user's PC
(`benchmarks/rtx-4070-ti-super/`) are kept but belong to none of the four configurations.

## INFEASIBLE and FAILED cells

- **⁵ Matrix-Game 2.0 on the RTX-5080 is INFEASIBLE as written; a one-line change makes it fit
  (user's exception, 2026-12-04, datapoint only; the cell stays INFEASIBLE).** Upstream's
  `inference_streaming.py:77` keeps the VAE encoder and CLIP (~2.4 GB) on the GPU for the whole
  session, although only the start image uses them (lines 111 and 115). Moving them to the CPU after
  that, `self.vae.to("cpu")` (`benchmark.py --offload-encoders`, `OFFLOAD=1` in
  `slurm/matrix-game-2.sbatch`; upstream's file is not edited), is the only change. First run
  7051983 (nekomata01): the 30-step benchmark passed; the live head run FAILED on a bug in our
  runner (after the warm-up session the encoder was still on the CPU when the live session encoded
  its start image), fixed in `benchmark.py`. Rerun 7055523 (nekomata01, 2026-12-05), all steps
  rc=0: latency 2.77 s median (p95 3.23) under the common display rule, 10.7 of 12 fps (below the
  cap), PyTorch peak 14.5 GiB of 15.47; steady 1.08 s per 12-frame step (11.1 frames/s, DiT 0.75 s,
  VAE decode 0.33 s); warp error per frame 0.0333 / 0.0342 / 0.0556 (116 pairs). For comparison,
  without the change on the other GPUs: 1.82 / 1.72 / 1.67 s (A100-40GB / A100-80GB / H100-NVL).
- **Matrix-Game 2.0, RTX-5080** (job 6942745, 2026-11-16): INFEASIBLE with upstream's default
  session (`max_num_output_frames` 360, no offloading). Both the 30-step benchmark and the head run
  stopped in the VAE decoder's first decode (`demo_utils/vae_block3.py`, a 3D convolution):
  `torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 166.00 MiB. GPU 0 has a total
  capacity of 15.47 GiB of which 67.75 MiB is free. Including non-PyTorch memory, this process has
  15.39 GiB memory in use. Of the allocated memory 14.83 GiB is allocated by PyTorch`. (The A100
  peak for a 360-frame session was 16 GiB.) Inductor's autotuning also skipped some Triton
  matmul configurations that need more shared memory than the 5080 has (99 KB per block; "No valid
  triton configs. OutOfResources"); those warnings are not the failure. Upstream ships no smaller
  configuration, and self-applied quantization is excluded (user, 2026-11-16): final.
- **Matrix-Game 4.0, RTX-5080** (job 6942749, 2026-11-16): INFEASIBLE with upstream's default
  `--preset realtime` (bf16). All three model steps (sign check, benchmark, head run) stopped while
  loading: with the 10 GB DiT already on the GPU, moving the umT5-XXL text encoder (11.4 GB) there
  failed (`matrix_game/inference/loader.py`, `_text_encoder`): `torch.OutOfMemoryError: CUDA out of
  memory. Tried to allocate 80.00 MiB. GPU 0 has a total capacity of 15.47 GiB of which 45.75 MiB
  is free. Including non-PyTorch memory, this process has 15.42 GiB memory in use. Of the allocated
  memory 15.15 GiB is allocated by PyTorch`. Upstream's 16 GB preset `rtx5080` (FP8 block
  linears, half their bf16 size; the text encoder runs and is freed before the DiT loads) is the
  quantized attempt allowed by the plan; its row is labeled separately.
- **MoVerse, RTX-5080** (job 6942753, 2026-11-16): upstream's configuration (TAEHV decoder, which
  `run_sh/run_web_server_pano_gs.sh` passes) runs: pose check, smoke, benchmark, head trace,
  replay and stability all passed. Only the extra benchmark with the full Wan VAE decoder (not
  upstream's default; measured for comparison since the first bring-up) ran out of memory:
  `torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 442.00 MiB. GPU 0 has a total
  capacity of 15.47 GiB of which 165.75 MiB is free. Including non-PyTorch memory, this process
  has 15.30 GiB memory in use. Of the allocated memory 13.48 GiB is allocated by PyTorch`.
- **HY-Pano 2.0, RTX-5080** (job 6942757, 2026-11-16): INFEASIBLE with upstream's placement
  (`--offload none`: all of the 20.9B transformer, the 8.3B text encoder and the VAE on the GPU,
  ~54 GiB in bf16). Loading on the CPU (50 s) and the LoRA (12 s) worked; moving the weights to the
  GPU failed: `OutOfMemoryError: CUDA out of memory. Tried to allocate 1.02 GiB. GPU 0 has a total
  capacity of 15.47 GiB of which 547.75 MiB is free. Including non-PyTorch memory, this process has
  14.93 GiB memory in use. Of the allocated memory 14.48 GiB is allocated by PyTorch`. Upstream
  ships no lower-precision configuration (and even 8-bit weights would be ~27 GiB): final.
- **HY-Pano 2.0, A100-40GB** (job 6942758, 2026-11-16): INFEASIBLE with upstream's placement
  (`--offload none`). Loading on the CPU (45 s) and the LoRA (13 s) worked; moving the ~54 GiB of
  bf16 weights to the GPU failed after 39 GiB: `OutOfMemoryError: CUDA out of memory. Tried to
  allocate 18.00 MiB. GPU 0 has a total capacity of 39.49 GiB of which 11.56 MiB is free.
  Including non-PyTorch memory, this process has 39.47 GiB memory in use. Of the allocated memory
  39.05 GiB is allocated by PyTorch`. Upstream ships no lower-precision configuration, and
  self-applied quantization is excluded (user, 2026-11-16): final.
- **PanoWorld, RTX-5080** (job 6942865, 2026-11-16): INFEASIBLE with the authors' quick-start
  command (including its `--offload_diffusion_model`). The first pass's pipeline (base
  Cosmos-Predict2.5-2B) was being built on the GPU: the DiT was created (6.8 s), then moving the
  next module's states from meta tensors to the GPU failed (`to_empty`): `torch.OutOfMemoryError:
  CUDA out of memory. Tried to allocate 1.02 GiB. GPU 0 has a total capacity of 15.47 GiB of which
  253.75 MiB is free. Including non-PyTorch memory, this process has 15.21 GiB memory in use. Of the
  allocated memory 14.72 GiB is allocated by PyTorch`. 65 s after start; the H100 peak with the same
  command was 38.2 GiB. The authors ship no lower-precision configuration: final.

## Rerun vs baseline

- **Matrix-Game 4.0, A100-80GB**: the rerun (job 6942751) measured 32.0 fps and 125.8 ms per
  block against the baseline's 34.1 fps and 116 ms (job 6938314), 6-8% slower, on the same node,
  image and settings. The 60 s benchmark does not use the new lossless copy (only the head run
  does), so the difference is not from the frame saving; other users' jobs share cheetah04's
  CPUs and GPUs, which is the likely cause (not measured). Both rows are kept.

- **MoVerse, A100-80GB**: the rerun (job 6942755) measured 6.49 fps and 0.617 s per chunk (DiT 461
  ms) against the baseline's 6.99 fps and 0.573 s (DiT 449 ms; job 6938315), 7% slower; Wan VAE
  5.39 vs 5.78 fps (medians of the chunk rates; corrected 2026-11-29, were 6.96 and 5.80, the
  baseline's sustained rates). Unlike Matrix-Game 4.0, the software differs too: the rerun uses the rebuilt
  image (torch 2.7.1 + CUDA 12.8 instead of 2.6.0 + 12.4, flash-attn 2.8.3 instead of 2.7.4), so
  the torch upgrade and node load are both possible causes (not separated). Both rows are kept.

- **HY-Pano 2.0, A100-80GB**: the rerun (job 6942759, CUDA 12.8 build of the same torch 2.7.1)
  matches the baseline (job 6938316, CUDA 11.8 build): 144 vs 147 s per panorama, 3.26 vs 3.23 s
  per step, 62.0 GiB peak in both, 0.74 vs 0.76 ms per GPU view. Placing the weights on the GPU took
  19 s instead of 705 s: the weights were read from `/bigtemp` minutes earlier (the 40 GB run's
  read was on another node), so this is NFS/page-cache state, not the model. The CPU view time
  (15.9 ms) used 8 OpenCV threads instead of 16.

- **PanoWorld, H100-NVL**: the rerun (job 6942868) matches the baseline (job 6938469) where the
  model runs: 1.64 s per step in pass 1 (both) and 5.88 vs 5.90 s in pass 2, 38.2 GiB peak in both.
  The process wall time is 407 s instead of 679 s (`generate_pano.py`'s own count: 383 vs 655 s;
  corrected 2026-11-29, the comparison had mixed the two) because loading the weights from `/bigtemp` took ~120 s
  instead of ~340 s (NFS and page-cache state). The views were cut from the lossless copy of the
  generated video (the baseline used upstream's H.264).

## Cross-configuration notes

Stability differences between configurations are datapoints (docs/plan.md), not labeled as
nondeterminism.

- **Matrix-Game 2.0, A100-40GB vs A100-80GB** (jobs 6942746 and 6942747): the same start image,
  the same per-frame actions (the head trace's `actions.json`), the same image and settings, both
  sm_80, and the generated videos differ from the first frame on: mean absolute difference 7.9 (of
  255) in frame 0, 26.8 in frame 9, 68.7 in the last (117 frames, no frame identical). The cause
  (found 2026-12-04): the runs are not seeded. `docker/matrix-game-2/benchmark.py` passes `seed=0`,
  but upstream applies it only in `inference_streaming.py`'s `main()` (`set_seed`), which the
  benchmark bypasses, and the noise is drawn on the GPU, whose default seed differs per process. So
  every Matrix-Game 2.0 run (all configurations, live runs included) draws different noise; the
  difference is not the GPU. The warping errors differ accordingly (0.0339 vs 0.0322 mean); across
  all Matrix-Game 2.0 runs on the default trace they stay within 0.0322-0.0339. Head-to-display lag is
  higher on the faster card (2.06 vs 1.82 s) because its third step took 1.14 s and a 12 fps player
  only catches up slowly; the other steps were 0.81-0.85 s (A100-40GB: 0.89-0.93 s).
- **WorldMirror 2.0**: a fixed scene rendered at the same poses gives the same warping error to four
  decimals on all four configurations (0.0026 mean; p95 0.0040-0.0041). Its peak memory is 12.2 GiB
  on the RTX-5080 and both A100s but 15.0 GiB on the H100 NVL (same image, settings and input; not
  investigated: likely different kernel workspaces on sm_90).
- **MoVerse and Matrix-Game 4.0** run on the wall clock, so a faster GPU makes more frames from the
  same 10 s trace with smaller motion between them; their stability differs with speed. MoVerse:
  49 frames and 0.0334 mean warping error on the RTX-5080 (4.3 fps), 65 and 0.0307 on the
  A100-40GB (5.7 fps), 69 and 0.0268 on the A100-80GB (6.5 fps), 109 and 0.0245 on the H100 NVL
  (10.4 fps). Matrix-Game 4.0: 330 frames and 0.0152 on the RTX-5080 (8-bit), 277 and 0.0164 on
  the A100-40GB, 300 and 0.0155 on the A100-80GB, 406 and 0.0142 on the H100 NVL.

