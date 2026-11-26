# Study plan (from 2026-11-16)

This is the plan of record. It replaces every earlier plan and open-items list (the cougar01
bring-up, the Matrix-Game mapping follow-ups, the comparison page, the 40 GB runs with
offloading). Results already measured are kept as they are; nothing here overwrites them.

The study measures three things for six world models on four GPU configurations: **latency**,
**throughput** and **image stability** (temporal warping error). Every configuration is
reported on its own. Results from different GPUs are never pooled or averaged.

## GPU configurations

Every job asks for one GPU and is pinned to its node with `--nodelist`.

| Label | Node (pinned) | GPU | Partition / GRES | Notes |
|---|---|---|---|---|
| `RTX-5080` | nekomata01 (nekomata02 is identical) | GeForce RTX 5080 16 GB, Blackwell sm_120 | `gpu` / `gpu:nvidia_geforce_rtx_5080:2` | 22 CPUs, 125 GB RAM per node. Available: test job 6942341 (2026-11-16) read `NVIDIA GeForce RTX 5080`, 16303 MiB, compute capability 12.0, driver 580.159.04, 360 W limit. The fallback (the user's RTX 4070 Ti Super, `RTX-4070TiS`) is not needed |
| `A100-40GB` | cheetah01 | A100-PCIE-40GB, sm_80 | `gpu` / `gpu:nvidia_a100-pcie-40gb:4` | 28 usable CPUs, 250 GB RAM; often shared with long jobs |
| `A100-80GB` | cheetah04 | A100-SXM4-80GB, sm_80 | `gpu` / `gpu:a100:4` | SXM: higher power limit and clocks than the PCIe card, so A100 differences are not only memory |
| `H100-NVL` | serval08 (of serval06–09) | H100 NVL 94 GB, sm_90 | `gpu` / `gpu:nvidia_h100_nvl:2` | serval08 is where the existing H100 result ran, so all H100 cells use it |

Each run records the exact GPU name from `nvidia-smi`, the driver, the node and the job ID.

## Models and the matrix

All six models are attempted on all four configurations (24 cells):

| Model | Mode | What is evaluated for stability |
|---|---|---|
| PanoWorld | pre-generated | 90° perspective views cut from the 360° video at each trace pose |
| HY-Pano 2.0 (Qwen backend) | pre-generated | 90° perspective views cut from the panorama at each trace pose |
| WorldMirror 2.0 | pre-generated (reconstruction) | the Gaussian scene rendered at each trace pose |
| MoVerse | streaming | every displayed frame |
| Matrix-Game 2.0 | streaming | every generated frame |
| Matrix-Game 4.0 | streaming | every generated frame |

A cell ends in one of three states:

- **OK**: the model ran; latency, throughput, peak memory and stability are reported.
- **INFEASIBLE**: out of GPU memory with the released configuration. Recorded with the GPU,
  the peak memory reached (if available) and the error message. This is a result.
- **OK (8-bit)**: the released default configuration was INFEASIBLE and a lower-precision
  configuration **that the model's authors ship** for that class of GPU fits (Matrix-Game 4.0's
  `rtx5080` preset). Both outcomes are kept: the INFEASIBLE attempt and the authors' quantized
  configuration, each labeled (user's decision for Matrix-Game 4.0 on the RTX 5080, 2026-11-16).
- **FAILED**: any other failure (dependency, missing weights, unsupported op or architecture),
  recorded with the reason and reported to the user. No silent workarounds.

## Run rules

- Each model's released precision and default inference configuration first, i.e. the way the
  authors intend it to run. No added CPU offloading, no lower resolution, no shorter context, no
  other change to make a model fit. Settings in the authors' own published command stay: PanoWorld
  runs its quick-start with `--offload_diffusion_model` (the 2B diffusion model waits in CPU RAM
  while the text encoder and decoder use the GPU; user's decision, 2026-11-16).
- Quantization (user's rule, refined 2026-11-16): only a configuration the model's authors
  ship (Matrix-Game 4.0's `rtx5080` preset: FP8 linear layers, attention unchanged), only where
  the released default is INFEASIBLE, and never below half the released size. **No
  self-applied quantization** (e.g. torchao int8 on a model that has no such preset): it would
  change performance in ways the authors did not intend. Without an authors' configuration,
  INFEASIBLE is the final result.
- Image rebuilds (approved by the user 2026-11-16) are allowed where an image cannot run on a
  configuration's GPU, including newer torch builds, as long as each change is documented in the
  model's guide. The existing image is rebuilt in place rather than a new one added; the old
  `.sif` is kept with a date suffix. A rebuilt image is used on all four configurations, so every
  configuration runs the same software. Other dependency changes still need the user.
- Latency and throughput are measured exactly as before (the methods in each guide).
- No existing result is overwritten: every new run writes to its own folder, named by
  configuration and job ID.

## Image stability

### Frames

- Every output frame is saved losslessly in display order, with its timestamp and the camera
  pose it corresponds to. The frames go into one lossless video per run (FFV1, RGB: it decodes
  back to the exact pixels) instead of one PNG per frame, which is the same data in one file
  (cheap on `/bigtemp`'s slow file creation); the existing H.264 videos are lossy and are not
  used for the metric. Saving must not change the timed path (frames are kept in memory during
  the timed section and written afterwards). For Matrix-Game 2.0, which has no explicit camera,
  the pose is the head pose the frame was steered toward.
- Panoramic models (PanoWorld, HY-Pano): perspective viewports at each trace pose (90°
  horizontal FOV), never the equirectangular frames.
- WorldMirror: the Gaussian scene rendered at each trace pose.
- Before the metric, frames are resized to a height of 512 px, keeping the aspect ratio. Each
  model's native output resolution is recorded too.

### Temporal warping error

For each consecutive pair (I_t, I_t+1):

1. Forward flow F_t→t+1 and backward flow F_t+1→t with RAFT (torchvision `raft_large`,
   default pretrained weights).
2. Occlusion mask by forward-backward consistency: a pixel is occluded if
   |F_fwd + W(F_bwd)|² > 0.01 · (|F_fwd|² + |W(F_bwd)|²) + 0.5, where W(F_bwd) is the
   backward flow warped by the forward flow.
3. Warp I_t+1 back to time t with the forward flow; mean L1 error over non-occluded pixels,
   RGB in [0, 1].

Reported per model × configuration: mean, median and 95th percentile over all pairs, and the
fraction of pixels masked as occluded. The per-pair series is saved as CSV. Stability is
measured on every configuration, and the differences between configurations are reported as a
datapoint (user's decision, 2026-11-16), not labeled as nondeterminism: the streaming models'
frames depend on GPU speed by design (Matrix-Game 4.0 steers on the wall clock, MoVerse picks
each chunk's pose when the chunk starts), and quantized runs differ in precision. No
upscaling or interpolation for now: instability is reported as a property of each model.

Sanity checks, run and reported before any result: identical repeated frames (≈ 0), a real
frame translated by a few pixels (≈ 0, the flow compensates), independent random noise
(high).

### Code

`stability/`: a standalone script that takes a directory of frames and a pose/timestamp file
and writes the metrics. It does not depend on SLURM or this cluster's paths, so it also runs
on the user's own machine; it has a requirements file and a README. It accepts any frame
sequence and frame rate: later it will evaluate upscaled, interpolated, and
upscaled + interpolated variants of each model (not run yet).

If the RTX 5080 is unavailable, a run package for the user's machine is prepared as well: the
container images or environment files per model, the motion traces, one script that runs each
model with the same latency, throughput and frame-saving instrumentation as the cluster, and
instructions for sending the outputs back.

## Deliverables

1. `docs/results.md`: one row per model × configuration with the exact GPU string, status,
   latency, throughput, peak memory, warping error (mean / median / p95) and occlusion
   fraction.
2. Per-pair warping-error CSVs.
3. The stability script, requirements file and README.
4. The personal-machine run package (only if the RTX 5080 falls through).
5. A summary: RTX 5080 availability, INFEASIBLE and FAILED cells with reasons, reruns of
   baseline results, sanity-check values, cross-GPU stability differences, and anything that
   makes a model's stability hard to compare.

## Existing results and where they came from

| Result | Node | Counts for |
|---|---|---|
| Matrix-Game 4.0, MoVerse, HY-Pano (SLURM 6938314/5/6, 2026-11-16) | cheetah04, `NVIDIA A100-SXM4-80GB` | `A100-80GB` latency/throughput; no PNG frames, so rerun for stability |
| PanoWorld (SLURM 6938469, 2026-11-15) | serval08, `NVIDIA H100 NVL` | `H100-NVL` latency/throughput; no PNG frames, so rerun for stability |
| Matrix-Game 2.0, WorldMirror (2026-11-06) | cougar01, `NVIDIA A100-PCIE-40GB` | **none**: cougar01 is not one of the four nodes. Rerun on cheetah01 |
| Matrix-Game 2.0, WorldMirror (2026-10) | the user's PC, `RTX 4070 Ti SUPER` | `RTX-4070TiS` only if the 5080 falls through; MG2's head runs used encoder offloading, which the rules now exclude |

These files stay in `benchmarks/` unchanged.

## Order of work

1. RTX 5080 availability check: **done 2026-11-16, available** (job 6942341 on nekomata01).
2. Stability script, sanity checks, requirements and README: **done 2026-11-16**
   (`stability/`; sanity values in its README).
3. GPU checks on all four nodes, image rebuilds (MoVerse, WorldMirror, HY-Pano), lossless frames
   in all six models, per-run folders, `--nodelist` submission: **done 2026-11-16**.
4. The 24 runs with stability: **done 2026-11-17** (jobs 6942739-6942868). Results, errors and the
   summary: [`results.md`](results.md); per-pair CSVs and timing JSONs in `benchmarks/<gpu>/`.

Next, not started (user's direction, 2026-11-16): the same metrics on upscaled, interpolated, and
upscaled + interpolated versions of each model's frames.
