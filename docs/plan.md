# Study plan (from 2026-11-16)

This is the plan of record. It replaces every earlier plan and open-items list (the cougar01
bring-up, the Matrix-Game mapping follow-ups, the comparison page, the 40 GB runs with
offloading). Results already measured are kept as they are; nothing here overwrites them.

The study measures three things for six world models on four GPU configurations: **latency**,
**throughput** and **image stability** (temporal warping error). Every configuration is
reported on its own. Results from different GPUs are never pooled or averaged.

## GPU configurations

Every job asks for one GPU and is pinned to its node with `--nodelist`, except on `H100-NVL`,
where any H100 NVL node may be used (user's decision; `--gres=gpu:nvidia_h100_nvl:1`).

| Label | Node (pinned) | GPU | Partition / GRES | Notes |
|---|---|---|---|---|
| `RTX-5080` | nekomata01 (nekomata02 is identical) | GeForce RTX 5080 16 GB, Blackwell sm_120 | `gpu` / `gpu:nvidia_geforce_rtx_5080:2` | 22 CPUs, 125 GB RAM per node. Available: test job 6942341 (2026-11-16) read `NVIDIA GeForce RTX 5080`, 16303 MiB, compute capability 12.0, driver 580.159.04, 360 W limit. The fallback (the user's RTX 4070 Ti Super, `RTX-4070TiS`) is not needed |
| `A100-40GB` | cheetah01 | A100-PCIE-40GB, sm_80 | `gpu` / `gpu:nvidia_a100-pcie-40gb:4` | 28 usable CPUs, 250 GB RAM; often shared with long jobs |
| `A100-80GB` | cheetah04 | A100-SXM4-80GB, sm_80 | `gpu` / `gpu:a100:4` | SXM: higher power limit and clocks than the PCIe card, so A100 differences are not only memory |
| `H100-NVL` | any H100 NVL node (serval06–09, serval03) | H100 NVL 94 GB, sm_90 | `gpu` / `gpu:nvidia_h100_nvl:2` | The 24-cell matrix ran on serval08; later runs may use any H100 NVL node (user's decision), and each run records its node |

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
- **Exception (user, 2026-12-04): WorldMirror reconstructs at `--target-size 518` from 16 of
  Messy_Room's 32 images**, below upstream's defaults (`target_size=952`, all images;
  `hyworld2/worldrecon/pipeline.py`). The model is not penalized for its input size: inputs can be
  downscaled before serving. At 952 px, 16 images need 25.8 GiB and 32 images do not fit in 40 GB
  (`benchmarks/a100-40gb/worldmirror_amp.json`, cougar01), so at upstream's defaults the RTX-5080
  and A100-40GB cells would not fit.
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
5. Fix or label the measurement differences under "Open issues" below: **urgent** (user,
   2026-11-26), started 2026-11-29, **done 2026-11-30** ("Comparable measurements" in
   [`results.md`](results.md)). The report focuses on three metrics: latency (head input →
   image output), throughput (effective fps) and image quality, **one definition per metric**.
   **This is user-focused work: every metric is taken from the end user's perspective (what the
   viewer sees and when), not from inside the pipeline** (user, 2026-11-29).
   Decided (user, 2026-11-29):
   - Latency = when a frame is on screen minus when the head was at the pose that frame shows. It
     includes waiting for a chunk's worth of head motion, generation, and waiting for the frame's
     turn on screen. **One display rule for all streaming models**: a frame is shown once it is
     ready, at most one frame per interval of the model's own frame rate, and the last frame stays
     on screen while the next is late (model delays show up as held frames and higher latency).
     Before, each model's display followed its own upstream player, simulated after the run
     (Matrix-Game 4.0: fixed 1/40 s pacing with a 4-frame queue; MoVerse: 0.85 × the last chunk
     time / 4 per frame, clamped to 40-500 ms; Matrix-Game 2.0: 12 fps, holding the last frame).
   - Matrix-Game 2.0's latency is measured live, the way Matrix-Game 4.0's is (its runner gets a
     real-time mode; reruns on its three configurations).
   - Throughput (streaming models): total frames generated ÷ wall-clock time of generation, on the
     head-trace run; its validity is checked per model before it replaces the current numbers.
   - Pre-generated models: no throughput; their generation time (excluding model loading) is
     reported as generation latency.
   - Peak memory: PyTorch's peak (it only decides whether a model fits).
   - Stability additionally on what is on screen every 0.1 s (10 Hz), the same for all models.
     **Also at 5 Hz and per frame (user, 2026-12-02)**, because 10 Hz rewards held frames when a
     model makes fewer than 10 frames per second: 5 Hz = every other 10 Hz frame (on screen every
     0.2 s); per frame = every frame the model (or the post-processing) made, in order (the native
     metric; for the post-processed variants every output frame, regenerated untimed because the
     timed runs kept only the 10 Hz frames). All three are reported side by side.
   - Camera trailing the head (issue 4): computed as a secondary datapoint.
   - A new "comparable measurements" table in `results.md`; the current table stays.
   - Effective fps = total frames shown during the live run ÷ the session time (from t = 0 to the
     end of the trace; model loading and warm-up are before t = 0). As computed
     (`docker/phone/comparable.py`, stated in `results.md`): (frames shown − 1) ÷ (last shown −
     first shown).
   - **Each model's frame-rate cap is noted, and every effective fps says whether it is at the cap
     (the model keeps up; its spare capacity does not show) or below it (limited by the GPU).**
     Caps: Matrix-Game 2.0 12 fps (our mapping: 1/12 s of head motion per frame; upstream also
     writes its videos at 12 fps, `utils/visualize.py`), Matrix-Game 4.0
     40 fps (upstream's game capture rate, `--fps 40`), MoVerse 16 fps (Wan 2.1's native rate;
     each chunk starts as soon as the last one is done, so it scales with the GPU). Raising a cap
     would change the released configuration or our mapping: not planned; interpolation on the
     local GPU is the route to higher displayed rates.
   - PanoWorld's per-view times (the 90° view cut from its 360° video per head pose) were measured
     on the CPU, so they reflect each node's CPU: **discarded**. The views are re-timed on the GPU,
     with the same code as HY-Pano's, together with the upscaling/interpolation runs.

Next (user's direction, 2026-11-16), **done 2026-11-30 to 12-02** ("Upscaling and interpolation on
the local RTX 5080" in [`results.md`](results.md)): the same metrics on upscaled, interpolated, and
upscaled + interpolated versions of each model's frames. Only after step 5 (user, 2026-11-26).
Decided so far (user, 2026-11-26):

- Tools: Real-ESRGAN `x2plus` (2× resolution; official GitHub release v0.2.1) and RIFE 4.25
  (Practical-RIFE; the author's Google Drive archive plus two helper files at commit `bbfd2ea`).
  Both download without an account or token. Upscaling for all six models; interpolation (to 60
  and 90 fps) only for the three streaming models, since the pre-generated models' 30 Hz comes from
  the trace's sampling, not from the model.
- **Measured as a full pipeline, online**: the post-processing runs live on each frame as it is
  produced, and latency, throughput and peak memory are measured on that pipeline, not added up
  from separate measurements (interpolation has to wait for the next frame, and on a shared GPU
  the stages compete).
- **The post-processing runs on a "local" GPU, the RTX 5080**, standing in for the user's own
  device; the world model runs on its server configuration. Two setups (user, 2026-11-29):
  **server → local 5080** for every model on the A100s and H100 (frames go from the server GPU to
  the 5080 as they are made), and **same-GPU** post-processing on the 5080 for the models that also
  run there (MoVerse, Matrix-Game 4.0 at 8-bit, WorldMirror).
  **Server → local needs no second node** (user, 2026-11-29): each run's saved frames are fed to
  the post-processing on a 5080 at the times they left the server (the per-frame ready times the
  run recorded, so the model's own rate and chunk bursts are kept), and the post-processing's
  per-frame latency is measured under that arrival pattern (including any queueing). The
  server → device transfer is added later as a separate term; the latencies are a sum, so the
  order does not matter. The same-GPU case cannot be replayed (the two compete for the GPU), so
  it runs live on the 5080. The replays use the per-frame times from after step 5's fixes.
- **Some models will not fit on the 5080 with the upscaler and interpolator on top** (on the 5080
  alone: MoVerse 14.0 GiB in use, WorldMirror 12.2 GiB, Matrix-Game 4.0 at 8-bit 10.9 GiB at load,
  of 15.5 GiB). Out of memory in the same-GPU case is a result (INFEASIBLE, with the peak and the
  error), as in the run rules.
- PanoWorld's views are re-timed on the GPU in the same round of runs (step 5, above).
- Tools at their released defaults (user, 2026-11-29): Real-ESRGAN x2plus as its inference script
  ships (half precision, no tiling), RIFE 4.25 as its video script ships (full precision, scale
  1.0, its scene-cut rule). Interpolated frames follow the common display rule at 60 and 90 fps;
  their latency is on screen minus the head time they show. New container `postproc.sif` approved.
- The movement round keeps the current walk (user, 2026-11-29); leaving the scene is reported as a
  property of the scene-based models.
- **WorldMirror's walk run is kept as data but not used for motion numbers (user, 2026-12-02).**
  At 1 scene unit per metre it leaves the reconstruction within a second (93.6% empty pixels); no
  rerun at another scale. WorldMirror is evaluated on its reconstruction without movement (the
  default trace, rotation only).
- **Interpolation stays as measured (user, 2026-12-02)**: no frame skipping; the existing
  results are the interpolation results. (Discussed: letting the display skip interpolated frames
  when it falls behind, and warming up both tools; they were already warmed up 3 times before
  every run.)
- **Server → device transfer (user, 2026-12-02)**: the user calculates it statically and adds it
  to the latencies; nothing is built or measured for it here.
- **Matrix-Game 4.0's interpolation start-up delay (user, 2026-12-02)**: in 5 of its 6 replayed
  interpolation runs the reported latency is set within the first 3 output frames by a delay in
  the post-processing, which the no-drop display then carries for the whole run. Find the cause
  (diagnostic replays, no reported number changes). If it cannot be found, the user asked for the
  median instead of the mean; the reported latency is already the median, and it equals the
  delayed value too (every later frame keeps the delay), so that fallback goes back to the user.
  **Decided (user, 2026-12-02): left as measured and labeled**; no further investigation.
- **Exception (user, 2026-12-04): Matrix-Game 2.0 on the RTX 5080 with the VAE encoder and CLIP
  moved to the CPU after the start image** (one line, `benchmark.py --offload-encoders`), run as a
  labeled datapoint. The cell stays INFEASIBLE everywhere it is reported; the note says it is
  infeasible as written but feasible with a one-line change.
- **Stability (user, 2026-12-02)**: per frame, 10 Hz and 5 Hz are all reported; the user analyses
  the data, no headline sampling is chosen here.
- Work on step 5, the movement round, PanoWorld's views and this round runs without check-ins,
  stopping only on problems; everything is logged in [`worklog.md`](worklog.md). The design
  questions listed here on 2026-11-26 (frame transfer from the server, waiting for the next frame
  at chunk boundaries, the same-GPU RTX-5080 cells) were settled by the decisions above.
- Built and used for every post-processing run: `docker/postproc/Dockerfile` =
  `apptainer/postproc.def`, `apptainer/postproc/build.sh`, `apptainer/postproc/download.sh`
  (pinned, SHA256-checked).

Also next (user, 2026-11-26): a **movement trace**, run on one H100-NVL for all six models after
step 5. **Done 2026-11-26/29**: all six ran ("Movement trace" in [`results.md`](results.md)).

- Trace `alyx-p43-0602-30s` (`outputs/phone/alyx-p43-0602-30s/`, plot in `trace.png`): Alyx player
  43, 6:02-6:32, real head rotation (pitch −50° to +56°, yaw −71° to +130°) plus a **synthetic
  seeded walk** that moves, stops and moves (`headset_to_actions.py --walk random --walk-seed 0
  --move walk`): 9 moves of 1-3 s (forward, back, left, right, then diagonals and forward)
  between 0.5-2 s stops, 1.4 m/s relative to where the head faces, 20.5 s moving, 24.8 m walked,
  ending 9.4 m from the start. Synthetic because the recording has no walking: the player moved by
  teleport (short forward trackpad presses; the thumb otherwise rests on the pad).
- How each model takes it: MoVerse and WorldMirror the position (`pos_m`, 1 scene unit per metre;
  WorldMirror's `--use-position`), Matrix-Game 2.0 W/S/A/D (`actions.json`), Matrix-Game 4.0 the
  game's `forward`/`right`; HY-Pano and PanoWorld rotation only (one viewpoint). Jobs pick it with
  `TRACE=alyx-p43-0602-30s` (`slurm/common.sh`; the default trace is unchanged, checked byte for
  byte); such runs skip the trace-independent benchmark steps and go to
  `outputs/phone/runs/<config>/<job>-<trace>-<id>/`. HY-World's walkable world generation stays
  out of scope (user, 2026-11-26).
- **MoVerse pilot** (job 7006793, serval08, `NVIDIA H100 NVL`, 2026-11-26; the other H100 NVL
  nodes were full or reserved): ran without errors. Against the default trace on the same node
  (job 6942756):

  | | Default trace (10 s) | Movement trace (30 s) |
  |---|---|---|
  | Head → display, median (p95) | 0.65 s (0.69) | 0.65 s (0.68) |
  | Throughput while streaming | 10.4 fps | 10.4 fps (317 frames, 80 chunks) |
  | Warping error mean / median / p95 | 0.0245 / 0.0229 / 0.0511 | 0.0419 / 0.0392 / 0.0779 |
  | Occluded | 11.0% | 30.8% |

  Latency and throughput don't change with the trace; stability gets much worse.
- **Observation: the walk leaves the scene.** The alcove scaffold is built from one panorama and
  covers about one room. After about 2-3 m of walking (the first forward and strafe moves, by
  t ≈ 6 s) the scaffold render that conditions MoVerse is mostly black, and from then on MoVerse
  invents the surroundings: a blurred frame at t ≈ 6 s, then new rooms, rows of windows and a long
  corridor that are not in the alcove, with smeared tile textures (contact sheets
  `pilot_sheet_lossless.png` and `pilot_sheet_render.png` in the run folder). So most of the 30 s
  measures MoVerse outside its scene, not walking inside it. WorldMirror's Messy_Room
  reconstruction will run into the same limit (expect mostly empty renders). Matrix-Game 2.0 and
  4.0 generate or render open worlds and are not limited this way.
- **Decided (user, 2026-11-29): the walk stays as it is**; leaving the scene is a reported property
  of the scaffold models (the alternative was a walk bounded to about 1-1.5 m from the start, or a
  lower speed). Step 5's definitions apply to these runs too (Matrix-Game 2.0 ran live, job
  7034117; Matrix-Game 4.0's camera trailing is given for the movement run in `results.md`).
  Matrix-Game 2.0's `A` key does not move (`docs/motion-input.md`).

## Open issues (urgent, user 2026-11-26)

Found by tracing every number in `results.md` back to its JSON in `benchmarks/<gpu>/` (checked on
the H100 rows). Status (2026-12-04): issues 1 and 2 are handled by step 5's comparable
measurements ([`results.md`](results.md); the original table stays as measured), issue 3 was fixed
2026-11-29, issue 4 decided 2026-12-02. Changing how a model is measured needs the user's approval
(run rules: "measured exactly as before"). Corrected or recomputed numbers go into new files or
into `results.md` with their source, never over an existing result.

Only image stability is computed the same way for all six models (`stability/warp_error.py`, same
settings); its inputs still differ in frame rate (about 10 to 40 fps) and resolution. Some
differences come from the models themselves and stay: how the camera is driven (Matrix-Game 4.0's
game reports its pose, MoVerse takes an absolute pose, Matrix-Game 2.0 takes only relative mouse
input), how much head motion one step uses (1 s for Matrix-Game 2.0, 0.1 s for Matrix-Game 4.0,
the time since the last chunk for MoVerse), and the output frame rate. The issues below do not.

1. **The streaming models are not measured the same way.**
   - Latency: Matrix-Game 4.0 (`apptainer/matrix-game-4/session.py`, `head_to_display_ms`) and
     MoVerse (`apptainer/moverse/headless.py` head mode, `lag_display_minus_head_s`) are timed
     live against the head trace's clock. Matrix-Game 2.0 is not: `docker/matrix-game-2/benchmark.py`
     runs the pre-planned steps back to back, and `docker/phone/make_stream.py` computes afterwards
     when each frame would have been shown. Its reported latency is the median / p95 of
     `frame_ready_s - frame_head_t_s` in that `stream.json`, stored in no JSON (H100, job 6942748:
     1.409 / 1.425 s; `realtime_video.py` prints a 1.45 s median for the same run, sampled at
     30 fps). Even the two live ones differ: the head time a frame is matched to is the game's
     capture time for Matrix-Game 4.0 but the time of the pose its chunk was built from for MoVerse,
     and each display time follows that model's own upstream player, simulated after the run
     (Matrix-Game 4.0: fixed 1/40 s pacing with a 4-frame queue; MoVerse: an interval of 0.85 × the
     last chunk time / 4, clamped to 40-500 ms; Matrix-Game 2.0: 12 fps, holding the last frame).
   - Throughput: different workloads, timed spans, warm-up handling and averaging. Matrix-Game 4.0
     reports `model_fps_steady` = total frames / total model processing time, waiting for the game
     left out (60 s scripted pan, first 25 chunks left out). MoVerse's JSON holds both
     `fps.sustained` (total frames / total chunk wall time) and `fps.median` (4 / median chunk wall
     time), timed from scaffold render to decode (120 chunks on a scripted path, after a separate
     6-chunk warm-up); `results.md` reports `fps.median`. Matrix-Game 2.0 reports
     `steady_fps_median` = median of the per-step fps, DiT and decoder, preview-video writing left
     out (30 steps of a fixed action script, from step 3). So the reported numbers are median-based
     for MoVerse and Matrix-Game 2.0 and total-based for Matrix-Game 4.0. The per-step and
     per-chunk times are saved for all three, so one rule can be applied without reruns.
   - The A100-80GB baseline rows use other fields than the reruns: Matrix-Game 4.0's 34.1 fps is
     `model_fps_upstream_definition` (chunks from 2; the reruns use `model_fps_steady`, chunks from
     25), MoVerse's 6.96 fps is `fps.sustained` (the reruns use `fps.median`).
   - Peak memory: Matrix-Game 4.0 reports PyTorch's allocation at load and reservation while
     streaming, MoVerse nvidia-smi (whole GPU) at startup, Matrix-Game 2.0 PyTorch's peak during
     the benchmark.
2. **The pre-generated models are not measured the same way either.** PanoWorld's throughput is the
   whole process (`wall_s`, 407 s on the H100), including loading the weights from `/bigtemp`;
   HY-Pano (`times_s.generation`, 99 s) and WorldMirror (`inference_s`, 8.6 s) leave loading out.
   Peak memory is nvidia-smi for PanoWorld, PyTorch for HY-Pano and WorldMirror. Per-view latency
   runs on the CPU (4 threads) for PanoWorld and on the GPU for the other two.
3. **MoVerse peak-memory units are wrong in all four rows of `results.md`:** nvidia-smi MiB divided
   by 1000 and labeled GiB. The H100's 15077 MiB is shown as 15.1 GiB; it is 14.7 GiB.
   **Fixed 2026-11-29** (user's OK), with the same error in the MoVerse and Matrix-Game 4.0 baseline
   rows and two guides, plus three other errors found by checking every number in `results.md`
   against its JSON (PanoWorld's baseline total was a different measure than its other rows,
   MoVerse's baseline fps likewise, two last digits); footnotes under the table give the old values.
4. **Matrix-Game 4.0's latency starts at the game's frame capture.** When the camera trails the head
   (fast turns, the game's 90°/s cap), that delay appears in `camera_vs_head` (yaw RMS), not in the
   latency. **Decided (user, 2026-12-02):** the latency stays head → output; the trailing is noted
   in `results.md` (estimated in time from the recorded camera yaw), not added.
