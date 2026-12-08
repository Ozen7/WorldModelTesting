# SLURM jobs (UVA CS cluster)

One job per model and GPU configuration: it runs the model's profiling and its head-motion
showcase, then writes the real-time side-by-side video. What runs where, and the rules for
it, are in [`docs/plan.md`](../docs/plan.md): six models × four configurations, one GPU per
job, pinned to its node with `--nodelist` (except `H100-NVL`, which takes any H100 NVL node),
released precision and default settings only (no offloading or quantization to make a model fit).

| Label | Node |
|---|---|
| `RTX-5080` | nekomata01 |
| `A100-40GB` | cheetah01 |
| `A100-80GB` | cheetah04 |
| `H100-NVL` | any H100 NVL node (`--gres=gpu:nvidia_h100_nvl:1`): serval06–09, serval03; the 24-cell matrix ran on serval08 |

`slurm/submit.sh` places each job on its configuration. Every model job uses released settings
only (`hyworld-pano` always runs with `--offload none`, `panoworld` with upstream's quick-start
flags), writes into its own folder, keeps every head-motion frame losslessly, and ends with the
stability metric. Setup (images, weights, traces): [`docs/apptainer.md`](../docs/apptainer.md).

```bash
ssh portal.cs.virginia.edu
cd ~/Workspace/WorldModelTesting
bash slurm/submit.sh check all                  # every image's GPU check on the four nodes (no weights)
bash slurm/submit.sh worldmirror RTX-5080       # one model on one configuration
bash slurm/submit.sh matrix-game-4 all          # one model on all four configurations
PRESET=rtx5080 bash slurm/submit.sh matrix-game-4 RTX-5080   # upstream's 8-bit preset, only after INFEASIBLE
sbatch -J build-moverse slurm/build.sbatch moverse           # rebuild an image (CPU node), old one kept
squeue --me                                     # queue; sacct -j <id> for finished jobs
```

| Job | Time limit | Memory | Steps |
|---|---|---|---|
| `check` | 45 min | 48 GB | GPU checks of all six images (torch, gsplat, flash-attn), MG4 game over EGL |
| `matrix-game-4` | 3 h | 96 GB | GPU check, camera sign check, 60 s benchmark at 40 fps capture, head trace, replay, stability |
| `moverse` | 4 h | 96 GB | pose check, smoke, benchmark (TAEHV), benchmark (Wan VAE), head trace, replay, stability |
| `hyworld-pano` | 3 h | 96 GB | Qwen panorama (960×1952, 40 steps, no offload), 3DoF look-around, replay, stability |
| `panoworld` | 4 h | 96 GB | upstream's quick-start, head views from its lossless output, replay, stability |
| `worldmirror` | 1 h | 48 GB | reconstruct Messy_Room (16 frames), render every head pose, replay, stability |
| `matrix-game-2` | 2 h | 64 GB | 30-step benchmark (360-frame session), head trace (calibrated mapping), replay, stability |
| `stability` | 1 h | 16 GB | `stability/warp_error.py` on any frames (any GPU) |
| `display10hz` | 4 h | 32 GB | per model run: the frame on screen every 0.1 s, then the stability on it (any GPU) |
| `display5hz` | 6 h | 32 GB | per model run or post-processed variant: every other 10 Hz frame (on screen every 0.2 s), then the stability (any GPU) |
| `postproc-replay` | 12 h | 64 GB | server → local: a run's frames replayed into the upscaling/interpolation on an RTX 5080, then 10 Hz stability |
| `postproc-live` | 12 h | 96 GB | same GPU: a model and the post-processing live on one RTX 5080, then 10 Hz stability |
| `postproc-every-frame` | 16 h | 64 GB | every output frame of post-processed variants regenerated untimed on an RTX 5080 (`view.mp4` to watch), checked against the timed run's frames, then per-frame stability |
| `build` (CPU partition) | 4 h | 32 GB | rebuild one image next to the current one; the old one is kept as `<image>-<date>.sif` |

Memory is host RAM, at most 96 GB so that every job fits the RTX 5080 nodes (125 GB) and next to
the long jobs on cheetah01.

Jobs are submitted from a login node (**portal** or the NoMachine desktops); gpusrv* servers are
not part of SLURM and have no `sbatch`. Compute nodes see `/u` and `/bigtemp`, so the repo, the
images and the weights are used where they are. Submit from the repo root (log paths and
`slurm/common.sh` are relative to it).

## Where things go

- Job log: `outputs/slurm/<job>-<id>.out`; per-step return codes and times:
  `outputs/slurm/<job>-<id>.tsv`. A job fails (in `sacct`) if any step failed, but it keeps
  going after a failed step when later steps do not depend on it.
- Every job has its own folder, named by configuration and job ID (`RUN_TAG=<config>/<job>-<id>`,
  set in `common.sh`, which refuses to reuse one): head-motion runs in
  `outputs/phone/runs/<RUN_TAG>/<model>/` (`lossless.mkv` + `lossless.json`: every frame
  losslessly with its time and pose; `stability/`: `per_pair.csv`, `summary.json`; `stream.json`,
  `realtime.mp4`; plus the trace it replayed, `motion.json`), model outputs and benchmarks in
  `outputs/<model>/runs/<RUN_TAG>/` (PanoWorld: `outputs/panoworld/quickstart-<config>-<id>/`).
  The trace is `outputs/phone/a100/alyx-p43-0500/motion.json`. Results from before the plan stay
  where they were (`outputs/phone/<gpu tag>/...`, `outputs/<model>/<gpu tag>/`).
- Each job gets its own container `/tmp` (`/bigtemp/bmz5ds/tmp/slurm-<id>`, deleted at the end).
- `outputs/` is git-ignored (11 GB: videos, lossless frames, logs). What goes into git is copied
  by hand into `results/<gpu>/`: each run's timing JSONs (`<model>_head_<job>.json`,
  `_bench…`, `_comparable…`), stability summaries (`<model>_stability…_<job>.json`) and per-pair
  warping errors (`…_per_pair.csv`, one row per pair of consecutive frames). Then
  `python3 scripts/export_csv.py results/csv` (on portal, standard library only) rewrites the
  CSV export from the runs' folders (`outputs/phone/runs/`, `/bigtemp/bmz5ds/postproc/`).

## Run log

- 2026-11-15, gpusrv09 (outside SLURM, RTX 4000 Ada): `check.sbatch`'s steps all passed.
- 2026-11-15, SLURM: `check.sbatch` passed on cheetah01 (A100-PCIE-40GB, job 6938209) and on
  serval08 (H100 NVL, job 6938210) except `moverse` (gsplat has no sm_90 kernels: "negative
  dimension"). Both nodes run driver 580.159.04.
- 2026-11-15/16, baseline runs (latency and throughput; no PNG frames): panoworld 6938469 on
  serval08 (H100 NVL, 11 min 53 s); matrix-game-4 6938314 (14 min 20 s), moverse 6938315
  (17 min 24 s) and hyworld-pano 6938316 (17 min 20 s) on cheetah04 (A100-SXM4-80GB). Every
  step passed. PanoWorld's first attempt (6938317) failed on checkpoints referenced only by
  training configs (fixed in `apptainer/panoworld/profile_generate.py`).
- 2026-11-16: four A100 40 GB jobs (6940753–6940756) were cancelled before they started: they
  used the old offloading fallbacks and saved no frames.
- 2026-11-16: stability sanity checks (`stability.sbatch`, RTX 2080 Ti, job 6942650) passed;
  values in `stability/README.md`. Image rebuilds on CPU nodes (`build.sbatch`):
  `hyworld-pano` 6942655 (31 min), `worldmirror` 6942654 (42 min), `moverse` 6942669 (32 min;
  the first attempt, 6942658, failed when the lock re-resolved torch back to 2.6.0).
- 2026-11-16: `check.sbatch` passed on cheetah01 (A100-PCIE-40GB, job 6942634, old images) and on
  nekomata01 (RTX 5080, jobs 6942632 and 6942730, rebuilt images): every image runs on sm_120,
  including gsplat and flash-attn 2.8.3.
- 2026-11-16/17: the 24 study runs, all with lossless frames and stability: RTX-5080 jobs 6942739,
  6942745, 6942749, 6942753, 6942757, 6942810 (MG4 `PRESET=rtx5080`), 6942865; A100-40GB 6942742,
  6942746, 6942750, 6942754, 6942758, 6942866; A100-80GB 6942743, 6942747, 6942751, 6942755,
  6942759, 6942867; H100-NVL 6942744, 6942748, 6942752, 6942756, 6942760, 6942868. GPU checks on
  cheetah04 (6942635) and serval08 (6942633) passed with the rebuilt images. Results:
  `docs/results.md`.

