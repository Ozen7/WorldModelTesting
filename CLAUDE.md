# World model testing: project synopsis for coding agents

## What this is

The user's Fall 2026 AI Systems course project: a feasibility, latency and cost study of
open-source world models for mobile and VR. Since 2026-11-16 the direction is set by
**[`docs/plan.md`](docs/plan.md), the plan of record**: six models, each attempted on four GPU
configurations, measured for **latency, throughput and image stability** (temporal warping
error), every configuration reported separately. It replaces all earlier plans and open
items. Results go in [`docs/results.md`](docs/results.md). The proposal
(`Building_World_Models_for_Mobile_Devices.pdf`, git-ignored) only sets the rough direction.
Repo: github.com/Ozen7/WorldModelTesting (this folder is the root). Docker Hub account:
`nozer7`.

## GPU configurations (SLURM, partition `gpu`)

One GPU per job, pinned with `--nodelist`, except `H100-NVL`: **any H100 NVL node may be used**
(user's decision; `slurm/submit.sh` asks for `--gres=gpu:nvidia_h100_nvl:1`). Never pool or
average results across configurations.

| Label | Node | GPU | GRES |
|---|---|---|---|
| `RTX-5080` | nekomata01 (nekomata02 identical) | GeForce RTX 5080 16 GB, sm_120 (Blackwell) | `gpu:nvidia_geforce_rtx_5080:2` |
| `A100-40GB` | cheetah01 | A100-PCIE-40GB, sm_80 | `gpu:nvidia_a100-pcie-40gb:4` |
| `A100-80GB` | cheetah04 | A100-SXM4-80GB, sm_80 (higher power/clocks than PCIe) | `gpu:a100:4` |
| `H100-NVL` | any H100 NVL node: serval06–09 (2 GPUs each), serval03 (1); the 24-cell matrix ran on serval08 | H100 NVL 94 GB, sm_90 | `gpu:nvidia_h100_nvl:2` |

## Machines and tools

- Jobs are submitted from **portal** (or NoMachine); job scripts are in `slurm/`
  (`slurm/README.md`). Partition `gpu`: 2 h default, 4 days max. Compute nodes see `/u` and
  `/bigtemp`; `module load apptainer` works there. Every job gets its own
  `TMP_DIR=/bigtemp/bmz5ds/tmp/slurm-<id>` (`slurm/common.sh`).
- Development happens on **gpusrv09** (4 × RTX 4000 Ada 20 GB, sm_89, driver 580.159.04;
  direct SSH, not part of SLURM, no `sbatch`). Builds and quick checks run there.
- **No Docker on the servers, and no sudo.** Everything runs in Apptainer images; setup in
  `docs/apptainer.md`. Each image has a folder `apptainer/<model>/` with its `.def`, build script
  and `run.sh`; `apptainer/run.sh <worldmirror|matrix-game-2|postproc>` runs the other three.
  Paths are in `apptainer/config.env`. Apptainer is an Lmod module; `apptainer/paths.sh` loads it.
- **Storage (user's rule, 2026-11-07): every weight, image (`.sif`), cache, dataset, build
  scratch and temporary file goes under `/bigtemp/bmz5ds/`** (mode 700). Never `/tmp` and
  never the home directory. `/bigtemp` is NFS network scratch ("volatile"), so the build and
  download scripts (`docs/apptainer.md`) must be able to rebuild everything. `apptainer/run.sh` binds `$TMP_DIR` at `/tmp` inside the containers. Creating
  many small files on it is slow, and weights load slowly from it (1.5–12 min per model).
- Unprivileged builds work: `apptainer build --fakeroot` (no `/etc/subuid` entry needed).
- Images and their CUDA builds (checked 2026-11-16). Blackwell (sm_120) needs CUDA ≥ 12.8;
  compiled extensions run only on the architectures they were built for. Rebuilt images keep
  their predecessor as `<image>-<date>.sif`; rebuild with `sbatch slurm/build.sbatch <image>`
  (worldmirror, hyworld-pano, moverse, postproc) or the image's `apptainer/<model>/build.sh`:

  | Image | torch / CUDA | Compiled kernels |
  |---|---|---|
  | `matrix-game-2.sif` (pulled from public `nozer7/matrix-game-2:2026-10-25`; recipe `apptainer/matrix-game-2/Dockerfile`) | 2.7.1 / 12.8 | |
  | `matrix-game-4.sif` | 2.12.0 / 13.2 | |
  | `moverse.sif` | 2.7.1 / 12.8 (rebuilt 2026-11-16; upstream pins 2.6.0 / 12.4) | gsplat for 8.0, 8.9, 9.0, 12.0 |
  | `hyworld-pano.sif` | 2.7.1 / 12.8 (rebuilt 2026-11-16; upstream uses 11.8) | |
  | `panoworld.sif` | 2.7.0 / 12.8 | |
  | `worldmirror.sif` | 2.7.1 / 12.8 | gsplat for 8.0, 8.9, 9.0, 12.0 (rebuilt 2026-11-16) |
  | `postproc.sif` | 2.7.1 / 12.8 | |

- Apptainer shares the host network: bind servers to 127.0.0.1 and use an SSH tunnel.

## Rules the user set

1. Every model runs in a container (`apptainer/`), never pip installs on the host.
2. **Weight cap: never install a model whose weights exceed 20 GB.** Check sizes with the
   Hugging Face tree API first. Only the user grants exceptions. Approved: MoVerse and
   Matrix-Game 4.0 (2026-11-05); PanoWorld and HY-World 2.0's Qwen panorama backend
   (Qwen-Image-Edit-2509 + HY-Pano-2.0 LoRA, ~58 GB) (2026-11-07). No HY-World world generation
   and no HunyuanImage-3. Download only what inference loads; weights under
   `/bigtemp/bmz5ds/weights/`.
3. **Scope: four model families (HY-World, Matrix-Game, MoVerse, PanoWorld), six models**
   (the table in `docs/plan.md`). Every other world model is a datapoint only: cite
   published numbers labeled "not run"; never install, download, build or run it.
4. Stop and report when something gets difficult. Report back before any major decision.
5. Upstream code (the `HY-World-2.0`, `Matrix-Game`, `MoVerse` and `PanoWorld` submodules)
   is never edited. Changes live in `apptainer/` and `scripts/`, and each guide lists what
   differs from upstream.
6. HY-World images (`worldmirror.sif`, `hyworld-pano.sif`) are never published; the only place
   they may go is the **private** Docker Hub repo `nozer7/hyworld` (its license limits
   distribution to its Territory: not the EU, UK or South Korea). The Matrix-Game 2.0 image is
   public (MIT).
7. **Run rules (2026-11-16):** each model's released precision and default inference
   configuration first. No added CPU offloading, no lower resolution, no shorter context, no
   other change to make a model fit. Out of memory is a result (**INFEASIBLE**, with the peak
   memory and the error); any other failure is **FAILED** with its reason, reported to the
   user, never worked around silently. **Quantization**: only a configuration the authors ship
   (Matrix-Game 4.0's `rtx5080` preset), only where the default is INFEASIBLE, never below half
   size; both results kept and labeled. **No self-applied quantization** (user, 2026-11-16: it
   changes performance in ways the authors didn't intend); without an authors' preset,
   INFEASIBLE is final. Settings in the authors' published command stay (PanoWorld's
   `--offload_diffusion_model`, user's decision 2026-11-16). WorldMirror reconstructs at
   `--target-size 518` from 16 of Messy_Room's 32 images, below upstream's defaults (952 px, all
   images): user's decision 2026-12-04, input size is a serving choice. **Image rebuilds** (incl. newer torch builds) are
   approved where an image can't run on a configuration's GPU: rebuild the existing image in
   place (keep the old `.sif` with a date suffix), document it in the guide, and use it on all
   four configurations. Other dependency changes still need the user.
8. **Don't change how latency and throughput are measured, and never overwrite existing
   results:** every run writes to its own folder (configuration + job ID).
9. The user's HF token, when needed, goes in `/bigtemp/bmz5ds/hf_token` (mode 600), passed into
   containers as `HF_TOKEN`, never printed, deleted after use.

## Models

| Model | Mode | Image | Guide |
|---|---|---|---|
| PanoWorld (Cosmos-Predict2.5-2B fine-tune), upstream quick-start | pre-generated 360° video | `panoworld.sif` | `docs/panoworld.md` |
| HY-Pano 2.0 (HY-World 2.0 panorama, Qwen backend) | pre-generated 360° panorama | `hyworld-pano.sif` | `docs/hyworld-pano.md` |
| WorldMirror 2.0 (HY-World 2.0 reconstruction) | pre-built Gaussian scene | `worldmirror.sif` | `docs/worldmirror.md` |
| MoVerse, stage III, bundled `alcove` scene | streaming | `moverse.sif` | `docs/moverse.md` |
| Matrix-Game 2.0 | streaming | `matrix-game-2.sif` | `docs/matrix-game-2.md` |
| Matrix-Game 4.0, Ancient Egypt, `--preset realtime` | streaming | `matrix-game-4.sif` | `docs/matrix-game-4.md` |

Measured numbers live in the guides, `results/<gpu>/` and `docs/results.md`. **The 24-cell matrix
is complete (2026-11-17):** 20 OK (one at 8-bit), 4 INFEASIBLE (plus Matrix-Game 4.0's bf16
attempt on the RTX-5080, before its 8-bit preset), none FAILED; summary at the top of
`docs/results.md`.

## Motion input

The headset supplies a **motion trace only** (position + yaw/pitch); its camera images are
never the scene (user's framing, 2026-10-26).

- Data: one Who Is Alyx session (player 43, 2022-05-23, CC BY-NC-SA), a 10 s window at 5:00.
  `apptainer/setup.sh` downloads it to `$DATASETS_DIR`. The trace every run replays is
  `outputs/phone/a100/alyx-p43-0500/motion.json` (30 Hz: yaw, pitch, position in metres; no
  roll). In this window the head moves only ±20 cm (the player mostly stands). The movement
  runs use `TRACE=alyx-p43-0602-30s` (30 s, real head rotation plus a synthetic seeded walk).
  Both traces are tracked in git (the rest of `outputs/` is ignored); `docs/motion-input.md`
  regenerates them.
- `scripts/headset_to_actions.py` makes `motion.json` and Matrix-Game 2.0's
  `actions.json` (calibrated mapping: mouse capped at 0.1 ≈ 16 °/s, 0.05 when tilting up, one
  axis per latent frame; details in `docs/motion-input.md`).
- How each model uses it: Matrix-Game 4.0 steers the game camera (yaw/pitch, closed loop);
  MoVerse sets the scaffold camera from yaw, pitch and position; the panoramas and WorldMirror
  cut a 90° view at the head's yaw/pitch.
- `scripts/realtime_video.py` makes the side-by-side real-time replay from a run's
  `stream.json` (schema in its docstring).

## Layout and conventions

The repo holds only what the SLURM runs need (user, 2026-12-07); no Docker setup, no files for
other machines.

- `slurm/`: job scripts, `common.sh`, `submit.sh`, `README.md`. `stability/`: the warping-error
  script (standalone, no cluster paths).
- `apptainer/`: `paths.sh`, `config.env.example`, `setup.sh`, `download_weights.sh` (Matrix-Game
  2.0 and WorldMirror, pinned, SHA256-checked), `run.sh`, and one folder per image
  (`worldmirror/`, `hyworld/`, `matrix-game-2/`, `matrix-game-4/`, `moverse/`, `panoworld/`,
  `postproc/`) with its `.def` (Matrix-Game 2.0: the Dockerfile of the pulled image), lock file,
  build, run and download scripts and the model-specific runners.
- `scripts/`: shared scripts (trace making, replay, 10 Hz / 5 Hz display, comparable
  measurements, CSV export, comparison videos). Scripts are piped into containers
  (`python - < script.py`), so changing them needs no image rebuild.
- `docs/`: `plan.md`, `results.md`, `worklog.md`, one guide per model, `apptainer.md` (setup),
  `motion-input.md`, `postproc.md`. Style: plain sentences, measured numbers with the conditions
  they came from, "not run" or "untested" where it applies.
- `results/<gpu>/`: the runs' timing JSONs, stability summaries and per-pair CSVs, copied from
  `outputs/` (`slurm/README.md`); `results/csv/`: `scripts/export_csv.py`'s export.
  `outputs/`: everything the runs write (git-ignored, except the two motion traces).
- Commit or push only when the user asks.
