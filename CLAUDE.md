# World model testing: project synopsis for coding agents

## What this is

The user's Fall 2026 AI Systems course project: a feasibility, latency and cost study of
open-source world models for mobile and VR. Each model gets a simple, reproducible proof
that it runs, either a live world you can move through or a generated or reconstructed 3D
scene, plus timing. Full-quality runs are not the goal. The proposal
(`Building_World_Models_for_Mobile_Devices.pdf`, git-ignored) only sets the rough
direction; the real scope is smaller. Repo: github.com/Ozen7/WorldModelTesting (this
folder is the root). Docker Hub account: `nozer7`.

## Machines: UVA CS servers, Apptainer, SLURM

The project moved on 2026-11-01 from a Windows 11 PC (RTX 4070 Ti Super 16 GB, 64 GB RAM,
Docker Desktop on WSL2; every number in `benchmarks/rtx-4070-ti-super/` and the older parts of
`docs/` comes from it) to cougar01 (one A100-PCIE 40 GB, direct SSH; the A100 numbers of
2026-11-06 and the head-motion bring-up). **Since 2026-11-15 the work runs as SLURM jobs:**

- Development happens on **gpusrv09** (4 × RTX 4000 Ada 20 GB, sm_89, driver 580.159.04 /
  CUDA 13.0, 1.8 TB local disk; direct SSH, not part of SLURM, meant for development and short
  runs). Builds and quick checks run here.
- GPU jobs go to SLURM, submitted from **portal** (or NoMachine); gpusrv* has no `sbatch`, and
  SSH from gpusrv09 to portal needs the user's password. Job scripts and the submit commands are
  in `slurm/` (`slurm/README.md`). Partition `gpu` (2 h default, 4 days max); request GPUs with
  `--gres=gpu:1 --constraint=<feature>`: `a100_40gb` (cheetah01, 4 × A100 40 GB) or
  `h100_94gb` (serval03 1 × H100 NVL 94 GB, serval06-09 2 each). Compute nodes see `/u` and
  `/bigtemp`; `module load apptainer` works there.
- In SLURM jobs skip `flock /bigtemp/bmz5ds/gpu.lock` (the allocation is exclusive); each job
  gets its own `TMP_DIR=/bigtemp/bmz5ds/tmp/slurm-<id>` (`slurm/common.sh`).
- Images with compiled kernels: `moverse.sif` (gsplat, sm_80; runs on any 8.x GPU, not on the
  H100's sm_90) and `worldmirror.sif` (gsplat, 8.0 and 8.9). The others use prebuilt wheels that
  include sm_90.
- `/bigtemp` from gpusrv09 on 2026-11-15: ~3 ms per file create, ~350 MB/s writes (cougar01 saw
  ~1 s per create when it was congested on 2026-11-07).

- **There is no Docker here, and you have no sudo.** Use `apptainer/run.sh <service>` in
  place of `docker compose run --rm <service>`. Setup and the command translation are in
  `docs/apptainer.md`. Paths (weights, images, caches) are in `apptainer/config.env`.
- Apptainer is an Lmod module (`module load apptainer`); a fresh shell doesn't have it.
  `apptainer/paths.sh` loads it, so the scripts in `apptainer/` work as they are. For a bare
  `apptainer` command, source `apptainer/paths.sh` first.
- **Storage (user's rule, 2026-11-07): every weight, image (`.sif`), cache, dataset, build
  scratch and temporary file goes under `/bigtemp/bmz5ds/`** (mode 700). Never `/tmp`
  (the user doesn't want project files there) and never the home directory (short on space).
  `/bigtemp` is the department's network scratch space (NFS from corezfs04, 174 TB, ~61 TB
  free on 2026-11-07, ~80–100 MB/s writes; creating many small files is slow). It survives
  reboots but is "volatile scratch", so `FAKEROOT=1 bash apptainer/build.sh` and
  `bash apptainer/setup.sh` must still be able to rebuild everything. `apptainer/run.sh`
  binds `$TMP_DIR` (`/bigtemp/bmz5ds/tmp`) at `/tmp` inside the containers, so nothing a
  model writes lands in the host's `/tmp`. `/tmp` itself is only 147 GB on the root disk,
  shared with the OS (that was the earlier misunderstanding).
- **One GPU, shared by parallel jobs:** wrap every GPU command in
  `flock /bigtemp/bmz5ds/gpu.lock <command>`.
- Unprivileged image builds work: `apptainer build --fakeroot` succeeds without an
  `/etc/subuid` entry (tested 2026-11-01 on a small image), also with `APPTAINER_TMPDIR`
  on `/bigtemp` (tested 2026-11-07). So `FAKEROOT=1 bash
  apptainer/build.sh` and new `.def` builds need no sudo. System packages or drivers on the
  host still need the user.
- `apptainer/worldmirror.def` repeats `docker/worldmirror/Dockerfile` step for step. When
  one changes, change the other. `matrix-game-2.sif` is pulled from the public
  `nozer7/matrix-game-2:2026-10-25`.
- The A100 is sm_80. Anything with compiled CUDA kernels needs 8.0 in `TORCH_CUDA_ARCH_LIST`.
  The A100 has no FP8 tensor cores and no NVENC video encoder.
- Apptainer shares the host network, so bind servers to 127.0.0.1 and reach them over an
  SSH tunnel.

## Rules the user set (2026-10-24 and 2026-10-26)

1. Every model runs in a container: the images in `docker/` or `apptainer/`, never pip
   installs on the host.
2. **Weight cap: never install a model whose weights exceed 20 GB.** Check sizes with the
   Hugging Face tree API before downloading. Flag exceptions; don't make them. The bigger
   GPU does not lift the cap. Only the user can. **Exceptions approved 2026-11-05:
   MoVerse and Matrix-Game 4.0. Approved 2026-11-07** (the user asked for them to run):
   **PanoWorld** (`github.com/ostadabbas/PanoWorld`) and **HY-World 2.0's Qwen panorama
   backend** (Qwen-Image-Edit-2509 + HY-Pano-2.0 LoRA, ~58 GB). The user chose the 360°
   panorama only: no HY-World world generation (~154 GB more, `facebook/sam3` gated) and not
   the 169 GB HunyuanImage-3 panorama model. Download only what inference loads; weights under `/bigtemp/bmz5ds/weights/`.
3. **Scope: only four model families are implemented: HY-World, Matrix-Game, MoVerse,
   PanoWorld** (PanoWorld is run since 2026-11-07, no longer a datapoint). Every other world model (e.g. the extra ones in the proposal) is a
   datapoint only: cite published specs and speeds labeled "not run", and never install,
   download, build or run it.
4. Stop and report when something gets difficult. Report back before any major decision.
5. Upstream submodules (`HY-World-2.0`, `Matrix-Game`, `MoVerse`) and the `PanoWorld/`
   clone (git-ignored) are never edited. Every
   change lives in `docker/` or `apptainer/`, and each guide lists what differs from upstream.
6. HY-World images stay in the **private** Docker Hub repo `nozer7/hyworld`. The HY-World
   license limits distribution to its Territory (not the EU, UK or South Korea). The
   Matrix-Game image is public (MIT).

## Status (as of 2026-11-15)

| Model | Status | Weights | Guide |
|---|---|---|---|
| WorldMirror 2.0 (HY-World 2.0 reconstruction) | Runs. Photos/video → 3DGS + mesh; Gradio on :8081. A100: 2 views in 0.23 s (518 px) / 0.50 s (952 px), 32 views fit; app post-processing on the slow server CPU dominates (9.9 s for 2 views). RTX: 0.3–0.9 s | 5.2 GB | `docs/worldmirror.md` |
| Matrix-Game 2.0 | Runs. A100: 0.90 s per 12-frame step (13.3 fps), no offloading needed, 360-frame sessions fit (16 GiB at 30 steps); one-time compile 8.6 min. RTX: 1.54 s (7.8 fps) with encoders offloaded, 60-frame sessions only. `torchao` pinned to 0.11.0 for torch 2.7.1 | 11.8 GB | `docs/matrix-game-2.md` |
| HY-World 2.0 panorama (Qwen backend) | Bring-up on the A100 started 2026-11-07: a 360° panorama from one image, viewed with the head trace (rotation only). **Runs (SLURM 6938316, A100-SXM4-80GB on cheetah04, 2026-11-16, no offload): 147 s per 1920×960 panorama (40 steps × 3.23 s), peak 62 GiB (needs offloading on 40 GB, not tried); 705 s one-time weight placement (lazy reads from /bigtemp); head views 0.76 ms each on the GPU, 15.8 ms on the CPU; `realtime.mp4` done.** World generation (planning, WorldStereo, 3DGS) is not run, by the user's choice (2026-11-07) | ~58 GB, approved 2026-11-07 | `docs/hyworld-generation.md` |
| Matrix-Game 4.0 | Bring-up started 2026-11-07 (one scene, `--preset realtime`). Weights downloaded and verified, `matrix-game-4.sif` built. **Runs (SLURM 6938314, A100-SXM4-80GB on cheetah04, 2026-11-16): 34.1 fps model throughput (upstream ~38–39 on the same GPU), 116 ms per 4-frame block, 29.9 fps online at 40 fps capture, peak 21 GB; head trace: 176 ms head-to-display, yaw RMS 9.3°, coherent picture; `realtime.mp4` done.** A100 40 GB not run yet (21 GB peak should fit) | ~24 GB, approved 2026-11-05 | `docs/matrix-game-4.md` (in progress) |
| MoVerse | Stage III live roaming, bundled `alcove` scene, as shipped. **Runs (SLURM 6938315, A100-SXM4-80GB on cheetah04, 2026-11-16): 6.96 fps with TAEHV (573 ms per 4-frame chunk, DiT 449 ms), 5.80 fps with the Wan VAE; peak 14–18 GB; head trace: 0.96 s behind the head, follows yaw/pitch/position; `realtime.mp4` done.** gsplat is sm_80 only (no H100) | 23.3 GB, approved 2026-11-05 | `docs/moverse.md` (in progress) |
| PanoWorld (`ostadabbas/PanoWorld`, Cosmos-Predict2.5-2B fine-tune) | Bring-up on the A100 started 2026-11-07. Upstream says 80 GB GPU, ~7 min per 5 s 360° clip. All weights fetched, including the gated Cosmos files. `panoworld.sif` built on gpusrv09 2026-11-15 (14 min; the `%post` fix and `apptainer/panoworld/uv.lock`, 340 packages); Config-only checkpoints skipped by `profile_generate.py`. **Runs on the H100 NVL (SLURM 6938469, 2026-11-15): 655 s per 5.8 s 360° clip (pass 1 80 s, pass 2 219 s, ~340 s loading weights from /bigtemp), peak 38.2 GiB; head views 8.1 ms each on the CPU; `realtime.mp4` done.** A100 40 GB not tried (38.2 GiB peak should just fit) | 4.6 GB checkpoint + Cosmos deps, approved 2026-11-07 | `docs/panoworld.md` (in progress) |

The cougar01 hold of 2026-11-15 (another user's job on its A100) is over: the user moved the
work to gpusrv09 + SLURM the same day and asked for the PanoWorld fix and the SLURM jobs.

A100 numbers are in `docs/benchmarks.md` and `benchmarks/a100-40gb/` (2026-11-06).
Matrix-Game reaches about half of upstream's 25 fps claim on this A100 (PCIe, 250 W).

## Motion input (the current line of work)

The user's framing, a correction from 2026-10-26: the phone or headset supplies a **motion
trace only** (x/y/z + pitch/yaw, like a VR/XR headset), which moves the camera through a
world the model generates or reconstructs. Its camera images are never the scene.

- Data: one Who Is Alyx session (player 43, 2022-05-23, CC BY-NC-SA), a 10 s window at
  5:00: head rotation, and head position with `--move head`. The CSV also has both
  controllers (pose, trackpad, buttons); the trackpad may be in-game locomotion, unconfirmed,
  and unused in our window. `apptainer/setup.sh` downloads it to `$DATASETS_DIR`.
- `docker/phone/headset_to_actions.py` turns the trace into `motion.json` and Matrix-Game
  `actions.json`. `docker/matrix-game-2/benchmark.py --actions` replays them, with per-frame
  mouse values. `docker/phone/worldmirror_look_around.py` turns a camera inside a
  Messy_Room reconstruction (3.2 ms per pose).
- Matrix-Game calibration (2026-10-27, `docker/phone/calibrate_matrix_game.py`): mouse 0.1
  ≈ 16 °/s, not 45. FOV ≈ 86–90°. Following the head faithfully blacks out the picture
  (fast turns, left turns, looking up, turning and tilting at once). The stable mapping
  caps the mouse at 0.1 (0.05 when tilting up) and moves one axis per latent frame.
- Mapping experiments on the A100 (2026-11-06, `docs/motion-input.md#improving-the-matrix-game-mapping-2026-11-06`):
  - Turning while tilting *down* is stable (`--both-axes-down`); while tilting up it isn't.
  - Long left turns (≳45–50° at 0.1, or turning back after a long right turn) break the
    picture, so even the stable mapping breaks the clip's last 2 steps some of the time.
  - Keys are on/off with a ~50% threshold (fractions and duty below that do nothing); A (strafe
    left) did nothing on two scenes; head leaning maps below the threshold.
  - Real-time yaw error stays ~18–20° RMS (the 16 °/s cap). Closed loop
    (`closed_loop_mg2.py`) helps a little, mostly on other scenes. Dilation
    (`--max-dilation 4`) reaches 79–83° of 98° at 2.2× the frames but runs into the
    long-left-turn failure.
  - WorldMirror (`measure_camera.py`) is unreliable for rotation; use image shifts.
- The comparison page is the claude.ai artifact https://claude.ai/artifact/Jxo8ciJgFSN69ZYxrpcYhb,
  and its source is `outputs/report/` (from the transfer archive). Section 02 has the
  calibration results. Its "implementation notes" boxes were left for another agent to fill.

## Open items

1. **Done 2026-11-06:** bring-up on the A100 (setup, benchmarks, head-motion runs),
   `docs/motion-input.md` updated to the calibrated mapping, superseded phone-capture
   scripts marked. Still open from the bring-up: nothing.
2. **The user's request of 2026-11-07:** PanoWorld, Matrix-Game, HY-World with the Qwen
   backend (if at all possible) and MoVerse, each with **profiled results and a video of the
   human head movements showing what it actually looks like in real time**. Four bring-ups
   (MoVerse, Matrix-Game 4.0, HY-World Qwen, PanoWorld) run in parallel; each writes its own
   `apptainer/<model>.def`, `apptainer/run_<model>.sh`, `docs/<model>.md`,
   `benchmarks/a100-40gb/<model>_*.json` and `outputs/phone/a100/alyx-p43-0500/<model>/`.
   Merge their run/download pieces into `run.sh`/`download_weights.sh`/`setup.sh` afterwards.
   **All four ran on SLURM 2026-11-15/16** (results in each guide and `benchmarks/<gpu>/`).
   Still open: the 40 GB A100 runs (PanoWorld and MG4 should fit; HY-Pano needs `--offload
   group`), the comparison page, and merging the per-model scripts.
   The user's HF token goes in `/bigtemp/bmz5ds/hf_token` (mode 600; pass it into
   containers as `HF_TOKEN`, never print it). Access granted 2026-11-07 to
   `nvidia/Cosmos-Predict2.5-2B` (PanoWorld). `facebook/sam3` is not needed (no worldgen).
3. Realtime head-motion videos (format settled 2026-11-07): `docker/phone/realtime_video.py`
   plays a run's generated frames on the head trace's clock (each frame shown when it would
   be ready), side by side with the head (yaw tape, pitch bar, position trail). Each run
   writes a `stream.json` (schema in the script's docstring). Offline methods (PanoWorld,
   HY-World) show their pre-generation time as a caption and are then viewed live. Done for
   Matrix-Game 2.0 and WorldMirror (2026-11-07, cougar01) and for Matrix-Game 4.0, MoVerse,
   HY-Pano and PanoWorld (2026-11-15/16, SLURM): `realtime.mp4` in
   `outputs/phone/<gpu tag>/alyx-p43-0500/<model>/`.
4. Mapping follow-ups the user hasn't decided on: a lower left-turn cap (e.g. 0.07) to stop
   the end-of-clip breaks; running the closed loop's measurement on the GPU (0.39 s per
   step on the CPU now); several runs per variant to tell chance from effect; a
   pose-conditioned model (HY-World 1.5 WorldPlay, 34 GB+ per checkpoint, far over the cap).
5. The comparison page (artifact above) does not have the A100 or mapping results yet.

## Layout and conventions

- `docker/`: Dockerfiles, lock files, `compose.yaml`, `download_weights.sh` (pinned, SHA256-checked),
  benchmark scripts, `phone/` motion scripts. Scripts are piped into containers
  (`python - < script.py`), so changing them never needs an image rebuild.
- `apptainer/`: `worldmirror.def`, `build.sh` (root step), `setup.sh` (no root), `run.sh`, `paths.sh`, `config.env.example`.
- `docs/`: one guide per model plus setup, benchmarks, larger models, motion input,
  Apptainer. Style: plain sentences, measured numbers with the conditions they came from,
  "not run" or "untested" where it applies.
- `benchmarks/<gpu>/`: raw timing JSON per GPU. `outputs/`: run results (git-ignored).
- Commit or push only when the user asks.
