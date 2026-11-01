# World model testing: project synopsis for coding agents

## What this is

The user's Fall 2026 AI Systems course project: a feasibility, latency and cost study of
open-source world models for mobile and VR. Each model gets a simple, reproducible proof
that it runs, either a live world you can move through or a generated or reconstructed 3D
scene, plus timing. Full-quality runs are not the goal. The proposal
(`Building_World_Models_for_Mobile_Devices.pdf`, git-ignored) only sets the rough
direction; the real scope is smaller. Repo: github.com/Ozen7/WorldModelTesting (this
folder is the root). Docker Hub account: `nozer7`.

## This machine: Linux, one A100 40 GB, Apptainer

The project moved here on 2026-11-01 from a Windows 11 PC (RTX 4070 Ti Super 16 GB, 64 GB
RAM, Docker Desktop on WSL2). Every number in `docs/` and `benchmarks/rtx-4070-ti-super/`
comes from that PC.

- **There is no Docker here, and you have no sudo.** Use `apptainer/run.sh <service>` in
  place of `docker compose run --rm <service>`. Setup and the command translation are in
  `docs/apptainer.md`. Paths (weights, images, caches) are in `apptainer/config.env`.
- Anything that needs root, such as building `worldmirror.sif` (unless the user enabled
  fakeroot, then `FAKEROOT=1 bash apptainer/build.sh --force`), system packages or
  drivers: ask the user.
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
   GPU does not lift the cap. Only the user can.
3. **Scope: only four model families are implemented: HY-World, Matrix-Game, MoVerse,
   PanoWorld.** Every other world model (e.g. the extra ones in the proposal) is a
   datapoint only: cite published specs and speeds labeled "not run", and never install,
   download, build or run it.
4. Stop and report when something gets difficult. Report back before any major decision.
5. Upstream submodules (`HY-World-2.0`, `Matrix-Game`, `MoVerse`) are never edited. Every
   change lives in `docker/` or `apptainer/`, and each guide lists what differs from upstream.
6. HY-World images stay in the **private** Docker Hub repo `nozer7/hyworld`. The HY-World
   license limits distribution to its Territory (not the EU, UK or South Korea). The
   Matrix-Game image is public (MIT).

## Status (as of 2026-11-01)

| Model | Status | Weights | Guide |
|---|---|---|---|
| WorldMirror 2.0 (HY-World 2.0 reconstruction) | Runs. Photos/video → 3DGS + mesh; Gradio on :8081; 2 views in 0.3–0.9 s GPU time on 16 GB | 5.2 GB | `docs/worldmirror.md` |
| Matrix-Game 2.0 | Runs. 1.54 s per 12-frame step (7.8 fps) on 16 GB with encoders offloaded; one-time ~15 min `torch.compile` autotune per GPU type; 60-frame sessions (360 stalls 16 GB); `torchao` pinned to 0.11.0 for torch 2.7.1 | 11.8 GB | `docs/matrix-game-2.md` |
| HY-World 2.0 world generation | Containers built and checked (34/34), never run: ~160 GB weights + 58–169 GB for panoramas, ≥ 4 large GPUs, so out of reach on one A100 too | over cap | `docs/hyworld-generation.md` |
| Matrix-Game 4.0 | Notes only: ~24 GB weights (over cap) | over cap | `docs/larger-models.md` |
| MoVerse | Notes only: 23 GB as shipped, 17.6 GB with a small patch; the user has not answered whether to try it | over cap / borderline | `docs/larger-models.md` |
| PanoWorld | Datapoint only (user's decision, 2026-10-26): pre-generated 360° video baseline; ~30 GB weights, 80 GB GPU | over cap | none (`PanoWorld/` is git-ignored and was not transferred) |

Nothing has been measured on the A100 yet. Upstream claims 25 fps for Matrix-Game 2.0
on A100/H100.

## Motion input (the current line of work)

The user's framing, a correction from 2026-10-26: the phone or headset supplies a **motion
trace only** (x/y/z + pitch/yaw, like a VR/XR headset), which moves the camera through a
world the model generates or reconstructs. Its camera images are never the scene.

- Data: one Who Is Alyx session (player 43, 2022-05-23, CC BY-NC-SA), a 10 s window at
  5:00, head rotation only. `apptainer/setup.sh` downloads it to `$DATASETS_DIR`.
- `docker/phone/headset_to_actions.py` turns the trace into `motion.json` and Matrix-Game
  `actions.json`. `docker/matrix-game-2/benchmark.py --actions` replays them, with per-frame
  mouse values. `docker/phone/worldmirror_look_around.py` turns a camera inside a
  Messy_Room reconstruction (3.2 ms per pose).
- Matrix-Game calibration (2026-10-27, `docker/phone/calibrate_matrix_game.py`): mouse 0.1
  ≈ 16 °/s, not 45. FOV ≈ 86–90°. Following the head faithfully blacks out the picture
  (fast turns, left turns, looking up, turning and tilting at once). The stable mapping
  caps the mouse at 0.1 (0.05 when tilting up) and moves one axis per latent frame.
- The comparison page is the claude.ai artifact https://claude.ai/artifact/Jxo8ciJgFSN69ZYxrpcYhb,
  and its source is `outputs/report/` (from the transfer archive). Section 02 has the
  calibration results. Its "implementation notes" boxes were left for another agent to fill.

## Open items

1. **Bring-up on this machine.** If the user hasn't already, run `bash apptainer/setup.sh`.
   Then run the benchmarks in `docs/apptainer.md#benchmarks`, save the JSONs to
   `benchmarks/<gpu>/`, and add an A100 section to `docs/benchmarks.md`. Matrix-Game should
   fit 360-frame sessions without offloading here, but that is untested.
2. `docs/motion-input.md` still describes the **old** Matrix-Game mapping (45 °/s
   reference, cap ±0.1 on both axes) and the results from it. `headset_to_actions.py` uses
   the calibrated mapping above. Update the doc.
3. Pending request, 2026-10-27 ("no need to work on it yet"): a "realtime" version of the
   head-motion videos, with frames shown when they would actually be available
   (Matrix-Game: 12 frames per ~1.42 s step plus that step's input lag; WorldMirror: 3 ms
   per pose), probably side by side with the head motion. The timings are in the
   benchmark and timing JSONs. **Confirm the format with the user before building.**
4. `docker/phone/prepare_capture.py` and `run_capture.sh` (ARKitScenes phone video as the
   scene) are superseded by the motion-trace approach. They still point to a
   `docs/phone-input.md` that no longer exists. Their benchmark JSONs
   (`*_phone-arkitscenes-41069050.json`) stay as a record. In that run, Matrix-Game went
   black from step 14.
5. With 40 GB of VRAM, MoVerse's reduced path (17.6 GB weights, 24 GB GPU) and Matrix-Game
   4.0 would fit in memory. Both are over the weight cap and need the user's approval
   first. Without the WSL2 issues, Matrix-Game 4.0's main risk here is the A100 itself
   (no FP8, no NVENC; only the INT8 `rtx5070ti`-style preset is a candidate). PanoWorld
   (80 GB GPU) and HY-World generation stay out of reach.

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
