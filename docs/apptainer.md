# Setup on the UVA CS cluster (Apptainer)

Everything in the study runs in Apptainer images on the department's SLURM cluster. There is no
Docker on the servers and no sudo; every step below runs as yourself.

- **portal** (`ssh portal.cs.virginia.edu`, or a NoMachine desktop): submits the jobs (`sbatch`).
- **Compute nodes** (partition `gpu`; partition `cpu` for image builds): run the jobs. They see
  `/u` and `/bigtemp`, so the repo, images and weights are used where they are.
- **gpusrv09** (direct SSH, not part of SLURM, no `sbatch`): development, image builds that are
  not in `slurm/build.sbatch`, and quick checks.

The GPU configurations, models and run rules are in [plan.md](plan.md); the job scripts in
[slurm/README.md](../slurm/README.md).

## Requirements

- Apptainer ≥ 1.2, an Lmod module on the servers (`module load apptainer`); `apptainer/paths.sh`
  loads it, so every script in `apptainer/` works from a fresh shell.
- NVIDIA driver ≥ 570 for the CUDA 12.8 images; `matrix-game-4.sif` uses torch's CUDA 13.2
  wheels, which need a newer one. The nodes run 580.159.04, which runs all of them.
- About 250 GB under `/bigtemp/<user>` (weights 144 GB, images 77 GB including the kept
  predecessors, plus caches; December 2026).
- Internet access to GitHub, Hugging Face, Docker Hub, PyPI, download.pytorch.org and Google
  Drive (PanoWorld's checkpoint). PanoWorld's gated Cosmos files need a Hugging Face token.

**Storage rule (user, 2026-11-07):** every weight, image, cache, dataset, build scratch and
temporary file goes under `/bigtemp/<user>/` (mode 700), never `/tmp` or the home directory.
`/bigtemp` is the department's network scratch (NFS). It survives reboots but is "volatile", so
everything below must be able to rebuild it. Creating many small files there is slow, and
weights load slowly from it (1.5–12 min per model).

## 1. Source and paths

```bash
git clone --recurse-submodules https://github.com/Ozen7/WorldModelTesting.git
cd WorldModelTesting
cp apptainer/config.env.example apptainer/config.env     # git-ignored; paths under /bigtemp/<user>
```

`apptainer/paths.sh` reads `config.env` and exports `DATA_DIR`, `WEIGHTS_DIR`, `SIF_DIR`,
`CACHE_DIR`, `DATASETS_DIR`, `APPTAINER_CACHEDIR`, `APPTAINER_TMPDIR` and `TMP_DIR`. Containers
get `TMP_DIR` at `/tmp`; every SLURM job sets its own (`/bigtemp/<user>/tmp/slurm-<id>`).

## 2. Images

Each image has a folder in `apptainer/` with its `.def`, its build script and its run script.
Builds are unprivileged (`apptainer build --fakeroot`, no `/etc/subuid` entry needed).
`slurm/build.sbatch` builds on a CPU node and keeps the image it replaces as
`<image>-<date>.sif`.

| Image | Build | Time |
|---|---|---|
| `worldmirror.sif` | `sbatch -J build-worldmirror slurm/build.sbatch worldmirror` | 42 min |
| `hyworld-pano.sif` | `sbatch -J build-hyworld-pano slurm/build.sbatch hyworld-pano` | 31 min |
| `moverse.sif` | `sbatch -J build-moverse slurm/build.sbatch moverse` | 32 min |
| `postproc.sif` | `sbatch -J build-postproc slurm/build.sbatch postproc` | |
| `panoworld.sif` | `FAKEROOT=1 bash apptainer/panoworld/build.sh` (gpusrv09) | 14 min |
| `matrix-game-4.sif` | `bash apptainer/matrix-game-4/build.sh` (gpusrv09; scratch in a fuse2fs-mounted file) | |
| `matrix-game-2.sif` | pulled by `apptainer/setup.sh` from `nozer7/matrix-game-2:2026-10-25` (recipe: `apptainer/matrix-game-2/Dockerfile`) | |

Compiled kernels run only on the GPUs they were built for: gsplat in `worldmirror.sif` and
`moverse.sif` is built for sm_80, 8.9, 9.0 and 12.0 (A100, RTX 40, H100, RTX 50). Blackwell
(sm_120) needs CUDA ≥ 12.8. The torch and CUDA version of each image is in `CLAUDE.md`.

## 3. Weights and data

All weights are pinned to a revision and checked (sizes, and SHA256 where the scripts say so).

```bash
bash apptainer/setup.sh                       # Matrix-Game 2.0 + WorldMirror weights (17 GB), the Who Is
                                              # Alyx recording, matrix-game-2.sif, GPU checks (needs a GPU:
                                              # run it on gpusrv09)
bash apptainer/hyworld/run.sh download pano   # HY-Pano 2.0: Qwen-Image-Edit-2509 + LoRA (58.6 GB)
bash apptainer/moverse/download.sh            # MoVerse (23.3 GB)
bash apptainer/panoworld/fetch_weights.sh     # PanoWorld (30.4 GB; gated files need $DATA_DIR/hf_token)
bash apptainer/postproc/download.sh           # Real-ESRGAN x2plus + RIFE 4.25 (0.1 GB)
```

Matrix-Game 4.0 (24.4 GB, one scene) is fetched with upstream's downloader:
[matrix-game-4.md](matrix-game-4.md#setup-no-root).

The Hugging Face token, when one is needed, goes in `/bigtemp/<user>/hf_token` (mode 600), is
passed into the containers as `HF_TOKEN`, is never printed, and is deleted after use.

## 4. Motion traces

The jobs replay `outputs/phone/a100/alyx-p43-0500/motion.json` (and, with
`TRACE=alyx-p43-0602-30s`, the movement trace). Both come with the repo: they are the only files
under `outputs/` that git tracks. To make them again, see
[motion-input.md](motion-input.md#2-make-the-traces).

## 5. Check and run

```bash
bash slurm/submit.sh check all          # every image's GPU check on the four configurations (no weights)
bash slurm/submit.sh <job> <config>     # then the study's jobs: slurm/README.md
```

## How the images run

- `apptainer/run.sh <worldmirror|matrix-game-2|postproc> <command…>` runs those three images;
  the others have `apptainer/<model>/run.sh`. Scripts are piped in (`python - < script.py`), so
  changing one needs no rebuild. `worldmirror.sif` also runs the shared scripts in `scripts/` and
  `stability/`.
- Images are read-only. Every script writes only to the mounted folders (`outputs/…`,
  `$CACHE_DIR`, `$TMP_DIR`).
- `--cleanenv` keeps host Python and CUDA variables out, and `PYTHONNOUSERSITE=1` keeps
  `~/.local` packages out. `CUDA_VISIBLE_DEVICES` is passed through.
- Apptainer shares the host network: a server inside a container listens on 127.0.0.1 only;
  reach it over an SSH tunnel.

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `no kernel image is available for execution on the device` | An image lacks kernels for this GPU. Rebuild it with `--build-arg TORCH_CUDA_ARCH_LIST="<x.y>"` (`nvidia-smi --query-gpu=compute_cap --format=csv`); a rebuild needs the user's approval (`CLAUDE.md`, rule 7). |
| Build or pull fails with `no space left on device` | `APPTAINER_TMPDIR` is too small; point it at more space under `/bigtemp`. |
| `WARNING: Could not find any nv files on this host!` | The NVIDIA driver is not visible on the host. Check `nvidia-smi` outside the container. |
| `apptainer not found` | Run `module load apptainer` (the scripts try it themselves). |
| `OSError: [Errno 116] Stale file handle` from Inductor workers | A transient NFS issue on `/bigtemp`; it was not fatal when seen (MoVerse, job 6938315). |
