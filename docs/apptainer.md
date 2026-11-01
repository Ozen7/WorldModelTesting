# Setup on Linux with Apptainer (A100 40 GB)

For machines that have Apptainer instead of Docker, such as the A100 40 GB server this
project moved to on 2026-11-01. It uses the same images, mounts and scripts as the Docker
setup: `apptainer/run.sh <service>` stands in for `docker compose run --rm <service>`.
It covers the two models that run on one GPU, WorldMirror 2.0 and Matrix-Game 2.0.
[HY-World world generation](hyworld-generation.md) needs four or more large GPUs and
stays Docker-only.

Steps 1–3 need sudo and are done once by the machine's owner. Steps 4 and later need no
root, so an agent without sudo can do them.

## Requirements

- NVIDIA driver ≥ 570, because the images use CUDA 12.8. `nvidia-smi` should report
  `CUDA Version: 12.8` or higher.
- Apptainer ≥ 1.2 (`apptainer --version`). Build arguments need 1.2.
- About 60 GB free for `DATA_DIR` (17 GB of weights, about 25 GB of images, caches). It may
  be on NFS.
- Up to 40 GB of scratch space on a **local** disk while an image is built or pulled
  (`df -h /tmp`). NFS won't do for this, because root can't write to it during the sudo build.
- Internet access to GitHub, Hugging Face, Docker Hub, PyPI and download.pytorch.org.

## 1. Source and transfer archive (owner)

```bash
git clone --recurse-submodules https://github.com/Ozen7/WorldModelTesting.git
cd WorldModelTesting
tar -xf /path/to/worldmodels-transfer.tar     # outputs/report, outputs/phone, proposal PDF
```

The archive holds the git-ignored results from the first machine: the comparison
page's source (`outputs/report/`), the head-motion and calibration runs
(`outputs/phone/`), and the proposal PDF. Nothing else depends on it.

## 2. Paths (owner)

```bash
cp apptainer/config.env.example apptainer/config.env
nano apptainer/config.env       # DATA_DIR: ~60 GB free; APPTAINER_TMPDIR: a local disk with ~40 GB free
```

Weights, images (`.sif`), the Matrix-Game compile cache, datasets and Apptainer's layer cache
default to folders under `DATA_DIR`. Scratch space (`APPTAINER_TMPDIR`) defaults to
`/tmp/<user>-apptainer`.
`apptainer/config.env` is git-ignored.

## 3. Build the WorldMirror image (owner, sudo, ~20 min)

```bash
bash apptainer/build.sh
```

This builds `worldmirror.sif` from `apptainer/worldmirror.def` and asks for sudo for the
build itself. It builds from a copy of the needed files in `APPTAINER_TMPDIR`, then moves
the image into `SIF_DIR` as you. Under sudo, root usually can't read a home directory on NFS. A prebuilt image can't be used here: gsplat's CUDA kernels are compiled per
GPU generation, and the Docker Hub image (`nozer7/hyworld:worldmirror-2026-10-25`) only
has kernels for the RTX 40 series (sm_89). The definition compiles for the A100 (8.0) and
RTX 40 (8.9).

Optional: to let the agent rebuild the image later without sudo, enable fakeroot for your
user once. The agent can then run `FAKEROOT=1 bash apptainer/build.sh`.

```bash
sudo apptainer config fakeroot --add $USER
```

## 4. Weights, Matrix-Game image, GPU check (no root)

```bash
bash apptainer/setup.sh
```

This downloads the pinned weights (17 GB, SHA256-checked) and the Who Is Alyx head-motion
recording (80 MB). It then pulls the public Matrix-Game image (`nozer7/matrix-game-2:2026-10-25`,
the same image as a build from this repo) as `matrix-game-2.sif`, and runs a small CUDA
test in each image. It ends with two `[ok]` lines naming the GPU. Re-running it skips what
is already done.

## 5. Run

`apptainer/run.sh` binds the weights, `outputs/` and datasets to the same paths as
`docker/compose.yaml` and starts in `/app`. The guides' Docker commands carry over: run
them from the repo root, swap `docker compose run --rm -T <service>` (or
`docker compose exec -T <service>`) for `apptainer/run.sh <service>`, and prefix the
script paths with `docker/`.

```bash
# WorldMirror 2.0 web app on 127.0.0.1:8081 (Ctrl-C stops it)
apptainer/run.sh worldmirror
# from your laptop: ssh -L 8081:localhost:8081 <server>, then open http://localhost:8081

# WorldMirror headless check: one bundled scene through the app's handlers (no server needed)
apptainer/run.sh worldmirror python - < docker/worldmirror/smoke_test.py

# Matrix-Game 2.0: interactive, or the three-step smoke test
apptainer/run.sh matrix-game-2
apptainer/run.sh matrix-game-2 < docker/matrix-game-2/demo_actions.txt
MG2_MAX_FRAMES=360 apptainer/run.sh matrix-game-2    # upstream's session length, ~120 steps (untested)
```

The first Matrix-Game session on a new GPU type spends about 15 minutes compiling and
tuning the VAE decoder (`AUTOTUNE` lines). The result is cached in
`$CACHE_DIR/matrix-game-2`, and later sessions start in about a minute.

### Benchmarks

```bash
apptainer/run.sh matrix-game-2 python - --steps 19 < docker/matrix-game-2/benchmark.py
apptainer/run.sh matrix-game-2 python - --steps 19 --offload-encoders < docker/matrix-game-2/benchmark.py
apptainer/run.sh matrix-game-2 python - --max-frames 360 --steps 30 < docker/matrix-game-2/benchmark.py
apptainer/run.sh worldmirror python - < docker/worldmirror/benchmark.py
apptainer/run.sh worldmirror python - --bf16 < docker/worldmirror/benchmark.py
```

Results land in `outputs/matrix-game-2/benchmarks/` and `outputs/worldmirror/benchmarks/`,
named after the GPU. Copy the ones worth keeping to `benchmarks/<gpu>/` (e.g.
`benchmarks/a100-40gb/`), as was done for `benchmarks/rtx-4070-ti-super/`. See
[benchmarks.md](benchmarks.md) for what each one measures.

### Head-motion input

[motion-input.md](motion-input.md) with Apptainer paths. `setup.sh` already put the
recording in `$DATASETS_DIR`, which is mounted at `/datasets`:

```bash
apptainer/run.sh worldmirror python - \
  --csv /datasets/who-is-alyx/players/43/2022-05-23/vr-controllers.csv --start 300 \
  --name alyx-p43-0500 < docker/phone/headset_to_actions.py
apptainer/run.sh matrix-game-2 python - --image demo_images/universal/0000.png \
  --actions /phone/alyx-p43-0500/matrix-game/actions.json --offload-encoders \
  --out /phone/alyx-p43-0500/matrix-game < docker/matrix-game-2/benchmark.py
apptainer/run.sh worldmirror python - --motion /phone/alyx-p43-0500/motion.json \
  --out /phone/alyx-p43-0500/worldmirror < docker/phone/worldmirror_look_around.py
```

## Differences from the Docker setup

- **Images.** `matrix-game-2.sif` is converted from the public Docker image.
  `worldmirror.sif` is built from `apptainer/worldmirror.def`, which repeats
  `docker/worldmirror/Dockerfile` step for step. When one of them changes, change the other.
- **Read-only images.** A `.sif` can't be written to. All scripts write only to the
  mounted folders. If a tool insists on writing elsewhere, add `--writable-tmpfs` to
  `opts` in `run.sh`.
- **No `exec` into a running server.** Docker's `compose exec worldmirror` commands become
  separate `run.sh worldmirror` processes. None of the scripts talk to the server.
- **Host network.** There is no port mapping, so the Gradio app listens on 127.0.0.1 only.
  Reach it over an SSH tunnel.
- **Environment.** `run.sh` uses `--cleanenv` (host Python and CUDA variables stay out)
  and `PYTHONNOUSERSITE=1` (packages in `~/.local` stay out). `CUDA_VISIBLE_DEVICES` is
  passed through, so `CUDA_VISIBLE_DEVICES=1 apptainer/run.sh …` picks a GPU.

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `no kernel image is available for execution on the device` from gsplat | `worldmirror.sif` lacks kernels for this GPU. Rebuild with `--build-arg TORCH_CUDA_ARCH_LIST="<x.y>"` (`nvidia-smi --query-gpu=compute_cap --format=csv`). |
| Build or pull fails with `no space left on device` | Scratch space is too small. Point `APPTAINER_TMPDIR` in `config.env` at a bigger local disk. |
| `unable to open file …: permission denied` during the build | Root can't read the build files. The repo or `APPTAINER_TMPDIR` is on NFS (root squash). Use the current `build.sh` and a local `APPTAINER_TMPDIR`. |
| `WARNING: Could not find any nv files on this host!` | The NVIDIA driver is not visible on the host. Check `nvidia-smi` outside the container. |
| `FATAL: … fakeroot …` with `FAKEROOT=1` | Fakeroot is not enabled for this user. Use the sudo path, or ask the owner to run `sudo apptainer config fakeroot --add <user>`. |
| A process holds the GPU after Ctrl-C | `nvidia-smi` shows its PID. Stop it with `kill <pid>`. |
