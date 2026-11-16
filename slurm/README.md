# SLURM jobs (UVA CS cluster)

One job per model: it runs the model's profiling and its head-motion showcase, then writes the
real-time side-by-side video. Jobs are submitted from a login node (**portal** or the NoMachine
desktops); gpusrv* servers are not part of SLURM and have no `sbatch`. Compute nodes see `/u`
and `/bigtemp`, so the repo, the images and the weights are used where they are.

Submit from the repo root (log paths and `slurm/common.sh` are relative to it):

```bash
ssh portal.cs.virginia.edu
cd ~/Workspace/WorldModelTesting

# 1. A few minutes per GPU type: every image's torch/driver check, gsplat kernels, EGL for the game.
sbatch slurm/check.sbatch                              # A100 40 GB (cheetah01)
sbatch --constraint=h100_94gb slurm/check.sbatch       # H100 NVL 94 GB (serval03, serval06-09)

# 2. The models (after the checks pass on that GPU type)
sbatch slurm/matrix-game-4.sbatch                      # A100 40 GB, ~1 h
sbatch slurm/moverse.sbatch                            # A100 40 GB only (gsplat built for sm_80), ~1-2 h
sbatch slurm/hyworld-pano.sbatch                       # A100 40 GB, weights offloaded group by group
sbatch slurm/panoworld.sbatch                          # H100 NVL 94 GB (upstream asks for 80 GB)

# Optional second GPU type
sbatch --constraint=a100_40gb slurm/panoworld.sbatch   # does it fit in 40 GB with offloading?
sbatch --constraint=h100_94gb slurm/hyworld-pano.sbatch      # no offloading needed on 94 GB
sbatch --constraint=h100_94gb slurm/matrix-game-4.sbatch

squeue --me                                            # queue; sacct -j <id> for finished jobs
```

| Job | Default GPU | Time limit | Memory | Steps |
|---|---|---|---|---|
| `check` | `a100_40gb` | 45 min | 48 GB | torch/driver checks of all six images, MG4 game over EGL (no weights) |
| `matrix-game-4` | `a100_40gb` | 3 h | 96 GB | GPU check, camera sign check, 60 s benchmark at 40 fps capture, head trace, real-time video |
| `moverse` | `a100_40gb` | 4 h | 96 GB | pose check, smoke, benchmark (TAEHV), benchmark (Wan VAE), head trace, real-time video |
| `hyworld-pano` | `a100_40gb` | 3 h | 128 GB | Qwen panorama (960×1952, 40 steps), 3DoF look-around, real-time video |
| `panoworld` | `h100_94gb` | 4 h | 160 GB | quick-start generation (retried with more offloading on < 80 GB GPUs), head views, real-time video |

GPUs are requested by feature (`--constraint`), as the department's wiki asks, not by host
name. `cheetah01` has 4 × A100 40 GB (`a100_40gb`); `serval03` has 1 × H100 NVL 94 GB and
`serval06-09` have 2 each (`h100_94gb`).

## Where things go

- Job log: `outputs/slurm/<job>-<id>.out`; per-step return codes and times:
  `outputs/slurm/<job>-<id>.tsv`. A job fails (in `sacct`) if any step failed, but it keeps
  going after a failed step when later steps do not depend on it.
- Head-motion runs: `outputs/phone/<gpu tag>/alyx-p43-0500/<model>/` with `stream.json` and
  `realtime.mp4`, where the tag comes from the GPU name (`a100-sxm4-40gb`, `a100-pcie-40gb`,
  `h100-nvl`, ...), so runs on different GPUs never overwrite each other. The trace itself is
  `outputs/phone/a100/alyx-p43-0500/motion.json` (from cougar01's bring-up).
- Benchmarks: `outputs/<model>/<gpu tag>/...` and the paths each guide lists
  (`docs/<model>.md`); they are copied into `benchmarks/<gpu>/` when written up.
- Each job gets its own container `/tmp` (`/bigtemp/bmz5ds/tmp/slurm-<id>`, deleted at the end).
  The `flock /bigtemp/bmz5ds/gpu.lock` used on cougar01 is skipped in SLURM jobs: the allocation
  already gives the job its GPU alone.

## Tested so far (2026-11-15)

`check.sbatch` ran outside SLURM on gpusrv09 (RTX 4000 Ada, sm_89, GPU 0) with the job
environment set by hand. Everything passed: MG4's torch build, Triton kernel and CUDA graphs,
and its game over EGL on the NVIDIA GPU; gsplat in moverse.sif; torch in hyworld-pano.sif and
worldmirror.sif; and panoworld.sif (rebuilt the same day) with every checkpoint resolving
offline. Nothing has been submitted to SLURM yet. The compute nodes' driver versions are unknown until the check
job runs: matrix-game-4.sif uses CUDA 13.2 wheels, the others CUDA 11.8–12.8.

On SLURM (2026-11-15, submitted from portal04): `check.sbatch` passed every step on cheetah01
(A100-PCIE-40GB, job 6938209, 3 min 20 s) and on serval08 (H100 NVL, job 6938210) except
`moverse`, as expected: gsplat in moverse.sif has no sm_90 kernels and returns garbage there
("negative dimension"). Both nodes run driver 580.159.04; MG4's game renders over EGL on the
A100 and the H100. serval03 was down; `h100_94gb` also matches serval06-09. The four model jobs
were submitted the same evening (6938314 matrix-game-4, 6938315 moverse, 6938316 hyworld-pano,
6938317 panoworld). The three A100 jobs were then widened to `a100_40gb|a100_80gb` with
`scontrol update` (the 40 GB node was booked for days). PanoWorld 6938317 failed after 47 s on
checkpoints referenced only by training configs (see docs/panoworld.md); 6938469 is the
resubmission with the fix in `profile_generate.py`.

Results (all four finished, every step passed): panoworld 6938469 on serval08 (H100 NVL,
11 min 53 s), matrix-game-4 6938314 (14 min 20 s), moverse 6938315 (17 min 24 s) and
hyworld-pano 6938316 (17 min 20 s), the last three on cheetah04 (A100-SXM4-80GB). Numbers are
in each model's guide and in `benchmarks/h100-nvl/` and `benchmarks/a100-sxm4-80gb/`.
