# WorldMirror 2.0 (HY-World 2.0)

WorldMirror 2.0 is the reconstruction half of Tencent's HY-World 2.0. It is a feed-forward
model that takes a few photos or a short video of a real scene and predicts depth, normals,
camera poses, and a 3D Gaussian splat in a single pass. It reconstructs worlds rather than
generating them; HY-World's panorama stage is in [hyworld-pano.md](hyworld-pano.md).

- Code: `HY-World-2.0/` (submodule, never edited)
- Image: `$SIF_DIR/worldmirror.sif`, built from `apptainer/worldmirror/worldmirror.def`
  (`FAKEROOT=1 bash apptainer/worldmirror/build.sh`, or `sbatch slurm/build.sbatch worldmirror`)
- Weights: `$WEIGHTS_DIR/HY-World-2.0` (5.2 GB, pinned and SHA256-checked by
  `apptainer/download_weights.sh`, which `apptainer/setup.sh` runs)
- SLURM job: `slurm/worldmirror.sbatch` (`bash slurm/submit.sh worldmirror <config>`)
- Results: [results.md](results.md); raw numbers in `results/<gpu>/worldmirror_*.json`

`worldmirror.sif` is also the container the jobs use for the shared scripts (`scripts/`,
`stability/warp_error.py`): it has the pinned torch, torchvision and ffmpeg.

## In the study

`slurm/worldmirror.sbatch` runs `apptainer/worldmirror/worldmirror_look_around.py`: it
reconstructs the bundled Messy_Room scene once, in upstream precision (`enable_bf16=False`), then
renders the Gaussian scene at every pose of the head trace, one frame at a time as a viewer would,
with every frame kept losslessly. The camera turns about the middle input camera; position is not
applied on the default trace, and is applied (head plus walk, 1 scene unit per metre) on any other
trace. Then the real-time replay and the stability metric.

**Below upstream's defaults (user's decision, 2026-12-04):** the reconstruction uses 16 of
Messy_Room's 32 images (`--views 16`) at `--target-size 518` (518×350). Upstream's defaults are
`target_size=952` and all images (`hyworld2/worldrecon/pipeline.py`, `DOCUMENTATION.md`). The model
is not penalized for its input size, since inputs can be downscaled before serving. At 952 px, 16
images need 25.8 GiB and 32 images do not fit in 40 GB (measured 2026-11-06 on an earlier A100
40 GB server; the raw file is in git history before 2026-12-07), so at upstream's defaults the
RTX-5080 and A100-40GB cells would not fit.

The load log shows `Loaded 1545/1593 keys`. The 48 keys it skips are all `rope.periods` buffers,
which the model computes when it is constructed. Every learned weight in the checkpoint is
loaded.

## What the image changes from upstream

Nothing in the HY-World source is edited. The image:

- installs only what `hyworld2.worldrecon` imports (the repo's shared
  `requirements.txt` also covers world generation and builds cupy from source),
  pinned in `apptainer/worldmirror/requirements.lock.txt`;
- uses PyTorch 2.7.1 + CUDA 12.8 with a prebuilt flash-attn 2.8.3 wheel;
- builds the repo's own gsplat variant (`hyworld2/worldgen/third_party/gsplat_maskgaussian`),
  fetching the GLM headers its missing submodule should provide (the commit upstream
  gsplat v1.5.3 pins), with CUDA kernels for the A100 (8.0), RTX 40 (8.9), H100 (9.0) and
  RTX 50 (12.0). The last two were added on 2026-11-16 for the study's GPUs (rebuild approved by
  the user; SLURM job 6942654, 42 min on a CPU node). Every Python package is the same version
  as before; the previous image (8.0 and 8.9 only) is kept as `worldmirror-2026-11-01.sif`;
- symlinks `skyseg.onnx` from the weights mount so nothing is downloaded at run time;
- adds the `NOTICE` file the HY-World license requires for redistribution
  (`apptainer/worldmirror/NOTICE`; `hyworld-pano.sif` carries it too).
