# WorldMirror 2.0 (HY-World 2.0)

WorldMirror 2.0 is the reconstruction half of Tencent's HY-World 2.0. It is a
feed-forward model that takes a few photos or a short video of a real scene and
predicts depth, normals, camera poses, and a 3D Gaussian splat in a single pass.
The bundled Gradio app shows the result in a browser viewer you can orbit. It
reconstructs worlds rather than generating them from text; HY-World's generation
models are too large for this setup (see [larger-models.md](larger-models.md)).

- Image: `worldmodels/worldmirror` (built from `docker/worldmirror/Dockerfile`)
- Weights: `<WEIGHTS_DIR>/HY-World-2.0` (5.2 GB, see [setup.md](setup.md#3-weights))
- Port: http://localhost:8081 (bound to localhost only)

## Run the web app

From `docker/`:

```bash
docker compose up -d worldmirror
```

1. Open http://localhost:8081.
2. Pick an example scene (e.g. *Desk* or *Office*), or upload your own images or a
   video. For a video, the *time interval* setting controls how many frames are kept.
3. Click **Reconstruct**. The first request loads the model, which takes about 25 s.
   After that, a 2-image scene finishes in a few seconds.
4. Orbit the result in the app's 3D viewers: a point cloud/mesh (GLB) and the Gaussian
   splat. Depth and normal maps are shown per input view.

Results are written to `outputs/worldmirror/input_images_<timestamp>/`: `gaussians.ply`,
`scene_*.glb`, `predictions.npz`, and `camera_params.json`. The `.ply` opens in any
Gaussian-splat viewer, e.g. [SuperSplat](https://superspl.at/editor).

Stop it with `docker compose stop worldmirror`. Logs: `docker compose logs -f worldmirror`.

## Headless check

`docker/worldmirror/smoke_test.py` runs one bundled example through the same handlers
as the **Reconstruct** button and prints what it wrote. The server must be running
(`docker compose up -d worldmirror`). From `docker/`:

```bash
# Git Bash / Linux
docker compose exec -T worldmirror python - < worldmirror/smoke_test.py
```
```powershell
# PowerShell
Get-Content worldmirror/smoke_test.py | docker compose exec -T worldmirror python -
```

Pass a different scene as an argument after `-`, e.g.
`python - examples/worldrecon/realistic/Office`.

### Measured on the RTX 4070 Ti Super (16 GB)

| | |
|---|---|
| Model load (5 GB from `E:` bind mount) | 22–28 s |
| Inference, 2 views at 714×952 | 1.9 s |
| Full request incl. masks, GLB and `.ply` export | 35 s |
| Peak VRAM (PyTorch allocated) | 9.0 GiB |
| Output | 795k Gaussians (50 MB `.ply`), 1.3M-point GLB |

Speed across 1–32 views, both resolutions and both precisions is in
[benchmarks.md](benchmarks.md#worldmirror-20). In short: about 8 views/s at 518 px and
2.3 views/s at 952 px, and CPU post-processing takes most of a small request.

The load log shows `Loaded 1545/1593 keys`. The 48 keys it skips are all
`rope.periods` buffers, which the model computes when it is constructed. Every learned
weight in the checkpoint is loaded.

## In the study

`slurm/worldmirror.sbatch` runs `docker/phone/worldmirror_look_around.py`: it reconstructs the
bundled Messy_Room scene once, in upstream precision (`enable_bf16=False`), then renders the
Gaussian scene at every pose of the head trace. Results: [results.md](results.md).

**Below upstream's defaults (user's decision, 2026-12-04):** the reconstruction uses 16 of
Messy_Room's 32 images (`--views 16`) at `--target-size 518` (518×350). Upstream's defaults are
`target_size=952` and all images (`hyworld2/worldrecon/pipeline.py`, `DOCUMENTATION.md`). The model
is not penalized for its input size, since inputs can be downscaled before serving. At 952 px, 16
images need 25.8 GiB and 32 images do not fit in 40 GB (`benchmarks/a100-40gb/worldmirror_amp.json`,
cougar01), so at upstream's defaults the RTX-5080 and A100-40GB cells would not fit.

## What the image changes from upstream

Nothing in the HY-World source is edited. The image:

- installs only what `hyworld2.worldrecon` imports (the repo's shared
  `requirements.txt` also covers world generation and builds cupy from source),
  pinned in `docker/worldmirror/requirements.lock.txt`;
- uses PyTorch 2.7.1 + CUDA 12.8 with a prebuilt flash-attn 2.8.3 wheel;
- builds the repo's own gsplat variant (`hyworld2/worldgen/third_party/gsplat_maskgaussian`),
  fetching the GLM headers its missing submodule should provide (the commit upstream
  gsplat v1.5.3 pins), with CUDA kernels for the A100 (8.0), RTX 40 (8.9), H100 (9.0) and
  RTX 50 (12.0). The last two were added on 2026-11-16 for the study's GPUs (rebuild approved by
  the user; SLURM job 6942654, 42 min on a CPU node). Every Python package is the same version
  as before; the previous image (8.0 and 8.9 only) is kept as `worldmirror-2026-11-01.sif`;
- symlinks `skyseg.onnx` from the weights mount so the app does not download it at run time;
- adds the `NOTICE` file the HY-World license requires for redistribution.

For more VRAM headroom, run the app in bf16 by adding this to the `worldmirror`
service in `compose.yaml`:

```yaml
    command: [python, -m, hyworld2.worldrecon.gradio_app,
              --pretrained_model_name_or_path, /weights/HY-World-2.0,
              --host, 0.0.0.0, --port, "8081", --enable_bf16]
```
