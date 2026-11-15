# Generation speed

Timing for the two models that run on one GPU, on two machines, plus the scripts to repeat
the measurements on another GPU. Raw results are in `benchmarks/<gpu>/` as JSON. On a
machine with Apptainer instead of Docker, the same scripts run through `apptainer/run.sh`
([apptainer.md](apptainer.md#benchmarks)).

| Machine | GPU | Host | Software |
|---|---|---|---|
| Windows PC (until 2026-10-31) | RTX 4070 Ti Super 16 GB, driver 617.42 | Windows 11, Docker Desktop on WSL2; Windows keeps ~1.3 GB of VRAM | PyTorch 2.7.1 + CUDA 12.8 |
| Linux server (from 2026-11-01) | A100-PCIE-40GB (250 W), driver 580.159.04 | Ubuntu 22.04, Apptainer 1.3.6, Xeon Gold 6330 (2.0 GHz, 112 threads), 251 GB RAM; weights on local disk | same images |

## A100 40 GB (2026-11-06)

| | Matrix-Game 2.0 | WorldMirror 2.0 |
|---|---|---|
| Model load (from local disk) | 53 s | 17–18 s |
| Steady-state speed | **0.90 s per 12-frame step = 13.3 frames/s** (no offloading needed) | **0.23 s for 2 views, 1.4 s for 16 views** at 518 px; 0.50 s for 2 views at 952 px |
| Against the RTX 4070 Ti Super | 1.7× faster (1.54 s per step) | 1.2–1.5× faster at 518 px, 1.8× at 952 px |
| Upstream reference | 25 fps on A100/H100 (README); measured here: about half | — |
| Peak VRAM | 14.2 GiB (60-frame session), 21.7 GiB (full 360-frame session, 120 steps) | 3–34 GiB depending on views, resolution and precision |
| Largest input tried that fits | 360-frame session (upstream's default) | 32 views at 518 px; 32 views at 952 px with bf16 weights only |

### Matrix-Game 2.0

| Run | First session step 1 / 2 | Steps 3+, median | DiT / VAE per step | Peak VRAM |
|---|---|---|---|---|
| First session on the A100 (empty compile cache) | 311 s / 207 s (compile + autotune, 8.6 min in all) | 0.90 s | 0.65 s / 0.25 s | 14.2 GiB |
| Default, warm cache | 9.2 s / 4.9 s | **0.90 s (13.3 frames/s)** | 0.64 s (4 × 161 ms) / 0.25 s | 14.2 GiB |
| `--offload-encoders` | 16.7 s / 8.4 s | 0.91 s | 0.65 s / 0.25 s | 12.8 GiB |
| `--max-frames 360 --steps 30` | 9.2 s / 5.0 s; setup 26.8 s (5.8 s at 60 frames) | 0.91 s | 0.65 s / 0.26 s | 16.2 GiB |
| `--max-frames 360 --steps 120` (a full session) | as above | 0.91 s | 0.65 s / 0.26 s | 21.7 GiB |

- With 40 GB there is no memory pressure, so offloading the encoders changes nothing except
  a slower first step. Upstream's 360-frame session length fits: a full 120-step session
  (about 2 minutes of video) holds 0.91 s per step to the end and peaks at 21.7 GiB.
- Upstream's preview video (re-encoded from the start after every step) takes 0.47–0.50 s
  per step here, twice the PC's 0.25 s: ffmpeg encodes on the CPU and the A100 has no
  NVENC. An interactive session pays it every step (≈1.4 s per step in all); the
  benchmark does not count it.
- The one-time compile is cached in `$CACHE_DIR/matrix-game-2` (under `/bigtemp/bmz5ds`
  since 2026-11-07; it was measured with the cache on the local disk).

### WorldMirror 2.0

Model inference, seconds (median of 3):

| Views | 518 px default | 518 px bf16 | 952 px default | 952 px bf16 |
|---|---|---|---|---|
| 1 | 0.18 | 0.19 | 0.28 | 0.25 |
| 2 | 0.23 | 0.22 | 0.50 | 0.44 |
| 4 | 0.38 | 0.34 | 0.98 | 0.85 |
| 8 | 0.69 | 0.61 | 2.06 | 1.83 |
| 16 | 1.40 | 1.25 | 4.83 | 4.35 |
| 32 | 3.03 | 2.71 | out of memory | 11.7 |
| Peak VRAM at largest fit | 18.5 GiB | 14.4 GiB | 25.8 GiB (16 views) | 34.2 GiB |

Throughput peaks at about 12 views/s at 518 px (13 with bf16) and 4 views/s at 952 px.

Full app request (952 px, model already loaded):

| Views | Total, default | Model | Masks + GLB + `.ply` (CPU) | Total, bf16 | Model | CPU |
|---|---|---|---|---|---|---|
| 2 | 10.0 s | 0.52 s | 9.5 s | 9.9 s | 0.56 s | 9.3 s |
| 8 | 31.6 s | 2.2 s | 29.5 s | 32.4 s | 1.9 s | 30.6 s |
| 32 | out of memory | — | — | 97.4 s | 11.7 s | 85.8 s |

Post-processing runs on the CPU and is about twice as slow as on the PC (9.3 s against
4.2 s for 2 views): the server's cores are slower one at a time (2.0–3.1 GHz). It takes
over 90% of the request time.

Head-motion look-around (Messy_Room, 16 frames, bf16, 518 px): one new head pose renders in
3.6 ms median, 3.7 ms p95 (2.46M Gaussians), slightly slower than the PC's 3.2 ms.

## Summary (RTX 4070 Ti Super)

| | Matrix-Game 2.0 | WorldMirror 2.0 |
|---|---|---|
| What one unit of work is | One step: an action in, 12 new 640×352 frames out | One reconstruction of N photos/frames |
| Model load (from `E:` bind mount) | 44–51 s | 22–28 s |
| Steady-state speed | **1.54 s per step = 7.8 frames/s** (encoders offloaded, see below) | **0.29 s for 2 views, 2.2 s for 16 views** at 518 px; 0.90 s for 2 views at 952 px |
| Upstream reference | 25 fps on A100/H100 (README) | — |
| Peak VRAM | 11.8 GiB | 3–12 GiB depending on views and resolution |
| Largest input that fits 16 GB | 19 steps (one full 60-frame session) | 16 views at 518 px, 4 views at 952 px |

## Matrix-Game 2.0

`docker/matrix-game-2/benchmark.py` runs the upstream streaming pipeline unchanged,
replacing keyboard input with a fixed list of actions. For each step it records the
time from action to decoded frames, split into the diffusion transformer (DiT: three
denoising passes plus one KV-cache pass) and the VAE decoder. Writing the preview mp4
(upstream re-encodes the whole session after every step) is timed separately and not
counted as generation.

### Results

| Phase | Time |
|---|---|
| Model load | 44 s |
| Encode start image + set up caches | 8.2 s |
| Step 1 (9 frames) | 3.7 s; loads compiled decoder kernels |
| Step 2 | 3.6 s; one expected decoder recompile |
| **Steps 3–19, median** | **1.54 s** (DiT 1.01 s = 4 × 253 ms, VAE decode 0.52 s) → **7.8 frames/s** |
| Preview mp4 per step (not counted) | 0.25 s |
| Final videos at the end | 2.7 s |

These numbers use `--offload-encoders`. The VAE encoder and the CLIP image encoder
(~2.4 GB) are only needed to encode the starting image, so they are moved to the CPU
before step 1.

**Without offloading, the default container is not usable for long sessions on 16 GB.**
Steps 3–6 also take ~1.57 s, but PyTorch then holds 14–14.5 GB, Windows holds another
1.3 GB, and the card is full (16.0 of 16.4 GB). Windows starts paging GPU memory, and step
times jump to 4–78 s (`matrix-game-2_default.json`). On a Linux server with a larger GPU
this paging does not happen, so the default settings are fine there.

The first session on a new machine also spends **~15 minutes** compiling and tuning
the VAE decoder (`torch.compile` max-autotune). The result is cached in the
`mg2-cache` volume, and every number above is measured with that cache warm.

### Rerun

From `docker/`:

```bash
docker compose run --rm -T matrix-game-2 python - < matrix-game-2/benchmark.py                 # default
docker compose run --rm -T matrix-game-2 python - --steps 19 --offload-encoders < matrix-game-2/benchmark.py
```

PowerShell: `Get-Content matrix-game-2/benchmark.py | docker compose run --rm -T matrix-game-2 python - --steps 19`.
On a GPU with more memory, also try the upstream session length:
`python - --max-frames 360 --steps 30`. Results go to `outputs/matrix-game-2/benchmarks/`.

## WorldMirror 2.0

`docker/worldmirror/benchmark.py` loads the model once. It then times the model on
1–32 frames of the bundled 32-frame *Messy_Room* sequence (1035×690) at two resolutions:
518 px and the app's default of 952 px on the long edge. Each point is the median of
3 runs. It also times the full Gradio request: sky and edge masks, GLB mesh, and
Gaussian `.ply` export. It runs twice: once in the app's default precision (fp32
weights with bf16 autocast) and once with `--bf16` (bf16 weights, the app's
`--enable_bf16`).

### Model inference, seconds (median of 3)

| Views | 518 px default | 518 px bf16 | 952 px default | 952 px bf16 |
|---|---|---|---|---|
| 1 | 0.19 | 0.16 | 0.47 | 0.41 |
| 2 | 0.29 | 0.24 | 0.90 | 0.74 |
| 4 | 0.51 | 0.41 | 1.74 | 1.38 |
| 8 | 0.99 | 0.79 | did not fit | 14–74 (paging) |
| 16 | 2.16 | 1.74 | — | did not fit |
| 32 | did not fit | did not fit | — | — |
| Peak VRAM at largest fit | 12.2 GiB | 8.4 GiB | 11.1 GiB | 7.4 GiB (4 views) |

Throughput settles at about **8 views/s at 518 px** (10 with bf16 weights) and
**2.3 views/s at 952 px** (2.9 with bf16). bf16 weights are ~20% faster and use about
half the memory.

### Full app request (952 px, model already loaded)

| Views | Total | Model | Masks + GLB + `.ply` (CPU) |
|---|---|---|---|
| 2 (default) | 5.2 s | 1.0 s | 4.2 s |
| 2 (bf16) | 4.9 s | 0.8 s | 4.1 s |
| 8 (bf16) | 24–54 s | 11–41 s (paging) | 12.3 s |

For small inputs, post-processing on the CPU takes about 80% of the request time.

### Rerun

The service must be running (`docker compose up -d worldmirror`). From `docker/`:

```bash
docker compose exec -T worldmirror python - < worldmirror/benchmark.py
docker compose exec -T worldmirror python - --bf16 < worldmirror/benchmark.py
```

Options: `--views 1,2,4,8,16,32 --sizes 518,952 --app-views 2,8,32 --scene <frames dir>`.
On Windows a configuration that does not fit fails with `CUDA driver error: device not
ready` rather than a clean out-of-memory error, and the process cannot continue. The
script records it as "did not fit" and saves what it has, so run large sweeps one
resolution at a time. Results go to `outputs/worldmirror/benchmarks/`.

## Reading the numbers for a mobile/VR target

- Matrix-Game 2.0 on this card delivers 12 frames every ~1.5 s, about a third of
  real-time video. Interactive control lags by one step, since an action changes the
  next 12 frames. Upstream claims 25 fps on A100/H100.
- Matrix-Game 4.0 (not installed here) reports 58–67 fps on 16 GB RTX 5070 Ti/5080
  cards with fixed prompts and SageAttention. It is the speed-oriented successor; see
  [larger-models.md](larger-models.md#matrix-game-40).
- WorldMirror reconstructs a few phone photos in well under a second of GPU time. End to
  end it is dominated by mesh and splat export, which could be skipped or moved off the
  request path.
