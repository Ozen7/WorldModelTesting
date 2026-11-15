# World model testing

Reproducible Docker setups showing that open-source world models run on a single
consumer GPU: an RTX 4070 Ti Super (16 GB) on Windows 11 with Docker Desktop on WSL2.
Since 2026-11-01 the same images also run with Apptainer on a Linux server with an A100
40 GB ([docs/apptainer.md](docs/apptainer.md)).
The goal is a simple proof that each model runs, either a live world you can move
around in or a generated or reconstructed 3D scene. These are not full-quality or
production runs.

Rules for the study: everything runs in Docker, and a model is only installed if its
weights total 20 GB or less. Models above that limit have setup notes but are not
installed.

## Models

| Model | What it does | Status on 16 GB | Weights | Guide |
|---|---|---|---|---|
| **WorldMirror 2.0** (Tencent HY-World 2.0) | Photos/video → 3D Gaussian splat + mesh, orbit in the browser | ✅ Runs: 2 views in 0.3–0.9 s of GPU time, ~5 s per full request (A100: 0.2–0.5 s) | 5.2 GB | [docs/worldmirror.md](docs/worldmirror.md) |
| **Matrix-Game 2.0** (Skywork) | Interactive video world model: camera and WASD keys drive the next frames | ✅ Runs: 1.5 s per step of 12 frames (7.8 fps) with encoders offloaded; one-time ~15 min compile (A100: 0.90 s, 13.3 fps) | 11.8 GB | [docs/matrix-game-2.md](docs/matrix-game-2.md) |
| HY-World 2.0 world generation (Tencent) | Panorama → VLM-planned camera paths → WorldStereo views → 3DGS world | Containers built and checked, not run: needs ≥ 4 large GPUs | ~160 GB + 58–169 GB | [docs/hyworld-generation.md](docs/hyworld-generation.md) |
| Matrix-Game 4.0 (Skywork) | Real-time neural re-rendering of a game engine, streamed over WebRTC | Notes only: over the 20 GB limit (exception approved 2026-11-05, not installed yet) | ~24 GB | [docs/larger-models.md](docs/larger-models.md#matrix-game-40) |
| MoVerse (Orange 3DV) | Image → panorama → 3D Gaussian scaffold → real-time explorable video | Notes only: over the 20 GB limit as shipped (exception approved 2026-11-05, not installed yet) | 23 GB (17.6 GB with a patch) | [docs/larger-models.md](docs/larger-models.md#moverse) |
| PanoWorld | Panoramic world generation | Skipped: 26 GB weights + 7B text encoder, 80 GB GPU | — | — |

## Quick start

1. Set up the host (WSL2, Docker Desktop, GPU check): [docs/setup.md](docs/setup.md#1-host).
   On Linux with Apptainer instead of Docker (the A100 40 GB machine), follow
   [docs/apptainer.md](docs/apptainer.md) instead of the steps below.
2. Clone with the pinned model repos:
   ```bash
   git clone --recurse-submodules https://github.com/Ozen7/WorldModelTesting.git
   cd WorldModelTesting
   ```
3. Download weights (~17 GB total, pinned and checksummed):
   ```bash
   bash docker/download_weights.sh all     # WEIGHTS_DIR defaults to E:\weights
   ```
4. Build the images (or [pull the prebuilt Matrix-Game image](docs/setup.md#4-prebuilt-image-optional),
   `nozer7/matrix-game-2`):
   ```bash
   cd docker
   docker compose build worldmirror matrix-game-2
   ```
5. Run:
   ```bash
   docker compose up -d worldmirror                  # then open http://localhost:8081
   docker compose run --rm matrix-game-2             # type keys to step the world
   ```

Generation speed on the 16 GB card and the A100, and scripts to measure another GPU:
[docs/benchmarks.md](docs/benchmarks.md).

To steer both models with recorded head rotation from a VR headset (the Who Is Alyx
dataset), see [docs/motion-input.md](docs/motion-input.md).

## Layout

```
.
├── CLAUDE.md                     # project synopsis, rules and open items for coding agents
├── apptainer/                    # the two runnable images for Apptainer: def, build, setup, run.sh
├── docker/
│   ├── compose.yaml              # both services, GPU access, weight/output mounts
│   ├── download_weights.sh       # pinned, checksummed weight download
│   ├── worldmirror/              # Dockerfile, lock file, NOTICE, smoke_test.py
│   ├── matrix-game-2/            # Dockerfile, lock file, demo_actions.txt
│   ├── hyworld/                  # full HY-World 2.0 generation image, run_worldgen, check_env.py
│   ├── hyworld-pano/             # HY-Pano 2.0 panorama image
│   └── phone/                    # motion traces → Matrix-Game actions and a WorldMirror look-around
├── docs/                         # setup, per-model guides, benchmarks, notes on larger models
├── benchmarks/                   # raw timing results (JSON) per GPU
├── HY-World-2.0/                 # submodule (Tencent-Hunyuan/HY-World-2.0)
├── Matrix-Game/                  # submodule (SkyworkAI/Matrix-Game, v1–v4)
├── MoVerse/                      # submodule (Orange-3DV-Team/MoVerse), notes only
└── outputs/                      # created at run time, git-ignored
```

The submodules are used unmodified. Every change needed to run them lives in
`docker/` (and `apptainer/`), and each guide lists what the image does differently from upstream.

## Licenses

The model code and weights keep their own licenses: HY-World 2.0 uses the
*Tencent HY-World 2.0 Community License* (it does not apply in the EU, UK or South
Korea), Matrix-Game is MIT, and MoVerse ships without a license file. Weight
licenses are on each Hugging Face model card. The images include no weights.
