# World model testing

A feasibility, latency and cost study of open-source world models for mobile and VR. Six
models are each attempted on four GPU configurations (RTX 5080 16 GB, A100 40 GB, A100 80 GB,
H100 NVL 94 GB) and measured for latency, throughput and image stability (temporal warping
error), with each configuration reported on its own. Every model is driven by the same
recorded VR head trace (Who Is Alyx dataset).

- Plan and rules: [docs/plan.md](docs/plan.md)
- Results table: [docs/results.md](docs/results.md)

Models run with their released precision and default inference configuration; nothing is
quantized, offloaded or downscaled by us to make it fit. A run that runs out of memory is
recorded as INFEASIBLE, any other failure as FAILED. The exceptions, each labeled in the results
(details in [docs/plan.md](docs/plan.md)): Matrix-Game 4.0 on the RTX 5080 also runs its
authors' 8-bit `rtx5080` preset after the bf16 default ran out of memory; PanoWorld keeps the
`--offload_diffusion_model` of its authors' quick-start command; WorldMirror reconstructs at 518
px from 16 images instead of upstream's 952 px default (user's decision).

## Models

| Model | What it does | Mode | Weights | Guide |
|---|---|---|---|---|
| **PanoWorld** (Northeastern) | One image → 5 s 360° video (Cosmos-Predict2.5-2B fine-tune) | pre-generated | 30.4 GB with dependencies | [docs/panoworld.md](docs/panoworld.md) |
| **HY-Pano 2.0** (Tencent HY-World 2.0, Qwen backend) | One image → 360° panorama | pre-generated | ~58 GB | [docs/hyworld-generation.md](docs/hyworld-generation.md) |
| **WorldMirror 2.0** (Tencent HY-World 2.0) | Photos/video → 3D Gaussian splat + mesh | pre-built scene | 5.2 GB | [docs/worldmirror.md](docs/worldmirror.md) |
| **MoVerse** (Orange 3DV) | Rough 3D Gaussian scaffold re-rendered live by a video model | streaming | 23.3 GB | [docs/moverse.md](docs/moverse.md) |
| **Matrix-Game 2.0** (Skywork) | Interactive video world model driven by mouse and WASD | streaming | 11.8 GB | [docs/matrix-game-2.md](docs/matrix-game-2.md) |
| **Matrix-Game 4.0** (Skywork) | A low-poly game re-rendered live by a video model | streaming | 24.4 GB | [docs/matrix-game-4.md](docs/matrix-game-4.md) |

HY-World 2.0's full world generation (panorama → 3D world) is out of scope and not run: it
needs about 154 GB more weights and several large GPUs. Its Docker setup from an earlier plan is
still in `docker/hyworld/`.

## Running

- **On the UVA CS SLURM cluster** (Apptainer, no Docker): set up with
  [docs/apptainer.md](docs/apptainer.md), then submit the jobs in [slurm/](slurm/README.md).
- **On a Windows/Linux PC with Docker**: [docs/setup.md](docs/setup.md) (host, weights,
  images); per-model commands are in each guide.

The head trace and its conversion to each model's input: [docs/motion-input.md](docs/motion-input.md).

## Layout

```
.
├── CLAUDE.md                     # project synopsis and rules for coding agents
├── apptainer/                    # .def files, build/setup/run scripts, per-model scripts
├── slurm/                        # one job per model, common.sh, GPU checks
├── stability/                    # temporal warping-error evaluation (standalone)
├── docker/                       # Dockerfiles, compose.yaml, weight download, phone/ motion scripts
├── docs/                         # plan, results, per-model guides, setup, benchmarks, motion input
├── benchmarks/                   # raw timing results (JSON) per GPU
├── HY-World-2.0/                 # submodule (Tencent-Hunyuan/HY-World-2.0)
├── Matrix-Game/                  # submodule (SkyworkAI/Matrix-Game, v1–v4)
├── MoVerse/                      # submodule (Orange-3DV-Team/MoVerse)
├── PanoWorld/                    # submodule (ostadabbas/PanoWorld)
└── outputs/                      # created at run time, git-ignored
```

Upstream code is used unmodified. Every change needed to run it lives in `docker/` and
`apptainer/`, and each guide lists what differs from upstream.

## Licenses

The model code and weights keep their own licenses: HY-World 2.0 uses the
*Tencent HY-World 2.0 Community License* (it does not apply in the EU, UK or South
Korea), Matrix-Game is MIT, and MoVerse ships without a license file. PanoWorld builds on
NVIDIA Cosmos-Predict2.5, whose weights are gated behind NVIDIA's license. Weight licenses are
on each Hugging Face model card. The images include no weights. The head trace is from the
Who Is Alyx dataset (CC BY-NC-SA).
