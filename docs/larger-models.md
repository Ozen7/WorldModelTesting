# Setup notes: Matrix-Game 4.0 and MoVerse

> **Historical (October 2026).** Both models were later approved despite the weight cap (user,
> 2026-11-05), installed in Apptainer images and run on all four GPU configurations; see
> [matrix-game-4.md](matrix-game-4.md), [moverse.md](moverse.md) and [results.md](results.md).
> These notes are kept as the pre-install record.

Both exceed the 20 GB weight budget, so neither is installed. These notes record
what each needs on this machine (RTX 4070 Ti Super 16 GB, 64 GB RAM, Docker
Desktop on WSL2) and the risks found while reading the code. Sizes are from the
Hugging Face file listings, checked 2026-10-24.

## Matrix-Game 4.0

Engine-grounded neural rendering: a C++ low-poly game runs the gameplay and a
causal video model re-renders its frames in real time, streamed to the browser
over WebRTC. Docs: `Matrix-Game/Matrix-Game-4/README.md`, `docs/installation.md`,
`docs/online.md`.

### Weights for one scene: about 24.2 GB

| File | Size |
|---|---|
| `base/models_t5_umt5-xxl-enc-bf16.pth` (umT5 text encoder) | 11.36 GB |
| `models/<scene>/model.safetensors` (per scene) | ~10.0 GB |
| `base/Wan2.2_VAE.pth` | 2.82 GB |
| `base/taew2_2.pth`, tokenizer, sink image, configs | <0.1 GB |
| Game assets (all scenes) | 0.19 GB |

Download into `E:\weights\Matrix-Game-4.0` with the repo's verified downloader:

```bash
matrix-game download --manifest releases/models.json \
  --repo-id Skywork/Matrix-Game-4.0 --repo-type model \
  --revision 2c53100457da7abcf0e966f75637c644d3423a63 \
  --scene ancient-egypt --resources /weights/Matrix-Game-4.0
matrix-game download --manifest releases/game-assets.json \
  --repo-id Skywork/Matrix-Game-4.0 --repo-type model \
  --revision 2c53100457da7abcf0e966f75637c644d3423a63 \
  --scene ancient-egypt --resources /weights/Matrix-Game-4.0
```

### Container recipe

- Base: Ubuntu 24.04 (native Python 3.12, which the project requires). The driver
  here reports CUDA 13.4, which covers the cu132 wheels.
- Python: `torch==2.12.0 torchvision==0.27.0 --index-url https://download.pytorch.org/whl/cu132`,
  then `pip install -e '.[inference,server,download,test]'`.
- Game build: `build-essential cmake pkg-config libsdl2-dev libglew-dev libgl-dev libegl-dev
  libavcodec-dev libavformat-dev libavutil-dev ffmpeg`, then `bash scripts/build_game.sh`.
- Browser streaming: GStreamer sidecar packages from `docs/installation.md`
  (`python3-gi`, `gstreamer1.0-plugins-{base,good,bad,ugly}`, `gstreamer1.0-rtsp`, …)
  plus a pinned MediaMTX release binary.
- Launch: `mediamtx configs/mediamtx.yml` and
  `bash scripts/serve.sh --scene ancient-egypt --resources /weights/Matrix-Game-4.0 --preset rtx5070ti --prompt-mode fixed --fps 40`.

### 16 GB presets on this GPU

The 16 GB presets target Blackwell (sm_120); none are validated on Ada (sm_89).

- `rtx5070ti` (INT8 W8A8 linears, ~9.2 GB on a 5070 Ti) is the best first try: Ada has
  INT8 tensor cores.
- `rtx5080` uses FP8 linears tuned for sm_120 kernels. Ada supports FP8, but expect
  kernel or performance problems.
- `-sage` variants need a SageAttention build against CUDA 13.2; skip them initially.
- Both presets are fixed-prompt only: T5 encodes the prompt and is freed before the DiT
  loads. Loading the 11.4 GB T5 plus the 10 GB DiT on the CPU side may exceed WSL2's
  default memory cap (half of RAM, 32 GB). Raise it in `%UserProfile%\.wslconfig`:
  ```ini
  [wsl2]
  memory=48GB
  ```

### Main risks under Docker on WSL2

1. **Headless OpenGL.** The game needs hardware EGL/OpenGL to capture frames, and the
   server rejects software renderers (`llvmpipe`, `softpipe`, `swrast`). NVIDIA's
   Linux GL driver is not available inside WSL2, so the only hardware path is
   Mesa's D3D12 driver over `/dev/dxg` + `/usr/lib/wsl/lib` (renderer string
   `D3D12 (NVIDIA …)`, which the check would accept). This is untested here.
   `--allow-software-rendering` works for functional tests, but its FPS numbers are invalid.
2. **Loopback-only networking.** Everything binds to `127.0.0.1` inside the container:
   HTTP 8025, WHEP 8890, ICE/TCP 8190, RTSP 8555, and MediaMTX `authInternalUsers`
   only allows reads from `127.0.0.1`. Docker port publishing reaches the container
   from the bridge gateway, not loopback. A Docker-specific `mediamtx.yml` must
   listen on `0.0.0.0`, keep `webrtcAdditionalHosts: [127.0.0.1]` so ICE candidates
   point at the published host ports, and allow the Docker subnet for `read`. The
   HTTP server's bind address must be changed too: `matrix_game/server/app.py` only
   exposes `--port`. The alternative is Docker Desktop's host-networking option.
3. **Offline fallback.** `matrix-game render --input lowpoly.mp4 …` needs no GL or
   WebRTC, but it needs a recorded low-poly input video, and recording one needs the
   game (`scripts/play.sh`, F9).

## MoVerse

Three stages: (I) image → 360° panorama with FLUX.1-Fill-dev, (II) panorama → 3D
Gaussian scaffold with DA3 plus a feed-forward predictor, and (III) a Self-Forcing
Wan2.1-1.3B model that turns scaffold renders into photoreal video in real time,
with WASD + mouse in a Vue web app.

### Full pipeline: well over 20 GB

FLUX.1-Fill-dev alone is a 12B model (≥24 GB in bf16) and is gated: you must accept
its license on Hugging Face and provide a token. With DA3-Giant, Wan2.1-T2V-1.3B
(17.6 GB) and MoVerse's own 7.6 GB, it is far beyond budget. The README also asks
for a 24 GB GPU; per a code comment, FLUX alone uses about 20 GB.

### Reduced path: live roaming of the bundled `alcove` scene

`examples/alcove/input_pano.ply` is a pre-built Gaussian scaffold, and
`world_engine/scenes_gs.yaml` already lists it. FLUX, DA3 and the Gaussian predictor
load lazily, only when *Create New Scene* is used in the UI, so stage III runs without them.

| File (under `checkpoints/`) | Size | Needed |
|---|---|---|
| `self_forcing_video.pt` (Orange-3DV-Team/MoVerse) | 5.68 GB | yes |
| `taew2_1.pth` (Orange-3DV-Team/MoVerse) | <0.05 GB | yes (`--taehv`) |
| `Wan2.1-T2V-1.3B/models_t5_umt5-xxl-enc-bf16.pth` | 11.36 GB | yes (prompt encoding) |
| `Wan2.1-T2V-1.3B/Wan2.1_VAE.pth` | 0.51 GB | yes |
| `Wan2.1-T2V-1.3B/google/umt5-xxl/*` tokenizer, `config.json` | 0.02 GB | yes |
| `Wan2.1-T2V-1.3B/diffusion_pytorch_model.safetensors` | 5.68 GB | see below |
| `gaussian_predictor_checkpoint.pth`, `gimbal360/*`, FLUX, DA3 | — | no |

- **As shipped: about 23.3 GB.** `utils/wan_wrapper.py` builds the DiT with
  `from_pretrained("checkpoints/Wan2.1-T2V-1.3B/")`, which loads the base weights.
- **About 17.6 GB with a small patch.** `server_pano_gs.py` then overwrites the whole
  generator with the Self-Forcing checkpoint (`load_state_dict`), so the base DiT
  weights are never used. Constructing the model from `config.json` alone would drop
  the 5.68 GB file and bring the path under 20 GB.

### Container recipe

- Python 3.10; `requirements.txt` pins `torch==2.6.0 torchvision==0.21.0 triton==3.2.0`
  (use the cu124 index) plus a matching flash-attn wheel. PyPI `gsplat` JIT-compiles,
  so use a CUDA devel base image. Depth-Anything-3 is only needed for scene creation.
- Frontend: Node 18+, `cd world_engine && npm install && npm run build`.
- Paths are hard-coded relative to the repo (`checkpoints/...`): mount
  `E:\weights\MoVerse` at `/app/checkpoints`.
- Launch: `run_sh/run_web_server_pano_gs.sh` (FLUX/DA3 arguments can stay; they are
  only read on scene creation), publish port 8889, open http://localhost:8889/moverse/.
- VRAM: the 1.3B video model plus T5 (offloaded after encoding) plausibly fits in 16 GB,
  but that is unverified. The README's 24 GB figure appears to be driven by FLUX.
  64 GB host RAM is recommended, so raise the WSL2 memory cap as above.
