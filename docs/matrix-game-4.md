# Matrix-Game 4.0 (Skywork)

Matrix-Game 4.0 is engine-grounded neural rendering. A small C++ game (a third-person
shooter with low-poly graphics) runs the gameplay, physics and input, and a causal video
model re-renders each block of its frames into a realistic picture in real time. The model is
a Wan2.2-5B-based DiT (48-channel latents, 30×54 latent grid, 864×480 output) that takes one
latent per block: 1 frame first, then 4 frames per block, with a rolling 21-latent KV cache, a
fixed scene prompt and one denoising step. Upstream streams the result to a browser over
WebRTC. This setup runs the same game → model pipeline on the server without the browser
stack and writes the frames to files.

- Image: `$SIF_DIR/matrix-game-4.sif` (built from `apptainer/matrix-game-4.def`)
- Weights: `$WEIGHTS_DIR/Matrix-Game-4.0` (one scene, Ancient Egypt: 24.4 GB with the game
  assets; over the 20 GB cap, exception approved by the user on 2026-11-05)
- Wrapper: `apptainer/run_matrix_game_4.sh` (mounts like `apptainer/run.sh`)
- Scripts: `apptainer/matrix-game-4/`
- Output: `outputs/matrix-game-4/`, head-motion run in
  `outputs/phone/a100/alyx-p43-0500/matrix-game-4/`, benchmarks in
  `benchmarks/a100-40gb/matrix-game-4_*.json`

Everything below was run on cougar01: A100-PCIE-40GB (250 W), driver 580.159.04, Apptainer
1.3.6, with the GPU lock held for every GPU step.

## Setup (no root)

```bash
bash apptainer/matrix-game-4/build.sh          # image -> $SIF_DIR/matrix-game-4.sif (fakeroot)
MG4_WEIGHTS_RW=1 apptainer/run_matrix_game_4.sh bash -c '
  for m in game-assets models; do
    matrix-game download --manifest releases/$m.json --repo-id Skywork/Matrix-Game-4.0 \
      --repo-type model --revision 2c53100457da7abcf0e966f75637c644d3423a63 \
      --scene ancient-egypt --resources /weights/Matrix-Game-4.0
  done'
apptainer/run_matrix_game_4.sh bash -c '
  for m in game-assets models; do
    matrix-game verify --manifest releases/$m.json --scene ancient-egypt --resources /weights/Matrix-Game-4.0
  done'
flock /bigtemp/bmz5ds/gpu.lock apptainer/run_matrix_game_4.sh python /scripts/gpu_check.py
```

The downloader is upstream's: it fetches each file at a pinned revision, checks its size and
SHA256 against `releases/*.json`, then copies it into place. It goes through the Hugging Face
cache (`$CACHE_DIR/matrix-game-4/huggingface`), so a download needs twice the space; the
cache copy can be deleted afterwards (`matrix-game verify` checks the installed files).
{{DOWNLOAD_NOTE}}

What one scene installs (sizes from the Hugging Face API at the pinned revisions, checked
2026-11-07; they match upstream's manifests):

| File | Size |
|---|---|
| `base/models_t5_umt5-xxl-enc-bf16.pth` (umT5-XXL text encoder, from `alibaba-pai/Wan2.2-Fun-5B-Control`) | 11.36 GB |
| `models/ancient-egypt/model.safetensors` (the DiT) | 10.00 GB |
| `base/Wan2.2_VAE.pth` (only used by `--preset quality`) | 2.82 GB |
| `base/taew2_2.pth` (TAEHV, the fast codec), tokenizer, sink image, configs, licenses | 0.05 GB |
| Game assets (shared + Ancient Egypt) | 0.13 GB |
| **Total** | **24.36 GB** |

The T5 encoder only encodes the fixed scene prompt at startup and is then freed.

## How the pieces fit

Upstream's online service (`matrix-game serve`, `matrix_game/server/app.py`) starts the native
`CastleReferenceServer` (the game, rendering headless over EGL at 1280×720), asks it for one
block of frames at a time over a private socket, crops/resizes each frame to 864×480,
pushes the block through the model (`CastleStream.push`: TAEHV encode → one DiT denoising
step → TAEHV decode → clean KV-cache update) and hands the decoded RGB to a GStreamer/WebRTC
sidecar that plays it in the browser on a clock at `--fps`. The game runs its physics at
120 Hz and captures every `120 / fps` ticks. It renders the next block while the model works
on the current one; when the model is slower than the capture cadence the game waits, so
game time slows down rather than skipping frames.

`apptainer/matrix-game-4/session.py` is that producer loop with the browser parts left out:
the same game process and IPC class (`CastleGame`), the same preprocessing worker
(`ReferencePreprocessor`), the same model loader and stream with early publication, and the
same throughput definitions. Instead of WebRTC it writes the frames to H.264 files and times
every block. Camera input goes in through the game's own control channel, the packets the
browser sends: `look_x`/`look_y` mouse pixels (0.002 rad each) and `forward`/`right`.

{{BODY3}}

## Differences from upstream

Nothing in `Matrix-Game/Matrix-Game-4` is edited. What differs:

- **No browser stack.** The image leaves out the GStreamer sidecar, MediaMTX and the aiohttp
  web client's media path (aiohttp itself is installed with the `server` extra). The
  measurements use `session.py`, which reuses upstream's game, preprocessing, model and
  stream classes but writes frames to files instead of WebRTC. Encoding, network and browser
  latency are therefore not in any number here.
- **Image recipe** (`apptainer/matrix-game-4.def`): Ubuntu 24.04 (its own Python 3.12), torch
  2.12.0 + torchvision 0.27.0 from the PyTorch {{TORCH_CUDA}} index, then
  `pip install -e '.[inference,server,download,test]'`, then `scripts/build_game.sh` (CMake
  Release build plus its unit tests). Installed with pip instead of a venv's pip-equivalent
  `uv`, without bytecode, and apt without docs/man pages, only to cut the number of files
  written to the NFS build scratch. The installed versions are frozen in
  `apptainer/matrix-game-4/requirements.lock.txt` {{LOCK_NOTE}}.
- **EGL vendor file.** The image carries `/usr/share/glvnd/egl_vendor.d/10_nvidia.json`
  (pointing GLVND at `libEGL_nvidia.so.0`, which `apptainer --nv` binds from the host), the
  file the NVIDIA container toolkit would add under Docker. Without it the game finds no EGL
  device.
- **Camera input from a script.** Upstream's input comes from a browser (mouse/keyboard over a
  WebSocket). `session.py` sends the same control packets to the game from a 120 Hz thread
  (see the head-motion section).
- **Weights** were fetched with upstream's downloader code {{DL_DIFF}}.



