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
- Output: `outputs/matrix-game-4/<gpu>/`, head-motion run in
  `outputs/phone/<gpu>/alyx-p43-0500/matrix-game-4/`, benchmarks in
  `benchmarks/<gpu>/matrix-game-4_*.json`
- SLURM job: `slurm/matrix-game-4.sbatch` (see `slurm/README.md`)

The image and weights were set up on cougar01 (2026-11-07). The GPU results below come from
SLURM job 6938314 (2026-11-16) on cheetah04: **A100-SXM4-80GB**, driver 580.159.04, Apptainer
1.3.6. The job asked for an A100 40 GB; its constraint was widened to `a100_40gb|a100_80gb`
while it waited, so it ran on the 80 GB SXM card, the same GPU as upstream's reference numbers.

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
The cache copy (23 GB in `$CACHE_DIR/matrix-game-4/huggingface`) has not been deleted yet.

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

## Results: A100-SXM4-80GB (SLURM job 6938314, 2026-11-16)

Ancient Egypt, `--preset realtime --prompt-mode fixed` (TAEHV codec, one denoising step,
`ring-fused` DiT runtime, CUDA graphs), 864×480, game capture at upstream's 40 fps.
`benchmarks/a100-sxm4-80gb/matrix-game-4_bench-fps40.json` (60 s scripted pan, 479 blocks, the
first 25 left out as warm-up):

| | Measured |
|---|---|
| Model throughput (upstream's definition) | **34.1 fps** (upstream: ~38–39 fps on the same GPU type) |
| One block of 4 frames, median (p95) | 116 ms (125 ms) |
| ... of which DiT denoise / clean KV update / TAEHV encode / decode (CUDA time) | 45.6 / 44.3 / 5.8 / 3.0 ms |
| End-to-end online rate (game frames in → frames out) | 29.9 fps; the game ran at 75% of wall-clock speed because the model could not keep up with 40 fps capture |
| Game capture → decoded RGB, median (p95) | 148 ms (187 ms) |
| Peak GPU memory | 12.7 GiB allocated (13.3 reserved) while streaming, 20.1 GiB while loading; 20.7 GiB for the whole GPU incl. the game's OpenGL context |
| Startup (T5 encode + DiT load from `/bigtemp`, stream init, game start) | 97 + 3 + 8 s |

The peak of 21 GB means the 40 GB A100 should fit it; it did (job 6942750 on cheetah01, OK; see
[results.md](results.md)).

### Head motion (same job)

`session.py --motion` drives the game camera with the Who Is Alyx trace in real time (absolute
yaw/pitch, closed loop on the camera pose the game reports; the game caps turns at 90°/s).
The model stays in the loop: each game frame at head time t goes through the model and is
shown when its block is decoded. `benchmarks/a100-sxm4-80gb/matrix-game-4_head-alyx-p43-0500.json`,
video `outputs/phone/a100-sxm4-80gb/alyx-p43-0500/matrix-game-4/realtime.mp4`:

| | Measured |
|---|---|
| Head pose → displayed frame, median (p95, max) | **176 ms** (188 ms, 195 ms) |
| Camera vs head, yaw RMS (max) | 9.3° (39.6°, during the fastest turn, above the 90°/s cap) |
| Camera vs head, pitch RMS (max) | 0.19° (2.6°) |
| Model throughput / online rate during the run | 34.8 fps / 30.4 fps |

Unlike Matrix-Game 2.0 (about 1.8 s behind the head and 18–20° yaw RMS on the A100-PCIe,
with the picture breaking on long left turns), the camera covers 88.5° of the head's 99° yaw
range (it falls ~10° short at the end of the fastest left turn, where the 90°/s cap makes it
lag) and the picture stays coherent: the game owns the camera and geometry, and the model only
re-renders it.

### Camera sign check

`session.py --script signs` turns the camera right by 20° (t = 1–2 s), then up by 10°
(t = 3–4 s); `check_signs.py` measures the image shift by phase correlation. Looking up moved
the content down by 84 px, as expected (10° of a ~58° vertical FOV on 480 rows). For the right
turn the measurement on the generated video is not usable (a diagonal +74/−72 px shift, where
a rigid turn would give about −190 px): the model re-renders the scene and the third-person
character in front of it, so the frames are not a shifted copy of each other. The game's own
frames settle it: in `lowpoly.mp4` the buildings move left after the turn
(`outputs/matrix-game-4/a100-sxm4-80gb/signs/_yaw_check_lowpoly.png`), and the game reports
yaw +20°. So the controls have the right signs. `check_signs.py` now adds up frame-to-frame
shifts of the top half of the frame (above the character) instead of one comparison across the
whole ramp, and on the same run it reports −142 px for the right turn and +56 px for looking up,
so all three verdicts in `signs.json` are true (rerun 2026-11-16; the one-step values are kept as
`image_shift_px_one_step_full_frame`). The game's own frames give −183 px the same way.

### Rerun

```bash
sbatch slurm/matrix-game-4.sbatch                           # from portal; A100 40 GB by default
sbatch --constraint=a100_80gb slurm/matrix-game-4.sbatch    # the GPU these numbers come from
```

## Differences from upstream

Nothing in `Matrix-Game/Matrix-Game-4` is edited. What differs:

- **No browser stack.** The image leaves out the GStreamer sidecar, MediaMTX and the aiohttp
  web client's media path (aiohttp itself is installed with the `server` extra). The
  measurements use `session.py`, which reuses upstream's game, preprocessing, model and
  stream classes but writes frames to files instead of WebRTC. Encoding, network and browser
  latency are therefore not in any number here.
- **Image recipe** (`apptainer/matrix-game-4.def`): Ubuntu 24.04 (its own Python 3.12), torch
  2.12.0 + torchvision 0.27.0 from the PyTorch cu132 index, then
  `pip install -e '.[inference,server,download,test]'`, then `scripts/build_game.sh` (CMake
  Release build plus its unit tests). Installed with pip instead of a venv's pip-equivalent
  `uv`, without bytecode, and apt without docs/man pages, only to cut the number of files
  written to the NFS build scratch. The installed versions are frozen in
  `apptainer/matrix-game-4/requirements.lock.txt` (`pip freeze` of the built image, written 2026-11-16: torch 2.12.0+cu132,
  torchvision 0.27.0+cu132, triton 3.7.0).
- **EGL vendor file.** The image carries `/usr/share/glvnd/egl_vendor.d/10_nvidia.json`
  (pointing GLVND at `libEGL_nvidia.so.0`, which `apptainer --nv` binds from the host), the
  file the NVIDIA container toolkit would add under Docker. Without it the game finds no EGL
  device.
- **Camera input from a script.** Upstream's input comes from a browser (mouse/keyboard over a
  WebSocket). `session.py` sends the same control packets to the game from a 120 Hz thread
  (see the head-motion section).
- **Weights** were fetched with upstream's downloader code (`matrix-game download` and `matrix-game verify`, unchanged), with the
  Hugging Face cache under `$CACHE_DIR` instead of the home directory.



