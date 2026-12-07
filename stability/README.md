# Image stability: temporal warping error

`warp_error.py` measures frame-to-frame instability (flicker, jitter) of any frame sequence:
for each consecutive pair it estimates optical flow both ways with RAFT, masks occluded pixels
by forward-backward consistency, warps the second frame back onto the first, and takes the mean
L1 error over the remaining pixels (RGB in [0, 1]). Lower is more stable. The method is in the
script's docstring and in [`docs/plan.md`](../docs/plan.md#image-stability).

It is standalone: no SLURM, no cluster paths. It needs only `torch`, `torchvision`, `numpy`
and `pillow` (`requirements.txt`), and works on a GPU or, slowly, on the CPU.

## Input

- A directory of frames (PNG or JPEG), all the same size, saved before any video encoding.
- Or a losslessly encoded video (`--video`, e.g. FFV1, or H.264 at `-qp 0` in RGB), decoded with
  `ffmpeg`/`ffprobe`, which must be on the PATH (they are not in `requirements.txt`). Every run
  in this study uses this: its `lossless.mkv`, with its `lossless.json` as `--poses` (entry i is
  frame i; `file` is optional).
- A pose/timestamp file giving the display order (recommended):

  ```json
  {"frames": [{"file": "000000.png", "t": 0.000, "pose": {"yaw_deg": 0.0, "pitch_deg": -11.2}},
              {"file": "000001.png", "t": 0.033, "pose": {"yaw_deg": 0.4, "pitch_deg": -11.1}}]}
  ```

  or a CSV with a `file` column and optional `t` and pose columns. `pose` is carried along
  but not used by the metric. Without the file, frames are read in sorted name order and
  `--fps` sets the timestamps.

Any frame rate or sequence works, so upscaled, interpolated, and upscaled + interpolated
variants of a model's output are evaluated the same way: point `--frames` at their frames.

## Usage

```bash
# Sanity checks on one real frame (run these first)
python warp_error.py --sanity --image frames/000000.png --out out/sanity

# A sequence
python warp_error.py --frames frames --poses frames.json --out out/stability \
    --label "matrix-game-4 A100-80GB job 1234"

# A lossless video (as every run in this study)
python warp_error.py --video run/lossless.mkv --poses run/lossless.json --out out/stability
```

Options: `--height` (evaluation height, default 512; aspect ratio kept), `--device`
(`cuda`/`cpu`, default automatic), `--torch-home` (where torchvision keeps the RAFT weights,
about 20 MB, downloaded on first use from download.pytorch.org), `--fps`.

On the UVA cluster it runs in `worldmirror.sif`, which has the pinned versions (the
post-processed variants ran in `postproc.sif`, with the same torch 2.7.1 and torchvision 0.22.1):

```bash
# from the repo root; paths are the container's (/outputs, /phone, ...), as for the other scripts
apptainer/run.sh worldmirror python - --frames /phone/... --out /phone/... < stability/warp_error.py
```

On another machine, either the `worldmirror` Docker image (`docker/compose.yaml`) or a
virtual environment:

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu128
```

## Output

- `per_pair.csv`: one row per pair: `pair, frame_a, frame_b, t_a, t_b, warp_error,
  valid_pixels, warp_error_unmasked, occluded_fraction, out_of_frame_fraction, masked_fraction,
  mean_flow_px`. `warp_error_unmasked` (the error over every in-frame pixel, ignoring the
  consistency check) is a diagnostic, not the metric: when the frames change so much that the
  flow fails, the check masks almost everything and `warp_error` rests on a few pixels.
- `summary.json`: mean, median and 95th percentile of the warping error over the pairs; the
  same for the occluded, out-of-frame and total masked fractions; native and evaluation
  resolution; frame rate and duration from the timestamps; settings and library versions.
- `sanity.json` (with `--sanity`): the three checks.

## Details

- Frames are resized to the evaluation height with antialiased bilinear filtering; sizes are
  padded to a multiple of 8 for RAFT and the flow is cropped back.
- RAFT: `torchvision.models.optical_flow.raft_large`, `Raft_Large_Weights.DEFAULT`
  (`C_T_SKHT_V2`), 12 flow updates (torchvision's default), fp32.
- Besides the consistency check, pixels whose forward flow lands outside the frame are
  excluded (there is nothing to warp from). They are reported as `out_of_frame_fraction`;
  `occluded_fraction` is the consistency check alone.
- A pair with every pixel masked has no error (empty in the CSV, counted in
  `pairs_with_no_valid_pixels`) and is left out of the statistics.

## Sanity checks (2026-11-16)

`--sanity` on frame 0 of Matrix-Game 4.0's A100-80GB head run (864×480, evaluated at 900×490),
RTX 2080 Ti (SLURM job 6942650), `outputs/phone/stability/sanity-mg4-frame0-v2/sanity.json`:

| Check | Warping error | Pixels used | Occluded | Out of frame | Mean flow |
|---|---|---|---|---|---|
| Identical frames | 0.00016 | 439,799 (99.7%) | 0.0% | 0.3% | 0.01 px |
| Translated by (3, 2) px | 0.00069 | 436,597 (99.0%) | 0.0% | 1.0% | 3.62 px (true 3.61) |
| Independent uniform noise | 0.296 (unmasked 0.287) | **2** | 99.9996% | 55% | 165 px |

The first two are ≈ 0, as expected. For noise the consistency check masks essentially every
pixel: the error (≈ 1/3, what two independent uniform images give) comes from 2 pixels. So for
content that changes completely between frames, the occluded fraction carries the signal, and
`warp_error_unmasked` is kept as a diagnostic.
