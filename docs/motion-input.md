# Motion input: steer the models with recorded head rotation

The models get a recorded motion trace (how a head or phone turned over time) and move
through a world they generated or reconstructed themselves. No camera images from the
recording are used.

Current source: one 10 s window of headset tracking from the
[Who Is Alyx](https://github.com/cschell/who-is-alyx) dataset (HTC Vive Pro, players of
Half-Life: Alyx; CC BY-NC-SA 4.0). Only head rotation is used: yaw (turning) and pitch
(looking up or down). Position and roll are ignored for now.

| Model | Its world | What the head rotation does |
|---|---|---|
| Matrix-Game 2.0 | Generated, starting from its bundled demo image | Becomes one mouse command per latent frame (4 video frames, 1/3 s), turning the camera toward the head at a capped rate |
| WorldMirror 2.0 | A room reconstructed once from 16 frames of the bundled Messy_Room sequence | Turns a camera standing at one point in the room; one rendered frame per head pose at 30 Hz |

## 1. Get one recording

Each Who Is Alyx session is one CSV (about 80 MB for a 45-minute session at 90 Hz). The
files sit on the authors' DVC server, addressed by the MD5 in each `.dvc` file of the repo.
Player 43, session 2022-05-23, Git Bash:

```bash
D=/e/datasets/who-is-alyx/players/43/2022-05-23
mkdir -p $D
curl -fL -o $D/vr-controllers.csv \
  https://downloads.hci.informatik.uni-wuerzburg.de/cschell/who-is-alyx/2f/9a88b5781adf8531f8f5252328e5db
echo "2f9a88b5781adf8531f8f5252328e5db  $D/vr-controllers.csv" | md5sum -c -
```

For another session, read the `md5` in `players/<id>/<date>/vr-controllers.csv.dvc` on
GitHub. The download URL is the server URL plus `<first 2 hex digits>/<remaining 30>`.
Players 42 and up were recorded at a steady 90 Hz; earlier players drop to 10–15 Hz.

## 2. Make the motion trace and actions

From `docker/`:

```bash
docker compose run --rm -T -v E:/datasets:/datasets:ro worldmirror python - \
  --csv /datasets/who-is-alyx/players/43/2022-05-23/vr-controllers.csv --start 300 \
  --name alyx-p43-0500 < phone/headset_to_actions.py
```

`--start` is seconds into the session, and `--seconds` (default 10) sets the window length. This writes
`outputs/phone/alyx-p43-0500/`:

- `motion.json`: yaw and pitch at 30 Hz (yaw from the window start, + = right; pitch from level, + = up)
- `matrix-game/actions.json`: per-frame mouse values grouped by step, with the head's turn
  and tilt rates and the camera angle the mapping expects
- `capture.json`: summary

Matrix-Game's mouse input is a turn rate without units. `docker/phone/calibrate_matrix_game.py`
measured what each value does on the bundled demo scene (2026-10-27, a fresh session per
direction; full tables in section 02 of the comparison page):

| Mouse value | Turn right | Turn left | Tilt down | Tilt up |
|---|---|---|---|---|
| 0.02 | 0 °/s | 3.2 °/s | 0 °/s | 0 °/s |
| 0.05 | 6.7 | 8.7 | 5.0 | 5.5, breaks on the 2nd step |
| 0.1 | 16.1 | 15.7 | 14.6 | 13.9, breaks on the 2nd step |
| 0.2 | 27–32 | breaks at once | 28.4 | 29.0, breaks on the 2nd step |

The camera's field of view is 86–90° horizontal. "Breaks" means a black region enters the
frame and stays for the rest of the session. That also happens when the camera turns and
tilts at the same time, even at values each axis handles alone.

`headset_to_actions.py` uses these tables in reverse. Every latent frame (4 video frames)
gets one command that turns the camera toward the head's angle at the end of those frames,
within limits that keep the picture intact:

- at most 0.1 on either axis (about 16 °/s), and 0.05 when looking up
- one axis per latent frame: the axis that is further behind moves and the other waits
- what a fast turn leaves unfinished carries over to the next latent frame

Pitch is taken relative to the window start. Movement keys stay off. The caps are set with
`--max-mouse` and `--max-pitch-up`, and `--both-axes` lifts the one-axis rule (which breaks
the picture).

## 3. Run the models

```bash
# Matrix-Game 2.0 from its demo scene (one step per second of motion)
docker compose run --rm -T matrix-game-2 python - --image demo_images/universal/0000.png \
  --actions /phone/alyx-p43-0500/matrix-game/actions.json --offload-encoders \
  --out /phone/alyx-p43-0500/matrix-game < matrix-game-2/benchmark.py

# WorldMirror 2.0: reconstruct Messy_Room, then look around it with the same motion
docker compose run --rm -T worldmirror python - --motion /phone/alyx-p43-0500/motion.json \
  --out /phone/alyx-p43-0500/worldmirror < phone/worldmirror_look_around.py
```

Outputs:

- **Matrix-Game:** `matrix-game/0000.png.mp4` and `0000.png_icon.mp4` (with the input
  overlay), plus a per-step timing JSON.
- **WorldMirror:** `worldmirror/look_around.mp4`, `look_around_depth.mp4` and
  `timing.json`. Options: `--scene <frames dir>`, `--views`, and `--camera <index>` to
  pick the standing point (the default is the middle input camera).

## Results on the RTX 4070 Ti Super

Window: player 43, 5:00–5:10. The head turns up to 98° left, with one fast turn of about
80° out and back between 7.4 s and 9.6 s, and tilts between 7° and 28° below level.

| | Time |
|---|---|
| Matrix-Game 2.0, 10 head-driven steps | 1.39 s per 12-frame step (8.7 frames/s); 40 s load, 7.3 s setup |
| WorldMirror 2.0, reconstruct 16 frames once | 1.76 s (bf16, 518 px); 22 s load |
| WorldMirror 2.0, render one new head pose | 3.2 ms median, 4.0 ms p95 (~314 frames/s) at 518×350, 2.46M Gaussians |

- **Matrix-Game:** stays coherent for all 10 steps from both `0000.png` (haystack) and
  `0003.png` (street). The camera, measured from the video, stays within 2.6° (yaw) and
  3.3° (pitch) RMS of what the mapping planned, or 4.3° and 4.2° on the street scene.
  It lags the head on anything faster than about 16 °/s: the head reaches 98° left, the
  camera 42–44°. While turning it holds the tilt still, so after the fast turn it ends
  14–15° below the head's tilt.
- **WorldMirror:** follows every head pose immediately. Where none of the 16 input frames
  looked, the view is black, which shows most during the 98° turn.

The first run used an earlier mapping: one command per 1 s step, with 0.1 assumed to
be 45 °/s. The camera turned about 20° at most and never went black. Following the head
faithfully (caps of 0.2, both axes at once) breaks the picture from frame 45–46.

Raw timings: `benchmarks/rtx-4070-ti-super/matrix-game-2_head-alyx-p43-0500-calibrated.json`
(the current mapping), `matrix-game-2_head-alyx-p43-0500.json` (the earlier one) and
`worldmirror_head-alyx-p43-0500.json`.

## Results on the A100 40 GB (2026-11-06)

Same window, same plan (`headset_to_actions.py` defaults), same start image.

| | Time |
|---|---|
| Matrix-Game 2.0, 10 head-driven steps | 0.90 s per 12-frame step (13.4 frames/s); 53 s load, 5.8 s setup |
| WorldMirror 2.0, reconstruct 16 frames once | 2.7 s (bf16, 518 px, first call); 17 s load |
| WorldMirror 2.0, render one new head pose | 3.6 ms median, 3.7 ms p95 (~280 frames/s), 2.46M Gaussians |

The camera follows the plan as closely as on the PC (2.9° yaw, 2.9° pitch RMS) and reaches
43° of the head's 98°. Unlike the PC run, the last two steps break: a black wedge enters
from the left (9.5% and 23.6% of the frame). Re-measured the same way, the PC run's last
step was already 2.9% black. The long left turn at the 0.1 cap is right at the edge of what
the model holds, and small numerical differences between GPUs decide the outcome.

Raw timings: `benchmarks/a100-40gb/matrix-game-2_head-alyx-p43-0500-calibrated.json` and
`worldmirror_head-alyx-p43-0500.json`.

## Improving the Matrix-Game mapping (2026-11-06)

The question was whether head motion can drive Matrix-Game's mouse and keys more finely
and more faithfully. Everything below ran on the A100 from `0000.png` unless noted. The
outputs are under `outputs/phone/sweeps/` and `outputs/phone/a100/`.

### Tools

| Script | What it does |
|---|---|
| `docker/phone/plan_sweeps.py` | Writes the input sweeps below (keys, diagonal mouse, out-and-back turn), one fresh session each |
| `docker/phone/measure_camera.py` | Camera path of a generated video with WorldMirror 2.0 (rotation and translation per frame) |
| `docker/phone/analyze_sweeps.py` | Per-step turn rate, movement and black share of each sweep |
| `docker/phone/closed_loop_mg2.py` | Runs a head plan one step at a time, measuring the camera in the frames just decoded and planning the next step from there |
| `docker/phone/calibrate_matrix_game.py check` | Now also scores runs with dilated time (what a viewer sees in real time), and takes `--wm` to use WorldMirror's measurement |
| `docker/matrix-game-2/benchmark.py` | Now also takes per-frame and fractional key values |

New `headset_to_actions.py` options: `--max-dilation`, `--both-axes-down`, and
`--move head` with `--key-mode fraction|pwm`, `--walk-speed`, `--move-deadzone` and a
neck model (`--neck-forward`, `--neck-up`). The defaults reproduce the earlier plan exactly.

**Measuring.** WorldMirror is not a good rotation meter on this video. On the PC's
calibration sweeps its total turn is within about 20% of the image-shift measurement, but it
reads the first step after a command change at about twice the second step's rate (the image
shifts show the two equal). Its field of view (56°) disagrees with the image-shift fit
(86°), and on the head clip it reads 67° of turn where the image shifts read 43°. Rotation
below is measured by image shifts (`calibrate_matrix_game.py check`). WorldMirror is used
only for translation, which image shifts cannot measure, and only as a relative number.

### What the model accepts

- **Mouse timing.** For each latent frame, the model sees the per-frame mouse values of the
  last 12 frames (`wan/modules/action_module.py`). Per-frame commands are therefore possible,
  but each one also keeps acting for about a second. On the PC, per-frame and per-latent-frame
  commands tracked equally well.
- **Turning and tilting together.** Tilting down while turning held up at every value
  tried, up to 0.1 on both axes, left and right. Tilting up while turning broke the picture
  at 0.03 (turning left) and 0.05 (turning right). The one-axis rule is only needed when
  looking up (`--both-axes-down`).
- **Long left turns.** Turning right at 0.1 for 6 s (about 100°) held up. Turning back left
  at −0.1 broke the picture from the second step. On the head clip, left turns of about
  45–50° at 0.1 break it some of the time (see the table below).
- **Keys are on/off.** W, A and the on/off patterns ran in fresh sessions with nothing in
  the way. D and S come from the first-round sessions (after other keys):

  | Input | Moves? |
  |---|---|
  | W = 1, S = 1, D = 1 | yes |
  | W = 0.5 | not for 2 s, then yes |
  | W = 0.25 | no |
  | D = 0.5 | yes, about 70% of D = 1 (frame change) |
  | W on 2 frames, off 2 (50%) | yes, about half of W = 1 |
  | W on 1 frame in 4 (25%) | no |
  | A = 1 | no, also on the street image `0003.png`, where D = 1 moves; upstream's own key layout |

  The model behaves as if it thresholds the key's average over its 12-frame window at
  about one half. That matches on/off key logs in its game training data, but that's an
  inference, not something the paper states. Speed can't be set below about half of W = 1.
  The model also seems to have learned collisions: after W walks the camera up to the
  haystack, later W presses do nothing.
- **Head movement as keys.** Leaning and stepping in this window (36 cm side to side,
  median 4 cm/s) maps to key values of about 0.1 at `--walk-speed 1.4`, below the
  threshold. With either key mode the generated camera doesn't move. The neck model
  removes the headset's swing when the head only turns (step 9's A dropped from 0.18 to
  0.01).

### Head clip, every variant

RMS error in degrees, yaw/pitch, measured by image shifts. "Real time" compares what a
viewer would see at each moment with where the head was then; it differs from "vs head"
only for dilated runs. Black is the largest share of near-black pixels in any step, and
from which step it exceeds 2%. The street scene has dark houses (7–18% from the start).

| Variant | vs head | Real time | Yaw reached (head −98°) | Frames | Black |
|---|---|---|---|---|---|
| Baseline (open loop, as on the PC) | 19.9 / 5.8 | 20.1 / 5.8 | −43° | 117 | 24% from step 9 |
| `--hold 12` (axes alternate per step) | 18.5 / 6.7 | 18.7 / 6.7 | −47° | 117 | none |
| `--both-axes-down` | 19.3 / 6.7 | 19.5 / 6.8 | −45° | 117 | 25% from step 9 |
| Closed loop | 18.2 / 4.3 | 18.4 / 4.3 | −48° | 117 | 26% from step 9 |
| Closed loop + `--both-axes-down` | 18.4 / 5.1 | 18.6 / 5.2 | −47° | 117 | none |
| `--max-dilation 4` | 14.7 / 8.4 | 11.1 / 6.4 | −79° | 261 | 9% (top band, last step) |
| Closed loop + `--max-dilation 4` | 11.5 / 4.9 | 8.9 / 3.6 | −83° | 261 | 54% from step 12 (broken) |
| `--move head`, fraction | 20.1 / 5.5 | 20.2 / 5.5 | −42° | 117 | 12% from step 9 |
| `--move head --key-mode pwm` | 20.2 / 6.2 | 20.4 / 6.2 | −43° | 117 | none |
| Street `0003.png`, open loop | 20.5 / 6.8 | 20.7 / 6.8 | −42° | 117 | (dark scene) |
| Street `0003.png`, closed loop | 18.7 / 4.8 | 18.9 / 4.8 | −47° | 117 | (dark scene) |

- **Real time, the cap decides.** Every real-time variant stays at 18–20.5° yaw error,
  because the head turns much faster than 16 °/s and faster input breaks the picture.
  Whether the last two steps break looks like chance among these variants. One run each is
  not enough to rank them.
- **Closed loop** corrects drift from the calibration and helps most on the scene the
  calibration didn't use (street: yaw 20.5 → 18.7°, pitch 6.8 → 4.8°). Measuring a step on
  the CPU takes 0.39 s, which would add to latency unless it ran on the GPU or on
  smaller frames.
- **Dilation** (generating extra frames while the head is too fast) is the only variant
  that gets close to the head: up to 83° of 98°, and 9–11° yaw error in real time, for
  2.2× the frames. But it makes the camera turn far enough left to hit the long-left-turn
  failure. The closed-loop version broke, and the open-loop version degraded into smeared
  close-ups before recovering. At 0.90 s per 12 frames, 2.2× the frames means about 2 s
  of generation per second of head motion.

### Prior work

From a literature search (2026-11-05). No published work drives a mouse-and-keyboard world
model from a headset trace; the closest work conditions on camera pose directly.

- **Generated Reality** (Xie et al., Stanford; arXiv 2602.18422, 2026): live Quest 3 head
  and hand pose drive a distilled Wan-based video model at 11 fps with 1.4 s latency on an
  H100. That latency is in line with ours.
- **HY-World 1.5 / WorldPlay** (Tencent; arXiv 2512.14614): keys plus continuous camera
  poses ("dual action"), within the HY-World family. Each checkpoint is 34 GB on Hugging Face
  (`tencent/HY-WorldPlay`), plus parts of HunyuanVideo-1.5 and a text encoder: far over the
  weight cap. Not run.
- **Matrix-Game 3.0** (arXiv 2604.08995): Skywork derives WASD labels by projecting camera
  position changes into the camera frame, the same direction of conversion as ours.
- **Hunyuan-GameCraft** (arXiv 2506.17201) and **Yume** (arXiv 2507.17744) map keys and
  mouse to camera motion with capped or quantized speeds. **VPT** (arXiv 2206.11795)
  quantizes the mouse into 11 bins per axis, finer near zero.
- **1€ filter** (Casiez et al., CHI 2012) and opentrack's smoothing and deadzones are the
  usual treatment of head-tracking jitter. Head tracking in games (TrackIR, VorpX) maps
  rotation to relative mouse input and drifts, as an open loop does. In VR, users don't
  notice when the virtual rotation is roughly 0.67–1.25 times the physical one (Steinicke
  et al., TVCG 2010). A camera reaching 44° of a 98° turn is a gain of about 0.45.
- Hiding the remaining lag on the display side (time warp, head-pose prediction) is the
  standard answer in VR (van Waveren 2016; LaValle et al. 2014).
