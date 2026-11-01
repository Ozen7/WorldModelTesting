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
| Matrix-Game 2.0 | Generated, starting from its bundled demo image | Becomes one mouse command per step (1 s of video) |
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
- `matrix-game/actions.json`: one command per step, with the measured turn and tilt rates
- `capture.json`: summary

Rotation becomes Matrix-Game's mouse as 0.1 × rate ÷ reference rate, capped at ±0.1
(the model's preset turn). The reference is 45 °/s for yaw and 30 °/s for pitch, and
anything under 4 °/s counts as still. Movement keys stay off.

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
| Matrix-Game 2.0, 10 head-driven steps | 1.41 s per 12-frame step (8.5 frames/s); 42 s load, 7.4 s setup |
| WorldMirror 2.0, reconstruct 16 frames once | 1.76 s (bf16, 518 px); 22 s load |
| WorldMirror 2.0, render one new head pose | 3.2 ms median, 4.0 ms p95 (~314 frames/s) at 518×350, 2.46M Gaussians |

- **Matrix-Game:** stays coherent for all 10 steps and pans with the head. It only takes
  one command per second, so motion within a step is averaged. The fast turn out and
  back mostly cancels.
- **WorldMirror:** follows every head pose immediately. Where none of the 16 input frames
  looked, the view is black, which shows most during the 98° turn.

Raw timings: `benchmarks/rtx-4070-ti-super/matrix-game-2_head-alyx-p43-0500.json` and
`worldmirror_head-alyx-p43-0500.json`.
