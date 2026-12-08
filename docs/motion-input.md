# Motion input: steer the models with a recorded head trace

The models get a recorded motion trace (how a head turned and moved over time) and move through
a world they generated or reconstructed themselves. No camera images from the recording are
used (user's framing, 2026-10-26).

Source: headset tracking from the [Who Is Alyx](https://github.com/cschell/who-is-alyx) dataset
(HTC Vive Pro, players of Half-Life: Alyx; CC BY-NC-SA 4.0), player 43, session 2022-05-23.

| Trace | Window | What is in it | Used by |
|---|---|---|---|
| `alyx-p43-0500` (default) | 5:00–5:10 | Head yaw, pitch and position; the head moves only ±20 cm (the player mostly stands) | The 24-cell matrix and every job unless `TRACE` is set |
| `alyx-p43-0602-30s` | 6:02–6:32 | Head rotation plus a synthetic, seeded move/stop walk (the recording has none: the players moved by teleport) | The movement runs (`TRACE=alyx-p43-0602-30s`, [results.md](results.md)) |

How each model takes the trace:

| Model | What the trace does |
|---|---|
| Matrix-Game 2.0 | Head rotation becomes one mouse command per latent frame (4 video frames), turning the generated camera toward the head at a capped rate; the walk becomes W/S/A/D |
| Matrix-Game 4.0 | Steers the game camera (absolute yaw/pitch, closed loop on the camera the game reports); the walk becomes the game's `forward`/`right` |
| MoVerse | Sets the scaffold camera from yaw, pitch and position |
| WorldMirror 2.0 | Turns a camera standing at one input camera; position (`--use-position`) only on the movement trace |
| HY-Pano 2.0, PanoWorld | A 90° view cut from the panorama at the head's yaw and pitch (one viewpoint: position cannot apply) |

## 1. The recording

`apptainer/setup.sh` downloads the session to
`$DATASETS_DIR/who-is-alyx/players/43/2022-05-23/vr-controllers.csv` (80 MB, MD5-checked). Each
Who Is Alyx session is one CSV on the authors' DVC server, addressed by the MD5 in the repo's
`.dvc` file: for another session, read the `md5` in `players/<id>/<date>/vr-controllers.csv.dvc`
on GitHub; the download URL is the server URL plus `<first 2 hex digits>/<remaining 30>`.
Players 42 and up were recorded at a steady 90 Hz; earlier players drop to 10–15 Hz.

## 2. Make the traces

Both traces are tracked in git (`motion.json`, `capture.json`, `matrix-game/actions.json`; the
rest of `outputs/` is ignored), so this is only needed for a new window. They were made with
`scripts/headset_to_actions.py`, from the repo root (`/datasets` and `/phone` are
`$DATASETS_DIR` and `outputs/phone`):

```bash
CSV=/datasets/who-is-alyx/players/43/2022-05-23/vr-controllers.csv
# the default trace (its folder name is historical: the jobs read it from outputs/phone/a100/)
apptainer/run.sh worldmirror python - --csv $CSV --start 300 \
  --name alyx-p43-0500 --out /phone/a100/alyx-p43-0500 < scripts/headset_to_actions.py
# the movement trace
apptainer/run.sh worldmirror python - --csv $CSV --start 362 --seconds 30 \
  --name alyx-p43-0602-30s --walk random --walk-seed 0 --move walk < scripts/headset_to_actions.py
```

Each writes:

- `motion.json`: yaw and pitch at 30 Hz (yaw from the window start, + = right; pitch from
  level, + = up) and `pos_m` (head position, plus the walk); with a walk also the per-sample key
  axes and the walk's segments
- `matrix-game/actions.json`: per-frame mouse (and key) values grouped by Matrix-Game 2.0 step,
  with the head's turn and tilt rates and the camera angle the mapping expects
- `capture.json`: summary

The walk moves 1–3 s, stops 0.5–2 s, and moves again in one of 8 directions relative to where
the head faces (the first four moves are forward, back, left and right in a seeded order), at
1.4 m/s with 0.3 s ramps: on the movement trace, 9 moves, 20.5 s moving, 24.8 m walked, ending
9.4 m from the start.

## 3. Matrix-Game 2.0's mouse mapping

Matrix-Game 2.0's mouse input is a turn rate without units. A calibration run measured what each
value does on the bundled demo scene (2026-10-27, a fresh session per direction; the calibration
script is in git history before 2026-12-07):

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

Pitch is taken relative to the window start. The caps are set with `--max-mouse` and
`--max-pitch-up`; `--both-axes` lifts the one-axis rule (which breaks the picture). Other options
(`--both-axes-down`, `--hold`, `--max-dilation`, `--move head`, the neck model) were tried while
the mapping was developed and are off by default.

What the model accepts (from the mapping experiments of November 2026):

- **The cap decides.** The head turns much faster than 16 °/s, and faster input breaks the
  picture, so the generated camera lags fast turns: on the default trace it reaches about 43°
  of the head's 98° left turn. Closed-loop steering, per-frame commands and the other variants
  tried all stayed at 18–20.5° yaw error against the head in real time.
- **Long left turns.** Turning right at 0.1 for 6 s (about 100°) held up; turning back left at
  −0.1 broke the picture from the second step. On the default trace, left turns of about
  45–50° at 0.1 break it some of the time.
- **Turning and tilting together.** Tilting down while turning held up at every value tried;
  tilting up while turning broke the picture at 0.03–0.05.
- **Keys are on/off.** The model behaves as if it thresholds each key's average over its
  12-frame window at about one half (W = 0.5 moves only after 2 s, W = 0.25 never). **A does not
  move**, also on the street image `0003.png`, where D does. Speed can't be set below about half
  of W = 1.

## Prior work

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
