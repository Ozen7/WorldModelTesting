"""Calibrate Matrix-Game 2.0's camera input in degrees per second.

Matrix-Game's mouse input is a unitless turn rate ([pitch, yaw], + = up/right; the bundled
presets use 0.1). This script measures what each value does to the generated camera:

  plan  writes two action scripts that hold the camera turning (yaw) or tilting (pitch) at a
        range of values in both directions, each for two steps, with no movement keys
  fit   measures the two generated videos by phase correlation, estimates the camera's focal
        length from how the image motion grows toward the frame edges, and writes
        calibration.json: per axis, a table of value -> degrees per second (the response is
        not symmetric: left turns run faster than right ones, and tiny values do almost nothing)
  check measures the camera angle a head-driven run actually reached, frame by frame, against
        the head and the prediction in its actions.json (from headset_to_actions.py)

Run from docker/ (see docs/motion-input.md):
    docker compose run --rm -T worldmirror python - plan < phone/calibrate_matrix_game.py
    for a in yaw-right yaw-left pitch; do
      docker compose run --rm -T matrix-game-2 python - --actions /phone/calibration/$a/actions.json \
        --offload-encoders --out /phone/calibration/$a < matrix-game-2/benchmark.py
    done
    docker compose run --rm -T worldmirror python - fit < phone/calibrate_matrix_game.py
    docker compose run --rm -T worldmirror python - check --run /phone/alyx-p43-0500/matrix-game \
        < phone/calibrate_matrix_game.py
"""
import argparse
import glob
import json
import math
import os
import subprocess

import numpy as np

FPS = 12                 # Matrix-Game 2.0 writes its videos at 12 frames/s
W, H = 640, 352
LATENT = 4               # frames per latent; the first latent of a step still blends the previous command
# A session holds at most 20 steps (--max-frames 60). Black regions appear at the leading edge
# from 0.3 on (and sooner after long turns, so each turn direction gets a fresh session); once
# black, the picture never recovers, so the sweeps stop at 0.2 and black steps are not fitted.
SWEEPS = {"yaw-right": [0.02, 0.05, 0.1, 0.2], "yaw-left": [-0.02, -0.05, -0.1, -0.2]}
PITCH_SWEEP = [0.02, 0.05, 0.1, 0.2]   # each tilted down for two steps, then back up for two
BLACK = 0.02                           # a step with more than 2% near-black pixels is broken

p = argparse.ArgumentParser()
p.add_argument("cmd", choices=["plan", "fit", "check"])
p.add_argument("--dir", default="/phone/calibration")
p.add_argument("--max-linear", type=float, default=0.2,
               help="largest |value| used for the degrees-per-unit fit (the picture breaks up from 0.3)")
p.add_argument("--run", help="check: a head-driven run folder holding actions.json and <image>.png.mp4")
p.add_argument("--wm", help="check: camera_wm.json from measure_camera.py, used instead of the image-shift measurement")
args = p.parse_args()


def step(label, pitch, yaw):
    return {"label": label, "mouse": [pitch, yaw], "keyboard": [0, 0, 0, 0]}


def plan():
    plans = {name: [step("still", 0, 0)] + [step(f"yaw{v:+g}", 0, v) for v in sweep for _ in range(2)]
             for name, sweep in SWEEPS.items()}
    plans["pitch"] = [step("still", 0, 0)]
    for v in PITCH_SWEEP:
        plans["pitch"] += [step(f"pitch{-v:+g}", -v, 0)] * 2 + [step(f"pitch{v:+g}", v, 0)] * 2
    for name, steps in plans.items():
        os.makedirs(f"{args.dir}/{name}", exist_ok=True)
        with open(f"{args.dir}/{name}/actions.json", "w") as f:
            json.dump({"purpose": f"Matrix-Game {name} calibration sweep", "steps": steps}, f, indent=2)
        print(f"wrote {args.dir}/{name}/actions.json ({len(steps)} steps)")


def frames(video, fmt="gray"):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", video, "-vf", f"scale={W}:{H}", "-f", "rawvideo",
                          "-pix_fmt", fmt, "-"], check=True, capture_output=True).stdout
    c = 3 if fmt == "rgb24" else 1
    return np.frombuffer(raw, np.uint8).reshape(-1, H, W, c).squeeze(-1 if c == 1 else None).astype(np.float32)


def shift(a, b):
    """Content shift (dx, dy) in pixels from image a to image b, and the correlation peak."""
    h, w = a.shape
    win = np.outer(np.hanning(h), np.hanning(w))
    fa, fb = np.fft.fft2((a - a.mean()) * win), np.fft.fft2((b - b.mean()) * win)
    r = fb * np.conj(fa)
    r = np.fft.ifft2(r / (np.abs(r) + 1e-9)).real
    y, x = np.unravel_index(np.argmax(r), r.shape)

    def sub(c, n, get):  # parabolic sub-pixel peak
        l, m, rr = get((c - 1) % n), get(c), get((c + 1) % n)
        d = l - 2 * m + rr
        return c + (0.5 * (l - rr) / d if d else 0)

    xs, ys = sub(x, w, lambda i: r[y, i]), sub(y, h, lambda i: r[i, x])
    return (xs - w if xs > w / 2 else xs), (ys - h if ys > h / 2 else ys), r.max()


def strip_flow(f, axis):
    """Per-strip median image motion along one axis. axis 0: 5 vertical strips (horizontal motion,
    + = camera turned right); axis 1: 4 horizontal strips (vertical motion, + = camera looked up)."""
    if axis == 0:
        edges = np.linspace(0, W, 6).astype(int)
        cuts = [(slice(None), slice(a, b)) for a, b in zip(edges, edges[1:])]
        pos = (edges[:-1] + edges[1:]) / 2 - W / 2
    else:
        edges = np.linspace(0, H, 5).astype(int)
        cuts = [(slice(a, b), slice(None)) for a, b in zip(edges, edges[1:])]
        pos = (edges[:-1] + edges[1:]) / 2 - H / 2
    out = []
    for c in cuts:
        d = [shift(f[i - 1][c], f[i][c]) for i in range(1, len(f))]
        out.append(np.median([-v[0] if axis == 0 else v[1] for v in d]))
    return pos, np.array(out)


def fit_quadratic(pos, flow):
    """Rotation by d radians moves the image by f*d*(1 + x^2/f^2) at offset x from the centre.
    Fit flow = a + b*x^2 and return (a = centre motion in px/frame, focal length f = sqrt(a/b))."""
    A = np.stack([np.ones_like(pos), pos ** 2], 1)
    a, b = np.linalg.lstsq(A, flow, rcond=None)[0]
    return a, (math.sqrt(a / b) if a * b > 0 else float("nan"))


def measure(name, axis):
    d = f"{args.dir}/{name}"
    video = f"{d}/0000.png.mp4"
    steps = json.load(open(sorted(glob.glob(f"{d}/*_20*.json"))[-1]))["per_step"]
    plan_steps = json.load(open(f"{d}/actions.json"))["steps"]
    f = frames(video)
    rows, i = [], 0
    for s, a in zip(steps, plan_steps):
        n = s["frames"]
        seg = f[i + LATENT: i + n]       # skip the first latent of the step
        i += n
        pos, flow = strip_flow(seg, axis)
        centre, focal = fit_quadratic(pos, flow)
        rows.append({"step": s["step"], "label": a["label"], "value": a["mouse"][1 - axis],
                     "centre_px_per_frame": round(float(centre), 2), "strip_px_per_frame": np.round(flow, 2).tolist(),
                     "focal_px": round(focal, 1) if focal == focal else None,
                     "mean_luma": round(float(seg.mean()), 1), "luma_std": round(float(seg.std()), 1),
                     "black": round(float((seg < 10).mean()), 3)})
    return rows, f


def contact_sheet(name, steps_frames, out):
    """Last frame of every step, four per row at half size, for checking breakage by eye."""
    rgb = frames(f"{args.dir}/{name}/0000.png.mp4", "rgb24")
    idx = np.cumsum(steps_frames) - 1
    tiles = [rgb[k, ::2, ::2] for k in idx]
    while len(tiles) % 4:
        tiles.append(np.zeros_like(tiles[0]))
    grid = np.concatenate([np.concatenate(tiles[r:r + 4], 1) for r in range(0, len(tiles), 4)], 0).astype(np.uint8)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s",
                    f"{grid.shape[1]}x{grid.shape[0]}", "-i", "-", out], input=grid.tobytes(), check=True)


def fit():
    result = {"fps": FPS, "frame_size": [W, H]}
    focals = {}
    tables = {"yaw": [], "pitch": []}
    for name, axis in (("yaw-right", 0), ("yaw-left", 0), ("pitch", 1)):
        rows, _ = measure(name, axis)
        tables[name.split("-")[0]] += rows
        steps = json.load(open(sorted(glob.glob(f"{args.dir}/{name}/*_20*.json"))[-1]))["per_step"]
        contact_sheet(name, [s["frames"] for s in steps], f"{args.dir}/{name}/contact_sheet.png")
        print(f"\n{name}: value -> centre motion (px/frame), focal estimate, mean luma, black fraction")
        for r in rows:
            print(f"  step {r['step']:2d} {r['label']:>10s}  {r['centre_px_per_frame']:+7.2f}  f={r['focal_px']}  "
                  f"luma {r['mean_luma']:.0f}±{r['luma_std']:.0f}  black {r['black']:.3f}  strips {r['strip_px_per_frame']}")
    for name in tables:
        tables[name] = [r for r in tables[name] if r["black"] <= BLACK]
        big = [r["focal_px"] for r in tables[name] if abs(r["value"]) >= 0.1 and r["focal_px"]]
        focals[name] = float(np.median(big)) if big else float("nan")
    focal = focals["yaw"]           # the yaw estimate uses 640 px of width; pitch only 352 px of height
    result["focal_px"] = round(focal, 1)
    result["focal_px_from_pitch"] = round(focals["pitch"], 1)
    result["horizontal_fov_deg"] = round(math.degrees(2 * math.atan(W / 2 / focal)), 1)
    for name in ("yaw", "pitch"):
        # Each value is held for steps (2, 3), (4, 5), ...; use the second step of each pair,
        # since the first still blends the previous command.
        pts = sorted((r["value"], math.degrees(math.atan(r["centre_px_per_frame"] / focal)) * FPS)
                     for r in tables[name] if r["step"] > 1 and r["step"] % 2 == 1 and abs(r["value"]) <= args.max_linear)
        v, w = np.array(pts).T
        gain = float((v * w).sum() / (v * v).sum())   # least squares through the origin
        result[f"{name}_deg_s_per_unit"] = round(gain, 1)
        # value -> deg/s table through (0, 0), forced monotonic so it can be inverted
        table = sorted(pts + [(0.0, 0.0)])
        rates = np.maximum.accumulate([b for _, b in table])
        result[f"{name}_table"] = [[float(a), round(float(b), 2)] for (a, _), b in zip(table, rates)]
        print(f"\n{name}: value -> deg/s " + ", ".join(f"{a:+g}->{b:+.1f}" for a, b in result[f"{name}_table"])
              + f"  (linear fit {gain:.1f} deg/s per unit)")
    result["tables"] = tables
    print(f"\nfocal length {focal:.0f} px from yaw ({focals['pitch']:.0f} px from pitch), "
          f"horizontal field of view {result['horizontal_fov_deg']} deg")
    with open(f"{args.dir}/calibration.json", "w") as f:
        json.dump(result, f, indent=2)
    print(f"wrote {args.dir}/calibration.json and contact sheets")


def run_video(d):
    """The full-session video benchmark.py writes, named after the start image (e.g. 0000.png.mp4)."""
    vids = sorted(glob.glob(f"{d}/*.png.mp4"))
    assert len(vids) == 1, f"expected one <image>.png.mp4 in {d}, found {vids}"
    return vids[0]


def check():
    focal = json.load(open(f"{args.dir}/calibration.json"))["focal_px"]
    steps = json.load(open(f"{args.run}/actions.json"))["steps"]
    head = np.concatenate([s["head_deg"] for s in steps])               # [pitch, yaw] per frame
    pred = np.concatenate([s["predicted_camera_deg"] for s in steps])
    video = run_video(args.run)
    f = frames(video)
    assert len(f) == len(head), f"{len(f)} frames in the video, {len(head)} in actions.json"
    if args.wm:
        # WorldMirror's per-frame camera (measure_camera.py) in place of the image-shift estimate
        wm = json.load(open(args.wm))
        meas = np.stack([wm["pitch_deg"], wm["yaw_deg"]], 1)
        assert len(meas) == len(f), f"{len(meas)} frames in {args.wm}, {len(f)} in the video"
    else:
        # Motion at offset x from the centre is (1 + x^2/f^2) times the centre's, so measure
        # strips as in fit, scale each back to the centre and take the median.
        centre = []
        for i in range(1, len(f)):
            pair = f[i - 1: i + 1]
            c = []
            for axis in (1, 0):                                                 # pitch, then yaw
                pos, flow = strip_flow(pair, axis)
                c.append(float(np.median(flow / (1 + pos ** 2 / focal ** 2))))
            centre.append(c)
        # a turn by a moves the image centre by focal * tan(a)
        inc = np.degrees(np.arctan(np.array(centre) / focal))                  # [pitch up, yaw right]
        meas = np.concatenate([np.zeros((1, 2)), np.cumsum(inc, 0)])
    print("frame  time   yaw: head  predicted  measured    pitch: head  predicted  measured")
    for n in [s["frames"][1] for s in steps]:
        print(f"{n:5d} {n / FPS:5.2f}s   {head[n, 1]:+9.1f} {pred[n, 1]:+10.1f} {meas[n, 1]:+9.1f}"
              f"   {head[n, 0]:+12.1f} {pred[n, 0]:+10.1f} {meas[n, 0]:+9.1f}")
    rms = lambda a, b: np.sqrt(((a - b) ** 2).mean(0))  # noqa: E731
    display = {}
    if "head_time_s" in steps[0]:
        # Generated frame n shows head time tau[n]. Replayed in real time, display frame i (time
        # i/12) shows the newest generated frame with tau <= i/12; compare it with the head then.
        tau = np.concatenate([s["head_time_s"] for s in steps])
        shown = np.searchsorted(tau, np.arange(int(round(tau[-1] * FPS)) + 1) / FPS + 1e-6, side="right") - 1
        head_now = np.stack([np.interp(np.arange(len(shown)) / FPS, tau, head[:, k]) for k in (0, 1)], 1)
        display = {"generated_frames": len(tau), "display_frames": len(shown),
                   "dilation": round(len(tau) / len(shown), 2),
                   "rms_displayed_vs_head_now_deg": dict(zip(("pitch", "yaw"), rms(meas[shown], head_now).round(1).tolist())),
                   "displayed_frame_index": shown.tolist()}
        rgb = frames(video, "rgb24")[shown].astype(np.uint8)
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                        "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
                        f"{args.run}/display.mp4"], input=rgb.tobytes(), check=True)
    summary = {"frames": len(f), "focal_px": focal, "measured_by": "WorldMirror" if args.wm else "phase correlation",
               **{k: v for k, v in display.items() if k != "displayed_frame_index"},
               "rms_measured_vs_head_deg": dict(zip(("pitch", "yaw"), rms(meas, head).round(1).tolist())),
               "rms_measured_vs_predicted_deg": dict(zip(("pitch", "yaw"), rms(meas, pred).round(1).tolist())),
               "measured_range_deg": {"pitch": [round(float(meas[:, 0].min()), 1), round(float(meas[:, 0].max()), 1)],
                                      "yaw": [round(float(meas[:, 1].min()), 1), round(float(meas[:, 1].max()), 1)]},
               "head_range_deg": {"pitch": [round(float(head[:, 0].min()), 1), round(float(head[:, 0].max()), 1)],
                                  "yaw": [round(float(head[:, 1].min()), 1), round(float(head[:, 1].max()), 1)]},
               "per_frame_deg": {"head": head.round(2).tolist(), "predicted": pred.round(2).tolist(),
                                 "measured": meas.round(2).tolist()},
               **({"displayed_frame_index": display["displayed_frame_index"]} if display else {})}
    name = "tracking_wm.json" if args.wm else "tracking.json"
    with open(f"{args.run}/{name}", "w") as fh:
        json.dump(summary, fh)
    print({k: v for k, v in summary.items() if k not in ("per_frame_deg", "displayed_frame_index")})


{"plan": plan, "fit": fit, "check": check}[args.cmd]()
