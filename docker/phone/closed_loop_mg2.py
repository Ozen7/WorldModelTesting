"""Drive Matrix-Game 2.0 from a head trace in closed loop: measure, then correct.

headset_to_actions.py plans every mouse value ahead of time from calibrated rate tables
(open loop): it tracks its own prediction of the camera, so a scene where the model turns
faster or slower than on the calibration scene drifts away from the head, and nothing
notices. This script runs the same session one step at a time. After each step it measures
the camera's actual turn and tilt in the frames just decoded (phase correlation, as in
calibrate_matrix_game.py), then plans the next step's 12 per-frame values from that measured
angle toward the head, with the same caps and axis rules. Feedback comes once per step
(~1 s of video), which is when the pipeline asks for a new action anyway.

Input: an actions.json from headset_to_actions.py (it supplies the head angle and head time
of every frame and the mapping settings). Step 1 uses its plan unchanged; nothing has been
measured yet. Writes to --out: the session video (<image>.mp4), actions.json with the values
actually sent (so calibrate_matrix_game.py check and measure_camera.py work on it), and
closed_loop.json with timing and the per-frame measured angle.

  apptainer/run.sh matrix-game-2 python - --plan /phone/alyx-p43-0500/matrix-game/actions.json \
    --out /phone/alyx-p43-0500/matrix-game-closed < docker/phone/closed_loop_mg2.py
"""
import argparse
import builtins
import json
import os
import statistics
import sys
import time

import numpy as np
import torch

sys.path.insert(0, "/app")
import inference_streaming  # noqa: E402
import pipeline.causal_inference as ci  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--plan", required=True, help="actions.json from headset_to_actions.py")
p.add_argument("--out", required=True)
p.add_argument("--image", default="demo_images/universal/0000.png")
p.add_argument("--focal", type=float, default=343.0, help="focal length in px at 640x352 (calibration.json)")
p.add_argument("--max-frames", type=int, default=0, help="--max_num_output_frames (default: 60, as benchmark.py, or more if the plan needs it)")
p.add_argument("--offload-encoders", action="store_true")
p.add_argument("--weights", default="/weights/Matrix-Game-2.0")
args = p.parse_args()

plan = json.load(open(args.plan))
cfg, psteps = plan["mapping"], plan["steps"]
target = np.concatenate([s["head_deg"] for s in psteps])               # [pitch, yaw] per frame
tau = np.concatenate([s.get("head_time_s", np.arange(s["frames"][0], s["frames"][1] + 1) / 12) for s in psteps])
n_frames = len(target)
# keys are taken from the plan unchanged (per step or per frame)
keys_plan = np.concatenate([np.array(s["keyboard"], float) if np.ndim(s["keyboard"]) == 2 else
                            np.tile(np.array(s["keyboard"], float), (s["frames"][1] - s["frames"][0] + 1, 1))
                            for s in psteps])
tables = [np.array(cfg["value_to_deg_s"][k]).T for k in ("pitch", "yaw")]
to_mouse = lambda rate, k: float(np.interp(rate, tables[k][1], tables[k][0]))   # noqa: E731
to_rate = lambda value, k: float(np.interp(value, tables[k][0], tables[k][1]))  # noqa: E731
lo = np.array([-cfg["max_mouse"], -cfg["max_mouse"]])
hi = np.array([cfg["max_pitch_up"], cfg["max_mouse"]])
hold, both_axes, FPS = cfg["hold_frames"], cfg["both_axes"], cfg["fps"]
both_axes_down = cfg.get("both_axes_down", False)
H, W = 352, 640


def plan_frames(a, b, cam0):
    """Per-frame mouse for frames a..b-1, tracking the head from camera angle cam0 (as in
    headset_to_actions.py, but from a measured start)."""
    mouse, pred, cam = [], [], np.array(cam0, float)
    for c in range(a, b, hold):
        d = min(c + hold, b)
        behind = target[d - 1] - cam
        v = np.clip([to_mouse(behind[k] * FPS / (d - c), k) for k in (0, 1)], lo, hi)
        v[np.abs(behind) < 0.05] = 0.0
        if not both_axes and (v != 0).all() and not (both_axes_down and v[0] < 0):
            v[np.argmin(np.abs(behind))] = 0.0
        for _ in range(c, d):
            mouse.append(v.copy())
            cam = cam + np.array([to_rate(v[k], k) for k in (0, 1)]) / FPS
            pred.append(cam.copy())
    return np.array(mouse), np.array(pred)


# --- camera measurement (calibrate_matrix_game.py, check) ---------------------------------
def shift(a, b):
    h, w = a.shape
    win = np.outer(np.hanning(h), np.hanning(w))
    fa, fb = np.fft.fft2((a - a.mean()) * win), np.fft.fft2((b - b.mean()) * win)
    r = fb * np.conj(fa)
    r = np.fft.ifft2(r / (np.abs(r) + 1e-9)).real
    y, x = np.unravel_index(np.argmax(r), r.shape)

    def sub(c, n, get):
        l, m, rr = get((c - 1) % n), get(c), get((c + 1) % n)
        dd = l - 2 * m + rr
        return c + (0.5 * (l - rr) / dd if dd else 0)

    xs, ys = sub(x, w, lambda i: r[y, i]), sub(y, h, lambda i: r[i, x])
    return (xs - w if xs > w / 2 else xs), (ys - h if ys > h / 2 else ys)


def increment(f0, f1):
    """[pitch up, yaw right] in degrees from frame f0 to f1 (grayscale float arrays)."""
    out = []
    for axis in (1, 0):
        if axis == 0:
            edges = np.linspace(0, W, 6).astype(int)
            cuts = [(slice(None), slice(a, b)) for a, b in zip(edges, edges[1:])]
            pos = (edges[:-1] + edges[1:]) / 2 - W / 2
        else:
            edges = np.linspace(0, H, 5).astype(int)
            cuts = [(slice(a, b), slice(None)) for a, b in zip(edges, edges[1:])]
            pos = (edges[:-1] + edges[1:]) / 2 - H / 2
        flow = np.array([(-shift(f0[c], f1[c])[0]) if axis == 0 else shift(f0[c], f1[c])[1] for c in cuts])
        out.append(float(np.median(flow / (1 + pos ** 2 / args.focal ** 2))))
    return np.degrees(np.arctan(np.array(out) / args.focal))


# --- session harness (as in docker/matrix-game-2/benchmark.py) ----------------------------
rec = {"sent": [], "pred": [], "meas": [np.zeros(2)], "last": None, "steps": []}
n_steps = 1 + (n_frames - 9) // 12


def now():
    torch.cuda.synchronize()
    return time.perf_counter()


class Capture(torch.nn.Module):
    """Wraps the VAE decoder: times it and measures the camera in every decoded frame."""

    def __init__(self, inner):
        super().__init__()
        self.inner = inner

    def forward(self, *a, **k):
        out = self.inner(*a, **k)
        s = rec["steps"][-1]
        s["done"] = now()
        t = time.perf_counter()
        v = out[0][0].float()                                              # T, C, H, W in [-1, 1]
        gray = ((0.299 * v[:, 0] + 0.587 * v[:, 1] + 0.114 * v[:, 2] + 1) * 127.5).clamp(0, 255).cpu().numpy()
        for f in gray:
            if rec["last"] is not None:
                rec["meas"].append(rec["meas"][-1] + increment(rec["last"], f))
            rec["last"] = f
        s["decoded"] = len(gray)
        s["measure_s"] = time.perf_counter() - t
        return out

    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.inner, name)


def next_action(mode="universal"):
    i = len(rec["steps"])
    t = time.perf_counter()
    if i == 0:
        a, b = 0, 9
        mouse = np.array(psteps[0]["mouse"], float)
        pred = np.array(psteps[0]["predicted_camera_deg"], float)
        if args.offload_encoders:
            game.vae.to("cpu", game.weight_dtype)
            torch.cuda.empty_cache()
    else:
        a = 9 + 12 * (i - 1)
        b = a + 12
        assert len(rec["meas"]) == a, f"measured {len(rec['meas'])} frames, step starts at {a}"
        mouse, pred = plan_frames(a, b, rec["meas"][-1])
    rec["sent"].append(mouse)
    rec["pred"].append(pred)
    rec["steps"].append({"step": i + 1, "frames": [a, b - 1], "plan_s": time.perf_counter() - t, "start": now()})
    return {"mouse": torch.tensor(mouse, dtype=torch.float32).cuda(),
            "keyboard": torch.tensor(keys_plan[a:b], dtype=torch.float32).cuda()}


real_cond_current = ci.cond_current


def per_frame_cond_current(conditional_dict, current_start_frame, num_frame_per_block, replace=None, mode="universal"):
    """As in benchmark.py: one [pitch, yaw] and one [W, S, A, D] per frame."""
    if not isinstance(replace, dict):
        return real_cond_current(conditional_dict, current_start_frame, num_frame_per_block, replace, mode)
    first = {k: v[0] for k, v in replace.items()}
    out = real_cond_current(conditional_dict, current_start_frame, num_frame_per_block, first, mode)
    final = 1 + 4 * (current_start_frame + num_frame_per_block - 1)
    for k in ("mouse", "keyboard"):
        v = replace[k]
        conditional_dict[f"{k}_cond"][:, final - len(v): final] = v[None].to(conditional_dict[f"{k}_cond"].dtype)
    return out


def scripted_input(prompt=""):
    if "image path" in prompt:
        return args.image
    if "Continue" in prompt:
        return "n" if len(rec["steps"]) >= n_steps else ""
    return "n"


real_process_video = ci.process_video


def final_videos_only(*a, **k):
    """Skip upstream's per-step preview re-encode (it rewrites the whole session every step)."""
    if len(rec["steps"]) >= n_steps:
        real_process_video(*a, **k)


ci.get_current_action = next_action
ci.cond_current = per_frame_cond_current
ci.process_video = final_videos_only
builtins.input = scripted_input

os.makedirs(args.out, exist_ok=True)
run_args = argparse.Namespace(
    config_path="configs/inference_yaml/inference_universal.yaml",
    checkpoint_path=f"{args.weights}/base_distilled_model/base_distill.safetensors",
    pretrained_model_path=args.weights, output_folder=args.out,
    max_num_output_frames=args.max_frames or max(60, 3 * n_steps), seed=0)
t0 = time.perf_counter()
game = inference_streaming.InteractiveGameInference(run_args)
load_s = time.perf_counter() - t0
game.pipeline.vae_decoder = Capture(game.pipeline.vae_decoder)
mode = game.config.pop("mode")
game.generate_videos(mode)

meas = np.array(rec["meas"])
sent, pred = np.concatenate(rec["sent"]), np.concatenate(rec["pred"])
n = len(meas)
rms = lambda x, y: np.sqrt(((x - y) ** 2).mean(0)).round(1).tolist()  # noqa: E731
lat = [s["done"] - s["start"] for s in rec["steps"]]
steps_out = []
for s, m, pr in zip(rec["steps"], rec["sent"], rec["pred"]):
    a, b = s["frames"]
    steps_out.append({"step": s["step"], "frames": [a, b], "label": psteps[s["step"] - 1]["label"],
                      "mouse": np.round(m, 4).tolist(), "keyboard": [0, 0, 0, 0],
                      "head_time_s": np.round(tau[a:b + 1], 4).tolist(), "head_deg": np.round(target[a:b + 1], 2).tolist(),
                      "predicted_camera_deg": np.round(pr, 2).tolist()})
json.dump({"capture": plan.get("capture"), "mapping": dict(cfg, method="closed loop: per step, plan from the measured camera"),
           "steps": steps_out}, open(f"{args.out}/actions.json", "w"), indent=2)
summary = {"plan": args.plan, "image": args.image, "gpu": torch.cuda.get_device_name(0), "frames": n,
           "load_s": round(load_s, 2), "steps": len(lat),
           "steady_latency_s_median": round(statistics.median(lat[2:] or lat), 3),
           "measure_s_median": round(statistics.median(s["measure_s"] for s in rec["steps"]), 3),
           "plan_s_median": round(statistics.median(s["plan_s"] for s in rec["steps"]), 4),
           "rms_measured_vs_head_deg": dict(zip(("pitch", "yaw"), rms(meas, target[:n]))),
           "measured_range_deg": {"pitch": [round(float(meas[:, 0].min()), 1), round(float(meas[:, 0].max()), 1)],
                                  "yaw": [round(float(meas[:, 1].min()), 1), round(float(meas[:, 1].max()), 1)]},
           "per_frame_measured_deg": meas.round(2).tolist()}
json.dump(summary, open(f"{args.out}/closed_loop.json", "w"))
print(json.dumps({k: v for k, v in summary.items() if not k.startswith("per_frame")}, indent=2))
