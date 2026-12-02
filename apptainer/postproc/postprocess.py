"""Upscaling and interpolation of a run's frames as they arrive, timed per frame (docs/plan.md).

The local device (the RTX 5080) receives the world model's frames when they leave the server and
upscales and/or interpolates them before they go on screen. Server -> local is replayed: the run's
saved frames (lossless.mkv) are handed to the post-processing at the times the run recorded them
ready (the model's own rate and chunk bursts are kept; the transfer is added later as its own term).
--source fifo:<path> instead reads frames from a model running live on the same GPU (same-GPU case).

Variants:
  up2x            Real-ESRGAN x2plus on every frame, shown at the model's own frame rate
  interp60/90     RIFE 4.25 to a 60/90 fps display grid in head time: output k shows head time
                  g_k = h_0 + k/F, interpolated from the two received frames around it (timestep
                  (g - h_i)/(h_{i+1} - h_i); a frame exactly on the grid is shown as it is). An
                  output can only be made once the frame after it has arrived.
  up2x+interp60/90  upscale each frame, then interpolate at the upscaled size (the order of
                  DLSS-style pipelines: upscaling, then frame generation)

Both tools at their released defaults (user, 2026-11-29): Real-ESRGAN as inference_realesrgan.py
runs x2plus (half precision, no tiling, pre_pad 0, reflect padding to an even size; the output
scale is the model's own 2x, so no extra resize), RIFE as Practical-RIFE's inference_video.py runs
4.25 (full precision, scale 1.0, padding to a multiple of 128, arbitrary timesteps, and its scene-cut
rule: when SSIM of the two frames at 32x32 is below 0.2 the in-between frames repeat the first).
Not applied: inference_video.py's skipping of near-duplicate frames (SSIM > 0.996), which drops
input frames from a video file and has no place in a live stream.

Per output frame: ready (computed, synchronized), shown under the common display rule
(shown = max(ready, previous shown + 1/F), F = the output rate) and latency = shown - the head time
the frame shows; effective fps = (N - 1) / (last shown - first shown). The frame on screen every
0.1 s is kept (display10hz/) for stability/warp_error.py. Results: <out>/result.json.

    apptainer/run.sh postproc python - --run /phone/runs/<config>/<run>/<model> --variant up2x+interp60 \
        --out /pp/<config>/<run>/<model>/up2x+interp60 < apptainer/postproc/postprocess.py
"""
import argparse
import json
import math
import os
import queue
import struct
import subprocess
import sys
import threading
import time

import numpy as np
import torch
import torch.nn.functional as F

p = argparse.ArgumentParser()
p.add_argument("--run", help="replay: the run folder (lossless.mkv/json, comparable.json)")
p.add_argument("--size", help="fifo: frame size WxH (to warm up before the model starts)")
p.add_argument("--variant", required=True, choices=["up2x", "interp60", "interp90", "up2x+interp60", "up2x+interp90"])
p.add_argument("--out", required=True)
p.add_argument("--source", default="replay", help="replay (default) or fifo:<path> (frames from a live model)")
p.add_argument("--lead", type=float, default=1.0, help="replay: seconds between the start and head time 0")
p.add_argument("--weights", default="/weights/postproc")
p.add_argument("--every-frame", action="store_true",
               help="untimed regeneration (replay only): write every output frame to --out (lossless.mkv/json for "
                    "the per-frame stability, view.mp4 to watch) and no timing. The output frames depend only on "
                    "the input frames, their head times and their order, so they are the timed run's frames")
p.add_argument("--check", help="--every-frame: the timed run's display10hz folder; each saved frame is compared "
                               "with the regenerated frame of the same output index (regen.json)")
p.add_argument("--model", help="--every-frame on a run folder without comparable.json (the WorldMirror same-GPU "
                               "run): the model; its lossless.json gives the head and ready times")
p.add_argument("--like", help="--every-frame: the timed run's result.json; only the input frames it received are "
                              "used (a live model hands over only the trace's frames: from its first head time, "
                              "as many as it received)")
args = p.parse_args()
EVERY = args.every_frame
if EVERY and args.source != "replay":
    sys.exit("--every-frame regenerates from a run folder (--source replay)")
os.makedirs(args.out, exist_ok=True)
torch.set_grad_enabled(False)
dev = torch.device("cuda")
UP = args.variant.startswith("up2x")
FPS_OUT = float(args.variant[-2:]) if "interp" in args.variant else None

# ---------------------------------------------------------------- the run's frames and their times
LIVE = args.source.startswith("fifo:")
live_frames = {}
if LIVE:
    # Same-GPU case: the model runs live next to this process and writes its frames to a FIFO
    # (header: one JSON line with t0 = its head clock origin on the shared monotonic clock, the
    # model, its native fps and frame size; then per frame "<idd" index, head time, ready time on
    # the head clock, and W*H*3 RGB bytes).
    W, H = map(int, args.size.lower().split("x"))
    comp = {"run": "live", "config": "same GPU"}
    head, ready = [], []
    model = mode = native_fps = None
elif args.run is None:
    sys.exit("--run is needed for a replay")
elif EVERY and args.model and not os.path.exists(os.path.join(args.run, "comparable.json")):
    comp = {"model": args.model, "mode": "pregenerated", "run": os.path.basename(args.run.rstrip("/")),
            "config": "same GPU"}
else:
    comp = json.load(open(os.path.join(args.run, "comparable.json")))
if not LIVE:
    model, mode = comp["model"], comp["mode"]
if LIVE:
    pass
elif mode == "streaming":
    native_fps = comp["native_fps"]
    head = [f["head_t"] for f in comp["per_frame"]]
    ready = [f["ready"] for f in comp["per_frame"]]
    video = os.path.join(args.run, "lossless.mkv")
else:
    native_fps = 30.0                                         # one view per trace sample
    sub = "gpu_views" if model == "panoworld" else ""
    lj = json.load(open(os.path.join(args.run, sub, "lossless.json")))
    head = [f["t"] for f in lj["frames"]]
    ready = [f.get("ready_s", f["t"]) for f in lj["frames"]]
    video = os.path.join(args.run, sub, "lossless.mkv")
    if FPS_OUT:
        sys.exit("interpolation is only run for the streaming models (user, 2026-11-29)")
fps_out = FPS_OUT or native_fps
inputs = list(range(len(head)))                               # replayed in ready order
if args.like:
    lk = json.load(open(args.like))
    inputs = [i for i in sorted(inputs, key=lambda j: ready[j])
              if head[i] >= lk["per_frame"][0]["head_t"] - 1e-4][:lk["input"]["frames"]]


def probe(v):
    o = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height",
                        "-of", "csv=p=0", v], capture_output=True, text=True, check=True).stdout
    return tuple(map(int, o.strip().split(",")[:2]))


if not LIVE:
    W, H = probe(video)
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", video, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                         capture_output=True, check=True).stdout
    frames = torch.from_numpy(np.frombuffer(raw, np.uint8).reshape(-1, H, W, 3).copy()).pin_memory()
    del raw
    assert len(frames) >= len(head), (len(frames), len(head))

# ---------------------------------------------------------------- the two tools
sys.path.insert(0, os.path.join(args.weights, "rife-4.25"))
upsampler = rife = ssim_matlab = None
if UP:
    from spandrel import ModelLoader
    upsampler = ModelLoader().load_from_file(os.path.join(args.weights, "realesrgan", "RealESRGAN_x2plus.pth"))
    assert upsampler.scale == 2, upsampler.scale
    upsampler = upsampler.model.to(dev).eval().half()


def upscale(x):
    """x: 1x3xHxW float in [0, 1] -> 1x3x2Hx2W float (Real-ESRGAN x2plus, RealESRGANer's padding)."""
    h, w = x.shape[2:]
    ph, pw = h % 2, w % 2
    if ph or pw:
        x = F.pad(x, (0, pw, 0, ph), mode="reflect")
    y = upsampler(x.half()).float().clamp_(0, 1)
    return y[:, :, :2 * h, :2 * w]


if FPS_OUT:
    from train_log.IFNet_HDv3 import IFNet
    from model.pytorch_msssim import ssim_matlab
    rife = IFNet()
    sd = torch.load(os.path.join(args.weights, "rife-4.25", "train_log", "flownet.pkl"), map_location="cpu",
                    weights_only=True)
    if any(k.startswith("module.") for k in sd):              # load_model(path, -1) in inference_video.py
        sd = {k.replace("module.", ""): v for k, v in sd.items() if "module." in k}
    missing, unexpected = rife.load_state_dict(sd, False)
    rife = rife.to(dev).eval()
    RIFE_KEYS = {"missing": len(missing), "unexpected": len(unexpected)}
SCALE_LIST = [16, 8, 4, 2, 1]                                  # RIFE_HDv3.inference at scale 1.0


def rife_pad(x):
    h, w = x.shape[2:]
    return F.pad(x, (0, (128 - w % 128) % 128, 0, (128 - h % 128) % 128))


def interpolate(a_pad, b_pad, tau, h, w):
    _, _, merged = rife(torch.cat((a_pad, b_pad), 1), tau, SCALE_LIST)
    return merged[-1][:, :, :h, :w]


def scene_cut(a_pad, b_pad):
    a = F.interpolate(a_pad, (32, 32), mode="bilinear", align_corners=False)
    b = F.interpolate(b_pad, (32, 32), mode="bilinear", align_corners=False)
    return float(ssim_matlab(a[:, :3], b[:, :3])) < 0.2


def sync():
    torch.cuda.synchronize()
    return time.perf_counter()


def to_gpu(i):
    f = live_frames.pop(i) if LIVE else frames[i]
    return (f.to(dev, non_blocking=True).permute(2, 0, 1)[None].float() / 255)


# ---------------------------------------------------------------- warm-up (a live device would be warm)
x0 = torch.rand(1, 3, H, W, device=dev)
for _ in range(3):
    y = upscale(x0) if UP else x0
    if FPS_OUT:
        yp = rife_pad(y)
        interpolate(yp, yp, 0.5, *y.shape[2:])
        scene_cut(yp, yp)
sync()
torch.cuda.reset_peak_memory_stats()

# ---------------------------------------------------------------- frame source
arrivals = queue.Queue()


def replay_source(offset):
    for i in sorted(inputs, key=lambda j: ready[j]):
        wait = offset + ready[i] - time.perf_counter()
        if wait > 0 and not EVERY:                            # --every-frame: same order, no clock
            time.sleep(wait)
        arrivals.put(i)
    arrivals.put(None)


FIFO = {}


def fifo_source(f):
    """Frames from the live model (see LIVE above), read as they arrive."""
    n = W * H * 3
    while True:
        hdr = f.read(20)
        if len(hdr) < 20:
            break
        i, ht, rt = struct.unpack("<idd", hdr)
        buf = f.read(n)
        if len(buf) < n:
            break
        live_frames[i] = torch.frombuffer(bytearray(buf), dtype=torch.uint8).view(H, W, 3)
        while len(head) <= i:
            head.append(None)
            ready.append(None)
        head[i], ready[i] = ht, rt
        arrivals.put(i)
    arrivals.put(None)


if args.source == "replay":
    offset = time.perf_counter() + args.lead - min(ready)    # replay clock = head clock + offset
    threading.Thread(target=replay_source, args=(offset,), daemon=True).start()
elif LIVE:
    print(f"waiting for the model on {args.source[5:]}", flush=True)
    fh = open(args.source[5:], "rb")                          # blocks until the model opens it
    line = fh.readline()
    if not line.strip():
        sys.exit("no frames: the model closed the FIFO before its header (it did not start; see its log)")
    meta = json.loads(line)
    offset = meta["t0"]                                       # head clock = perf_counter - t0 (shared clock)
    model, mode, native_fps = meta["model"], meta["mode"], float(meta["native_fps"])
    assert (meta["width"], meta["height"]) == (W, H), meta
    fps_out = FPS_OUT or native_fps
    comp.update(model=model, mode=mode, config=meta.get("config", "same GPU"), run=meta.get("run", "live"),
                trace=meta.get("trace"))
    threading.Thread(target=fifo_source, args=(fh,), daemon=True).start()
else:
    sys.exit(f"unknown --source {args.source}")

# ---------------------------------------------------------------- processing, output timing, display
out = []                      # per output frame: head time it shows, ready, shown, kind, compute ms
proc_ms = {"upscale": [], "interp": [], "scene_check": []}
saved = []                    # the frame on screen at each 0.1 s mark: {"t", "frame"}
px_cpu = {}                   # pixels of those frames
state = {"prev_shown": None, "prev_frame": None, "tau": None}
cuts = 0


def take(k, frame):
    if k not in px_cpu:
        px_cpu[k] = (frame[0].clamp(0, 1) * 255).round().to(torch.uint8).permute(1, 2, 0).cpu().numpy()


every = {"frames": [], "enc": None, "check": None, "cmp": []}


def every_frame(head_t, frame, kind):
    """--every-frame: write output frame k to lossless.mkv and view.mp4, and compare it with the timed
    run's saved frame where that run kept frame k (its display10hz video, in output order)."""
    k = len(every["frames"])
    px = (frame[0].clamp(0, 1) * 255).round().to(torch.uint8).permute(1, 2, 0).contiguous().cpu().numpy()
    if every["enc"] is None:
        oh, ow = px.shape[:2]
        rate = f"{fps_out:g}"
        every["enc"] = [subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                                          "-s", f"{ow}x{oh}", "-r", rate, "-i", "-", *codec, os.path.join(args.out, name)],
                                         stdin=subprocess.PIPE)
                        for name, codec in [("lossless.mkv", ["-c:v", "ffv1", "-level", "3", "-g", "1", "-pix_fmt", "bgr0"]),
                                            ("view.mp4", ["-c:v", "libx264", "-crf", "16", "-preset", "medium",
                                                          "-pix_fmt", "yuv420p", "-movflags", "+faststart"])]]
        if args.check:
            cj = json.load(open(os.path.join(args.check, "lossless.json")))
            every["check"] = {"want": [s["source"] for s in cj["frames"]], "pos": 0, "size": cj["size"],
                              "dec": subprocess.Popen(["ffmpeg", "-v", "quiet", "-i", os.path.join(args.check, "lossless.mkv"),
                                                       "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)}
    for e in every["enc"]:
        e.stdin.write(px.tobytes())
    every["frames"].append({"t": round(head_t, 4), "kind": kind})
    c = every["check"]
    while c and c["pos"] < len(c["want"]) and c["want"][c["pos"]] == k:   # sources never decrease
        ref = c["dec"].stdout.read(px.size)
        assert len(ref) == px.size, f"check video ended at sample {c['pos']}"
        d = np.abs(np.frombuffer(ref, np.uint8).astype(np.int16) - px.reshape(-1).astype(np.int16))
        every["cmp"].append((int(d.max()), float(d.mean())))
        c["pos"] += 1


def emit(head_t, frame, kind, ms):
    """Record an output frame (already synchronized), apply the display rule, and keep the frame that
    was on screen at every 0.1 s mark before this one appears. Only those few frames are copied to
    the CPU, after this frame's time is taken."""
    if EVERY:
        every_frame(head_t, frame, kind)
        return
    t_ready = time.perf_counter() - offset
    k = len(out)
    shown = t_ready if state["prev_shown"] is None else max(t_ready, state["prev_shown"] + 1 / fps_out)
    out.append({"head_t": round(head_t, 4), "ready": round(t_ready, 4), "shown": round(shown, 4), "kind": kind,
                "ms": round(ms, 3)})
    if state["tau"] is None:
        state["tau"] = shown
    while k > 0 and state["tau"] < shown - 1e-9:              # frame k-1 was on screen until now
        saved.append({"t": round(state["tau"] - out[0]["shown"], 4), "frame": k - 1})
        take(k - 1, state["prev_frame"])
        state["tau"] += 0.1
    state["prev_shown"], state["prev_frame"] = shown, frame


prev = prev_pad = None
prev_h = None
grid_k = 0
h0 = None
while True:
    i = arrivals.get()
    if i is None:
        break
    t0 = sync()
    x = to_gpu(i)
    if UP:
        x = upscale(x)
    t1 = sync()
    if UP:
        proc_ms["upscale"].append((t1 - t0) * 1000)
    if not FPS_OUT:
        emit(head[i], x, "frame", (t1 - t0) * 1000)
        continue
    xp = rife_pad(x)
    hi = head[i]
    if h0 is None:
        h0, prev, prev_pad, prev_h = hi, x, xp, hi
        emit(hi, x, "frame", (t1 - t0) * 1000)               # g_0 = h_0
        grid_k = 1
        continue
    if hi <= prev_h + 1e-9:                                   # nothing new in head time
        prev, prev_pad, prev_h = x, xp, hi
        continue
    t2 = sync()
    cut = scene_cut(prev_pad, xp)
    t3 = sync()
    proc_ms["scene_check"].append((t3 - t2) * 1000)
    cuts += cut
    while True:
        g = h0 + grid_k / fps_out
        if g > hi + 1e-6:
            break
        if abs(g - hi) <= 1e-6:
            emit(g, x, "frame", 0.0)                          # on the grid: the frame itself
        elif cut:
            emit(g, prev, "repeat (scene cut)", 0.0)
        else:
            ts = sync()
            y = interpolate(prev_pad, xp, (g - prev_h) / (hi - prev_h), *x.shape[2:])
            te = sync()
            proc_ms["interp"].append((te - ts) * 1000)
            emit(g, y, "interpolated", (te - ts) * 1000)
        grid_k += 1
    prev, prev_pad, prev_h = x, xp, hi

if EVERY:
    for e in every["enc"]:
        e.stdin.close()
        assert e.wait() == 0, "ffmpeg failed"
    json.dump({"video": "lossless.mkv", "fps": fps_out,
               "notes": f"every output frame of {args.variant} of {comp['run']} (untimed regeneration; "
                        "t = head time the frame shows)", "frames": every["frames"]},
              open(os.path.join(args.out, "lossless.json"), "w"), indent=1)
    c = every["check"]
    chk = None
    if c:
        c["dec"].stdout.close()
        c["dec"].wait()
        chk = {"against": args.check, "samples": len(c["want"]), "compared": len(every["cmp"]),
               "identical": sum(m == 0 for m, _ in every["cmp"]),
               "max_abs_diff_u8": max((m for m, _ in every["cmp"]), default=None),
               "mean_abs_diff_u8": round(float(np.mean([a for _, a in every["cmp"]])), 6) if every["cmp"] else None}
    info = {"variant": args.variant, "model": model, "config": comp["config"], "run": comp["run"],
            "source": args.run, "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
            "input_frames": len(inputs), "output_frames": len(every["frames"]), "fps": fps_out,
            "kinds": {k: sum(f["kind"] == k for f in every["frames"]) for k in {f["kind"] for f in every["frames"]}},
            "check": chk}
    json.dump(info, open(os.path.join(args.out, "regen.json"), "w"), indent=1)
    print(json.dumps(info))
    if chk and chk["compared"] != chk["samples"]:
        sys.exit(f"check: compared {chk['compared']} of {chk['samples']} saved frames")
    sys.exit(0)

# the last frame stays on screen through its own interval
end = out[-1]["shown"] + 1 / fps_out
while state["tau"] < end - 1e-9:
    saved.append({"t": round(state["tau"] - out[0]["shown"], 4), "frame": len(out) - 1})
    take(len(out) - 1, state["prev_frame"])
    state["tau"] += 0.1
peak = torch.cuda.max_memory_allocated() / 2**30

# ---------------------------------------------------------------- results
lat = np.array([o["shown"] - o["head_t"] for o in out])
span = out[-1]["shown"] - out[0]["shown"]
eff = (len(out) - 1) / span if span > 0 else None


def st(v):
    v = np.asarray(v, float)
    return {"median": round(float(np.median(v)), 4), "p95": round(float(np.percentile(v, 95)), 4),
            "mean": round(float(v.mean()), 4), "max": round(float(v.max()), 4), "n": int(len(v))} if len(v) else None


d10 = os.path.join(args.out, "display10hz")
os.makedirs(d10, exist_ok=True)
oh, ow = px_cpu[saved[0]["frame"]].shape[:2]
enc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{ow}x{oh}",
                        "-r", "10", "-i", "-", "-c:v", "ffv1", "-level", "3", "-g", "1", "-pix_fmt", "bgr0",
                        os.path.join(d10, "lossless.mkv")], stdin=subprocess.PIPE)
for s in saved:
    enc.stdin.write(px_cpu[s["frame"]].tobytes())
enc.stdin.close()
assert enc.wait() == 0
json.dump({"video": "lossless.mkv", "size": [ow, oh], "native_size": [ow, oh], "fps": 10,
           "notes": f"{args.variant} of {comp['run']}: the frame on screen every 0.1 s (t since the first was shown)",
           "frames": [{"t": s["t"], "source": s["frame"]} for s in saved]},
          open(os.path.join(d10, "lossless.json"), "w"), indent=1)

res = {
    "variant": args.variant, "model": model, "config": comp["config"], "run": comp["run"], "trace": comp.get("trace"),
    "source": args.source, "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
    "input": {"frames": len(head), "size": [W, H], "native_fps": native_fps},
    "output": {"frames": len(out), "size": [ow, oh], "fps": fps_out,
               "interpolated": sum(o["kind"] == "interpolated" for o in out),
               "scene_cut_pairs": int(cuts)},
    "display_rule": f"shown = max(ready, previous shown + 1/{fps_out:g})",
    "latency_s": st(lat),
    "base_latency_s": comp.get("latency_s"),
    "effective_fps": round(eff, 2) if eff else None,
    "at_cap": bool(eff and eff >= 0.95 * fps_out),
    "processing_ms": {k: st(v) for k, v in proc_ms.items() if v},
    "peak_torch_gib": round(peak, 3),
    "settings": {"realesrgan": "x2plus, half precision, no tiling, pre_pad 0, reflect pad to even" if UP else None,
                 "rife": "4.25, fp32, scale 1.0 ([16, 8, 4, 2, 1]), pad to 128, scene cut at SSIM < 0.2"
                 if FPS_OUT else None,
                 "rife_state_dict": RIFE_KEYS if FPS_OUT else None},
    "per_frame": out,
}
json.dump(res, open(os.path.join(args.out, "result.json"), "w"), indent=1)
print(json.dumps({k: res[k] for k in ("variant", "model", "config", "run", "output", "latency_s", "effective_fps",
                                      "at_cap", "processing_ms", "peak_torch_gib")}))
