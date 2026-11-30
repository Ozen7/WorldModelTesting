"""Matrix-Game 4.0 headless session: native game -> model -> frames, without the browser stack.

It is upstream's online producer (matrix_game/server/app.py, Session.produce) with the WebRTC
output replaced by video files: the native CastleReferenceServer renders the low-poly game over
EGL, each block of frames goes through ReferencePreprocessor and CastleStream.push with early
publication, exactly as in `matrix-game serve`, and every published frame is timed. Nothing
upstream is modified; the game, the model and the preprocessing are upstream's classes.

Camera input goes through the game's own control channel (the packets the browser sends over
the WebSocket: look_x/look_y mouse pixels, forward/right). Two sources:
  --motion motion.json   a head trace (docker/phone/headset_to_actions.py): the camera follows
                         the head's absolute yaw/pitch in real time, closed loop on the camera
                         pose the game reports with every frame (see Controller); a trace with a
                         walk (--walk) also sends its key axes as forward/right (the browser's
                         W/S and D/A, relative to where the camera faces), 0 otherwise
  (default)              a slow scripted pan, for benchmarks

Writes to --out: generated.mp4 (model output, generation order), lowpoly.mp4 (the 864x480
model input), frames.json (per frame: game time, capture/ready times, camera pose, target),
session.json (settings, startup, throughput, latency, VRAM), and with --motion also
stream.json + stream.mp4 for docker/phone/realtime_video.py. With --lossless (head runs), the
generated frames shown during the trace also go into lossless.mkv (FFV1, RGB: the exact pixels)
with lossless.json (per frame: head time, display time, camera pose the game reported) for
stability/warp_error.py; the H.264 writer thread copies the frames during the session (off the
producer's path) and they are encoded after it.

    flock /bigtemp/bmz5ds/gpu.lock apptainer/run_matrix_game_4.sh python /scripts/session.py \
        --resources /weights/Matrix-Game-4.0 --preset realtime --prompt-mode fixed \
        --fps 40 --seconds 60 --out /outputs/bench-fps40
"""
import argparse
import json
import math
import os
import queue
import statistics
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

from matrix_game.scenes import add_model_arguments, resolve_model_arguments

RAD_PER_PX = 0.002            # game/src/CameraInput.h: RadiansPerPixel
MAX_DEG_S = 90.0              # game/src/CameraInput.h: MaxDegreesPerSecond (per simulation second)
mono = time.monotonic         # CLOCK_MONOTONIC, the same clock as the game's capture_monotonic

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
add_model_arguments(p)
p.add_argument("--game-root", type=Path, default=Path("/app/game"))
p.add_argument("--fps", type=int, default=40, help="game capture cadence (divides 120); upstream serves 40")
p.add_argument("--seconds", type=float, default=60, help="wall seconds after the pre-roll (head mode: the trace)")
p.add_argument("--preroll", type=float, default=4.0, help="wall seconds before t = 0 (head held at its start pose)")
p.add_argument("--motion", type=Path, help="head trace (motion.json) to drive the camera")
p.add_argument("--script", choices=("pan", "signs"), default="pan", help="camera script without --motion")
p.add_argument("--reference-only", action="store_true", help="game only, no model; saves 1280x720 frames")
p.add_argument("--allow-software-rendering", action="store_true")
p.add_argument("--game-seed", type=int, default=1729)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--warmup-chunks", type=int, default=25, help="chunks left out of the steady-state numbers")
p.add_argument("--label", default="", help="one line of conditions for stream.json")
p.add_argument("--lossless", action="store_true", help="also keep the generated frames for lossless.mkv")
p.add_argument("--emit", help="with --motion: also hand the trace's frames to the post-processing on this GPU "
                              "through this FIFO")
p.add_argument("--out", type=Path, required=True)
args = p.parse_args()
args.early_publish, args.profile_chunks, args.reference_pipeline = True, True, "stream"
resolve_model_arguments(args, require_model=not args.reference_only)
if 120 % args.fps or not 1 <= args.fps <= 60:
    p.error("--fps must divide 120")
args.out.mkdir(parents=True, exist_ok=True)
args.runtime = args.out

import torch  # noqa: E402
from matrix_game.server.game import CastleGame  # noqa: E402
from matrix_game.server.reference_input import ReferencePreprocessor  # noqa: E402
from matrix_game.server.app import validate_renderer  # noqa: E402


# ---------------------------------------------------------------- helpers
def cam_angles(state):
    """Camera yaw (+ right) and pitch (+ up) in degrees from the game's eye/target."""
    e, t = state["camera"]["eye"], state["camera"]["target"]
    f = [t[i] - e[i] for i in range(3)]
    n = math.sqrt(sum(v * v for v in f))
    return math.degrees(math.atan2(f[0], f[2])), math.degrees(math.asin(max(-1, min(1, f[1] / n))))


def wrap(deg):
    return (deg + 180) % 360 - 180


def stats(values):
    v = sorted(values)
    if not v:
        return None
    return dict(n=len(v), mean=statistics.fmean(v), median=statistics.median(v),
                p95=v[max(0, math.ceil(len(v) * .95) - 1)], min=v[0], max=v[-1])


class Writer(threading.Thread):
    """H.264 writer fed from a queue, so encoding never blocks the producer. With keep=True it also
    copies every frame into self.kept (on this thread, so the producer's pinned buffers are released
    as before)."""
    def __init__(self, path, w, h, fps, crf=16, keep=False):
        super().__init__(daemon=True)
        self.q = queue.Queue()
        self.kept = [] if keep else None
        self.proc = subprocess.Popen(
            ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
             "-r", str(fps), "-i", "-", "-c:v", "libx264", "-preset", "fast", "-crf", str(crf),
             "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)], stdin=subprocess.PIPE)
        self.count = 0
        self.start()

    def put(self, frames):
        self.q.put(frames)

    def run(self):
        while (item := self.q.get()) is not None:
            for f in item:
                self.proc.stdin.write(np.ascontiguousarray(f).tobytes())
                self.count += 1
                if self.kept is not None:
                    self.kept.append(np.array(f))

    def close(self):
        self.q.put(None)
        self.join()
        self.proc.stdin.close()
        self.proc.wait()


class GpuSampler(threading.Thread):
    """nvidia-smi every 0.25 s: memory used, utilisation, power, SM clock."""
    def __init__(self):
        super().__init__(daemon=True)
        self.rows, self.stop = [], threading.Event()
        self.start()

    def run(self):
        cmd = ["nvidia-smi", "--query-gpu=memory.used,utilization.gpu,power.draw,clocks.sm",
               "--format=csv,noheader,nounits"]
        while not self.stop.is_set():
            try:
                out = subprocess.run(cmd, capture_output=True, text=True, timeout=5).stdout.split("\n")[0]
                self.rows.append([mono()] + [float(x) for x in out.split(",")])
            except Exception:
                pass
            self.stop.wait(.25)


class Emitter(threading.Thread):
    """--emit: frames to the post-processing running on the same GPU (apptainer/postproc/postprocess.py
    --source fifo:<path>; docs/plan.md). Opening the FIFO waits until the post-processing has loaded
    and warmed up. One JSON header line (t0 = head time 0 on the monotonic clock, which both
    processes share), then per frame "<idd" (index, head time, ready time, both on the head clock)
    and the RGB bytes. Written from this thread, so the model's loop never waits on it."""
    def __init__(self, path, meta):
        super().__init__(daemon=True)
        self.q, self.meta, self.n = queue.Queue(), meta, 0
        self.f = open(path, "wb")
        self.start()

    def begin(self, t0):
        self.q.put(("meta", t0))

    def put(self, frames_u8, head_ts, ready_t):
        self.q.put(("frames", frames_u8, head_ts, ready_t))

    def close(self):
        self.q.put(None)
        self.join()

    def run(self):
        while (item := self.q.get()) is not None:
            if item[0] == "meta":
                self.f.write((json.dumps(dict(self.meta, t0=item[1])) + "\n").encode())
            else:
                for a, ht in zip(item[1], item[2]):
                    self.f.write(struct.pack("<idd", self.n, float(ht), float(item[3])))
                    self.f.write(np.ascontiguousarray(a, dtype=np.uint8).tobytes())
                    self.n += 1
            self.f.flush()
        self.f.close()


# ---------------------------------------------------------------- camera targets
class HeadTarget:
    """Absolute yaw/pitch target from motion.json; yaw is relative to the camera's start yaw."""
    def __init__(self, path):
        m = json.loads(Path(path).read_text())
        self.t = np.asarray(m["t"], float)
        self.yaw, self.pitch = np.asarray(m["yaw_deg"], float), np.asarray(m["pitch_deg"], float)
        self.end = float(self.t[-1])
        self.keys = np.asarray(m["walk"], float) if "walk" in m else None   # [right, forward] per sample

    def __call__(self, t):   # t < 0 (pre-roll) holds the start pose, t > end holds the last
        return float(np.interp(t, self.t, self.yaw)), float(np.interp(t, self.t, self.pitch))

    def walk(self, t):       # (forward, right) in -1..1; standing still outside the trace
        if self.keys is None or not 0 <= t <= self.end:
            return 0.0, 0.0
        return (float(np.clip(np.interp(t, self.t, self.keys[:, 1]), -1, 1)),
                float(np.clip(np.interp(t, self.t, self.keys[:, 0]), -1, 1)))


class PanTarget:
    end = None

    def walk(self, t):
        return 0.0, 0.0

    def __call__(self, t):    # +-30 deg over 12 s, 15 deg/s at most, slightly down
        return 30 * math.sin(2 * math.pi * t / 12), -5.0


class SignsTarget:
    """Sign check: yaw +20 deg (right) during t = 1..2 s, then pitch +10 deg (up) during 3..4 s."""
    end = 5.0

    def walk(self, t):
        return 0.0, 0.0

    def __call__(self, t):
        ramp = lambda a, b: min(1.0, max(0.0, (t - a) / (b - a)))  # noqa: E731
        return 20 * ramp(1, 2), 10 * ramp(3, 4)


class Controller(threading.Thread):
    """Send the game look deltas at 120 Hz so its camera follows an absolute yaw/pitch target.

    The game takes only relative mouse input (look_x/look_y pixels, 0.002 rad each), applies at
    most 90 deg per simulation second, queues at most 50 ms of it, and drops what is queued while
    it is not advancing. So the controller closes the loop on the camera pose that arrives with
    every frame: error = target(now) - (last reported camera + deltas sent since that frame was
    captured). Each send is capped at the game's own rate limit for the time since the last send.
    The target's yaw is relative to the camera yaw at the first frame.
    """
    def __init__(self, game, target, t0):
        super().__init__(daemon=True)
        self.game, self.target, self.t0 = game, target, t0
        self.lock = threading.Lock()
        self.cam = None            # (capture_monotonic, yaw, pitch) of the newest frame
        self.yaw0 = None
        self.sent = []             # (time, dyaw, dpitch)
        self.stop = threading.Event()
        self.seq = 0
        self.packets = 0

    def on_state(self, state):
        yaw, pitch = cam_angles(state)
        with self.lock:
            if self.yaw0 is None:
                self.yaw0 = yaw
            self.cam = (state["capture_monotonic"], yaw, pitch)

    def goal(self, t):
        hy, hp = self.target(t)
        return self.yaw0 + hy, hp

    def run(self):
        period, last = 1 / 120, mono()
        while not self.stop.is_set():
            time.sleep(max(0., last + period - mono()))
            now = mono()
            dt, last = now - last, now
            with self.lock:
                cam = self.cam
                if cam is None:
                    continue
                self.sent = [s for s in self.sent if s[0] > cam[0]]
                est_yaw = cam[1] + sum(s[1] for s in self.sent)
                est_pitch = cam[2] + sum(s[2] for s in self.sent)
                gy, gp = self.goal(now - self.t0)
                fw, rt = self.target.walk(now - self.t0)
                cap = MAX_DEG_S * min(dt, 2 * period)
                dy = max(-cap, min(cap, wrap(gy - est_yaw)))
                dp = max(-cap, min(cap, gp - est_pitch))
                px, py = math.radians(dy) / RAD_PER_PX, -math.radians(dp) / RAD_PER_PX   # +y = look down
                self.seq += 1
                self.sent.append((now, dy, dp))
            self.game.send(dict(type="controls", sequence=self.seq, forward=round(fw, 4), right=round(rt, 4),
                                look_x=round(px, 4), look_y=round(py, 4)))
            self.packets += 1


class Game(CastleGame):
    """Upstream's game IPC; hands each frame's state to the controller as soon as it arrives."""
    on_state = None

    def _read(self):
        meta, payload = super()._read()
        if self.on_state is not None:
            for s in meta.get("states", []):
                self.on_state(s)
        return meta, payload


# ---------------------------------------------------------------- run
def driver():
    try:
        return subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                              capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:
        return None


report = dict(model="Matrix-Game 4.0 (" + args.scene + ")", script="apptainer/matrix-game-4/session.py",
              host=os.uname().nodename, driver=driver(), started=time.strftime("%Y-%m-%d %H:%M:%S"),
              argv=sys.argv[1:], fps=args.fps, preroll_s=args.preroll, motion=str(args.motion or ""),
              reference_only=args.reference_only, torch=torch.__version__, cuda=torch.version.cuda)
props = torch.cuda.get_device_properties(0)
report.update(gpu=props.name, gpu_memory_gib=round(props.total_memory / 2**30, 1),
              sm=f"{props.major}{props.minor}")
gpu = GpuSampler()
timeline = {}
components = stream = None
if not args.reference_only:
    from matrix_game.inference.loader import ModelComponents
    t = mono()
    components = ModelComponents(args)
    components.load()
    torch.cuda.synchronize()
    timeline["model_load_s"] = mono() - t
    t = mono()
    stream = components.stream(profile=True, seed=args.seed)      # TAEHV prime, CUDA graph capture, sink KV
    torch.cuda.synchronize()
    timeline["stream_init_s"] = mono() - t
    report["model_config"] = components.config()
    report["vram_after_init_gib"] = torch.cuda.memory_allocated() / 2**30
    report["peak_vram_load_torch_allocated_gib"] = torch.cuda.max_memory_allocated() / 2**30
    torch.cuda.reset_peak_memory_stats()

target = HeadTarget(args.motion) if args.motion else (SignsTarget() if args.script == "signs" else PanTarget())
em = Emitter(args.emit, {"model": "matrix-game-4", "mode": "streaming", "native_fps": args.fps, "width": 864,
                         "height": 480, "trace": args.motion.resolve().parent.name if args.motion else None,
                         "config": os.environ.get("CONFIG", "")}) if args.emit and args.motion else None
t = mono()
prepare = None if args.reference_only else ReferencePreprocessor(model=True, profile=True)
game = Game(args.game_root, fps=args.fps, asset_root=args.asset_root, scene=args.scene,
            expected_prompt=args.prompt, prepare=prepare, seed=args.game_seed,
            log_path=args.out / "game.log")
timeline["game_start_s"] = mono() - t
report["game_renderer"] = validate_renderer(game.hello, args.allow_software_rendering)
report["game_hello"] = {k: v for k, v in game.hello.items() if k not in ("prompt",)}
t0 = mono() + args.preroll                        # head time 0 on the monotonic clock
if em:
    em.begin(t0)
controller = Controller(game, target, t0)
game.on_state = controller.on_state
controller.start()
duration = target.end if target.end is not None else args.seconds

out_w, out_h = (1280, 720) if args.reference_only else (864, 480)
w_gen = None if args.reference_only else Writer(args.out / "generated.mp4", 864, 480, args.fps, keep=args.lossless)
w_low = Writer(args.out / "lowpoly.mp4", out_w, out_h, args.fps, crf=10 if args.reference_only else 16)

frames, chunks = [], []
cancel = threading.Event()
try:
    while True:
        cycle = mono()
        value = game.next(cancel)
        if value is None:
            report["game_ended"] = game.ended
            break
        ref, states = value
        got = mono()
        pub = {}
        if args.reference_only:
            rgb = ref[..., :3]
            w_low.put(list(rgb))
            pub["t"] = mono()
            timings = {}
        else:
            def publish(rgb_t):
                pub["t"] = mono()
                w_gen.put(list(rgb_t.numpy()))
                if em:
                    hts = [s["capture_monotonic"] - t0 for s in states]
                    keep = [k for k, h in enumerate(hts) if 0 <= h <= duration]
                    if keep:
                        arr = rgb_t.numpy()
                        em.put([arr[k] for k in keep], [hts[k] for k in keep], pub["t"] - t0)
            chunk = stream.push(ref.pixels, frame_start=states[0]["frame"], on_rgb=publish)
            done = mono()
            w_low.put([np.asarray(im) for im in ref.images])
            timings = dict(chunk.timings_ms)
            timings.update({"background_" + k: v for k, v in ref.timings_ms.items()})
        n = len(chunks)
        chunks.append(dict(chunk=n, frames=len(states), frame_start=states[0]["frame"],
                           wait_ms=(got - cycle) * 1000,
                           processing_ms=((done if not args.reference_only else pub["t"]) - got) * 1000,
                           rgb_ready_ms=(pub["t"] - got) * 1000, publish_t=pub["t"],
                           capture_first=states[0]["capture_monotonic"], **{k + "_ms": v for k, v in timings.items()}))
        for s in states:
            if controller.yaw0 is None:      # the first frame can arrive before the hook is set
                controller.on_state(s)
            yaw, pitch = cam_angles(s)
            gy, gp = controller.goal(s["capture_monotonic"] - t0)
            frames.append(dict(frame=s["frame"], chunk=n, simulation_time=s["simulation_time"],
                               capture=s["capture_monotonic"], ready=pub["t"], yaw=yaw, pitch=pitch,
                               target_yaw=gy, target_pitch=gp, health=s.get("health"),
                               eye=s["camera"]["eye"]))
        if states[-1]["capture_monotonic"] - t0 >= duration:
            break
finally:
    controller.stop.set()
    cancel.set()
    game.close()
    if stream is not None:
        stream.close()
    if w_gen is not None:
        w_gen.close()
    if em:
        em.close()
    w_low.close()
    gpu.stop.set()

# ---------------------------------------------------------------- results
fps = args.fps
steady = [c for c in chunks if c["chunk"] >= args.warmup_chunks]
report["timeline"] = timeline
report["frames"] = len(frames)
report["chunks"] = len(chunks)
report["warmup_chunks"] = args.warmup_chunks
report["resolution"] = "864x480 (WxH)" if not args.reference_only else "1280x720 game capture"
report["controller_packets"] = controller.packets
if not args.reference_only:
    # Upstream's two numbers (app.py): model processing FPS excludes waiting for game frames
    # (chunks >= 2, as upstream counts); online FPS is game frames per wall second from chunk 25.
    proc = [c for c in chunks if c["chunk"] >= 2]
    report["model_fps_upstream_definition"] = sum(c["frames"] for c in proc) / (sum(c["processing_ms"] for c in proc) / 1000)
    report["model_fps_steady"] = sum(c["frames"] for c in steady) / (sum(c["processing_ms"] for c in steady) / 1000)
    report["block_processing_ms_steady"] = stats([c["processing_ms"] for c in steady if c["frames"] == 4])
    report["block_rgb_ready_ms_steady"] = stats([c["rgb_ready_ms"] for c in steady if c["frames"] == 4])
    report["block_wait_for_game_ms_steady"] = stats([c["wait_ms"] for c in steady])
    report["block_processing_ms_first_chunks"] = [round(c["processing_ms"], 1) for c in chunks[:args.warmup_chunks]]
    keys = sorted({k for c in steady for k in c if k.endswith("_ms") and k not in
                   ("wait_ms", "processing_ms", "rgb_ready_ms")})
    report["cuda_stage_ms_steady"] = {k[:-3]: stats([c[k] for c in steady if k in c and c["frames"] == 4]) for k in keys}
    report["peak_vram_torch_allocated_gib"] = torch.cuda.max_memory_allocated() / 2**30
    report["peak_vram_torch_reserved_gib"] = torch.cuda.max_memory_reserved() / 2**30
if len(steady) > 1:
    a, b = steady[0], steady[-1]
    report["online_fps"] = (sum(c["frames"] for c in steady) - a["frames"]) / (b["publish_t"] - a["publish_t"])
    report["game_fps_captured"] = (frames[-1]["frame"] - steady[0]["frame_start"]) / (frames[-1]["capture"] - a["capture_first"])
    lat = [f["ready"] - f["capture"] for f in frames if f["chunk"] >= args.warmup_chunks]
    report["capture_to_rgb_ms_steady"] = stats([x * 1000 for x in lat])
    sim = frames[-1]["simulation_time"] - frames[0]["simulation_time"]
    report["simulation_vs_wall"] = sim / (frames[-1]["capture"] - frames[0]["capture"])
if gpu.rows:
    g = np.asarray(gpu.rows)
    report["nvidia_smi"] = dict(peak_memory_used_mib=float(g[:, 1].max()),
                                median_util_pct=float(np.median(g[:, 2])),
                                median_power_w=float(np.median(g[:, 3])), max_power_w=float(g[:, 3].max()),
                                median_sm_clock_mhz=float(np.median(g[:, 4])), samples=len(g),
                                note="whole GPU (model and the game's OpenGL context); the GPU lock was held")

# Display schedule: upstream's media sidecar plays decoded frames on a clock at --fps
# (transport/publisher.py FramePacer) from a 4-slot queue that drops the oldest when full.
period, origin, first, shown, dropped, qlen = 1 / fps, None, None, [], 0, []
for i, f in enumerate(frames):
    arrive = f["ready"]
    if origin is None:
        origin, first = arrive, i
    deadline = origin + (i - first) * period
    if arrive - deadline > period:
        origin += arrive - deadline
        deadline = arrive
    shown.append(max(arrive, deadline))
# queue depth check: frames waiting (ready, not yet shown) at any arrival; >4 means a drop
for i, f in enumerate(frames):
    waiting = sum(1 for j in range(i) if frames[j]["ready"] <= f["ready"] < shown[j])
    qlen.append(waiting)
report["display_queue_max"] = max(qlen) if qlen else 0
report["display_drops_estimated"] = sum(1 for q in qlen if q >= 4)
for f, s in zip(frames, shown):
    f["shown"] = s

if args.motion:
    err_y = [wrap(f["yaw"] - f["target_yaw"]) for f in frames if 0 <= f["capture"] - t0 <= duration]
    err_p = [f["pitch"] - f["target_pitch"] for f in frames if 0 <= f["capture"] - t0 <= duration]
    report["camera_vs_head"] = dict(
        yaw_rms_deg=math.sqrt(statistics.fmean(e * e for e in err_y)), yaw_max_deg=max(map(abs, err_y)),
        pitch_rms_deg=math.sqrt(statistics.fmean(e * e for e in err_p)), pitch_max_deg=max(map(abs, err_p)),
        note="camera pose the game reports at capture vs the head pose at that moment")
    lag = [f["shown"] - f["capture"] for f in frames if 0 <= f["capture"] - t0 <= duration]
    report["head_to_display_ms"] = stats([x * 1000 for x in lag])
for f in frames:
    for k in ("capture", "ready", "shown"):
        f[k + "_s"] = round(f.pop(k) - t0, 5)
(args.out / "frames.json").write_text(json.dumps(dict(t0_note="times are seconds on the head clock (t = 0 after the pre-roll)",
                                                      frames=frames, chunks=chunks), indent=0))
report["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
(args.out / "session.json").write_text(json.dumps(report, indent=2))

if not args.reference_only:
    # Low-poly game frame (model input) next to the model's frame, in generation order.
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(args.out / "lowpoly.mp4"), "-i",
                    str(args.out / "generated.mp4"), "-filter_complex", "hstack=inputs=2", "-c:v", "libx264",
                    "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p", str(args.out / "side_by_side.mp4")],
                   check=False)

if args.motion and not args.reference_only:
    # stream.json for docker/phone/realtime_video.py: from the newest frame on screen at t = 0.
    k0 = max([i for i, f in enumerate(frames) if f["shown_s"] <= 0] or [0])
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(args.out / "generated.mp4"), "-vf",
                    f"select=gte(n\\,{k0})", "-vsync", "0", "-c:v", "libx264", "-preset", "fast", "-crf", "16",
                    "-pix_fmt", "yuv420p", str(args.out / "stream.mp4")], check=True)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(args.out / "lowpoly.mp4"), "-vf",
                    f"select=gte(n\\,{k0})", "-vsync", "0", "-c:v", "libx264", "-preset", "fast", "-crf", "16",
                    "-pix_fmt", "yuv420p", str(args.out / "stream_lowpoly.mp4")], check=True)
    sel = frames[k0:]
    blk = report.get("block_processing_ms_steady") or {}
    st = dict(model="Matrix-Game 4.0",
              label=args.label or (f"{report['gpu']}, 864x480, game {fps} fps, realtime preset, "
                                   f"4-frame blocks, {blk.get('median', 0):.0f} ms median per block"),
              motion=os.path.relpath(args.motion.resolve(), args.out.resolve()),
              video="stream.mp4",
              frame_ready_s=[max(f["shown_s"], 0.0) if i == 0 else f["shown_s"] for i, f in enumerate(sel)],
              frame_head_t_s=[f["capture_s"] for f in sel],
              startup_s=round(sum(timeline.values()), 1),
              notes=(f"model in the loop: game frame at head time t -> model -> paced display; "
                     f"camera yaw error {report['camera_vs_head']['yaw_rms_deg']:.1f} deg RMS (game turn cap 90 deg/s)"))
    (args.out / "stream.json").write_text(json.dumps(st, indent=1))
    if args.lossless:
        kept = w_gen.kept
        if len(kept) != len(frames):
            print(f"warning: {len(kept)} generated frames kept, {len(frames)} frame records", file=sys.stderr)
        enc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "864x480",
                                "-r", str(fps), "-i", "-", "-c:v", "ffv1", "-level", "3", "-g", "1", "-pix_fmt", "bgr0",
                                str(args.out / "lossless.mkv")], stdin=subprocess.PIPE)
        for img in kept[k0:len(frames)]:
            enc.stdin.write(np.ascontiguousarray(img).tobytes())
        enc.stdin.close()
        assert enc.wait() == 0, "ffmpeg failed"
        (args.out / "lossless.json").write_text(json.dumps(dict(
            video="lossless.mkv", size=[864, 480], native_size=[864, 480], fps=fps,
            notes="generated frames shown during the trace, in display order; t = head time of the game frame "
                  "(capture), ready_s = display time; pose = camera the game reported at capture",
            frames=[dict(t=f["capture_s"], ready_s=f["shown_s"], frame=f["frame"],
                         pose=dict(yaw_deg=round(f["yaw"], 3), pitch_deg=round(f["pitch"], 3),
                                   target_yaw_deg=round(f["target_yaw"], 3), target_pitch_deg=round(f["target_pitch"], 3)))
                    for f in sel]), indent=1))
        del kept
print(json.dumps({k: v for k, v in report.items() if k not in ("game_hello", "model_config",
                  "block_processing_ms_first_chunks")}, indent=1))
