"""Write the stream.json that realtime_video.py replays, for runs made before that format existed.

  mg2 <run>          a head-driven Matrix-Game 2.0 run: <run>/actions.json (headset_to_actions.py)
                     and the benchmark JSON that benchmark.py wrote next to the video
  worldmirror <run>  a worldmirror_look_around.py run: <run>/timing.json and look_around.mp4

Matrix-Game 2.0 live: step k turns the head motion of [t0, t1] into 12 frames (the first step
9), so it can start once t1 has passed and the previous step is done, and all of its frames
appear together `latency` later. A player then shows them at the native 12 fps, holding the
last frame when the next step is late. Each frame's ready time is therefore
max(step ready, previous frame + 1/12). Steps measured during warm-up (before the benchmark's
steady_state_from_step) use the steady median instead, since a live session would be warm.
Runs made with benchmark.py --live (2026-11-29 on) measured each step's ready time on the real
head clock, so those are used as they are (no reconstruction); the 12 fps pacing is the same
common display rule (docs/plan.md step 5).

WorldMirror: the scene is reconstructed once (pregenerated_s = inference time), then each
head pose is rendered in render_ms_median.

    python3 docker/phone/make_stream.py mg2 outputs/phone/a100/alyx-p43-0500/matrix-game
"""
import glob
import json
import os
import sys

kind, run = sys.argv[1], sys.argv[2]
motion = os.path.relpath(os.path.join(run, "..", "motion.json"), run)

if kind == "mg2":
    act = json.load(open(os.path.join(run, "actions.json")))
    benches = sorted(glob.glob(os.path.join(run, "nvidia-*.json")))
    assert benches, f"no benchmark JSON in {run}"
    b = json.load(open(benches[-1]))
    lat = {s["step"]: s["latency_s"] for s in b["per_step"]}
    steady = b["steady_latency_s_median"]
    video = [v for v in sorted(glob.glob(os.path.join(run, "*.png.mp4"))) if "_current" not in v and "_icon" not in v]
    assert len(video) == 1, video
    ready, head_t, done, warm = [], [], 0.0, []
    live = {s["step"]: s["ready_head_s"] for s in b["per_step"]} if b.get("live") else None
    for s in act["steps"][:len(b["per_step"])]:
        k = s["step"]
        if live:
            done = live[k]
        else:
            l = lat[k] if k >= b["steady_state_from_step"] else steady
            if k < b["steady_state_from_step"]:
                warm.append(k)
            start = max(s["t1"], done)
            done = start + l
        for ht in s["head_time_s"]:
            r = done if not ready else max(done, ready[-1] + 1 / 12)
            ready.append(round(r, 4))
            head_t.append(ht)
    st = {"model": "Matrix-Game 2.0",
          "label": f"{b['gpu'].replace('NVIDIA ', '')}, 352x640, 12 frames per {steady:.2f} s step",
          "motion": motion, "video": os.path.basename(video[0]),
          "frame_ready_s": ready, "frame_head_t_s": head_t,
          "startup_s": round(b["load_s"] + b["prefill_s"], 1),
          "notes": f"a step needs its 1 s of head motion before it starts"
                   + ("; step ready times measured live" if live else " (step times reconstructed after the run)")
                   + (f"; warm-up steps {warm} use the steady {steady:.2f} s" if warm else ""),
          "source": {"actions": "actions.json", "benchmark": os.path.basename(benches[-1])}}
elif kind == "worldmirror":
    t = json.load(open(os.path.join(run, "timing.json")))
    m = json.load(open(os.path.join(run, motion)))
    r = t["render_ms_median"] / 1000
    st = {"model": "WorldMirror 2.0",
          "label": f"{t['gpu'].replace('NVIDIA ', '')}, {t['views']}-view reconstruction, {t['render_ms_median']:.1f} ms per pose",
          "motion": motion, "video": "look_around.mp4",
          "frame_ready_s": [round(x + r, 4) for x in m["t"][:t["frames"]]],
          "frame_head_t_s": m["t"][:t["frames"]],
          "pregenerated_s": t["inference_s"], "startup_s": t["load_s"],
          "notes": f"scene: {os.path.basename(t['scene'])}; the camera follows head rotation and position",
          "source": {"timing": "timing.json"}}
else:
    sys.exit(f"unknown kind {kind}")
json.dump(st, open(os.path.join(run, "stream.json"), "w"), indent=1)
print(f"{run}/stream.json: {len(st['frame_ready_s'])} frames, first ready {st['frame_ready_s'][0]:.2f} s, "
      f"last {st['frame_ready_s'][-1]:.2f} s")
