"""Comparable measurements for one head-motion run (docs/plan.md, step 5).

One definition per metric, from the end user's point of view, applied the same way to every model
from what each run saved (no reruns, standard library only, so it runs on the host):

  latency          when a frame is on screen minus the head time of the pose it shows. Frames are
                   shown under one display rule for all streaming models: a frame appears once it
                   is ready, at most one frame per interval of the model's own frame rate, and the
                   last frame stays on screen while the next is late:
                       shown[0] = ready[0];  shown[i] = max(ready[i], shown[i-1] + 1/native_fps)
                   Pre-generated models: the time to compute the view for a head pose (render).
  effective fps    (streaming) new frames shown during the session / session time:
                   (N - 1) / (shown[last] - shown[first]) over the frames of the trace. Compared
                   with the model's frame-rate cap (at the cap: >= 95% of it).
  generation       (pre-generated) time to make the asset once, model loading left out.
  peak memory      PyTorch's peak allocation over the run, loading included where recorded.
  10 Hz frames     which frame is on screen every 0.1 s from the first frame shown (repeats when a
                   frame is held): written to comparable.json for display_10hz.py, whose video
                   goes through stability/warp_error.py like the native frames.

Where the raw per-frame times come from:
  matrix-game-2   lossless.json t (head time the frame shows) and ready_s (live runs, benchmark.py
                  --live; older runs reconstructed their times and are not comparable)
  matrix-game-4   lossless.json t (game capture time, which steers from the head at that moment)
                  and frames.json ready_s (decoded frame published), matched by game frame number
  moverse         timing.json per_step: head_t_s per frame and the chunk's done_s
  pre-generated   the trace's sample times; the view time from the run's timing JSON

    python3 docker/phone/comparable.py outputs/phone/runs/H100-NVL/moverse-6942756/moverse
    python3 docker/phone/comparable.py --table outputs/phone/runs/*/*/*/comparable.json
"""
import argparse
import glob
import json
import os
import re
import statistics
import sys

NATIVE_FPS = {"matrix-game-2": 12.0, "matrix-game-4": 40.0, "moverse": 16.0}
CAP_NOTE = {"matrix-game-2": "our mapping: 1/12 s of head motion per frame",
            "matrix-game-4": "upstream's game capture rate (--fps 40)",
            "moverse": "Wan 2.1's native rate; chunks start as soon as the last one is done"}
KIND = {"matrix-game-2": "matrix-game-2", "matrix-game-4": "matrix-game-4", "moverse": "moverse",
        "hyworld-qwen": "hyworld-qwen", "worldmirror": "worldmirror", "panoworld": "panoworld"}
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class SkipRun(Exception):
    pass


def load(path):
    with open(path) as f:
        return json.load(f)


def pct(v, q):
    v = sorted(v)
    if not v:
        return None
    k = (len(v) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (k - lo)


def stats(v):
    return {"median": round(statistics.median(v), 4), "p95": round(pct(v, 0.95), 4),
            "mean": round(statistics.fmean(v), 4), "max": round(max(v), 4), "n": len(v)}


def display(ready, fps):
    shown = []
    for r in ready:
        shown.append(r if not shown else max(r, shown[-1] + 1 / fps))
    return shown


def on_screen_every(shown, step=0.1):
    """Index of the frame on screen at shown[0] + k * step, for every k up to the last frame."""
    out, i, k = [], 0, 0
    while True:
        tau = shown[0] + k * step
        if tau > shown[-1] + 1e-9:
            break
        while i + 1 < len(shown) and shown[i + 1] <= tau + 1e-9:
            i += 1
        out.append({"t": round(tau - shown[0], 4), "index": i})
        k += 1
    return out


def bench_json(model_file_prefix, job):
    hits = glob.glob(os.path.join(REPO, "benchmarks", "*", f"{model_file_prefix}_{job}.json"))
    return load(hits[0]) if hits else None


def streaming(kind, run, res):
    fps = NATIVE_FPS[kind]
    if kind == "matrix-game-2":
        lj = load(os.path.join(run, "lossless.json"))
        if not all("ready_s" in f for f in lj["frames"]):
            raise SkipRun(f"{run}: no live ready times (run made before benchmark.py --live); not comparable")
        head = [f["t"] for f in lj["frames"]]
        ready = [f["ready_s"] for f in lj["frames"]]
        b = sorted(glob.glob(os.path.join(run, "nvidia-*.json")))
        b = load(b[-1]) if b else {}
        res["peak_torch_gib"] = b.get("peak_vram_whole_run_gib", b.get("peak_vram_gib"))
        res["peak_torch_source"] = "whole run incl. loading" if "peak_vram_whole_run_gib" in b else "generation only"
        res["camera_trailing"] = None   # needs image-based camera estimates (not computed yet)
    elif kind == "matrix-game-4":
        lj = load(os.path.join(run, "lossless.json"))
        fr = {f["frame"]: f for f in load(os.path.join(run, "frames.json"))["frames"]}
        head = [f["t"] for f in lj["frames"]]
        ready = [fr[f["frame"]]["ready_s"] for f in lj["frames"]]
        s = load(os.path.join(run, "session.json"))
        res["peak_torch_gib"] = round(max(s.get("peak_vram_load_torch_allocated_gib") or 0,
                                          s.get("peak_vram_torch_allocated_gib") or 0), 2)
        res["peak_torch_source"] = "max of loading and streaming"
        cv = s.get("camera_vs_head") or {}
        res["camera_trailing"] = {k: round(cv[k], 2) for k in ("yaw_rms_deg", "yaw_max_deg", "pitch_rms_deg",
                                                                 "pitch_max_deg") if k in cv} or None
    else:  # moverse
        t = load(os.path.join(run, "timing.json"))
        head, ready = [], []
        for s in t["per_step"]:
            head += s["head_t_s"]
            ready += [s["done_s"]] * len(s["head_t_s"])
        pv = t.get("peak_vram", {})
        res["peak_torch_gib"] = round(max(pv.get("torch_max_allocated_gib") or 0,
                                          (pv.get("startup_and_warmup") or {}).get("torch_max_allocated_gib") or 0), 2)
        res["peak_torch_source"] = "max of warm-up and session (model load not tracked)"
        res["camera_trailing"] = {"note": "none: the scaffold camera is set from the head pose itself"}
    shown = display(ready, fps)
    lat = [s - h for s, h in zip(shown, head)]
    span = shown[-1] - shown[0]
    eff = (len(shown) - 1) / span if span > 0 else None
    res.update({
        "mode": "streaming", "frames": len(shown), "native_fps": fps, "fps_cap_note": CAP_NOTE[kind],
        "display_rule": f"shown = max(ready, previous shown + 1/{fps:g})",
        "latency_s": stats(lat),
        "effective_fps": round(eff, 2) if eff else None,
        "at_cap": bool(eff and eff >= 0.95 * fps),
        "first_shown_s": round(shown[0], 4), "last_shown_s": round(shown[-1], 4),
        "held_time_fraction": round(sum(max(0.0, b - a - 1 / fps) for a, b in zip(shown, shown[1:])) / span, 4)
        if span > 0 else None,
        "per_frame": [{"head_t": round(h, 4), "ready": round(r, 4), "shown": round(s, 4)}
                      for h, r, s in zip(head, ready, shown)],
        "display_10hz": on_screen_every(shown),
    })


def pregenerated(kind, run, res, job):
    m = load(os.path.join(run, "..", "motion.json"))
    n = len(m["t"])
    if kind == "worldmirror":
        t = load(os.path.join(run, "timing.json"))
        res["view_ms"] = {"median": t["render_ms_median"], "p95": t["render_ms_p95"], "device": "GPU"}
        res["generation_s"] = round(t["inference_s"], 2)
        res["generation_note"] = "reconstruction forward pass (inference_s), weights loading left out"
        res["peak_torch_gib"] = t["peak_vram_gib"]
        res["peak_torch_source"] = "torch max allocated over the run"
    elif kind == "hyworld-qwen":
        lt = load(os.path.join(run, "timing.json"))
        pt = load(os.path.join(run, "panorama_timing.json"))
        res["view_ms"] = {"median": lt["render_gpu_ms"]["median"], "p95": lt["render_gpu_ms"]["p95"], "device": "GPU"}
        res["generation_s"] = round(pt["times_s"]["generation"], 2)
        res["generation_note"] = pt["times_s"].get("note", "") + "; loading and placing the weights left out"
        res["peak_torch_gib"] = round(pt["memory"]["torch_peak_allocated_gib"], 2)
        res["peak_torch_source"] = "torch max allocated over the run"
    else:  # panoworld
        g = os.path.join(run, "gpu_views", "views_gpu.json")
        if os.path.exists(g):
            vg = load(g)["view_ms"]
            res["view_ms"] = {"median": vg["median"], "p95": vg["p95"], "device": "GPU"}
            res["view_note"] = "re-timed on the GPU (apptainer/panoworld/views_gpu.py); the CPU times are discarded"
        else:
            res["view_ms"] = None
            res["view_note"] = "CPU view times discarded (user, 2026-11-29); GPU re-timing pending"
        q = bench_json("panoworld_quickstart", job)
        if q is None:                                          # the profiler's own copy
            hits = glob.glob(os.path.join(REPO, "outputs", "panoworld", "benchmarks", f"panoworld_quickstart-*-{job}_*.json"))
            if not hits:
                raise SkipRun(f"no PanoWorld profile JSON for job {job}")
            q = load(hits[0])
        # Generation = process wall time minus the start-up before the first model load and minus every
        # model-loading interval (merged where they nest).
        loads = sorted((l["start_s"], l["start_s"] + l["s"]) for l in q["loads"] if "load" in l["name"])
        merged = []
        for a, b in loads:
            if merged and a <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], b)
            else:
                merged.append([a, b])
        load_s = sum(b - a for a, b in merged)
        startup = loads[0][0] if loads else 0.0
        res["generation_s"] = round(q["wall_s"] - startup - load_s, 1)
        res["generation_note"] = (f"process wall time {q['wall_s']} s minus {startup:.1f} s of start-up before the "
                                  f"first model load and {load_s:.1f} s of model loading (incl. SigLIP2 load+encode)")
        peaks = [v for v in q["peak_vram_gib"]["torch_max_allocated_by_phase"].values()]
        peaks += [l["torch_peak_alloc_gib"] for l in q["loads"] if "torch_peak_alloc_gib" in l]
        res["peak_torch_gib"] = round(max(peaks), 2)
        res["peak_torch_source"] = "max over the generation phases and model loads"
    res.update({"mode": "pre-generated", "frames": n,
                "latency_note": "head input to image output = the view's compute time (one view per head pose)",
                "display_10hz": [{"t": round(m["t"][i], 4), "index": i} for i in range(0, n, 3)]})


def analyse(run):
    run = os.path.normpath(run)
    base = os.path.basename(run)
    kind = KIND.get(base) or next((k for k in sorted(KIND, key=len, reverse=True) if base.startswith(k + "-")), None)
    if kind is None:
        raise SkipRun(f"{run}: unknown model folder")
    tag = os.path.basename(os.path.dirname(run))
    job = re.findall(r"(\d{6,})$", tag)
    job = job[0] if job else None
    res = {"model": kind, "config": os.path.basename(os.path.dirname(os.path.dirname(run))), "run": tag,
           "job": job, "trace": (re.findall(r"-(alyx-[a-z0-9-]+?)-\d{6,}$", tag) or ["alyx-p43-0500"])[0]}
    if kind in NATIVE_FPS:
        streaming(kind, run, res)
    else:
        pregenerated(kind, run, res, job)
    with open(os.path.join(run, "comparable.json"), "w") as f:
        json.dump(res, f, indent=1)
    brief = {k: res.get(k) for k in ("model", "config", "run", "latency_s", "effective_fps", "at_cap",
                                     "generation_s", "view_ms", "peak_torch_gib")}
    print(json.dumps(brief))


def table(paths):
    order = ["panoworld", "hyworld-qwen", "worldmirror", "moverse", "matrix-game-2", "matrix-game-4"]
    cfgs = ["RTX-5080", "A100-40GB", "A100-80GB", "H100-NVL"]
    rows = [load(p) | {"_dir": os.path.dirname(p)} for p in paths]
    rows.sort(key=lambda r: (order.index(r["model"]), cfgs.index(r["config"]) if r["config"] in cfgs else 9))
    print("| Model | Config | Run | Latency, head → on screen: median (p95) | Effective fps (cap) | "
          "Generation | Peak memory (PyTorch) | Warp error at 10 Hz: mean / median / p95 (pairs showing a held frame) |")
    print("|---|---|---|---|---|---|---|---|")
    for r in rows:
        s10 = os.path.join(r["_dir"], "display10hz", "stability", "summary.json")
        st = load(s10)["warp_error"] if os.path.exists(s10) else None
        src = [x["index"] for x in r["display_10hz"]]
        held = sum(a == b for a, b in zip(src, src[1:])) / max(len(src) - 1, 1)
        stab = (f"{st['mean']:.4f} / {st['median']:.4f} / {st['p95']:.4f} ({100 * held:.0f}% held)" if st
                else "pending")
        if r["mode"] == "streaming":
            lat = f"{1000 * r['latency_s']['median']:.0f} ms ({1000 * r['latency_s']['p95']:.0f})"
            eff = f"{r['effective_fps']:.1f} of {r['native_fps']:g} ({'at the cap' if r['at_cap'] else 'below'})"
            gen = "—"
        else:
            v = r.get("view_ms")
            lat = f"{v['median']:.2f} ms ({v['p95']:.2f}) per view, GPU" if v else "pending (GPU re-timing)"
            eff = "—"
            gen = f"{r['generation_s']:.1f} s"
        print(f"| {r['model']} | {r['config']} | {r['run']} | {lat} | {eff} | {gen} | {r['peak_torch_gib']:.1f} GiB | {stab} |")


def pp_table(paths):
    """results.md rows from post-processing result.json files (apptainer/postproc/postprocess.py)."""
    order = ["panoworld", "hyworld-qwen", "worldmirror", "moverse", "matrix-game-2", "matrix-game-4"]
    cfgs = ["RTX-5080", "A100-40GB", "A100-80GB", "H100-NVL", "same GPU"]
    vs = ["up2x", "interp60", "interp90", "up2x+interp60", "up2x+interp90"]
    rows = []
    for pth in paths:
        r = load(pth)
        s10 = os.path.join(os.path.dirname(pth), "stability_10hz.json")
        if not os.path.exists(s10):
            s10 = os.path.join(os.path.dirname(pth), "postproc_stability_10hz.json")
        r["_stab"] = load(s10)["warp_error"] if os.path.exists(s10) else None
        c = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(pth))), "comparable.json")
        r["_view"] = (load(c).get("view_ms") if os.path.exists(c) else None)
        rows.append(r)
    rows.sort(key=lambda r: (order.index(r["model"]), cfgs.index(r["config"]) if r["config"] in cfgs else 9,
                             vs.index(r["variant"])))
    print("| Model | Server config | Run | Variant | Latency, head → on screen: median (p95) | Before post-processing |"
          " Effective fps (cap) | Post-processing per frame (5080) | Warp error at 10 Hz (mean) |")
    print("|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        lat = r["latency_s"]
        base = r.get("base_latency_s")
        pm = r["processing_ms"]
        parts = [f"{k} {v['median']:.1f} ms" for k, v in pm.items() if v and k != "scene_check"]
        st = r["_stab"]
        base_s = ("%.0f ms" % (1000 * base["median"]) if base else
                  "%.2f ms per view" % r["_view"]["median"] if r.get("_view") else "—")
        stab_s = "%.4f" % st["mean"] if st else "pending"
        cap = "at the cap" if r["at_cap"] else "below"
        print(f"| {r['model']} | {r['config']} | {r['run']} | {r['variant']} | "
              f"{1000 * lat['median']:.0f} ms ({1000 * lat['p95']:.0f}) | {base_s} | "
              f"{r['effective_fps']:.1f} of {r['output']['fps']:g} ({cap}) | {', '.join(parts)} | {stab_s} |")


def stab_table(paths):
    """results.md rows: warping error per frame, at 10 Hz and at 5 Hz (user, 2026-12-02), from model runs'
    comparable.json and post-processing result.json / postproc_result.json files. Per frame = every frame
    the model (or the post-processing) made, in order; 10 Hz / 5 Hz = the frame on screen every 0.1 / 0.2 s
    (a held frame repeats; the share of pairs showing one is given)."""
    order = ["panoworld", "hyworld-qwen", "worldmirror", "moverse", "matrix-game-2", "matrix-game-4"]
    cfgs = ["RTX-5080", "A100-40GB", "A100-80GB", "H100-NVL", "same GPU"]
    vs = ["—", "up2x", "interp60", "interp90", "up2x+interp60", "up2x+interp90"]

    def held(idx):
        return sum(a == b for a, b in zip(idx, idx[1:])) / max(len(idx) - 1, 1)

    def summ(p):
        return load(p) if os.path.exists(p) else None

    rows = []
    for pth in paths:
        d, r = os.path.dirname(pth), load(pth)
        if os.path.basename(pth) == "comparable.json":
            idx = [x["index"] for x in r["display_10hz"]]
            rows.append({"model": r["model"], "config": r["config"], "run": r["run"], "variant": "—",
                         "pf": summ(os.path.join(d, "stability", "summary.json")),
                         "s10": summ(os.path.join(d, "display10hz", "stability", "summary.json")),
                         "s5": summ(os.path.join(d, "display5hz", "stability", "summary.json")),
                         "h10": held(idx), "h5": held(idx[::2])})
        else:
            pre = "postproc_" if os.path.basename(pth).startswith("postproc_") else ""
            shown = [f["shown"] for f in r["per_frame"]]
            idx = [x["index"] for x in on_screen_every(shown)]
            run = r["run"] if r["run"] != "live" else os.path.basename(os.path.dirname(d)) + " (live)"
            rows.append({"model": r["model"], "config": r["config"] or "same GPU", "run": run, "variant": r["variant"],
                         "pf": summ(os.path.join(d, pre + "stability_every_frame.json")),
                         "s10": summ(os.path.join(d, pre + "stability_10hz.json")),
                         "s5": summ(os.path.join(d, pre + "stability_5hz.json")),
                         "h10": held(idx), "h5": held(idx[::2])})
    rows.sort(key=lambda r: (order.index(r["model"]), cfgs.index(r["config"]) if r["config"] in cfgs else 9,
                             r["run"], vs.index(r["variant"])))

    def cell(s, extra):
        if not s:
            return "pending"
        w = s["warp_error"]
        return f"{w['mean']:.4f} / {w['median']:.4f} / {w['p95']:.4f} ({extra})"

    print("| Model | Config | Run | Variant | Per frame: mean / median / p95 (pairs, rate) | "
          "10 Hz: mean / median / p95 (held) | 5 Hz: mean / median / p95 (held) |")
    print("|---|---|---|---|---|---|---|")
    for r in rows:
        pf = r["pf"]
        pf_s = cell(pf, f"{pf['pairs']}, {pf['frame_rate_hz']:.1f} fps") if pf else "pending"
        h10, h5 = "%.0f%%" % (100 * r["h10"]), "%.0f%%" % (100 * r["h5"])
        print(f"| {r['model']} | {r['config']} | {r['run']} | {r['variant']} | {pf_s} | "
              f"{cell(r['s10'], h10)} | {cell(r['s5'], h5)} |")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--table", action="store_true", help="print the results.md table from comparable.json files")
    ap.add_argument("--pp-table", action="store_true", help="print the post-processing table from result.json files")
    ap.add_argument("--stability-table", action="store_true",
                    help="print the stability table (per frame, 10 Hz, 5 Hz) from comparable.json and result.json files")
    a = ap.parse_args()
    if a.stability_table:
        stab_table(a.paths)
    elif a.pp_table:
        pp_table(a.paths)
    elif a.table:
        table(a.paths)
    else:
        for r in a.paths:
            try:
                analyse(r)
            except SkipRun as e:
                print(f"skipped: {e}", file=sys.stderr)
            except FileNotFoundError as e:
                print(f"skipped {r}: {e.filename} missing (the run did not finish: INFEASIBLE or FAILED)", file=sys.stderr)
