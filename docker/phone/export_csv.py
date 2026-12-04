"""Export the study's results as CSV files (user, 2026-12-03), from what the runs saved.

    python3 docker/phone/export_csv.py benchmarks/csv   (kept in git: /bigtemp is volatile)

Writes into the folder given:
  summary_models.csv     one row per model run (docker/phone/comparable.py's comparable.json)
  summary_postproc.csv   one row per post-processed variant (apptainer/postproc/postprocess.py result.json)
  summary_stability.csv  one row per run or variant and sampling (per_frame, 10hz, 5hz)
  per_frame/             per run or variant: head_t, ready, shown, latency (s, head clock) per frame
  stability_pairs/       per run or variant and sampling: stability/warp_error.py's per_pair.csv
Standard library only; run on the host from the repo root.
"""
import csv
import glob
import json
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from comparable import on_screen_every  # noqa: E402

RUNS = "outputs/phone/runs"
PP = "/bigtemp/bmz5ds/postproc"
out = sys.argv[1]
for d in ("per_frame", "stability_pairs"):
    os.makedirs(os.path.join(out, d), exist_ok=True)


def load(p):
    return json.load(open(p)) if os.path.exists(p) else None


def write(name, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(os.path.join(out, name), "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)
    return len(rows)


def held(idx):
    return round(sum(a == b for a, b in zip(idx, idx[1:])) / max(len(idx) - 1, 1), 4)


def stab_rows(base, tag, summaries, pairs, h10, h5):
    rows = []
    for samp, s in summaries.items():
        s = load(s) if s else None
        if not s:
            continue
        w = s["warp_error"]
        rows.append(dict(base, sampling=samp, mean=round(w["mean"], 6), median=round(w["median"], 6),
                         p95=round(w["p95"], 6), pairs=s["pairs"], rate_hz=round(s["frame_rate_hz"], 3),
                         held_fraction={"10hz": h10, "5hz": h5}.get(samp, ""),
                         occluded_mean=round(s["occluded_fraction"]["mean"], 6)))
        if pairs.get(samp) and os.path.exists(pairs[samp]):
            shutil.copy(pairs[samp], os.path.join(out, "stability_pairs", f"{tag}__{samp}.csv"))
    return rows


models, pps, stabs = [], [], []
# ---------------------------------------------------------------- model runs
for p in sorted(glob.glob(f"{RUNS}/*/*/*/comparable.json")):
    if "/postproc-live-" in p:
        continue
    d, c = os.path.dirname(p), load(p)
    lat, v = c.get("latency_s") or {}, c.get("view_ms") or {}
    base = {"model": c["model"], "config": c["config"], "run": c["run"], "variant": ""}
    models.append(dict(base, job=c.get("job"), trace=c.get("trace"), mode=c["mode"],
                       latency_median_s=lat.get("median"), latency_p95_s=lat.get("p95"),
                       latency_mean_s=lat.get("mean"), latency_max_s=lat.get("max"),
                       effective_fps=c.get("effective_fps"), native_fps=c.get("native_fps"), at_cap=c.get("at_cap"),
                       generation_s=c.get("generation_s"), view_ms_median=v.get("median"), view_ms_p95=v.get("p95"),
                       peak_torch_gib=c.get("peak_torch_gib")))
    tag = f"{c['config']}__{c['run']}"
    if c.get("per_frame"):
        with open(os.path.join(out, "per_frame", tag + ".csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["head_t", "ready", "shown", "latency"])
            for x in c["per_frame"]:
                w.writerow([x["head_t"], x["ready"], x["shown"], round(x["shown"] - x["head_t"], 4)])
    idx = [x["index"] for x in c.get("display_10hz", [])]
    stabs += stab_rows(base, tag,
                       {s: os.path.join(d, sub, "summary.json") for s, sub in
                        [("per_frame", "stability"), ("10hz", "display10hz/stability"), ("5hz", "display5hz/stability")]},
                       {s: os.path.join(d, sub, "per_pair.csv") for s, sub in
                        [("per_frame", "stability"), ("10hz", "display10hz/stability"), ("5hz", "display5hz/stability")]},
                       held(idx), held(idx[::2]))

# ---------------------------------------------------------------- post-processed variants
found = [(p, "") for p in glob.glob(f"{RUNS}/*/*/*/postproc/*/result.json")] + \
        [(p, "postproc_") for p in glob.glob(f"{RUNS}/RTX-5080/postproc-live-*/*/postproc_result.json")]
for p, pre in sorted(found):
    d, r = os.path.dirname(p), load(p)
    v = r["variant"]
    if pre:                                    # .../RTX-5080/postproc-live-<job>/<model>-<variant>/
        live = os.path.basename(os.path.dirname(d))
        run, cfg, src, ppdir = live, "RTX-5080 (same GPU)", "same GPU", f"{PP}/RTX-5080/{live}/{r['model']}/{v}"
    else:                                      # .../<config>/<run>/<model>/postproc/<variant>/
        mdir = os.path.dirname(os.path.dirname(d))
        rel = os.path.relpath(mdir, RUNS)
        run, cfg, src, ppdir = r["run"], r["config"], "replay to RTX-5080", f"{PP}/{rel}/{v}"
    lat, b, pm = r["latency_s"], r.get("base_latency_s") or {}, r["processing_ms"]
    base = {"model": r["model"], "config": cfg, "run": run, "variant": v}
    pps.append(dict(base, source=src, gpu=r.get("gpu"), latency_median_s=lat["median"], latency_p95_s=lat["p95"],
                    latency_mean_s=lat["mean"], latency_max_s=lat["max"], base_latency_median_s=b.get("median"),
                    effective_fps=r["effective_fps"], output_fps=r["output"]["fps"], at_cap=r["at_cap"],
                    input_frames=r["input"]["frames"], output_frames=r["output"]["frames"],
                    interpolated_frames=r["output"]["interpolated"],
                    output_width=r["output"]["size"][0], output_height=r["output"]["size"][1],
                    upscale_ms_median=(pm.get("upscale") or {}).get("median"),
                    interp_ms_median=(pm.get("interp") or {}).get("median"),
                    scene_check_ms_median=(pm.get("scene_check") or {}).get("median"),
                    peak_torch_gib=r["peak_torch_gib"]))
    tag = f"{cfg.split(' ')[0]}__{run}__{v}"
    with open(os.path.join(out, "per_frame", tag + ".csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["head_t", "ready", "shown", "latency", "kind", "compute_ms"])
        for x in r["per_frame"]:
            w.writerow([x["head_t"], x["ready"], x["shown"], round(x["shown"] - x["head_t"], 4), x["kind"], x["ms"]])
    idx = [x["index"] for x in on_screen_every([x["shown"] for x in r["per_frame"]])]
    stabs += stab_rows(base, tag,
                       {"per_frame": os.path.join(d, pre + "stability_every_frame.json"),
                        "10hz": os.path.join(d, pre + "stability_10hz.json"),
                        "5hz": os.path.join(d, pre + "stability_5hz.json")},
                       {"per_frame": f"{ppdir}/every_frame/stability/per_pair.csv",
                        "10hz": f"{ppdir}/display10hz/stability/per_pair.csv",
                        "5hz": f"{ppdir}/display5hz/stability/per_pair.csv"},
                       held(idx), held(idx[::2]))

print(f"summary_models.csv: {write('summary_models.csv', models)} rows; "
      f"summary_postproc.csv: {write('summary_postproc.csv', pps)} rows; "
      f"summary_stability.csv: {write('summary_stability.csv', stabs)} rows; "
      f"per_frame/: {len(os.listdir(os.path.join(out, 'per_frame')))} files; "
      f"stability_pairs/: {len(os.listdir(os.path.join(out, 'stability_pairs')))} files")
