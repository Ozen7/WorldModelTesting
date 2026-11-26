"""Temporal warping error of a frame sequence (image stability).

For each consecutive pair (I_t, I_t+1) of a sequence, in display order:

  1. forward flow F_fwd = F_t->t+1 and backward flow F_bwd = F_t+1->t with RAFT
     (torchvision raft_large, default pretrained weights, default 12 flow updates);
  2. occlusion mask by forward-backward consistency: a pixel is occluded if
         |F_fwd + W(F_bwd)|^2 > 0.01 * (|F_fwd|^2 + |W(F_bwd)|^2) + 0.5,
     where W(F_bwd) is the backward flow sampled at x + F_fwd(x);
  3. I_t+1 warped back to time t with F_fwd; the error is the mean absolute difference to I_t
     over the pixels that are not occluded, RGB in [0, 1] (averaged over the 3 channels).

Pixels whose forward flow points outside the frame cannot be warped; they are excluded too and
counted separately (out_of_frame_fraction). Before the flow, every frame is resized to a height
of --height px (default 512), keeping the aspect ratio (bilinear, antialiased).

Input: a directory of frames (PNG or JPEG) or a losslessly encoded video (--video, e.g. FFV1
or H.264 at -qp 0 in RGB; needs ffmpeg on the PATH), and, optionally, a pose/timestamp file:

  JSON  {"frames": [{"file": "000000.png", "t": 0.0, "pose": {...}}, ...]}  (or just the list)
  CSV   a header with at least "file", optionally "t" and any pose columns

The file's order is the display order (for a video, entry i is frame i and "file" is
optional). Without one, frames are taken in sorted file-name order (or the video's order) and
timestamped from --fps. Any frame rate and any sequence works (generated, upscaled,
interpolated, ...).

Output (--out): per_pair.csv (one row per pair), summary.json (mean / median / p95 of the
error, occluded fractions, native and evaluation resolution, settings, versions).

  python warp_error.py --frames run/frames --poses run/frames.json --out run/stability
  python warp_error.py --video run/frames.mkv --poses run/frames.json --out run/stability
  python warp_error.py --sanity --image run/frames/000000.png --out sanity/

--sanity runs the three checks of the plan on one real frame: identical repeated frames
(expect ~0), the frame translated by a few pixels (expect ~0: the flow compensates) and
independent uniform noise (expect high, ~1/3 for an unmasked pixel).
"""
import argparse
import csv
import json
import math
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torchvision
from PIL import Image
from torchvision.models.optical_flow import Raft_Large_Weights, raft_large

EXTS = {".png", ".jpg", ".jpeg"}


def parse():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--frames", type=Path, help="directory of frames")
    p.add_argument("--video", type=Path, help="lossless video instead of a frame directory (decoded with ffmpeg)")
    p.add_argument("--poses", type=Path, help="pose/timestamp file (JSON or CSV); its order is the display order")
    p.add_argument("--fps", type=float, help="frame rate for timestamps when there is no pose file (or it has no t)")
    p.add_argument("--out", type=Path, required=True, help="output directory")
    p.add_argument("--height", type=int, default=512, help="evaluation height in px (aspect ratio kept)")
    p.add_argument("--label", default="", help="free text stored in summary.json (model, GPU configuration, run)")
    p.add_argument("--device", default="auto", help="cuda, cpu or auto")
    p.add_argument("--torch-home", type=Path, help="where torchvision keeps the RAFT weights (default: torch's own)")
    p.add_argument("--sanity", action="store_true", help="run the sanity checks instead of a sequence")
    p.add_argument("--image", type=Path, help="real frame for --sanity (default: the first of --frames)")
    p.add_argument("--shift", type=int, nargs=2, default=(3, 2), metavar=("DX", "DY"), help="--sanity translation in px")
    return p.parse_args()


# ---------------------------------------------------------------------------------- frames

def list_frames(frames_dir, poses, fps, video=None):
    """[(path, t or None, pose dict)] in display order."""
    rows = []
    if poses:
        if poses.suffix.lower() == ".csv":
            with poses.open(newline="") as f:
                for r in csv.DictReader(f):
                    t = r.pop("t", None)
                    rows.append((r.pop("file"), float(t) if t not in (None, "") else None, r))
        else:
            d = json.loads(poses.read_text())
            for i, r in enumerate(d["frames"] if isinstance(d, dict) else d):
                rows.append((r.get("file", f"frame{i:06d}"), r.get("t"), r.get("pose", {})))
        if frames_dir is None and video:
            rows = [(Path(f), t, pose) for f, t, pose in rows]
        else:
            rows = [((frames_dir / f) if frames_dir else poses.parent / f, t, pose) for f, t, pose in rows]
    elif video:
        rows = [(Path(f"frame{i:06d}"), None, {}) for i in range(video_frames(video))]
    else:
        files = sorted(q for q in frames_dir.iterdir() if q.suffix.lower() in EXTS)
        rows = [(q, None, {}) for q in files]
    if any(t is None for _, t, _ in rows):
        if fps:
            rows = [(q, i / fps if t is None else t, pose) for i, (q, t, pose) in enumerate(rows)]
    missing = [] if video else [str(q) for q, _, _ in rows if not q.exists()]
    if missing:
        sys.exit(f"{len(missing)} frames missing, e.g. {missing[0]}")
    return rows


def load(path, height, device):
    """RGB frame as a 1x3xHxW float tensor in [0, 1], resized to the evaluation height."""
    with Image.open(path) as im:
        a = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
    x = torch.from_numpy(a).permute(2, 0, 1)[None].to(device)
    native = (x.shape[3], x.shape[2])
    if x.shape[2] != height:
        w = max(1, round(x.shape[3] * height / x.shape[2]))
        x = F.interpolate(x, size=(height, w), mode="bilinear", align_corners=False, antialias=True).clamp(0, 1)
    return x, native


def video_size(video):
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height",
                          "-of", "csv=p=0", str(video)], capture_output=True, text=True, check=True).stdout
    w, h = map(int, out.strip().split(",")[:2])
    return w, h


def video_frames(video):
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames", "-show_entries",
                          "stream=nb_read_frames", "-of", "csv=p=0", str(video)], capture_output=True, text=True,
                         check=True).stdout
    return int(out.strip().split(",")[0])


def video_reader(video, height, device, max_frames=None):
    """Yields each frame of a video like load() does (decoded to RGB24 by ffmpeg, in order)."""
    if not shutil.which("ffmpeg"):
        sys.exit("--video needs ffmpeg on the PATH")
    w, h = video_size(video)
    limit = ["-frames:v", str(max_frames)] if max_frames else []
    proc = subprocess.Popen(["ffmpeg", "-v", "error", "-i", str(video), *limit, "-f", "rawvideo", "-pix_fmt", "rgb24",
                             "-"], stdout=subprocess.PIPE)
    n = w * h * 3
    try:
        while True:
            buf = proc.stdout.read(n)
            if len(buf) < n:
                break
            a = np.frombuffer(buf, np.uint8).reshape(h, w, 3).astype(np.float32) / 255.0
            x = torch.from_numpy(a).permute(2, 0, 1)[None].to(device)
            if h != height:
                x = F.interpolate(x, size=(height, max(1, round(w * height / h))), mode="bilinear",
                                  align_corners=False, antialias=True).clamp(0, 1)
            yield x, (w, h)
    finally:
        proc.stdout.close()
        proc.wait()


# ------------------------------------------------------------------------------------ flow

class Flow:
    def __init__(self, device, torch_home=None):
        if torch_home:
            torch.hub.set_dir(str(torch_home))
        self.weights = Raft_Large_Weights.DEFAULT
        self.model = raft_large(weights=self.weights, progress=False).eval().to(device)
        self.prep = self.weights.transforms()

    @torch.no_grad()
    def __call__(self, a, b):
        """Forward (a->b) and backward (b->a) flow, each 1x2xHxW in pixels (dx, dy)."""
        h, w = a.shape[2:]
        ph, pw = (-h) % 8, (-w) % 8                        # RAFT needs sizes divisible by 8
        if ph or pw:
            a = F.pad(a, (0, pw, 0, ph), mode="replicate")
            b = F.pad(b, (0, pw, 0, ph), mode="replicate")
        x1, x2 = self.prep(torch.cat([a, b]), torch.cat([b, a]))
        flow = self.model(x1, x2)[-1][..., :h, :w]
        return flow[:1], flow[1:]


def warp(x, flow):
    """Sample x at p + flow(p) (bilinear). Returns the warped image and a mask of p + flow(p) inside the frame."""
    _, _, h, w = x.shape
    ys, xs = torch.meshgrid(torch.arange(h, device=x.device, dtype=x.dtype),
                            torch.arange(w, device=x.device, dtype=x.dtype), indexing="ij")
    gx, gy = xs + flow[:, 0], ys + flow[:, 1]
    grid = torch.stack((2 * gx / max(w - 1, 1) - 1, 2 * gy / max(h - 1, 1) - 1), dim=-1)
    out = F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=True)
    inside = (gx >= 0) & (gx <= w - 1) & (gy >= 0) & (gy <= h - 1)
    return out, inside


def pair_error(flow, a, b):
    fwd, bwd = flow(a, b)
    bwd_w, inside = warp(bwd, fwd)
    lhs = (fwd + bwd_w).pow(2).sum(1)
    rhs = 0.01 * (fwd.pow(2).sum(1) + bwd_w.pow(2).sum(1)) + 0.5
    occluded = lhs > rhs
    b_w, _ = warp(b, fwd)
    valid = ~occluded & inside
    err = (a - b_w).abs().mean(1)                          # mean over RGB
    n = valid.sum().item()
    total = valid.numel()
    n_in = inside.sum().item()
    return dict(warp_error=(err[valid].sum().item() / n) if n else float("nan"),
                valid_pixels=int(n),
                # diagnostic only (not the metric): the error without the consistency mask
                warp_error_unmasked=(err[inside].sum().item() / n_in) if n_in else float("nan"),
                occluded_fraction=occluded.float().mean().item(),
                out_of_frame_fraction=(~inside).float().mean().item(),
                masked_fraction=1 - n / total,
                mean_flow_px=fwd.pow(2).sum(1).sqrt().mean().item())


def stats(v):
    v = np.asarray([x for x in v if not math.isnan(x)], dtype=np.float64)
    if not len(v):
        return dict(mean=None, median=None, p95=None, n=0)
    return dict(mean=float(v.mean()), median=float(np.median(v)), p95=float(np.percentile(v, 95)), n=int(len(v)))


def versions(device):
    gpu = torch.cuda.get_device_name(0) if device.type == "cuda" else None
    return dict(python=platform.python_version(), torch=torch.__version__, torchvision=torchvision.__version__,
                device=str(device), gpu=gpu, raft_weights=str(Raft_Large_Weights.DEFAULT))


# ------------------------------------------------------------------------------------ main

def run_sequence(args, device, flow):
    if bool(args.frames) == bool(args.video):
        sys.exit("give --frames or --video")
    rows = list_frames(args.frames, args.poses, args.fps, args.video)
    if len(rows) < 2:
        sys.exit("need at least 2 frames")
    args.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    frames = (video_reader(args.video, args.height, device) if args.video else
              (load(q, args.height, device) for q, _, _ in rows))
    prev, native = next(frames)
    natives = {native}
    out = []
    for i in range(1, len(rows)):
        try:
            cur, nat = next(frames)
        except StopIteration:
            sys.exit(f"the video has {i} frames, the pose file {len(rows)}")
        natives.add(nat)
        if cur.shape != prev.shape:
            sys.exit(f"frame {rows[i][0]} has size {tuple(cur.shape[2:])}, expected {tuple(prev.shape[2:])}")
        r = pair_error(flow, prev, cur)
        (pa, ta, _), (pb, tb, _) = rows[i - 1], rows[i]
        out.append(dict(pair=i - 1, frame_a=pa.name, frame_b=pb.name, t_a=ta, t_b=tb, **r))
        prev = cur
    with (args.out / "per_pair.csv").open("w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(out[0]))
        wr.writeheader()
        wr.writerows(out)
    ts = [t for _, t, _ in rows if t is not None]
    dts = np.diff(ts) if len(ts) == len(rows) else []
    summary = dict(
        label=args.label, frames=len(rows), pairs=len(out),
        native_resolution=[list(n) for n in sorted(natives)],            # [width, height]
        eval_resolution=[prev.shape[3], prev.shape[2]],
        frame_rate_hz=(float(1 / np.median(dts)) if len(dts) and np.median(dts) > 0 else None),
        duration_s=(float(ts[-1] - ts[0]) if len(dts) else None),
        warp_error=stats([r["warp_error"] for r in out]),
        occluded_fraction=stats([r["occluded_fraction"] for r in out]),
        out_of_frame_fraction=stats([r["out_of_frame_fraction"] for r in out]),
        masked_fraction=stats([r["masked_fraction"] for r in out]),
        warp_error_unmasked=stats([r["warp_error_unmasked"] for r in out]),
        pairs_with_no_valid_pixels=sum(math.isnan(r["warp_error"]) for r in out),
        settings=dict(height=args.height, occlusion="|f+W(b)|^2 > 0.01(|f|^2+|W(b)|^2) + 0.5, plus out-of-frame",
                      raft_updates=12, frames=str(args.video or args.frames), poses=str(args.poses) if args.poses else None),
        versions=versions(device), seconds=round(time.time() - t0, 1))
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1))
    w = summary["warp_error"]
    print(f"{len(out)} pairs: warp error mean {w['mean']:.4f}, median {w['median']:.4f}, p95 {w['p95']:.4f}; "
          f"occluded {summary['occluded_fraction']['mean']:.3f}; {summary['seconds']} s")


def run_sanity(args, device, flow):
    if args.image or args.frames:
        path = args.image or list_frames(args.frames, args.poses, args.fps)[0][0]
        img, native = load(path, args.height, device)
    elif args.video:
        path = args.video
        img, native = next(video_reader(args.video, args.height, device, max_frames=1))
    else:
        sys.exit("--sanity needs --image, --frames or --video (a real frame)")
    dx, dy = args.shift
    m = max(abs(dx), abs(dy)) + 8
    h, w = img.shape[2:]
    a = img[..., m:h - m, m:w - m]
    b = img[..., m + dy:h - m + dy, m + dx:w - m + dx]     # content moves by (-dx, -dy)
    g = torch.Generator(device="cpu").manual_seed(0)
    noise = [torch.rand(a.shape, generator=g).to(device) for _ in range(2)]
    checks = {
        "identical": pair_error(flow, a, a.clone()),
        f"translated_{dx}_{dy}px": pair_error(flow, a, b),
        "random_noise": pair_error(flow, noise[0], noise[1]),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    res = dict(image=str(path), native_resolution=list(native), eval_resolution=[a.shape[3], a.shape[2]],
               checks=checks, versions=versions(device))
    (args.out / "sanity.json").write_text(json.dumps(res, indent=1))
    for k, r in checks.items():
        print(f"{k:>18}: warp error {r['warp_error']:.4f} over {r['valid_pixels']} px "
              f"(unmasked {r['warp_error_unmasked']:.4f}), occluded {r['occluded_fraction']:.6f}, "
              f"out of frame {r['out_of_frame_fraction']:.3f}, mean flow {r['mean_flow_px']:.2f} px")


def main():
    args = parse()
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else
                          ("cpu" if args.device == "auto" else args.device))
    torch.backends.cudnn.benchmark = False
    flow = Flow(device, args.torch_home)
    (run_sanity if args.sanity else run_sequence)(args, device, flow)


if __name__ == "__main__":
    main()
