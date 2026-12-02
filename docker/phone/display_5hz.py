"""Write what is on screen every 0.2 s (5 Hz) of a run, for stability/warp_error.py.

The 5 Hz marks are every other 10 Hz mark (t = 0, 0.2, 0.4, ... since the first frame was shown),
so the frames are taken from the run's 10 Hz video: <dir>/display10hz/lossless.mkv and lossless.json
(docker/phone/display_10hz.py for a model run, apptainer/postproc/postprocess.py for a post-processed
variant) -> <dir>/display5hz/lossless.mkv (FFV1, RGB: the same pixels) and lossless.json. A held
frame repeats, as at 10 Hz. Needs ffmpeg and numpy (any of the images has both), paths as the
container sees them:

    apptainer/run.sh postproc python - /phone/runs/<config>/<run>/<model> < docker/phone/display_5hz.py
    apptainer/run.sh postproc python - /pp/<config>/<run>/<model>/<variant> < docker/phone/display_5hz.py
"""
import json
import os
import subprocess
import sys

run = sys.argv[1]
d10, d5 = os.path.join(run, "display10hz"), os.path.join(run, "display5hz")
j10 = json.load(open(os.path.join(d10, "lossless.json")))
w, h = j10["size"]
keep = j10["frames"][::2]
assert all(abs(f["t"] - 0.2 * k) < 2e-3 for k, f in enumerate(keep)), "10 Hz marks are not 0.1 s apart"
os.makedirs(d5, exist_ok=True)
dec = subprocess.Popen(["ffmpeg", "-v", "quiet", "-i", os.path.join(d10, "lossless.mkv"), "-f", "rawvideo",
                        "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
enc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
                        "-r", "5", "-i", "-", "-c:v", "ffv1", "-level", "3", "-g", "1", "-pix_fmt", "bgr0",
                        os.path.join(d5, "lossless.mkv")], stdin=subprocess.PIPE)
n, written = w * h * 3, 0
for k in range(len(j10["frames"])):
    buf = dec.stdout.read(n)
    if len(buf) < n:
        sys.exit(f"{d10}/lossless.mkv: {k} frames, its lossless.json lists {len(j10['frames'])}")
    if k % 2 == 0:
        enc.stdin.write(buf)
        written += 1
enc.stdin.close()
dec.stdout.close()
dec.wait()
assert enc.wait() == 0, "ffmpeg failed"
json.dump(dict({k: v for k, v in j10.items() if k != "frames"}, fps=5,
               notes="every other frame of ../display10hz (the frame on screen every 0.2 s); " + j10.get("notes", ""),
               frames=keep),
          open(os.path.join(d5, "lossless.json"), "w"), indent=1)
srcs = [f["source"] for f in keep]
print(f"{d5}/lossless.mkv: {written} frames ({len(set(srcs))} distinct; "
      f"{sum(a == b for a, b in zip(srcs, srcs[1:]))} of {len(srcs) - 1} pairs show a held frame)")
