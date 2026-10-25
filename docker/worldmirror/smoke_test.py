"""Headless WorldMirror check: reconstruct one bundled example via the Gradio app's
own handlers and list what it wrote. Run inside the container from /app:
    docker compose exec -T worldmirror python - < worldmirror/smoke_test.py [scene_dir]
"""
import glob
import os
import sys
import time

import torch

from hyworld2.worldrecon import gradio_app as app

scene = sys.argv[1] if len(sys.argv) > 1 else "examples/worldrecon/realistic/Desk"
files = sorted(glob.glob(os.path.join(scene, "*")))
print(f"[smoke] {scene}: {len(files)} input files")

app._init_pipeline_args(pretrained_model_name_or_path="/weights/HY-World-2.0")
target_dir, _ = app.process_uploaded_files(files)

t0 = time.time()
result = app.gradio_demo(target_dir)
elapsed = time.time() - t0

print(f"[smoke] status: {result[1]}")
print(f"[smoke] gradio_demo took {elapsed:.1f}s, "
      f"peak VRAM {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")
for path in sorted(os.listdir(target_dir)):
    full = os.path.join(target_dir, path)
    if os.path.isfile(full):
        print(f"[smoke]   {path}  {os.path.getsize(full) / 2**20:.1f} MiB")
ok = result[0] and os.path.exists(os.path.join(target_dir, "gaussians.ply"))
print("[smoke] PASS" if ok else "[smoke] FAIL")
sys.exit(0 if ok else 1)
