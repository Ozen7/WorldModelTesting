#!/usr/bin/env bash
# One-time setup (no root): downloads Matrix-Game 2.0's and WorldMirror 2.0's weights and the Who
# Is Alyx head-motion recording, pulls matrix-game-2.sif, then checks that both images see the GPU
# and run their CUDA kernels on it (run it where there is a GPU). Build worldmirror.sif first:
# FAKEROOT=1 bash apptainer/worldmirror/build.sh. Re-running skips whatever is already in place.
# The other models: docs/apptainer.md.
set -euo pipefail
. "$(dirname "$0")/paths.sh"

echo "== weights -> $WEIGHTS_DIR (17 GB)"
bash "$repo/apptainer/download_weights.sh" all

echo "== Who Is Alyx, player 43, 2022-05-23 (80 MB, CC BY-NC-SA; docs/motion-input.md)"
alyx=$DATASETS_DIR/who-is-alyx/players/43/2022-05-23/vr-controllers.csv
mkdir -p "$(dirname "$alyx")"
[[ -f $alyx ]] || curl -fL --retry 5 -C - -o "$alyx" \
  https://downloads.hci.informatik.uni-wuerzburg.de/cschell/who-is-alyx/2f/9a88b5781adf8531f8f5252328e5db
echo "2f9a88b5781adf8531f8f5252328e5db  $alyx" | md5sum -c -

echo "== images -> $SIF_DIR"
# The public Matrix-Game 2.0 image has no GPU-specific kernels; WorldMirror's gsplat kernels are
# compiled for the GPUs listed in its .def, hence apptainer/worldmirror/build.sh.
[[ -f $SIF_DIR/matrix-game-2.sif ]] || \
  apptainer pull "$SIF_DIR/matrix-game-2.sif" docker://nozer7/matrix-game-2:2026-10-25
[[ -f $SIF_DIR/worldmirror.sif ]] || \
  { echo "$SIF_DIR/worldmirror.sif not found: run FAKEROOT=1 bash apptainer/worldmirror/build.sh first" >&2; exit 1; }

echo "== GPU check: Matrix-Game 2.0 image"
"$repo/apptainer/run.sh" matrix-game-2 python - <<'EOF'
import torch
from flash_attn import flash_attn_func
q = torch.randn(1, 256, 8, 64, device="cuda", dtype=torch.bfloat16)
assert flash_attn_func(q, q, q).isfinite().all()
props = torch.cuda.get_device_properties(0)
print(f"[ok] {props.name}, {props.total_memory / 2**30:.0f} GiB, sm_{props.major}{props.minor}, "
      f"torch {torch.__version__}, flash-attn runs")
EOF

echo "== GPU check: WorldMirror 2.0 image"
"$repo/apptainer/run.sh" worldmirror python - <<'EOF'
import torch
from flash_attn import flash_attn_func
from gsplat import rasterization
dev = "cuda"
q = torch.randn(1, 256, 8, 64, device=dev, dtype=torch.bfloat16)
assert flash_attn_func(q, q, q).isfinite().all()
n = 200    # a tiny scene
means = torch.randn(n, 3, device=dev) * 0.5 + torch.tensor([0.0, 0.0, 4.0], device=dev)
quats = torch.nn.functional.normalize(torch.randn(n, 4, device=dev), dim=-1)
scales = torch.full((n, 3), 0.05, device=dev)
opacities = torch.full((n,), 0.8, device=dev)
colors = torch.rand(n, 3, device=dev)
ks = torch.tensor([[100.0, 0, 32], [0, 100.0, 32], [0, 0, 1]], device=dev)[None]
img, alpha, _ = rasterization(means, quats, scales, opacities, colors, torch.eye(4, device=dev)[None], ks, 64, 64)
assert img.shape == (1, 64, 64, 3) and alpha.sum() > 0
print(f"[ok] {torch.cuda.get_device_name(0)}: flash-attn and gsplat kernels run")
EOF

echo "[done] next: docs/apptainer.md"
