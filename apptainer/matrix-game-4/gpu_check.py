"""Quick check that the image's torch build runs on this driver: matmul, SDPA, a Triton kernel
(one of upstream's own fused kernels) and CUDA graph capture/replay. Run under the GPU lock:

    flock /bigtemp/bmz5ds/gpu.lock apptainer/run_matrix_game_4.sh python /scripts/gpu_check.py
"""
import json
import subprocess

import torch
import torch.nn.functional as F

out = dict(torch=torch.__version__, cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
           device=torch.cuda.get_device_name(0), capability=torch.cuda.get_device_capability(0))
out["driver"] = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                               capture_output=True, text=True).stdout.strip()
dev = "cuda"
a = torch.randn(4096, 4096, device=dev, dtype=torch.bfloat16)
assert torch.isfinite(a @ a).all()
out["matmul_bf16"] = "ok"

q = torch.randn(1, 24, 4096, 128, device=dev, dtype=torch.bfloat16)
y = F.scaled_dot_product_attention(q, q, q)
ref = torch.softmax((q.float() @ q.float().transpose(-1, -2)) / 128 ** .5, -1) @ q.float()
out["sdpa_max_abs_err"] = float((y.float() - ref).abs().max())
assert out["sdpa_max_abs_err"] < 0.05

# Upstream's Triton LayerNorm+modulation kernel (matrix_game/inference/kernels.py).
from matrix_game.inference.kernels import ln_modulate  # noqa: E402
x = torch.randn(1, 1620, 3072, device=dev, dtype=torch.bfloat16)
# The kernel takes e and the modulation in BF16 (kernels.py: _modulation_strides).
e = torch.randn(1, 1, 6, 3072, device=dev, dtype=torch.bfloat16)
mod = torch.randn(1, 6, 3072, device=dev, dtype=torch.bfloat16)
z, _ = ln_modulate(x, e, mod, 1e-6, 0, 1)
m = (mod.float().unsqueeze(1) + e.float()).chunk(6, dim=2)
zr = (F.layer_norm(x.float(), (3072,), eps=1e-6).unflatten(1, (1, 1620)) * (1 + m[1]) + m[0]).flatten(1, 2)
out["triton_ln_modulate_max_rel_err"] = float((z.float() - zr).abs().max() / zr.abs().max())
assert out["triton_ln_modulate_max_rel_err"] < 0.02

# CUDA graph capture and replay.
static = torch.randn(1024, 1024, device=dev)
s = torch.cuda.Stream()
s.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(s):
    for _ in range(2):
        r = static @ static
torch.cuda.current_stream().wait_stream(s)
g = torch.cuda.CUDAGraph()
with torch.cuda.graph(g):
    r = static @ static
static.copy_(torch.eye(1024, device=dev))
g.replay()
torch.cuda.synchronize()
assert torch.allclose(r, torch.eye(1024, device=dev))
out["cuda_graph"] = "ok"
print(json.dumps(out, indent=1))
