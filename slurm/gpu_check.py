"""Quick GPU check of one image on whatever node the job landed on (no model weights).

Prints the GPU, the torch build and the CUDA architectures it ships kernels for, then runs a
bf16 matmul, SDPA and grid_sample on the GPU. With --gsplat it also rasterizes a few Gaussians
with gsplat, whose kernels are compiled into the image for fixed architectures (moverse.sif:
8.0 only), so this is what fails on a GPU the image was not built for.

    apptainer/moverse/run.sh python - --gsplat < slurm/gpu_check.py
"""
import sys

import torch
import torch.nn.functional as F

cc = torch.cuda.get_device_capability(0)
arch = f"sm_{cc[0]}{cc[1]}"
archs = torch.cuda.get_arch_list()
print(f"[gpu] {torch.cuda.get_device_name(0)}, {torch.cuda.get_device_properties(0).total_memory / 2**30:.0f} GiB, "
      f"{arch}; torch {torch.__version__}, CUDA {torch.version.cuda}, kernels for {' '.join(archs)}")
# A cubin for sm_XY runs on sm_XZ with Z >= Y (same major); PTX (compute_XY) JIT-compiles upward.
ok = any(a == f"sm_{cc[0]}{m}" for a in archs for m in range(cc[1] + 1)) or any(
    a.startswith("compute_") and (int(a[8:-1]), int(a[-1])) <= cc for a in archs)
if not ok:
    print(f"[warn] torch has no kernels that run on {arch}")
x = torch.randn(1024, 1024, device="cuda", dtype=torch.bfloat16)
assert (x @ x).isfinite().all()
q = torch.randn(1, 8, 256, 64, device="cuda", dtype=torch.bfloat16)
assert F.scaled_dot_product_attention(q, q, q).isfinite().all()
img = torch.rand(1, 3, 64, 128, device="cuda")
grid = torch.rand(1, 32, 32, 2, device="cuda") * 2 - 1
assert F.grid_sample(img, grid, align_corners=False).isfinite().all()
print("[ok] matmul, SDPA, grid_sample")

# flash-attn ships prebuilt kernels for fixed architectures; models use it whenever it is installed.
try:
    import flash_attn
    from flash_attn import flash_attn_func
except ImportError:
    pass
else:
    qf = torch.randn(1, 256, 8, 64, device="cuda", dtype=torch.bfloat16)
    out = flash_attn_func(qf, qf, qf, causal=True)
    torch.cuda.synchronize()
    assert out.isfinite().all()
    print(f"[ok] flash-attn {flash_attn.__version__} on {arch}")

if "--gsplat" in sys.argv:
    import gsplat
    from gsplat import rasterization
    n = 2000
    g = torch.Generator(device="cuda").manual_seed(0)
    means = torch.randn(n, 3, device="cuda", generator=g) * 0.5 + torch.tensor([0.0, 0.0, 4.0], device="cuda")
    quats = F.normalize(torch.randn(n, 4, device="cuda", generator=g), dim=-1)
    scales = torch.rand(n, 3, device="cuda", generator=g) * 0.05
    opacities = torch.rand(n, device="cuda", generator=g)
    colors = torch.rand(n, 3, device="cuda", generator=g)
    viewmats = torch.eye(4, device="cuda")[None]
    Ks = torch.tensor([[300.0, 0, 160], [0, 300.0, 120], [0, 0, 1]], device="cuda")[None]
    rgb, alpha, _ = rasterization(means, quats, scales, opacities, colors, viewmats, Ks, 320, 240)
    torch.cuda.synchronize()
    assert rgb.isfinite().all() and alpha.max() > 0
    print(f"[ok] gsplat {gsplat.__version__} rasterization on {arch}")
