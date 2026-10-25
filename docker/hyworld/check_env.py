"""Weight-free check of the HY-World generation image: each compiled extension runs a
tiny GPU op, every worldgen module imports, and each stage script answers --help.
Run from docker/:
    docker compose --profile hyworld run --rm -T hyworld python - < hyworld/check_env.py
"""
import importlib
import subprocess
import sys

import torch

sys.path[:0] = ["/app/hyworld2/worldgen", "/app"]
dev = "cuda"
results = []


def check(name, fn):
    try:
        fn()
        results.append((name, "ok", ""))
    except BaseException as e:  # noqa: BLE001 - report everything, keep going
        msg = f"{type(e).__name__}: {e}".strip().splitlines()
        results.append((name, "FAIL", msg[0][:160] if msg else type(e).__name__))


def t_torch():
    assert torch.cuda.is_available()
    print(f"torch {torch.__version__}, {torch.cuda.get_device_name(0)}")


def t_flash_attn():
    from flash_attn import flash_attn_func
    q = torch.randn(1, 16, 2, 64, device=dev, dtype=torch.float16)
    flash_attn_func(q, q, q)


def t_gsplat():
    from gsplat import rasterization
    n = 200
    means = torch.randn(n, 3, device=dev) * 0.5 + torch.tensor([0.0, 0.0, 4.0], device=dev)
    quats = torch.nn.functional.normalize(torch.randn(n, 4, device=dev), dim=-1)
    scales = torch.full((n, 3), 0.05, device=dev)
    opacities = torch.full((n,), 0.8, device=dev)
    colors = torch.rand(n, 3, device=dev)
    viewmats = torch.eye(4, device=dev)[None]
    ks = torch.tensor([[100.0, 0, 32], [0, 100.0, 32], [0, 0, 1]], device=dev)[None]
    img, alpha, _ = rasterization(means, quats, scales, opacities, colors, viewmats, ks, 64, 64)
    assert img.shape == (1, 64, 64, 3) and alpha.sum() > 0


def t_pytorch3d():
    from pytorch3d.ops import knn_points
    x = torch.rand(1, 128, 3, device=dev)
    assert knn_points(x, x, K=2).idx.shape == (1, 128, 2)


def t_fused_ssim():
    from fused_ssim import fused_ssim
    a = torch.rand(1, 3, 32, 32, device=dev, requires_grad=True)
    fused_ssim(a, a.detach()).backward()


def t_cupy():
    import cupy as cp
    from cupyx.scipy.sparse.linalg import lsmr  # noqa: F401 - used by panorama_utils
    assert int(cp.arange(10).sum()) == 45


def t_transformers_sam3():
    from transformers import Sam3VideoModel, Sam3VideoProcessor  # noqa: F401


for name, fn in [("torch+cuda", t_torch), ("flash_attn", t_flash_attn), ("gsplat (maskgaussian)", t_gsplat),
                 ("pytorch3d", t_pytorch3d), ("fused_ssim", t_fused_ssim), ("cupy", t_cupy),
                 ("transformers Sam3", t_transformers_sam3)]:
    check(name, fn)

for mod in ["recast", "spz", "nerfview", "viser", "moge.model.v2", "utils3d", "open3d", "pymeshlab",
            "zim_anything", "decord", "tensorly", "sklearn", "diffusers", "peft", "openai",
            "models.worldstereo_wrapper", "src.retrieval_wm", "src.navi_utils", "src.panorama_utils",
            "gs.extract_mesh", "hyworld2.worldrecon.pipeline"]:
    check(f"import {mod}", lambda m=mod: importlib.import_module(m))

stages = {
    "traj_generate.py --help": ["python", "traj_generate.py", "--help"],
    "traj_render.py --help": ["torchrun", "--nproc_per_node", "1", "traj_render.py", "--help"],
    "video_gen.py --help": ["torchrun", "--nproc_per_node", "1", "video_gen.py", "--help"],
    "gen_gs_data.py --help": ["torchrun", "--nproc_per_node", "1", "gen_gs_data.py", "--help"],
    "world_gs_trainer default --help": ["python", "-m", "world_gs_trainer", "default", "--help"],
    "show_gs.py --help": ["python", "show_gs.py", "--help"],
}
for name, cmd in stages.items():
    def run(cmd=cmd):
        p = subprocess.run(cmd, cwd="/app/hyworld2/worldgen", capture_output=True, text=True, timeout=600)
        if p.returncode != 0 or "usage" not in (p.stdout + p.stderr).lower():
            tail = (p.stderr or p.stdout).strip().splitlines()[-1:] or ["no output"]
            raise RuntimeError(f"exit {p.returncode}: {tail[0]}")
    check(name, run)

width = max(len(n) for n, _, _ in results)
for name, status, msg in results:
    print(f"{name:<{width}}  {status}  {msg}")
failed = sum(s != "ok" for _, s, _ in results)
print(f"\n{len(results) - failed}/{len(results)} checks passed")
sys.exit(1 if failed else 0)
