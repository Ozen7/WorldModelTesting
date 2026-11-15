"""Quick check of panoworld.sif on the GPU, without loading any model weights.

    flock /bigtemp/bmz5ds/gpu.lock apptainer/run_panoworld.sh python - < apptainer/panoworld/check_gpu.py

Runs flash-attn on the GPU, imports transformer-engine, natten and decord, and checks that every
weight file generate_pano.py --v3 will ask for resolves offline (HF_HUB_OFFLINE=1).
"""
import os

import torch
from flash_attn import flash_attn_func

props = torch.cuda.get_device_properties(0)
q = torch.randn(1, 256, 8, 64, device="cuda", dtype=torch.bfloat16)
assert flash_attn_func(q, q, q).isfinite().all()
print(f"[ok] {props.name}, {props.total_memory / 2**30:.0f} GiB, sm_{props.major}{props.minor}, "
      f"torch {torch.__version__} (CUDA {torch.version.cuda}), flash-attn runs")

for mod in ("transformer_engine", "natten", "decord", "transformers", "cv2"):
    try:
        m = __import__(mod)
        print(f"[ok] import {mod} {getattr(m, '__version__', '')}")
    except Exception as e:  # report, don't stop: not every module is used by generate_pano.py
        print(f"[warn] import {mod}: {type(e).__name__}: {e}")

# Every checkpoint the --v3 path asks checkpoint_db.py for, resolved offline from the bound cache.
from cosmos_predict2._src.imaginaire.utils.checkpoint_db import get_checkpoint_path  # noqa: E402
from cosmos_predict2.config import DEFAULT_CHECKPOINT  # noqa: E402

assert os.environ.get("HF_HUB_OFFLINE") == "1"
paths = {
    "base DiT (2B/post-trained)": DEFAULT_CHECKPOINT.path,
    "text encoder (Cosmos-Reason1-7B)": get_checkpoint_path(
        "s3://bucket/cosmos_reasoning1/sft_exp700/sft_exp721-1_qwen7b_tl_721_5vs5_s3_balanced_n32_resume_16k/checkpoints/iter_000016000/model"),
    "Qwen processor": get_checkpoint_path("s3://bucket/cosmos_reasoning1/pretrained/Qwen_tokenizer/Qwen/Qwen2.5-VL-7B-Instruct/"),
    "Wan2.1 VAE (tokenizer.pth)": get_checkpoint_path("s3://bucket/cosmos_diffusion_v2/pretrain_weights/tokenizer/wan2pt1/Wan2.1_VAE.pth"),
}
from huggingface_hub import hf_hub_download  # noqa: E402

paths["SigLIP2 (main)"] = hf_hub_download("google/siglip2-so400m-patch14-384", "model.safetensors")
paths["PanoWorld EMA"] = "/weights/PanoWorld/panoworld_main/model_ema_bf16.pt"
for k, v in paths.items():
    assert os.path.exists(v), (k, v)
    print(f"[ok] {k}: {v}")
