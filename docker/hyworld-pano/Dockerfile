# HY-World 2.0 panorama generation (HY-Pano 2.0), following hyworld2/panogen/README.md:
# its own environment (Python 3.10, PyTorch 2.7.1; CUDA 12.8 wheels since 2026-11-16 for the
# RTX 5080, where upstream uses 11.8), separate from the
# worldgen image because the pins conflict (transformers 4.57 vs 5.2, numpy 2.2 vs 1.26).
# Build context is HY-World-2.0. Weights (58-169 GB) are downloaded into the mounted
# Hugging Face cache on first use. See docs/hyworld-generation.md.
FROM nvidia/cuda:12.8.1-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential ca-certificates git libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.8.12 /uv /usr/local/bin/uv
ENV UV_NO_CACHE=1 \
    UV_PYTHON_INSTALL_DIR=/opt/python \
    VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:$PATH \
    PYTHONUNBUFFERED=1
RUN uv venv --python 3.10 /opt/venv

RUN uv pip install torch==2.7.1 torchvision==0.22.1 torchaudio==2.7.1 \
        --index-url https://download.pytorch.org/whl/cu128

COPY hyworld2/panogen/requirements.txt /tmp/requirements.txt
COPY --from=docker hyworld-pano/requirements.lock.txt /tmp/constraints.txt
# peft: diffusers' load_lora_weights (the HY-Pano 2.0 LoRA) needs it, but upstream's
# panogen/requirements.txt does not list it. Same version as the worldgen requirements.
RUN uv pip install -r /tmp/requirements.txt peft==0.18.1 -c /tmp/constraints.txt

COPY hyworld2/panogen /app/hyworld2/panogen
COPY License.txt /app/License.txt
COPY --from=docker worldmirror/NOTICE /app/NOTICE
ENV HF_HOME=/root/.cache/huggingface
WORKDIR /app/hyworld2/panogen
CMD ["python", "pipeline_with_qwen_image.py", "--help"]
