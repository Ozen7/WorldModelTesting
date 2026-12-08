# Matrix-Game 2.0 (universal distilled model): interactive streaming inference.
# The recipe of the public image nozer7/matrix-game-2:2026-10-25, which apptainer/setup.sh pulls as
# matrix-game-2.sif. Kept as the record of how that image was made; the servers have no Docker.
# Built (on a machine with Docker) from the repo root with
#   docker buildx build -f apptainer/matrix-game-2/Dockerfile --build-context docker=apptainer \
#     --build-context matrix-game=Matrix-Game -t nozer7/matrix-game-2:<date> Matrix-Game/Matrix-Game-2
# Weights are mounted at /weights/Matrix-Game-2.0 and outputs are written to /outputs.
FROM nvidia/cuda:12.8.1-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential ca-certificates ffmpeg git libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.8.12 /uv /usr/local/bin/uv
ENV UV_NO_CACHE=1 \
    UV_PYTHON_INSTALL_DIR=/opt/python \
    VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:$PATH \
    PYTHONUNBUFFERED=1
RUN uv venv --python 3.10 /opt/venv

RUN uv pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128 \
    && python -c "import torch; assert torch.compiled_with_cxx11_abi()"
RUN uv pip install "https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/flash_attn-2.8.3+cu12torch2.7cxx11abiTRUE-cp310-cp310-linux_x86_64.whl"

# Official requirements minus TensorRT/pycuda (only used by the optional VAE->TensorRT
# export tools) and openai/CLIP (never imported), pinned to the tested versions in
# apptainer/matrix-game-2/requirements.lock.txt (the build context named "docker", above).
COPY requirements.txt /tmp/requirements.txt
COPY --from=docker matrix-game-2/requirements.lock.txt /tmp/constraints.txt
RUN grep -vE '^(nvidia-pyindex|nvidia-tensorrt|pycuda|git\+https://github.com/openai/CLIP)' /tmp/requirements.txt > /tmp/requirements.docker.txt \
    && uv pip install -r /tmp/requirements.docker.txt -c /tmp/constraints.txt

WORKDIR /app
COPY . /app
# The MIT license lives at the Matrix-Game repo root, outside this build context.
COPY --from=matrix-game LICENSE /app/LICENSE

# torch.compile / Triton caches live on a named volume so warm-up is paid once.
ENV TORCHINDUCTOR_CACHE_DIR=/cache/inductor \
    TRITON_CACHE_DIR=/cache/triton \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# The upstream default of 360 latent frames stalls a 16 GB card (VRAM fills up on the
# first step); 60 frames (~19 steps per session) peaks at 13.75 GiB.
CMD ["python", "inference_streaming.py", \
     "--config_path", "configs/inference_yaml/inference_universal.yaml", \
     "--checkpoint_path", "/weights/Matrix-Game-2.0/base_distilled_model/base_distill.safetensors", \
     "--pretrained_model_path", "/weights/Matrix-Game-2.0", \
     "--output_folder", "/outputs", \
     "--max_num_output_frames", "60"]
