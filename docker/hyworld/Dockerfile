# HY-World 2.0 world generation (WorldNav -> WorldStereo 2.0 -> 3DGS), plus world
# reconstruction (WorldMirror 2.0), in the single shared environment upstream's README
# describes. Build context is HY-World-2.0 (see docker/compose.yaml). Model weights
# (~150 GB) are not in the image; the code downloads them into the mounted
# Hugging Face cache on first use. See docs/hyworld-generation.md.
FROM nvidia/cuda:12.8.1-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
# zlib1g-dev: spz v3.0.0 otherwise downloads zlib 1.3.1 from zlib.net, which now 404s.
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential ca-certificates ffmpeg git libgl1 libglib2.0-0 libgomp1 \
        libegl1 libxrender1 libxext6 libsm6 zlib1g-dev \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.8.12 /uv /usr/local/bin/uv
ENV UV_NO_CACHE=1 \
    UV_PYTHON_INSTALL_DIR=/opt/python \
    VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:$PATH \
    PYTHONUNBUFFERED=1
RUN uv venv --python 3.11 /opt/venv

RUN uv pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128 \
    && python -c "import torch; assert torch.compiled_with_cxx11_abi()"
# FlashAttention-2 (upstream's simpler option; FlashAttention-3 is for Hopper only).
RUN uv pip install "https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/flash_attn-2.8.3+cu12torch2.7cxx11abiTRUE-cp311-cp311-linux_x86_64.whl"

# requirements.txt as published, except cupy==13.6.0 (a source build) is swapped for
# the identical-version CUDA 12 wheel. tensorly and scikit-learn are imported by
# worldgen but not listed. Versions are held to docker/hyworld/requirements.lock.txt.
COPY requirements.txt /tmp/requirements.txt
COPY --from=docker hyworld/requirements.lock.txt /tmp/constraints.txt
RUN sed 's/^cupy==/cupy-cuda12x==/' /tmp/requirements.txt > /tmp/requirements.docker.txt \
    && uv pip install -r /tmp/requirements.docker.txt tensorly scikit-learn -c /tmp/constraints.txt

# CUDA extensions are compiled for A100 (8.0), RTX 30/40 (8.6/8.9) and H100/H20 (9.0).
ARG TORCH_CUDA_ARCH_LIST="8.0;8.6;8.9;9.0"
ENV TORCH_CUDA_ARCH_LIST=$TORCH_CUDA_ARCH_LIST \
    MAX_JOBS=8 \
    FORCE_CUDA=1

# requirements_git.txt (source builds; spz needs CMake). pytorch3d is unpinned upstream,
# so pin it here.
COPY requirements_git.txt /tmp/requirements_git.txt
RUN sed 's|pytorch3d.git$|pytorch3d.git@204fe5831b3a5bbe079f09d72afb4515178f8892|' /tmp/requirements_git.txt \
        > /tmp/requirements_git.docker.txt \
    && uv pip install cmake ninja -c /tmp/constraints.txt \
    && uv pip install --no-build-isolation -r /tmp/requirements_git.docker.txt -c /tmp/constraints.txt

# gsplat variant with MaskGaussian; its GLM submodule is not vendored, so fetch the
# commit upstream gsplat v1.5.3 pins.
COPY hyworld2/worldgen/third_party/gsplat_maskgaussian /opt/gsplat
RUN git init -q /opt/gsplat/gsplat/cuda/csrc/third_party/glm \
    && git -C /opt/gsplat/gsplat/cuda/csrc/third_party/glm fetch -q --depth 1 \
        https://github.com/g-truc/glm.git 33b4a621a697a305bc3a7610d290677b96beb181 \
    && git -C /opt/gsplat/gsplat/cuda/csrc/third_party/glm checkout -q FETCH_HEAD \
    && cd /opt/gsplat && uv pip install --no-build-isolation -c /tmp/constraints.txt .

# Recast navmesh extension. recastnavigation is a git submodule of HY-World-2.0; fetch
# the commit it pins so the build does not depend on the submodule being checked out.
COPY hyworld2/worldgen/third_party/navmesh /opt/navmesh
RUN git init -q /opt/recastnavigation \
    && git -C /opt/recastnavigation fetch -q --depth 1 \
        https://github.com/recastnavigation/recastnavigation.git 9f4ce64458dfae86e1239c525ddc219c4e9e06f1 \
    && git -C /opt/recastnavigation checkout -q FETCH_HEAD \
    && cd /opt/navmesh && RECAST_PATH=/opt/recastnavigation \
        uv pip install --no-build-isolation -c /tmp/constraints.txt .

COPY . /app
COPY --from=docker worldmirror/NOTICE /app/NOTICE
COPY --chmod=755 --from=docker hyworld/run_worldgen.sh /usr/local/bin/run_worldgen
ENV HF_HOME=/root/.cache/huggingface
WORKDIR /app/hyworld2/worldgen
CMD ["run_worldgen", "--help"]
