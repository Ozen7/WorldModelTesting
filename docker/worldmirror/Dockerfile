# HY-World 2.0 / WorldMirror 2.0: photos or video -> 3D Gaussian splats, viewed in Gradio.
# Build context is HY-World-2.0 (see docker/compose.yaml); weights are mounted at
# /weights/HY-World-2.0 and the app serves on port 8081.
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
    PYTHONUNBUFFERED=1 \
    GRADIO_ANALYTICS_ENABLED=False
RUN uv venv --python 3.11 /opt/venv

RUN uv pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128 \
    && python -c "import torch; assert torch.compiled_with_cxx11_abi()"
RUN uv pip install "https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/flash_attn-2.8.3+cu12torch2.7cxx11abiTRUE-cp311-cp311-linux_x86_64.whl"

# Only what worldrecon imports. The shared requirements.txt also covers worldgen
# (e.g. cupy, which builds from source). Versions follow requirements.txt where it
# pins them; the app uses moviepy.editor (1.x) and Gradio 5 launch options. Everything
# is held to the tested versions in docker/worldmirror/requirements.lock.txt.
COPY --from=docker worldmirror/requirements.lock.txt /tmp/constraints.txt
RUN uv pip install -c /tmp/constraints.txt \
        numpy==1.26.4 opencv-python==4.10.0.84 matplotlib==3.10.3 scipy==1.14.1 \
        pycolmap==3.10.0 moviepy==1.0.3 "gradio>=5,<6" \
        einops huggingface_hub omegaconf onnxruntime pillow-heif plyfile requests \
        safetensors tqdm trimesh \
        ninja setuptools wheel

# The repo's gsplat variant compiles CUDA kernels at install time (8.0 = A100, 8.9 = RTX 40,
# 9.0 = H100, 12.0 = RTX 50; the last two added 2026-11-16).
# Its GLM submodule is not vendored, so fetch the commit upstream gsplat v1.5.3 pins.
# apptainer/worldmirror.def repeats these steps; keep the two in sync.
ARG TORCH_CUDA_ARCH_LIST="8.0;8.9;9.0;12.0"
COPY hyworld2/worldgen/third_party/gsplat_maskgaussian /opt/gsplat
RUN git init -q /opt/gsplat/gsplat/cuda/csrc/third_party/glm \
    && git -C /opt/gsplat/gsplat/cuda/csrc/third_party/glm fetch -q --depth 1 \
        https://github.com/g-truc/glm.git 33b4a621a697a305bc3a7610d290677b96beb181 \
    && git -C /opt/gsplat/gsplat/cuda/csrc/third_party/glm checkout -q FETCH_HEAD \
    && cd /opt/gsplat \
    && TORCH_CUDA_ARCH_LIST="$TORCH_CUDA_ARCH_LIST" MAX_JOBS=8 \
        uv pip install --no-build-isolation -c /tmp/constraints.txt .

WORKDIR /app
COPY . /app
# Required by the HY-World 2.0 license when the image is distributed (License.txt is
# already part of the source tree).
COPY --from=docker worldmirror/NOTICE /app/NOTICE
# The app looks for skyseg.onnx in its working directory; it ships with the weights.
RUN ln -s /weights/HY-World-2.0/skyseg.onnx /app/skyseg.onnx

EXPOSE 8081
CMD ["python", "-m", "hyworld2.worldrecon.gradio_app", \
     "--pretrained_model_name_or_path", "/weights/HY-World-2.0", \
     "--host", "0.0.0.0", "--port", "8081"]
