# Post-processing of the world models' frames: Real-ESRGAN 2x upscaling and RIFE 4.25 frame
# interpolation (docs/postproc.md). The same environment as apptainer/postproc.def, step for step.
# Pure PyTorch: no CUDA extensions are compiled, so the CUDA 12.8 wheels run on sm_80, 8.9, 9.0
# and 12.0. Weights and RIFE's model code are not in the image: apptainer/postproc/download.sh
# puts them under $WEIGHTS_DIR/postproc, mounted read-only at /weights/postproc.
FROM nvidia/cuda:12.8.1-runtime-ubuntu22.04
ENV DEBIAN_FRONTEND=noninteractive UV_NO_CACHE=1 UV_PYTHON_INSTALL_DIR=/opt/python \
    VIRTUAL_ENV=/opt/venv PATH=/opt/venv/bin:$PATH PYTHONUNBUFFERED=1
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl ffmpeg \
    && rm -rf /var/lib/apt/lists/*
RUN curl -LsSf https://github.com/astral-sh/uv/releases/download/0.8.12/uv-x86_64-unknown-linux-gnu.tar.gz \
        | tar -xz --strip-components=1 -C /usr/local/bin \
    && uv venv --python 3.10 /opt/venv
RUN uv pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
# spandrel: loads the Real-ESRGAN RRDBNet checkpoint without basicsr (whose torchvision import
# fails on torchvision >= 0.17).
RUN uv pip install spandrel==0.4.2 numpy==2.2.6 pillow==11.3.0
RUN mkdir -p /weights/postproc /phone /tmp
WORKDIR /app
