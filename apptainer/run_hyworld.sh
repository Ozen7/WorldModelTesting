#!/usr/bin/env bash
# Run HY-Pano 2.0 (HY-World 2.0's panorama stage, Qwen-Image-Edit backend) with Apptainer:
# the counterpart of the `hyworld-pano` Compose service. See docs/hyworld-generation.md.
#
#   apptainer/run_hyworld.sh hyworld-pano <command…>   starts in /app/hyworld2/panogen
#   apptainer/run_hyworld.sh download pano             pinned weights (58.6 GB) into the HF cache
#
# The GPU is shared: wrap GPU commands in `flock /bigtemp/bmz5ds/gpu.lock …`.
#
# Mounts: the Hugging Face cache HYWORLD_HF_CACHE at /root/.cache/huggingface, inside a
# writable home HYWORLD_HOME at /root (so nothing lands in the real home directory);
# outputs/hyworld at /data; outputs/phone at /phone; apptainer/hyworld (scripts) read-only
# at /work; TMP_DIR at /tmp. Runs offline (HF_HUB_OFFLINE=1) except `download`.
set -euo pipefail
. "$(dirname "$0")/paths.sh"

service=${1:?usage: apptainer/run_hyworld.sh <hyworld-pano|download> [command…]}
shift
HYWORLD_HF_CACHE=${HYWORLD_HF_CACHE:-$WEIGHTS_DIR/hyworld-hf-cache}
HYWORLD_HOME=${HYWORLD_HOME:-$DATA_DIR/scratch/hyworld-home}
# The cache is bound inside the bound home; its mount point must exist there, because a
# read-only image without overlay support (gpusrv09, SLURM nodes) cannot create it.
mkdir -p "$HYWORLD_HF_CACHE" "$HYWORLD_HOME/.cache/huggingface" "$repo/outputs/hyworld" "$repo/outputs/phone" "$TMP_DIR"
chmod 700 "$HYWORLD_HF_CACHE"

offline=1
case $service in
  hyworld-pano) sif=$SIF_DIR/hyworld-pano.sif; pwd=/app/hyworld2/panogen ;;
  download)
    # any image with huggingface_hub will do; prefer ours
    sif=$SIF_DIR/hyworld-pano.sif; [[ -f $sif ]] || sif=$SIF_DIR/matrix-game-2.sif
    pwd=/work; offline=0
    set -- python -I /work/download_weights.py "$@" ;;
  *) echo "unknown service '$service' (hyworld-pano or download)" >&2; exit 1 ;;
esac
[[ -f $sif ]] || { echo "$sif not found; see docs/hyworld-generation.md" >&2; exit 1; }
(($#)) || { echo "no command given" >&2; exit 1; }

opts=(--nv --cleanenv --pwd "$pwd" --home "$HYWORLD_HOME:/root"
      --bind "$HYWORLD_HF_CACHE:/root/.cache/huggingface"
      --bind "$repo/outputs/hyworld:/data" --bind "$repo/outputs/phone:/phone"
      --bind "$repo/apptainer/hyworld:/work:ro" --bind "$TMP_DIR:/tmp"
      --env PYTHONNOUSERSITE=1 --env HOME=/root --env HF_HOME=/root/.cache/huggingface
      --env XDG_CACHE_HOME=/root/.cache --env TORCH_HOME=/root/.cache/torch
      --env TRITON_CACHE_DIR=/root/.cache/triton
      --env HF_HUB_OFFLINE=$offline --env TRANSFORMERS_OFFLINE=$offline --env HF_HUB_DISABLE_TELEMETRY=1)
[[ -z ${CUDA_VISIBLE_DEVICES:-} ]] || opts+=(--env "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES")
[[ -z ${PYTORCH_CUDA_ALLOC_CONF:-} ]] || opts+=(--env "PYTORCH_CUDA_ALLOC_CONF=$PYTORCH_CUDA_ALLOC_CONF")
exec apptainer exec "${opts[@]}" "$sif" "$@"
