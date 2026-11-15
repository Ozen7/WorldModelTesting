#!/usr/bin/env bash
# Run the PanoWorld image (apptainer/panoworld.def) with the project's mounts, like
# apptainer/run.sh does for the other models. Starts in /workspace (the PanoWorld repo).
#
#   apptainer/run_panoworld.sh                          upstream's quick-start (lobby demo, 512x1024, 93 frames)
#   apptainer/run_panoworld.sh python generate_pano.py --help
#   apptainer/run_panoworld.sh python - [args] < script.py
#
# GPU commands go through the shared lock on cougar01:
#   flock /bigtemp/bmz5ds/gpu.lock apptainer/run_panoworld.sh ...
#
# Mounts: $WEIGHTS_DIR/PanoWorld read-only at /weights/PanoWorld (checkpoint, HF cache, local_checkpoints);
# outputs/panoworld at /outputs; outputs/phone at /phone; DATASETS_DIR read-only at /datasets;
# $CACHE_DIR/panoworld at /cache (Triton, torch, XDG caches) and as $HOME; TMP_DIR at /tmp.
# The image sets HF_HUB_OFFLINE=1: nothing is downloaded at run time (apptainer/panoworld/fetch_weights.sh does that).
set -euo pipefail
. "$(dirname "$0")/paths.sh"

sif=$SIF_DIR/panoworld.sif
out=$repo/outputs
weights=$WEIGHTS_DIR/PanoWorld
cache=$CACHE_DIR/panoworld
[[ -f $sif ]] || { echo "$sif not found; FAKEROOT=1 bash apptainer/panoworld/build.sh" >&2; exit 1; }
[[ -d $weights ]] || { echo "$weights not found; bash apptainer/panoworld/fetch_weights.sh" >&2; exit 1; }
mkdir -p "$out/panoworld" "$out/phone" "$cache/home" "$cache/triton" "$cache/torch" "$cache/xdg" "$TMP_DIR"

opts=(--nv --cleanenv --pwd /workspace --home "$cache/home"
      --bind "$weights:/weights/PanoWorld:ro" --bind "$out/panoworld:/outputs" --bind "$out/phone:/phone"
      --bind "$DATASETS_DIR:/datasets:ro" --bind "$cache:/cache" --bind "$TMP_DIR:/tmp"
      --env PYTHONNOUSERSITE=1 --env TRITON_CACHE_DIR=/cache/triton --env TORCH_HOME=/cache/torch
      --env XDG_CACHE_HOME=/cache/xdg --env MPLCONFIGDIR=/cache/xdg/matplotlib)
[[ -z ${CUDA_VISIBLE_DEVICES:-} ]] || opts+=(--env "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES")
[[ -z ${PYTORCH_CUDA_ALLOC_CONF:-} ]] || opts+=(--env "PYTORCH_CUDA_ALLOC_CONF=$PYTORCH_CUDA_ALLOC_CONF")

# Upstream's quick-start (README "Quick start" step 4), with this machine's paths.
default=(python generate_pano.py
  --input_path assets/panotest/lobby.png
  --prompt "$(cat "$repo/PanoWorld/assets/panotest/lobby.txt")"
  --pano_prompt "A 360-degree equirectangular view of a modern apartment lobby with warm ambient lighting, wooden panels, checkered tile floor, and a central glass entrance door."
  --output_dir /outputs/lobby_demo
  --finetune_checkpoint /weights/PanoWorld/panoworld_main/model_ema_bf16.pt
  --resolution 512,1024 --num_frames 93 --guidance 7 --num_steps 35 --seed 42
  --equirect_rope --num_input_frames 1
  --fov_x 90.0 --yaw 0.0 --pitch 0.0 --roll 0.0 --i2v_resolution 480,640
  --use_clip --v3 --disable_guardrails --offload_diffusion_model)
(($#)) || set -- "${default[@]}"
exec apptainer exec "${opts[@]}" "$sif" "$@"
