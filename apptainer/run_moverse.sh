#!/usr/bin/env bash
# Run the MoVerse image (stage III live roaming of a Gaussian scaffold) with Apptainer.
#
#   apptainer/run_moverse.sh                  web server on 127.0.0.1:8889; tunnel with ssh -L 8889:localhost:8889
#                                             and open http://localhost:8889/moverse/
#   apptainer/run_moverse.sh <command…>       anything else, e.g. the headless driver:
#       apptainer/run_moverse.sh python - smoke --out /outputs/smoke < apptainer/moverse/headless.py
#
# On a shared GPU, wrap GPU commands in the lock: flock /bigtemp/bmz5ds/gpu.lock apptainer/run_moverse.sh …
#
# Mounts: weights read-only at /app/checkpoints (upstream's relative checkpoints/ paths);
# outputs/moverse at /outputs; outputs/phone at /phone; DATASETS_DIR read-only at /datasets;
# CACHE_DIR/moverse at /cache (Triton, Inductor, Hugging Face caches); TMP_DIR at /tmp.
# --contain keeps the home directory and the host's /tmp out of the container, so every write
# lands in one of the folders above. Paths come from apptainer/config.env (see docs/apptainer.md).
set -euo pipefail
. "$(dirname "$0")/paths.sh"

sif=$SIF_DIR/moverse.sif
out=$repo/outputs
binds=("$WEIGHTS_DIR/MoVerse:/app/checkpoints:ro" "$out/moverse:/outputs" "$out/phone:/phone"
       "$DATASETS_DIR:/datasets:ro" "$CACHE_DIR/moverse:/cache" "$TMP_DIR:/tmp")
# run_sh/run_web_server_pano_gs.sh with --host 127.0.0.1 (Apptainer shares the host network) and
# without the stage I-II paths, whose weights are not downloaded ("Create New Scene" won't work).
default=(python world_engine/server_pano_gs.py
         --config_path configs/inference/cond_inference_multi.yaml
         --scenes_config world_engine/scenes_gs.yaml
         --translation_step 0.02 --rotation_step_deg 0.05 --render_fov_deg 85
         --taehv --show_render --taehv_checkpoint checkpoints/taew2_1.pth
         --host 127.0.0.1 --port 8889)

[[ -f $sif ]] || { echo "$sif not found; build it with bash apptainer/moverse/build.sh" >&2; exit 1; }
[[ -f $WEIGHTS_DIR/MoVerse/self_forcing_video.pt ]] || {
  echo "$WEIGHTS_DIR/MoVerse is incomplete; run bash apptainer/moverse/download.sh" >&2; exit 1; }
mkdir -p "$TMP_DIR/moverse-home"
# --cleanenv keeps the host's Python/CUDA variables out; the image's own environment still applies.
opts=(--nv --cleanenv --contain --pwd /app --env PYTHONNOUSERSITE=1 --env HOME=/tmp/moverse-home
      --env XDG_CACHE_HOME=/cache/xdg --env HF_HOME=/cache/huggingface --env TORCH_HOME=/cache/torch
      --env TRITON_CACHE_DIR=/cache/triton --env TORCHINDUCTOR_CACHE_DIR=/cache/inductor
      --env MPLCONFIGDIR=/cache/matplotlib)
[[ -z ${CUDA_VISIBLE_DEVICES:-} ]] || opts+=(--env "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES")
for b in "${binds[@]}"; do
  src=${b%%:*}
  [[ $src == "$WEIGHTS_DIR"/* ]] || mkdir -p "$src"
  opts+=(--bind "$b")
done
(($#)) || set -- "${default[@]}"
exec apptainer exec "${opts[@]}" "$sif" "$@"
