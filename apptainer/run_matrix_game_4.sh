#!/usr/bin/env bash
# Run a command in the Matrix-Game 4.0 image (apptainer/matrix-game-4.def), with the same kind
# of mounts as apptainer/run.sh. The GPU is shared on cougar01: wrap GPU work in the lock,
#   flock /bigtemp/bmz5ds/gpu.lock apptainer/run_matrix_game_4.sh <command…>
#
#   apptainer/run_matrix_game_4.sh                      a shell in /app (upstream Matrix-Game-4)
#   apptainer/run_matrix_game_4.sh matrix-game render … upstream CLI (render, download, verify)
#   apptainer/run_matrix_game_4.sh python /scripts/session.py …   the scripts in apptainer/matrix-game-4
#   MG4_WEIGHTS_RW=1 apptainer/run_matrix_game_4.sh …   weights writable (for the download only)
#
# Mounts: weights read-only at /weights/Matrix-Game-4.0; outputs/matrix-game-4 at /outputs;
# outputs/phone at /phone; benchmarks at /benchmarks; apptainer/matrix-game-4 read-only at
# /scripts; DATASETS_DIR read-only at /datasets; CACHE_DIR/matrix-game-4 at /cache (Hugging Face,
# Triton and CUDA caches); TMP_DIR at /tmp. HOME is TMP_DIR/matrix-game-4-home, so nothing is
# written to the real home directory. Paths come from apptainer/config.env (docs/apptainer.md).
set -euo pipefail
. "$(dirname "$0")/paths.sh"

sif=$SIF_DIR/matrix-game-4.sif
out=$repo/outputs
weights=$WEIGHTS_DIR/Matrix-Game-4.0
cache=$CACHE_DIR/matrix-game-4
[[ -f $sif ]] || { echo "$sif not found; run apptainer/matrix-game-4/build.sh" >&2; exit 1; }
mkdir -p "$weights" "$cache" "$out/matrix-game-4" "$out/phone" "$TMP_DIR/matrix-game-4-home"

ro=:ro
[[ ${MG4_WEIGHTS_RW:-0} != 1 ]] || ro=
binds=("$weights:/weights/Matrix-Game-4.0$ro" "$out/matrix-game-4:/outputs" "$out/phone:/phone"
       "$repo/benchmarks:/benchmarks" "$repo/apptainer/matrix-game-4:/scripts:ro"
       "$DATASETS_DIR:/datasets:ro" "$cache:/cache" "$TMP_DIR:/tmp")

# --cleanenv keeps the host's Python/CUDA variables out; every cache is pointed at /cache.
opts=(--nv --cleanenv --pwd /app --home "$TMP_DIR/matrix-game-4-home:/home/mg4"
      --env PYTHONNOUSERSITE=1 --env HF_HOME=/cache/huggingface --env TORCH_HOME=/cache/torch
      --env XDG_CACHE_HOME=/cache/xdg --env TRITON_CACHE_DIR=/cache/triton
      --env TORCHINDUCTOR_CACHE_DIR=/cache/inductor --env CUDA_CACHE_PATH=/cache/nv
      --env MPLCONFIGDIR=/cache/matplotlib --env TMPDIR=/tmp)
[[ -z ${CUDA_VISIBLE_DEVICES:-} ]] || opts+=(--env "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES")
for b in "${binds[@]}"; do opts+=(--bind "$b"); done
(($#)) || set -- bash
exec apptainer exec "${opts[@]}" "$sif" "$@"
