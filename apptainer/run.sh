#!/usr/bin/env bash
# Run worldmirror.sif, matrix-game-2.sif or postproc.sif with the project's mounts. The SLURM jobs
# also use worldmirror.sif to run the shared scripts (scripts/, stability/), which need its pinned
# torch, torchvision and ffmpeg. The other images have their own run.sh in apptainer/<model>/.
#
#   apptainer/run.sh worldmirror                Gradio app on 127.0.0.1:8081
#   apptainer/run.sh matrix-game-2              interactive session: type actions per step
#   apptainer/run.sh <service> <command…>       anything else, e.g. python - < script.py
#
# Mounts: weights read-only at /weights/<model>; outputs/matrix-game-2 at /outputs or
# outputs/worldmirror at /app/gradio_demo_output; outputs/phone at /phone; DATASETS_DIR
# read-only at /datasets; Matrix-Game's torch.compile cache at /cache; TMP_DIR at /tmp, so temporary
# files stay off the host's /tmp. Paths come from apptainer/config.env (see docs/apptainer.md).
set -euo pipefail
. "$(dirname "$0")/paths.sh"

service=${1:?usage: apptainer/run.sh <worldmirror|matrix-game-2|postproc> [command…]}
shift
sif=$SIF_DIR/$service.sif
out=$repo/outputs
case $service in
  matrix-game-2)
    binds=("$WEIGHTS_DIR/Matrix-Game-2.0:/weights/Matrix-Game-2.0:ro" "$out/matrix-game-2:/outputs"
           "$CACHE_DIR/matrix-game-2:/cache")
    # The image's CMD, with the session length adjustable (60 fits 16 GB; upstream uses 360).
    default=(python inference_streaming.py
             --config_path configs/inference_yaml/inference_universal.yaml
             --checkpoint_path /weights/Matrix-Game-2.0/base_distilled_model/base_distill.safetensors
             --pretrained_model_path /weights/Matrix-Game-2.0 --output_folder /outputs
             --max_num_output_frames "${MG2_MAX_FRAMES:-60}") ;;
  worldmirror)
    binds=("$WEIGHTS_DIR/HY-World-2.0:/weights/HY-World-2.0:ro" "$out/worldmirror:/app/gradio_demo_output")
    # Apptainer shares the host's network, so listen on localhost only and tunnel with ssh -L.
    default=(python -m hyworld2.worldrecon.gradio_app --pretrained_model_name_or_path /weights/HY-World-2.0
             --host 127.0.0.1 --port 8081) ;;
  postproc)
    # Real-ESRGAN + RIFE (docs/plan.md, upscaling/interpolation); large outputs go to /bigtemp at /pp.
    mkdir -p "$DATA_DIR/postproc"
    binds=("$WEIGHTS_DIR/postproc:/weights/postproc:ro" "$DATA_DIR/postproc:/pp")
    default=(python --version) ;;
  *) echo "unknown service '$service' (worldmirror, matrix-game-2 or postproc)" >&2; exit 1 ;;
esac
binds+=("$out/phone:/phone" "$DATASETS_DIR:/datasets:ro" "$TMP_DIR:/tmp")

[[ -f $sif ]] || { echo "$sif not found; see docs/apptainer.md" >&2; exit 1; }
# --cleanenv keeps the host's Python/CUDA variables out; the image's own environment still applies.
# Apptainer ignores Docker's WORKDIR, hence --pwd.
opts=(--nv --cleanenv --pwd /app --env PYTHONNOUSERSITE=1)
[[ -z ${CUDA_VISIBLE_DEVICES:-} ]] || opts+=(--env "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES")
for b in "${binds[@]}"; do
  src=${b%%:*}
  if [[ $src == "$WEIGHTS_DIR"/* ]]; then
    [[ -d $src ]] || { echo "$src not found; run apptainer/setup.sh first" >&2; exit 1; }
  else
    mkdir -p "$src"
  fi
  opts+=(--bind "$b")
done
(($#)) || set -- "${default[@]}"
exec apptainer exec "${opts[@]}" "$sif" "$@"
