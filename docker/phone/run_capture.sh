#!/usr/bin/env bash
# Run a prepared phone capture through WorldMirror 2.0 and Matrix-Game 2.0.
#   bash phone/run_capture.sh <name>     (from docker/; <name> is a folder in outputs/phone/)
# Prepare the capture first with phone/prepare_capture.py. Superseded by the motion-trace
# approach (docs/motion-input.md); kept as the record of the ARKitScenes run.
# Results land next to the inputs:
#   outputs/phone/<name>/worldmirror/with-poses/    frames + the phone's ARKit cameras as priors
#   outputs/phone/<name>/worldmirror/frames-only/   frames alone; the model estimates the cameras
#   outputs/phone/<name>/matrix-game/               start frame + actions from the phone's motion
set -euo pipefail
export MSYS_NO_PATHCONV=1          # Git Bash: pass /phone/... paths through unchanged
cd "$(dirname "$0")/.."
name=${1:?usage: bash phone/run_capture.sh <name>}
dir=/phone/$name
if [ ! -f "../outputs/phone/$name/matrix-game/actions.json" ]; then
  echo "outputs/phone/$name is not prepared; run phone/prepare_capture.py first" >&2
  exit 1
fi

worldmirror() {  # <result folder> [prior options]
  local out=$1; shift
  docker compose run --rm -T worldmirror python -m hyworld2.worldrecon.pipeline \
    --input_path "$dir/worldmirror/images" --pretrained_model_name_or_path /weights/HY-World-2.0 \
    --strict_output_path "$dir/worldmirror/$out" --target_size 518 --enable_bf16 \
    --save_rendered --render_depth --no_interactive "$@"
}

echo "== WorldMirror 2.0: frames + ARKit poses and intrinsics"
worldmirror with-poses --prior_cam_path "$dir/worldmirror/cameras.json"
echo "== WorldMirror 2.0: frames only"
worldmirror frames-only
echo "== Matrix-Game 2.0: start frame + actions from the phone's motion"
docker compose run --rm -T matrix-game-2 python - --image "$dir/matrix-game/start.png" \
  --actions "$dir/matrix-game/actions.json" --offload-encoders --out "$dir/matrix-game" \
  < matrix-game-2/benchmark.py
echo "Done: outputs/phone/$name"
