#!/usr/bin/env bash
# Upstream's quick-start (README "Quick start" step 4: the bundled lobby demo, 512x1024 ERP,
# 93 frames, 35 steps, guidance 7, seed 42, --offload_diffusion_model --disable_guardrails)
# through profile_generate.py, under the shared GPU lock. Extra arguments are appended to
# generate_pano.py's flags (a later flag overrides an earlier one), e.g. memory options.
#
#   bash apptainer/panoworld/generate.sh quickstart
#   bash apptainer/panoworld/generate.sh offload-te --offload_text_encoder
#
# Writes outputs/panoworld/<variant>/ (video, run JSON, log) and
# outputs/panoworld/benchmarks/panoworld_<variant>_<gpu>.json.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../.." && pwd)
variant=${1:?usage: generate.sh <variant> [extra generate_pano.py flags]}
shift
mkdir -p "$repo/outputs/panoworld/$variant"
flags=(--input_path assets/panotest/lobby.png
  --prompt "$(cat "$repo/PanoWorld/assets/panotest/lobby.txt")"
  --pano_prompt "A 360-degree equirectangular view of a modern apartment lobby with warm ambient lighting, wooden panels, checkered tile floor, and a central glass entrance door."
  --output_dir "/outputs/$variant"
  --finetune_checkpoint /weights/PanoWorld/panoworld_main/model_ema_bf16.pt
  --resolution 512,1024 --num_frames 93 --guidance 7 --num_steps 35 --seed 42
  --equirect_rope --num_input_frames 1
  --fov_x 90.0 --yaw 0.0 --pitch 0.0 --roll 0.0 --i2v_resolution 480,640
  --use_clip --v3 --disable_guardrails --offload_diffusion_model "$@")
# The shared lock is for direct-SSH GPU servers; a SLURM job already has its GPU to itself.
lock=(flock /bigtemp/bmz5ds/gpu.lock); [[ -z ${SLURM_JOB_ID:-} ]] || lock=()
"${lock[@]}" "$repo/apptainer/panoworld/run.sh" python - --variant "$variant" \
  --notes "extra flags beyond upstream's quick-start: ${*:-none}" -- "${flags[@]}" \
  < "$here/profile_generate.py" 2>&1 | tee "$repo/outputs/panoworld/$variant/run.log"
