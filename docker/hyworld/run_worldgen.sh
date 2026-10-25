#!/usr/bin/env bash
# Run the HY-World 2.0 world-generation pipeline inside the hyworld container, using the
# commands from upstream's hyworld2/worldgen/README.md.
#
# Usage:
#   run_worldgen example <case>            copy examples/worldgen/<case> to /data/<case>
#   run_worldgen run <scene_dir> [stage…]  stages: plan render expand gsdata train
#                                          (default: all five, in order)
#   run_worldgen view <result_dir>         browser viewer for a trained world (port 8082)
#
# Environment:
#   NUM_GPUS    GPUs for the multi-GPU stages (default: all visible)
#   LLM_ADDR, LLM_PORT, LLM_NAME
#               vLLM server used by plan and render (default: vllm, 8000,
#               Qwen/Qwen3-VL-8B-Instruct)
#   RESULT_DIR  3DGS output (default: <scene_dir>/gs_result)
#   MAX_STEPS   3DGS steps (default as upstream: 1500 on 8 GPUs, 2000 on 4,
#               4000 on 2, 8000 on 1). Densification steps scale by MAX_STEPS/1500.
set -euo pipefail
cd /app/hyworld2/worldgen

usage() { sed -n '2,20p' "$0" | sed 's/^# \{0,1\}//'; }

num_gpus() {
  if [[ -n ${NUM_GPUS:-} ]]; then echo "$NUM_GPUS"; else nvidia-smi -L | wc -l; fi
}

stage_plan() {
  python traj_generate.py --target_path "$1" \
    --llm_addr "$LLM_ADDR" --llm_port "$LLM_PORT" --llm_name "$LLM_NAME" \
    --apply_nav_traj --apply_up_route --apply_recon_iteration --force_vlm
}

stage_render() {
  torchrun --nproc_per_node "$NGPU" traj_render.py --target_path "$1" \
    --llm_addr "$LLM_ADDR" --llm_port "$LLM_PORT" --llm_name "$LLM_NAME"
}

stage_expand() {
  torchrun --nproc_per_node "$NGPU" video_gen.py --target_path "$1" --fsdp
}

stage_gsdata() {
  torchrun --nproc_per_node "$NGPU" gen_gs_data.py --root_path "$1" --save_normal --split_sky
}

stage_train() {
  local steps=${MAX_STEPS:-}
  if [[ -z $steps ]]; then
    case $NGPU in 1) steps=8000 ;; 2|3) steps=4000 ;; 4|5|6|7) steps=2000 ;; *) steps=1500 ;; esac
  fi
  s() { echo $(( $1 * steps / 1500 )); }
  python -m world_gs_trainer default \
    --data_dir "$1/gs_data" --result_dir "$RESULT_DIR" \
    --max_steps "$steps" --save_steps "$steps" --eval_steps "$steps" --ply_steps "$steps" \
    --save_ply --convert_to_spz --disable_video \
    --use_scale_regularization --antialiased \
    --depth_loss --normal_loss --sky_depth_from_pcd \
    --use_mask_gaussian --mask_export_stochastic \
    --no-mask-export-anchor-protection --use_anchor_protection --export_mesh \
    --strategy.refine-start-iter "$(s 150)" --strategy.refine-stop-iter "$(s 750)" \
    --strategy.refine-every "$(s 100)" --strategy.refine-scale2d-stop-iter "$(s 750)" \
    --strategy.reset-every 99990 --strategy.grow-grad2d 0.0001 --strategy.prune-scale3d 0.1
}

case ${1:-} in
  example)
    src=/app/examples/worldgen/${2:?usage: run_worldgen example <case>}
    dst=/data/$2
    [[ -d $src ]] || { echo "no example $2; have: $(ls /app/examples/worldgen)" >&2; exit 1; }
    if [[ -e $dst ]]; then echo "$dst already exists"; else cp -r "$src" "$dst"; echo "copied to $dst"; fi
    ;;
  run)
    scene=${2:?usage: run_worldgen run <scene_dir> [stage…]}
    [[ -f $scene/panorama.png ]] || { echo "$scene/panorama.png not found" >&2; exit 1; }
    shift 2
    stages=("$@")
    (( ${#stages[@]} )) || stages=(plan render expand gsdata train)
    NGPU=$(num_gpus)
    LLM_ADDR=${LLM_ADDR:-vllm} LLM_PORT=${LLM_PORT:-8000} LLM_NAME=${LLM_NAME:-Qwen/Qwen3-VL-8B-Instruct}
    RESULT_DIR=${RESULT_DIR:-$scene/gs_result}
    for st in "${stages[@]}"; do
      declare -F "stage_$st" >/dev/null || { echo "unknown stage: $st" >&2; exit 1; }
      echo "=== [$(date +%T)] stage $st on $scene ($NGPU GPU(s))"
      "stage_$st" "$scene"
    done
    echo "=== [$(date +%T)] done"
    ;;
  view)
    result=${2:?usage: run_worldgen view <result_dir>}
    ckpt=$(ls "$result"/ckpts/ckpt_*_rank*.pt 2>/dev/null | sed -E 's/.*ckpt_([0-9]+)_rank.*/\1/' | sort -n | tail -1)
    [[ -n $ckpt ]] || { echo "no checkpoints in $result/ckpts" >&2; exit 1; }
    exec python show_gs.py --port 8082 --gpu_id 0 --ckpt "$result/ckpts/ckpt_${ckpt}_rank*.pt"
    ;;
  *) usage ;;
esac
