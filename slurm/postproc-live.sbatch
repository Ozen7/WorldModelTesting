#!/bin/bash
#SBATCH -J postproc-live
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 12:00:00
#SBATCH -o outputs/slurm/%x-%j.out
# Upscaling/interpolation on the same GPU as the model (docs/plan.md): for the models that run on
# the RTX 5080 (submit with --nodelist=nekomata01). Per variant, the post-processing
# (apptainer/postproc/postprocess.py --source fifo:) starts, loads and warms up, then the model's
# head run starts with --emit and hands it every frame as it is made; both share the GPU. Out of
# memory in either is INFEASIBLE (docs/plan.md run rules). Then stability on the post-processed
# frames on screen every 0.1 s. The model's own outputs: outputs/phone/runs/RTX-5080/<job>/<model>-<variant>/.
#   sbatch --nodelist=nekomata01 slurm/postproc-live.sbatch moverse
#   sbatch --nodelist=nekomata01 slurm/postproc-live.sbatch matrix-game-4     (upstream's rtx5080 preset, 8-bit)
#   sbatch --nodelist=nekomata01 slurm/postproc-live.sbatch worldmirror      (up2x only)
. slurm/common.sh
model=${1:?model}
mkdir -p "$CACHE_DIR/torch"
export APPTAINER_BIND="$CACHE_DIR/torch:/torch-home${APPTAINER_BIND:+,$APPTAINER_BIND}"
case $model in
  moverse)       size=832x480; V="up2x interp60 interp90 up2x+interp60 up2x+interp90" ;;
  matrix-game-4) size=864x480; V="up2x interp60 interp90 up2x+interp60 up2x+interp90" ;;
  worldmirror)   size=518x350; V="up2x" ;;
  *) echo "unknown model $model" >&2; exit 2 ;;
esac
for v in ${VARIANTS:-$V}; do
  # one FIFO per variant, so nothing left over from a variant can read the next one's frames
  fifo=$TMP_DIR/pp-${v/+/-}.fifo
  rm -f "$fifo"; mkfifo "$fifo"
  pp=/pp/RTX-5080/$(basename "$HEAD_OUT_HOST")/$model/$v
  out=$HEAD_OUT/$model-$v
  mkdir -p "$HEAD_OUT_HOST/$model-$v"
  echo; echo "==== $model $v $(date -Is)"
  apptainer/run.sh postproc python - --source "fifo:/tmp/$(basename "$fifo")" --size "$size" --variant "$v" --out "$pp" \
    < apptainer/postproc/postprocess.py > "$HEAD_OUT_HOST/$model-$v/postproc.log" 2>&1 &
  cpid=$!
  # if the post-processing dies (e.g. out of memory), drain the FIFO so the model is not left waiting
  ( while kill -0 $cpid 2>/dev/null; do sleep 2; done; [[ -p $fifo ]] && exec timeout 3600 cat "$fifo" > /dev/null ) &
  wpid=$!
  case $model in
    moverse)
      step "head-$v" apptainer/moverse/run.sh python - head --motion "$MOTION" --emit "/tmp/$(basename "$fifo")" --out "$out" \
        < apptainer/moverse/headless.py ;;
    matrix-game-4)
      step "head-$v" apptainer/matrix-game-4/run.sh python /scripts/session.py --resources /weights/Matrix-Game-4.0 \
        --preset rtx5080 --prompt-mode fixed --fps 40 --motion "$MOTION" --lossless --emit "/tmp/$(basename "$fifo")" \
        --label "$GPU_NAME, 864x480, preset rtx5080, same GPU as $v" --out "$out" ;;
    worldmirror)
      step "head-$v" apptainer/run.sh worldmirror python - --motion "$MOTION" --emit "/tmp/$(basename "$fifo")" --out "$out" \
        < apptainer/worldmirror/worldmirror_look_around.py ;;
  esac
  # if the model died before opening the FIFO, let the post-processing see an empty stream
  kill -0 $cpid 2>/dev/null && timeout 10 bash -c ": > '$fifo'"
  wait $cpid; rc=$?
  kill $wpid 2>/dev/null; pkill -P $wpid 2>/dev/null; wait $wpid 2>/dev/null
  rm -f "$fifo"
  printf '%s\t%s\t%s\t%s\n' "postproc-$v" "$rc" "-" "$(date -Is)" >> "$SUMMARY"
  cat "$HEAD_OUT_HOST/$model-$v/postproc.log" | tail -5
  if [[ $rc == 0 ]]; then
    step "stability-$v" apptainer/run.sh postproc python - --torch-home /torch-home --video "$pp/display10hz/lossless.mkv" \
      --poses "$pp/display10hz/lossless.json" --out "$pp/display10hz/stability" \
      --label "$model $v same GPU ($GPU_NAME), on screen every 0.1 s" < stability/warp_error.py \
      && cp "$DATA_DIR/postproc/RTX-5080/$(basename "$HEAD_OUT_HOST")/$model/$v/result.json" "$HEAD_OUT_HOST/$model-$v/postproc_result.json" \
      && cp "$DATA_DIR/postproc/RTX-5080/$(basename "$HEAD_OUT_HOST")/$model/$v/display10hz/stability/summary.json" "$HEAD_OUT_HOST/$model-$v/postproc_stability_10hz.json"
  fi
done
finish
