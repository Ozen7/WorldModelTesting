#!/bin/bash
#SBATCH -J postproc-replay
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 12:00:00
#SBATCH -o outputs/slurm/%x-%j.out
# Upscaling/interpolation, server -> local (docs/plan.md): each run's frames are replayed into
# apptainer/postproc/postprocess.py on this job's GPU (the RTX 5080: submit with
# --nodelist=nekomata01) at the times they left the server; then the stability metric on what is on
# screen every 0.1 s. Streaming runs get up2x, interp60, interp90, up2x+interp60, up2x+interp90; the
# pre-generated ones up2x. Large files in /bigtemp/bmz5ds/postproc (/pp in the container); result.json
# and the stability summary are copied to <run>/postproc/<variant>/ under outputs/phone.
#   sbatch --nodelist=nekomata01 slurm/postproc-replay.sbatch /phone/runs/H100-NVL/moverse-6942756/moverse ...
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
module load apptainer
export TMP_DIR=/bigtemp/bmz5ds/tmp/slurm-${SLURM_JOB_ID:-$$}
mkdir -p "$TMP_DIR"; trap 'rm -rf "$TMP_DIR"' EXIT
. apptainer/paths.sh
mkdir -p "$CACHE_DIR/torch"
export APPTAINER_BIND="$CACHE_DIR/torch:/torch-home${APPTAINER_BIND:+,$APPTAINER_BIND}"
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
echo "== postproc-replay ${SLURM_JOB_ID:-?} on $(hostname) at $(date -Is); $GPU"
SUMMARY=outputs/slurm/postproc-replay-${SLURM_JOB_ID:-$$}.tsv
printf 'run\tvariant\trc\tseconds\n' > "$SUMMARY"
fail=0
for r in "$@"; do
  host=outputs/phone/${r#/phone/}
  mode=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['mode'])" "$host/comparable.json")
  if [[ $mode == streaming ]]; then V="up2x interp60 interp90 up2x+interp60 up2x+interp90"; else V="up2x"; fi
  rel=${r#/phone/runs/}
  for v in $V; do
    out=/pp/$rel/$v
    t0=$(date +%s)
    echo; echo "==== $rel $v $(date -Is)"
    apptainer/run.sh postproc python - --run "$r" --variant "$v" --out "$out" < apptainer/postproc/postprocess.py \
      && apptainer/run.sh postproc python - --torch-home /torch-home --video "$out/display10hz/lossless.mkv" \
           --poses "$out/display10hz/lossless.json" --out "$out/display10hz/stability" \
           --label "$rel $v on $GPU, on screen every 0.1 s" < stability/warp_error.py
    rc=$?
    printf '%s\t%s\t%s\t%s\n' "$rel" "$v" "$rc" "$(( $(date +%s) - t0 ))" >> "$SUMMARY"
    if [[ $rc == 0 ]]; then
      mkdir -p "$host/postproc/$v"
      cp "$DATA_DIR/postproc/$rel/$v/result.json" "$host/postproc/$v/"
      cp "$DATA_DIR/postproc/$rel/$v/display10hz/stability/summary.json" "$host/postproc/$v/stability_10hz.json"
    else
      echo "FAILED: $rel $v (rc=$rc)"; fail=1
    fi
  done
done
column -t -s $'\t' "$SUMMARY"
exit $fail
