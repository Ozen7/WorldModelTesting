#!/bin/bash
#SBATCH -J postproc-every-frame
#SBATCH -p gpu
#SBATCH --gres=gpu:nvidia_geforce_rtx_5080:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 16:00:00
#SBATCH -o outputs/slurm/%x-%j.out
# Per-frame stability of the post-processed variants (user, 2026-12-02). The timed runs kept only the
# frame on screen every 0.1 s, so every output frame is regenerated untimed (postprocess.py
# --every-frame) on an RTX 5080, as the timed runs used, from the same input frames, head times and
# order; each frame the timed run kept is compared with the regenerated one (regen.json: "check").
# Then stability/warp_error.py on every output frame in order. Writes /pp/<...>/<variant>/every_frame/
# (lossless.mkv, lossless.json, view.mp4 to watch, regen.json, stability/); regen.json and the
# stability summary are copied next to the 10 Hz files under outputs/phone. No timing is recorded.
#   sbatch slurm/postproc-every-frame.sbatch /pp/H100-NVL/moverse-6942756/moverse/interp60 \
#          /pp/RTX-5080/postproc-live-7034540/matrix-game-4/interp60 ...
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
module load apptainer
export TMP_DIR=/bigtemp/bmz5ds/tmp/slurm-${SLURM_JOB_ID:-$$}
mkdir -p "$TMP_DIR"; trap 'rm -rf "$TMP_DIR"' EXIT
. apptainer/paths.sh
mkdir -p "$CACHE_DIR/torch"
export APPTAINER_BIND="$CACHE_DIR/torch:/torch-home${APPTAINER_BIND:+,$APPTAINER_BIND}"
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
echo "== postproc-every-frame ${SLURM_JOB_ID:-?} on $(hostname) at $(date -Is); $GPU"
SUMMARY=outputs/slurm/postproc-every-frame-${SLURM_JOB_ID:-$$}.tsv
printf 'variant\trc\tseconds\n' > "$SUMMARY"
fail=0
for pp in "$@"; do
  rel=${pp#/pp/}; v=$(basename "$rel"); m=$(dirname "$rel")         # <config>/<run>/<model>
  extra=()
  if [[ $m == */postproc-live-* ]]; then                            # same-GPU run: the model's own folder
    run=/phone/runs/$m-$v; host=outputs/phone/runs/$m-$v; pre=postproc_   # .../postproc-live-<job>/<model>-<variant>
    [[ -f $host/comparable.json ]] || extra=(--model "$(basename "$m")")
  else
    run=/phone/runs/$m; host=outputs/phone/runs/$m/postproc/$v; pre=
  fi
  out=$pp/every_frame
  t0=$(date +%s)
  echo; echo "==== $rel $(date -Is)"
  apptainer/run.sh postproc python - --every-frame --run "$run" --variant "$v" --out "$out" \
      --like "$pp/result.json" --check "$pp/display10hz" "${extra[@]}" < apptainer/postproc/postprocess.py \
    && apptainer/run.sh postproc python - --torch-home /torch-home --video "$out/lossless.mkv" \
         --poses "$out/lossless.json" --out "$out/stability" \
         --label "$rel on $GPU, every output frame" < stability/warp_error.py
  rc=$?
  printf '%s\t%s\t%s\n' "$rel" "$rc" "$(( $(date +%s) - t0 ))" >> "$SUMMARY"
  if [[ $rc == 0 ]]; then
    cp "$DATA_DIR/postproc/$rel/every_frame/regen.json" "$host/${pre}regen.json"
    cp "$DATA_DIR/postproc/$rel/every_frame/stability/summary.json" "$host/${pre}stability_every_frame.json"
  else
    echo "FAILED: $rel (rc=$rc)"; fail=1
  fi
done
column -t -s $'\t' "$SUMMARY"
exit $fail
