#!/bin/bash
#SBATCH -J panoworld
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 04:00:00
#SBATCH -o outputs/slurm/%x-%j.out
# PanoWorld: upstream's quick-start (lobby demo, 512x1024 ERP, 93 frames, 35 steps) with timing
# and memory probes, then the head-motion views and the real-time replay. The flags are
# upstream's own quick-start command (including its --offload_diffusion_model); nothing more is
# offloaded on smaller GPUs (docs/plan.md). The head views are cut from the lossless copy of the
# generated video (profile_generate.py), then the stability metric runs on them.
#   bash slurm/submit.sh panoworld <RTX-5080|A100-40GB|A100-80GB|H100-NVL|all>
. slurm/common.sh
mkdir -p outputs/panoworld
V=quickstart-$CONFIG-${SLURM_JOB_ID:-$$}
[[ ! -e outputs/panoworld/$V ]] || { echo "outputs/panoworld/$V exists" >&2; exit 2; }
step generate bash apptainer/panoworld/generate.sh "$V"
erp=$(ls outputs/panoworld/"$V"/*equirect*.mkv 2>/dev/null | grep -v concat | head -1)
if [[ -n $erp ]]; then
  base=$(basename "${erp%.mkv}")
  step head-views apptainer/run_panoworld.sh python - --erp "/outputs/$V/$base.mkv" \
    --gen-json "/outputs/$V/$base.json" --motion "$MOTION" --out "$HEAD_OUT/panoworld" \
    --label "$GPU_NAME, 512x1024 ERP, 93 frames" < apptainer/panoworld/head_views.py \
  && step realtime realtime "$HEAD_OUT/panoworld/stream.json" \
  && step stability stability "$HEAD_OUT/panoworld"
else
  echo "no lossless ERP video in outputs/panoworld/$V: skipping the head-motion views"
fi
finish
