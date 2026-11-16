#!/bin/bash
#SBATCH -J panoworld
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint=h100_94gb
#SBATCH -c 16
#SBATCH --mem=160G
#SBATCH -t 04:00:00
#SBATCH -o outputs/slurm/%x-%j.out
# PanoWorld: upstream's quick-start (lobby demo, 512x1024 ERP, 93 frames, 35 steps) with timing
# and memory probes, then the head-motion views and the real-time replay. Upstream asks for an
# 80 GB GPU, so the H100 NVL (94 GB) is the default. On a smaller GPU, if the quick-start fails
# the job retries with the text encoder and tokenizer offloaded to the CPU as well.
#   sbatch slurm/panoworld.sbatch                            # H100 NVL 94 GB
#   sbatch --constraint=a100_40gb slurm/panoworld.sbatch     # the 40 GB attempt
. slurm/common.sh
mkdir -p outputs/panoworld
V=quickstart-$GPU_TAG
if ! step generate bash apptainer/panoworld/generate.sh "$V" && (( GPU_MEM_MIB < 80000 )); then
  V=offload-all-$GPU_TAG
  step generate-offload-all bash apptainer/panoworld/generate.sh "$V" --offload_text_encoder --offload_tokenizer
fi
erp=$(ls outputs/panoworld/"$V"/*equirect*.mp4 2>/dev/null | grep -v concat | head -1)
if [[ -n $erp ]]; then
  base=$(basename "${erp%.mp4}")
  step head-views apptainer/run_panoworld.sh python - --erp "/outputs/$V/$base.mp4" \
    --gen-json "/outputs/$V/$base.json" --motion "$MOTION" --out "$HEAD_OUT/panoworld" \
    --label "$GPU_NAME, 512x1024 ERP, 93 frames" < apptainer/panoworld/head_views.py \
  && step realtime realtime "$HEAD_OUT/panoworld/stream.json"
else
  echo "no ERP video in outputs/panoworld/$V: skipping the head-motion views"
fi
finish
