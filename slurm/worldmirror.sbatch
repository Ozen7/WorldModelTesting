#!/bin/bash
#SBATCH -J worldmirror
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 01:00:00
#SBATCH -o outputs/slurm/%x-%j.out
# WorldMirror 2.0 (upstream precision, enable_bf16=False): reconstruct the bundled Messy_Room scene
# from 16 frames once, then render the Gaussian scene at every head pose of the trace (rotation
# about the middle input camera; position not applied on the default trace, applied (pos_m: head
# plus walk, 1 scene unit per metre) on any other TRACE), one frame at a time as a viewer would, with
# every frame kept losslessly; the real-time replay and the stability metric.
#   bash slurm/submit.sh worldmirror <RTX-5080|A100-40GB|A100-80GB|H100-NVL|all>
. slurm/common.sh
out=$HEAD_OUT/worldmirror
mkdir -p "$HEAD_OUT_HOST/worldmirror"
P=(); [[ $TRACE == "$DEFAULT_TRACE" ]] || P=(--use-position)
step look-around apptainer/run.sh worldmirror python - --motion "$MOTION" "${P[@]}" --out "$out" \
    < apptainer/worldmirror/worldmirror_look_around.py \
  && step stream apptainer/run.sh worldmirror python - worldmirror "$out" < scripts/make_stream.py \
  && step realtime realtime "$out/stream.json" \
  && step stability stability "$out"
finish
