#!/usr/bin/env bash
# Download everything PanoWorld's inference needs into $WEIGHTS_DIR/PanoWorld (no root):
#   panoworld_main/model_ema_bf16.pt   4.59 GB  Google Drive (fetch_checkpoint.sh, only this member of the 26 GB tar)
#   hf/  (HF_HOME)                      21.1 GB  Cosmos-Reason1-7B text encoder, SigLIP2 (ungated)
#   hf/  + local_checkpoints/           4.63 GB  Cosmos-Predict2.5-2B base DiT + Wan2.1 VAE (GATED)
#
#   bash apptainer/panoworld/fetch_weights.sh          # open files; gated ones too if a token exists
#
# The gated files need a Hugging Face token whose account accepted the license on
# https://huggingface.co/nvidia/Cosmos-Predict2.5-2B. Put it in $DATA_DIR/hf_token (chmod 600).
# It reaches the container through APPTAINERENV_HF_TOKEN, so it is never on a command line,
# printed or written anywhere else.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
. "$here/../paths.sh"

pw=$WEIGHTS_DIR/PanoWorld
mkdir -p "$pw/hf" "$pw/local_checkpoints"
bash "$here/fetch_checkpoint.sh"

sif=$SIF_DIR/panoworld.sif
[[ -f $sif ]] || sif=$SIF_DIR/worldmirror.sif      # any image with huggingface_hub will do
what=(open)
token=$DATA_DIR/hf_token
if [[ -f $token ]]; then
  [[ $(stat -c %a "$token") == 600 ]] || { echo "$token must be mode 600" >&2; exit 1; }
  what+=(gated)
  APPTAINERENV_HF_TOKEN=$(tr -d '[:space:]' <"$token")
  export APPTAINERENV_HF_TOKEN
else
  echo "[note] no $token: skipping the gated Cosmos-Predict2.5-2B files (base DiT, tokenizer.pth)"
fi
apptainer exec --cleanenv --no-home --bind "$pw:/weights/PanoWorld" --bind "$TMP_DIR:/tmp" \
  --env HF_HOME=/weights/PanoWorld/hf --env COSMOS_LOCAL_CHECKPOINTS=/weights/PanoWorld/local_checkpoints \
  --env PYTHONNOUSERSITE=1 --env HF_HUB_DISABLE_TELEMETRY=1 \
  "$sif" python -I - "${what[@]}" <"$here/fetch_hf.py"
du -sh "$pw"/*
