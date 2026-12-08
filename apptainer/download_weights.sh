#!/usr/bin/env bash
# Download the pinned weights of Matrix-Game 2.0 and WorldMirror 2.0 (apptainer/setup.sh runs it).
# The other models have their own download scripts in apptainer/<model>/.
#
#   bash apptainer/download_weights.sh [matrix-game-2|worldmirror|all]
#
# Into WEIGHTS_DIR (from apptainer/paths.sh). Files already present with the right size are
# skipped; set VERIFY=1 to re-check their SHA256 as well. Partial downloads resume.
set -euo pipefail

[[ -n ${WEIGHTS_DIR:-} ]] || . "$(dirname "$0")/paths.sh"
VERIFY="${VERIFY:-0}"
TARGET="${1:-all}"

# Pinned Hugging Face revisions (resolved 2026-10-24).
MG2_REPO=Skywork/Matrix-Game-2.0
MG2_REV=08c42d1a99e57e79df60a964bb815618cdf460f8
HYW_REPO=tencent/HY-World-2.0
HYW_REV=d78a16c91c7a56488894a1c8de4f5c7cc28aa8b0
SKY_REPO=JianyuanWang/skyseg
SKY_REV=3ba8c6df1d9ba9ff26f637c7ba9568ac11a9aa7f

# fetch <repo> <revision> <repo_path> <dest> <size> [sha256]
fetch() {
  local repo=$1 rev=$2 path=$3 dest=$4 size=$5 sha=${6:-}
  local fresh=0
  mkdir -p "$(dirname "$dest")"
  if [[ -f $dest && $(stat -c %s "$dest") == "$size" ]]; then
    echo "[cached] $dest"
  else
    echo "[download] $repo@${rev:0:8}/$path -> $dest"
    # curl's own --retry skips some errors (e.g. 92, an HTTP/2 stream reset); each new attempt
    # resumes from what is already on disk (-C -).
    local try
    for try in 1 2 3 4 5; do
      curl -L --fail --progress-bar --retry 5 --retry-delay 10 -C - -o "$dest" \
        "https://huggingface.co/$repo/resolve/$rev/$path" && break
      echo "[retry $try/5] download interrupted, resuming in 10 s" >&2
      sleep 10
    done
    fresh=1
  fi
  local actual
  actual=$(stat -c %s "$dest")
  if [[ $actual != "$size" ]]; then
    echo "[error] size mismatch for $dest: got $actual, expected $size" >&2
    exit 1
  fi
  if [[ -n $sha && ( $fresh == 1 || $VERIFY == 1 ) ]]; then
    echo "[verify] sha256 $dest"
    echo "$sha  $dest" | sha256sum -c --quiet - || { echo "[error] sha256 mismatch for $dest" >&2; exit 1; }
  fi
}

matrix_game_2() {
  # Universal distilled model only (~11.8 GB); base and TempleRun checkpoints are skipped.
  local d="$WEIGHTS_DIR/Matrix-Game-2.0"
  fetch $MG2_REPO $MG2_REV Wan2.1_VAE.pth "$d/Wan2.1_VAE.pth" 507609880 \
    38071ab59bd94681c686fa51d75a1968f64e470262043be31f7a094e442fd981
  fetch $MG2_REPO $MG2_REV base_distilled_model/base_distill.safetensors "$d/base_distilled_model/base_distill.safetensors" 6477092432 \
    55133515cf15a1ddc3d49e1f1102d79d536a1fca5459fdb2498b82a9d1b7a7e7
  fetch $MG2_REPO $MG2_REV base_distilled_model/config.json "$d/base_distilled_model/config.json" 912
  fetch $MG2_REPO $MG2_REV models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth "$d/models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth" 4772359047 \
    628c9998b613391f193eb67ff68da9667d75f492911e4eb3decf23460a158c38
  fetch $MG2_REPO $MG2_REV xlm-roberta-large/sentencepiece.bpe.model "$d/xlm-roberta-large/sentencepiece.bpe.model" 5069051 \
    cfc8146abe2a0488e9e2a0c56de7952f7c11ab059eca145a0a727afce0db2865
  fetch $MG2_REPO $MG2_REV xlm-roberta-large/tokenizer.json "$d/xlm-roberta-large/tokenizer.json" 17082660 \
    62c24cdc13d4c9952d63718d6c9fa4c287974249e16b7ade6d5a85e7bbb75626
  fetch $MG2_REPO $MG2_REV xlm-roberta-large/special_tokens_map.json "$d/xlm-roberta-large/special_tokens_map.json" 280
  fetch $MG2_REPO $MG2_REV xlm-roberta-large/tokenizer_config.json "$d/xlm-roberta-large/tokenizer_config.json" 418
  fetch $MG2_REPO $MG2_REV model_index.json "$d/model_index.json" 46
}

worldmirror() {
  # WorldMirror 2.0 only (~5.2 GB); HY-Pano 2.0 and WorldStereo are skipped.
  local d="$WEIGHTS_DIR/HY-World-2.0"
  fetch $HYW_REPO $HYW_REV HY-WorldMirror-2.0/model.safetensors "$d/HY-WorldMirror-2.0/model.safetensors" 5053553272 \
    9fff06539d3d9e85338d7de1ffb5afffb7739fa5bf4d62b4b7c319b5ecdde54f
  fetch $HYW_REPO $HYW_REV HY-WorldMirror-2.0/config.json "$d/HY-WorldMirror-2.0/config.json" 842
  fetch $HYW_REPO $HYW_REV HY-WorldMirror-2.0/README.md "$d/HY-WorldMirror-2.0/README.md" 352
  # Sky segmentation model the Gradio app otherwise downloads into its working directory.
  fetch $SKY_REPO $SKY_REV skyseg.onnx "$d/skyseg.onnx" 175997079 \
    ab9c34c64c3d821220a2886a4a06da4642ffa14d5b30e8d5339056a089aa1d39
}

case $TARGET in
  matrix-game-2) matrix_game_2 ;;
  worldmirror) worldmirror ;;
  all) worldmirror; matrix_game_2 ;;
  *) echo "usage: $0 [matrix-game-2|worldmirror|all]" >&2; exit 1 ;;
esac
echo "[done] $TARGET -> $WEIGHTS_DIR"
