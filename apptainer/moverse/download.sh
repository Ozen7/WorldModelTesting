#!/usr/bin/env bash
# Download the MoVerse weights for stage III live roaming (the reduced path), as shipped.
#
#   bash apptainer/moverse/download.sh
#
# Only what stage III needs: self_forcing_video.pt and taew2_1.pth from Orange-3DV-Team/MoVerse,
# and the Wan2.1-T2V-1.3B files (DiT, T5 text encoder, VAE, tokenizer, config). FLUX.1-Fill-dev,
# DA3, gimbal360 and the Gaussian predictor (scene creation, stages I-II) are not downloaded.
# About 23.3 GB, over the 20 GB cap: an exception the user approved on 2026-11-05.
#
# Layout under $WEIGHTS_DIR/MoVerse matches upstream's checkpoints/ folder, so it is mounted
# at /app/checkpoints. Files already present with the right size are skipped; VERIFY=1 re-checks
# their hashes too. SKIP_VERIFY=1 only checks sizes (hashing 23 GB on a busy NFS share is slow);
# run with VERIFY=1 afterwards. Partial downloads resume (curl -C -). Sizes and hashes are from the Hugging
# Face tree API at the pinned revisions (checked 2026-11-07): SHA256 for LFS files, the git blob
# SHA-1 for small text files.
set -euo pipefail
. "$(dirname "$0")/../paths.sh"

VERIFY="${VERIFY:-0}"
SKIP_VERIFY="${SKIP_VERIFY:-0}"
MOV_REPO=Orange-3DV-Team/MoVerse
MOV_REV=00cd8e488d3a4f2a414c1fff11780936918ea742
WAN_REPO=Wan-AI/Wan2.1-T2V-1.3B
WAN_REV=37ec512624d61f7aa208f7ea8140a131f93afc9a
D="$WEIGHTS_DIR/MoVerse"

# fetch <repo> <revision> <repo_path> <dest> <size> <sha256|git:sha1>
fetch() {
  local repo=$1 rev=$2 path=$3 dest=$4 size=$5 hash=$6
  local fresh=0
  mkdir -p "$(dirname "$dest")"
  if [[ -f $dest && $(stat -c %s "$dest") == "$size" ]]; then
    echo "[cached] $dest"
  else
    echo "[download] $repo@${rev:0:8}/$path -> $dest"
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
  if [[ ( $fresh == 1 && $SKIP_VERIFY != 1 ) || $VERIFY == 1 ]]; then
    if [[ $hash == git:* ]]; then
      local got
      got=$( { printf 'blob %s\0' "$size"; cat "$dest"; } | sha1sum | cut -d' ' -f1)
      [[ $got == "${hash#git:}" ]] || { echo "[error] git blob hash mismatch for $dest" >&2; exit 1; }
    else
      echo "[verify] sha256 $dest"
      echo "$hash  $dest" | sha256sum -c --quiet - || { echo "[error] sha256 mismatch for $dest" >&2; exit 1; }
    fi
  fi
}

# Orange-3DV-Team/MoVerse: the Self-Forcing video model and the TAEHV decoder (5.7 GB)
fetch $MOV_REPO $MOV_REV self_forcing_video.pt "$D/self_forcing_video.pt" 5676543006 \
  6ab499647b6c868e14ed63590a406cd8297e11445d32c155bac89b845fef5af4
fetch $MOV_REPO $MOV_REV taew2_1.pth "$D/taew2_1.pth" 22678901 \
  d26151e76cdc2c9424bef988de874b33d9a53f30ef3060cd556c429c469c797e

# Wan-AI/Wan2.1-T2V-1.3B (17.6 GB). The base DiT is loaded and then overwritten by
# self_forcing_video.pt; it is kept because upstream's code builds the model from it.
W="$D/Wan2.1-T2V-1.3B"
fetch $WAN_REPO $WAN_REV config.json "$W/config.json" 249 git:d203bef600b2f3c64fe1f5f53d70a2087f4ccd2f
fetch $WAN_REPO $WAN_REV LICENSE.txt "$W/LICENSE.txt" 11357 git:261eeb9e9f8b2b4b0d119366dda99c6fd7d35c64
fetch $WAN_REPO $WAN_REV google/umt5-xxl/special_tokens_map.json "$W/google/umt5-xxl/special_tokens_map.json" 6623 \
  git:14855e7052ffbb595057dfd791d293c1c940db2c
fetch $WAN_REPO $WAN_REV google/umt5-xxl/tokenizer_config.json "$W/google/umt5-xxl/tokenizer_config.json" 61728 \
  git:4e1cc1cd85599ce0b47fd0a746af188fe4043ff2
fetch $WAN_REPO $WAN_REV google/umt5-xxl/spiece.model "$W/google/umt5-xxl/spiece.model" 4548313 \
  e3909a67b780650b35cf529ac782ad2b6b26e6d1f849d3fbb6a872905f452458
fetch $WAN_REPO $WAN_REV google/umt5-xxl/tokenizer.json "$W/google/umt5-xxl/tokenizer.json" 16837417 \
  6e197b4d3dbd71da14b4eb255f4fa91c9c1f2068b20a2de2472967ca3d22602b
fetch $WAN_REPO $WAN_REV Wan2.1_VAE.pth "$W/Wan2.1_VAE.pth" 507609880 \
  38071ab59bd94681c686fa51d75a1968f64e470262043be31f7a094e442fd981
fetch $WAN_REPO $WAN_REV diffusion_pytorch_model.safetensors "$W/diffusion_pytorch_model.safetensors" 5676070424 \
  96b6b242ca1c2f24e9d02cd6596066fab6d310e2d7538f33ae267cb18d957e8f
fetch $WAN_REPO $WAN_REV models_t5_umt5-xxl-enc-bf16.pth "$W/models_t5_umt5-xxl-enc-bf16.pth" 11361920418 \
  7cace0da2b446bbbbc57d031ab6cf163a3d59b366da94e5afe36745b746fd81d

echo "[ok] MoVerse stage III weights in $D ($(du -sh "$D" | cut -f1))"
