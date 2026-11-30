#!/usr/bin/env bash
# Weights and model code for the post-processing (docs/postproc.md), pinned and SHA256-checked,
# into $WEIGHTS_DIR/postproc (mounted read-only at /weights/postproc). No account or token needed.
#   RIFE 4.25 (Practical-RIFE, MIT): the author's Google Drive archive (flownet.pkl + model code in
#     train_log/) and two helpers from the repo at commit bbfd2ea (model/warplayer.py,
#     model/pytorch_msssim/__init__.py), plus its LICENSE.
#   Real-ESRGAN x2plus (BSD-3-Clause): the official GitHub release v0.2.1.
set -euo pipefail
. "$(dirname "$0")/../paths.sh"
dest=$WEIGHTS_DIR/postproc
mkdir -p "$dest/rife-4.25/model/pytorch_msssim" "$dest/realesrgan"
fetch() {   # fetch <url> <file> <sha256>
  local url=$1 file=$2 sha=$3
  if [[ -f $file ]] && echo "$sha  $file" | sha256sum -c --quiet - 2>/dev/null; then echo "[ok] $file"; return; fi
  echo "[get] $url"
  curl -fsSL --retry 3 -o "$file.part" "$url"
  echo "$sha  $file.part" | sha256sum -c --quiet - || { echo "[error] sha256 mismatch for $file" >&2; rm -f "$file.part"; exit 1; }
  mv "$file.part" "$file"
}
C=bbfd2ea90910789a860ea3e2b32a240cd577b75e
R=https://raw.githubusercontent.com/hzwer/Practical-RIFE/$C
fetch "https://drive.usercontent.google.com/download?id=1ZKjcbmt1hypiFprJPIKW0Tt0lr_2i7bg&export=download&confirm=t" \
  "$dest/rife-4.25/rife-4.25.zip" e63d481b7ae5d4a4e6ad7ac5b410ff78f3bf7be3b51b2e38ca8152747abde5b4
fetch "$R/model/warplayer.py" "$dest/rife-4.25/model/warplayer.py" feb3af9475b724749b023d1913c3b135431eff13d0045b8efb472a699058385f
fetch "$R/model/pytorch_msssim/__init__.py" "$dest/rife-4.25/model/pytorch_msssim/__init__.py" \
  220e4639c7dc0a4c22a50ade0f2fb51d0dac5d1fc9eedccfa4b25c16ae557425
fetch "$R/LICENSE" "$dest/rife-4.25/LICENSE" 7932fb49341512b959b1744a6d9cbb39e5a1ec89da438a34d0454d5d8df9fecd
touch "$dest/rife-4.25/model/__init__.py"
# Unpack only the files inference uses (not the macOS metadata in the archive).
( cd "$dest/rife-4.25" && python3 -I -c '
import sys, zipfile
z = zipfile.ZipFile("rife-4.25.zip")
for f in ("train_log/flownet.pkl", "train_log/IFNet_HDv3.py"):
    z.extract(f, ".")
print("[ok] unpacked flownet.pkl, IFNet_HDv3.py")' )
fetch https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth \
  "$dest/realesrgan/RealESRGAN_x2plus.pth" 49fafd45f8fd7aa8d31ab2a22d14d91b536c34494a5cfe31eb5d89c2fa266abb
du -sh "$dest"
