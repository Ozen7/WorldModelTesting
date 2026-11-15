#!/usr/bin/env bash
# Fetch only panoworld_main/model_ema_bf16.pt (4.6 GB) out of PanoWorld's 26 GB release tar
# on Google Drive, without downloading or storing the tar. Drive serves byte ranges, so this
# walks the tar headers with small range requests, finds the member, and downloads just its
# bytes (resumable). Needs only curl and the host's python3 (standard library); no root.
#
#   bash apptainer/panoworld/fetch_checkpoint.sh            # -> $WEIGHTS_DIR/PanoWorld/panoworld_main/
#
# Upstream publishes no checksum; the SHA256 of the first download (2026-11-07) is pinned
# below and checked on every run.
set -euo pipefail
. "$(dirname "$0")/../paths.sh"

FILE_ID=1p9k8GlCMg09PY_OG-sVaOycYfl-hfz-c          # panoworld_main.tar in folder 1Db7O2enPfuugamwd9mdE0IR6facOwVG0
MEMBER=panoworld_main/model_ema_bf16.pt
SIZE=4593366300
SHA256=a283d83d81a01c69e0b29f46c6a33b8e381a1329b5edac08ce83a857932e250f   # first download, 2026-11-07
out=$WEIGHTS_DIR/PanoWorld/$MEMBER
mkdir -p "$(dirname "$out")"

if [[ -f $out && $(stat -c %s "$out") == "$SIZE" && -s $out.sha256 ]]; then
  echo "[skip] $out already downloaded"
  grep -q "^$SHA256 " "$out.sha256" || { echo "recorded SHA256 differs from the pinned one" >&2; exit 1; }
  exit 0
fi

# Large files get a "can't scan for viruses" page; its form carries the confirm token (uuid).
form=$(curl -fsSL "https://drive.usercontent.google.com/download?id=$FILE_ID&export=download")
uuid=$(grep -o 'name="uuid" value="[^"]*"' <<<"$form" | sed 's/.*value="//; s/"$//')
url="https://drive.usercontent.google.com/download?id=$FILE_ID&export=download&confirm=t${uuid:+&uuid=$uuid}"

# Walk the tar headers (512-byte blocks; sizes may use GNU base-256) until MEMBER turns up.
read -r start size < <(python3 -I - "$url" "$MEMBER" <<'EOF'
import subprocess, sys
url, member = sys.argv[1:3]
def get(off, n=512):
    return subprocess.run(["curl", "-fsSL", url, "-r", f"{off}-{off + n - 1}"],
                          capture_output=True, check=True).stdout
off = 0
while True:
    h = get(off)
    name = h[:100].rstrip(b"\0").decode()
    if not name:
        sys.exit(f"{member} not found in the tar")
    f = h[124:136]
    size = int.from_bytes(f[1:], "big") if f[0] & 0x80 else int(f.rstrip(b"\0 ").decode() or "0", 8)
    if name == member:
        print(off + 512, size)
        break
    off += 512 + (size + 511) // 512 * 512
EOF
)
[[ $size == "$SIZE" ]] || { echo "unexpected size $size for $MEMBER (expected $SIZE)" >&2; exit 1; }
end=$((start + size - 1))
echo "== $MEMBER: tar bytes $start-$end ($((size / 1000000)) MB) -> $out"

# Resume from whatever is already on disk; retry on dropped connections.
for attempt in $(seq 1 20); do
  have=$( [[ -f $out.part ]] && stat -c %s "$out.part" || echo 0)
  ((have < size)) || break
  echo "   attempt $attempt: from byte $have"
  curl -fsSL --retry 3 -r "$((start + have))-$end" "$url" >>"$out.part" || sleep 10
done
[[ $(stat -c %s "$out.part") == "$size" ]] || { echo "download incomplete" >&2; exit 1; }
got=$(sha256sum "$out.part" | cut -d' ' -f1)
[[ $got == "$SHA256" ]] || { echo "SHA256 mismatch: $got (left as $out.part)" >&2; exit 1; }
mv "$out.part" "$out"
echo "$got  $(basename "$out")" >"$out.sha256"
echo "[ok] $out ($(cat "$out.sha256"))"
