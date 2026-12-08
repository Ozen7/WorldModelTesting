#!/usr/bin/env bash
# Build $SIF_DIR/matrix-game-4.sif from apptainer/matrix-game-4/matrix-game-4.def with fakeroot (no sudo).
# Extra arguments go to apptainer build, e.g. --build-arg TORCH_CUDA=cu130 for a driver
# older than CUDA 13.2 wheels need.
#
# Build scratch on /bigtemp (NFS) costs a network round trip per file created, and an image
# build creates ~60,000 files: on 2026-11-07, with other builds running, that was 0.05-0.5 s per
# file, i.e. many hours. So by default the scratch is one ext4 image file on /bigtemp
# ($APPTAINER_TMPDIR/matrix-game-4-scratch.img, sparse, deleted afterwards), mounted with
# fuse2fs (no root) on an empty directory in the user's runtime dir. All data stays in that
# file on /bigtemp; NFS only sees large writes. FUSE=0 builds directly in APPTAINER_TMPDIR.
set -euo pipefail
. "$(dirname "$0")/../paths.sh"
sif=$SIF_DIR/${MG4_SIF_NAME:-matrix-game-4.sif}
scratch=$APPTAINER_TMPDIR
if [[ ${FUSE:-1} == 1 ]]; then
  img=$APPTAINER_TMPDIR/matrix-game-4-scratch.img
  mnt=${XDG_RUNTIME_DIR:-/run/user/$(id -u)}/matrix-game-4-scratch
  mkdir -p "$mnt"
  ! mountpoint -q "$mnt" || fusermount -u "$mnt"
  rm -f "$img" && truncate -s 80G "$img"
  /usr/sbin/mke2fs -q -t ext4 -F -O ^has_journal -E lazy_itable_init=1,nodiscard "$img"
  fuse2fs "$img" "$mnt" -o fakeroot
  trap 'cd /; fusermount -u "$mnt" || true; rmdir "$mnt" || true; rm -f "$img"' EXIT
  mountpoint -q "$mnt" || { echo "fuse2fs mount failed" >&2; exit 1; }
  scratch=$mnt          # only exists while mounted, so nothing can land in the runtime dir
  export APPTAINER_TMPDIR=$mnt/apptainer-tmp
  mkdir "$APPTAINER_TMPDIR"
  echo "== scratch: $img mounted at $mnt"
fi
stage=$scratch/matrix-game-4-build
rm -rf "$stage" && mkdir -p "$stage"
echo "== copying the build context to $stage"
# Leave out what upstream's own .gitignore keeps out of the tree (game builds, resources).
tar -C "$repo" --exclude=.git --exclude=Matrix-Game/Matrix-Game-4/game/build \
  --exclude=Matrix-Game/Matrix-Game-4/game/bin --exclude=Matrix-Game/Matrix-Game-4/resources \
  -cf - apptainer/matrix-game-4 Matrix-Game/Matrix-Game-4 \
  | tar -C "$stage" -xf -
cd "$stage"                      # %files paths are relative to the repo root
# %post would otherwise see the host's /tmp (apt and pip write there): give it a scratch folder.
mkdir -p "$stage/post-tmp"
apptainer build --fakeroot --bind "$stage/post-tmp:/tmp" "$@" "$sif.partial" apptainer/matrix-game-4/matrix-game-4.def
mv "$sif.partial" "$sif"
cd / && rm -rf "$stage"
ls -lh "$sif"
