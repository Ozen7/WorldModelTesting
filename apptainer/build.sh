#!/usr/bin/env bash
# Build worldmirror.sif from apptainer/worldmirror.def (~20 min). This is the one step that
# needs root: run it as yourself and it asks for sudo, or set FAKEROOT=1 once
# `sudo apptainer config fakeroot --add <user>` has been run for you. Extra arguments go to
# apptainer build, e.g. --build-arg TORCH_CUDA_ARCH_LIST="8.0;9.0".
#
# The build runs from a copy in APPTAINER_TMPDIR, which must be on a local disk: with sudo,
# root usually can't read or write a home directory on NFS (root squash).
set -euo pipefail
. "$(dirname "$0")/paths.sh"
sif=$SIF_DIR/worldmirror.sif
stage=$APPTAINER_TMPDIR/worldmirror-build
rm -rf "$stage" && mkdir -p "$stage"
echo "== copying the build context to $stage"
tar -C "$repo" --exclude=.git -cf - apptainer/worldmirror.def docker/worldmirror HY-World-2.0 \
  | tar -C "$stage" -xf -
cd "$stage"                      # %files paths are relative to the repo root
if [[ ${FAKEROOT:-0} == 1 ]]; then
  apptainer build --fakeroot "$@" worldmirror.sif apptainer/worldmirror.def
else
  # root gets no cache, so nothing root-owned is left in APPTAINER_CACHEDIR
  sudo APPTAINER_TMPDIR="$APPTAINER_TMPDIR" apptainer build --disable-cache "$@" worldmirror.sif apptainer/worldmirror.def
  sudo chown "$(id -u):$(id -g)" worldmirror.sif
fi
mv worldmirror.sif "$sif"
cd / && rm -rf "$stage"
ls -lh "$sif"
