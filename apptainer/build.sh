#!/usr/bin/env bash
# Build worldmirror.sif from apptainer/worldmirror.def (~20 min). This is the one step that
# needs root: run it as yourself and it asks for sudo, or set FAKEROOT=1 once
# `sudo apptainer config fakeroot --add <user>` has been run for you. Extra arguments go to
# apptainer build, e.g. --force, or --build-arg TORCH_CUDA_ARCH_LIST="8.0;9.0".
set -euo pipefail
. "$(dirname "$0")/paths.sh"
cd "$repo"                       # %files paths are relative to the repo root
sif=$SIF_DIR/worldmirror.sif
if [[ ${FAKEROOT:-0} == 1 ]]; then
  apptainer build --fakeroot "$@" "$sif" apptainer/worldmirror.def
else
  # root gets no cache, so nothing root-owned is left in APPTAINER_CACHEDIR
  sudo APPTAINER_TMPDIR="$APPTAINER_TMPDIR" apptainer build --disable-cache "$@" "$sif" apptainer/worldmirror.def
  sudo chown "$(id -u):$(id -g)" "$sif"
fi
ls -lh "$sif"
