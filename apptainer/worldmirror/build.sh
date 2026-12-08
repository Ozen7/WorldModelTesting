#!/usr/bin/env bash
# Build worldmirror.sif from apptainer/worldmirror/worldmirror.def without root (~40 min):
#   FAKEROOT=1 bash apptainer/worldmirror/build.sh      (or: sbatch slurm/build.sbatch worldmirror)
# Without FAKEROOT=1 it asks for sudo. Extra arguments go to apptainer build, e.g.
# --build-arg TORCH_CUDA_ARCH_LIST="8.0;9.0". The build runs from a copy of the needed files in
# APPTAINER_TMPDIR, then moves the image into SIF_DIR.
set -euo pipefail
. "$(dirname "$0")/../paths.sh"
sif=$SIF_DIR/worldmirror.sif
stage=$APPTAINER_TMPDIR/worldmirror-build
rm -rf "$stage" && mkdir -p "$stage"
echo "== copying the build context to $stage"
tar -C "$repo" --exclude=.git -cf - apptainer/worldmirror/worldmirror.def apptainer/worldmirror/requirements.lock.txt \
  apptainer/worldmirror/NOTICE HY-World-2.0 \
  | tar -C "$stage" -xf -
cd "$stage"                      # %files paths are relative to the repo root
if [[ ${FAKEROOT:-0} == 1 ]]; then
  apptainer build --fakeroot "$@" worldmirror.sif apptainer/worldmirror/worldmirror.def
else
  # root gets no cache, so nothing root-owned is left in APPTAINER_CACHEDIR
  sudo APPTAINER_TMPDIR="$APPTAINER_TMPDIR" apptainer build --disable-cache "$@" worldmirror.sif apptainer/worldmirror/worldmirror.def
  sudo chown "$(id -u):$(id -g)" worldmirror.sif
fi
mv worldmirror.sif "$sif"
cd / && rm -rf "$stage"
ls -lh "$sif"
