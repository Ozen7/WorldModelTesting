#!/usr/bin/env bash
# Build panoworld.sif from apptainer/panoworld/panoworld.def. Unprivileged with FAKEROOT=1
# (APPTAINER_TMPDIR on /bigtemp); otherwise it asks for sudo. Extra arguments go
# to apptainer build. Like apptainer/worldmirror/build.sh it builds from a copy of the needed files in
# APPTAINER_TMPDIR, then moves the image into SIF_DIR.
#
#   FAKEROOT=1 bash apptainer/panoworld/build.sh
set -euo pipefail
. "$(dirname "$0")/../paths.sh"
sif=$SIF_DIR/panoworld.sif
stage=$APPTAINER_TMPDIR/panoworld-build
rm -rf "$stage" && mkdir -p "$stage"
echo "== copying the build context to $stage"
# Upstream's .dockerignore leaves out .venv, .git, checkpoints, datasets and output.
tar -C "$repo" --exclude=.git --exclude=PanoWorld/.venv --exclude=PanoWorld/checkpoints \
  --exclude=PanoWorld/datasets --exclude=PanoWorld/output \
  -cf - apptainer/panoworld/panoworld.def PanoWorld | tar -C "$stage" -xf -
# The lock pins every package; without one (first build) the image resolves it and keeps it.
mkdir -p "$stage/apptainer/panoworld"
if [[ -s $repo/apptainer/panoworld/uv.lock ]]; then
  cp "$repo/apptainer/panoworld/uv.lock" "$stage/apptainer/panoworld/uv.lock"
else
  echo "== no apptainer/panoworld/uv.lock: the build resolves one (copy it out afterwards)"
  : >"$stage/apptainer/panoworld/uv.lock"
fi
cd "$stage"                      # %files paths are relative to the repo root
if [[ ${FAKEROOT:-0} == 1 ]]; then
  apptainer build --fakeroot "$@" panoworld.sif apptainer/panoworld/panoworld.def
else
  sudo APPTAINER_TMPDIR="$APPTAINER_TMPDIR" apptainer build --disable-cache "$@" panoworld.sif apptainer/panoworld/panoworld.def
  sudo chown "$(id -u):$(id -g)" panoworld.sif
fi
mv panoworld.sif "$sif"
cd / && rm -rf "$stage"
ls -lh "$sif"
if [[ ! -s $repo/apptainer/panoworld/uv.lock ]]; then
  apptainer exec "$sif" cat /workspace/uv.lock >"$repo/apptainer/panoworld/uv.lock"
  echo "== saved the resolved lock to apptainer/panoworld/uv.lock (later builds install exactly it)"
fi
