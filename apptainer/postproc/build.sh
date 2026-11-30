#!/usr/bin/env bash
# Build postproc.sif from apptainer/postproc.def without root (--fakeroot). Nothing from the repo
# goes into the image, so the build runs from a copy of the .def alone in APPTAINER_TMPDIR.
set -euo pipefail
. "$(dirname "$0")/../paths.sh"
export XDG_DATA_HOME=$DATA_DIR/xdg-data          # keep apptainer's blob-info cache off the home directory
sif=$SIF_DIR/postproc.sif
stage=$APPTAINER_TMPDIR/postproc-build
rm -rf "$stage" && mkdir -p "$stage/apptainer"
cp "$repo/apptainer/postproc.def" "$stage/apptainer/"
cd "$stage"
apptainer build --fakeroot "$@" postproc.sif apptainer/postproc.def
apptainer exec postproc.sif uv pip freeze --python /opt/venv/bin/python > "$repo/docker/postproc/requirements.lock.txt" || true
mv postproc.sif "$sif"
cd / && rm -rf "$stage"
ls -lh "$sif"
