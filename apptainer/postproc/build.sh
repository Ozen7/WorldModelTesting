#!/usr/bin/env bash
# Build postproc.sif from apptainer/postproc/postproc.def without root (--fakeroot). Nothing from the repo
# goes into the image, so the build runs from a copy of the .def alone in APPTAINER_TMPDIR.
set -euo pipefail
. "$(dirname "$0")/../paths.sh"
export XDG_DATA_HOME=$DATA_DIR/xdg-data          # keep apptainer's blob-info cache off the home directory
sif=$SIF_DIR/postproc.sif
stage=$APPTAINER_TMPDIR/postproc-build
rm -rf "$stage" && mkdir -p "$stage/apptainer/postproc"
cp "$repo/apptainer/postproc/postproc.def" "$stage/apptainer/postproc/"
cd "$stage"
apptainer build --fakeroot "$@" postproc.sif apptainer/postproc/postproc.def
apptainer exec postproc.sif uv pip freeze --python /opt/venv/bin/python > "$repo/apptainer/postproc/requirements.lock.txt" || true
mv postproc.sif "$sif"
cd / && rm -rf "$stage"
ls -lh "$sif"
