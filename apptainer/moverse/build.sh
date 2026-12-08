#!/usr/bin/env bash
# Build moverse.sif from apptainer/moverse/moverse.def without root (--fakeroot; or:
# sbatch slurm/build.sbatch moverse). Extra arguments go to apptainer build, e.g. --build-arg TORCH_CUDA_ARCH_LIST="8.0;8.9".
#
# The build runs from a copy of the needed files in APPTAINER_TMPDIR (on /bigtemp), so
# nothing is written to /tmp or the home directory. On a busy NFS share it can take an hour.
set -euo pipefail
. "$(dirname "$0")/../paths.sh"
# The image library inside apptainer keeps a small blob-info cache under
# $XDG_DATA_HOME/containers (default: ~/.local/share); keep it off the home directory too.
export XDG_DATA_HOME=$DATA_DIR/xdg-data
sif=$SIF_DIR/moverse.sif
stage=$APPTAINER_TMPDIR/moverse-build
rm -rf "$stage" && mkdir -p "$stage"
echo "== copying the build context to $stage"
tar -C "$repo" --exclude=.git -cf - apptainer/moverse/moverse.def apptainer/moverse/requirements.lock.txt MoVerse \
  | tar -C "$stage" -xf -
cd "$stage"                      # %files paths are relative to the repo root
apptainer build --fakeroot "$@" moverse.sif apptainer/moverse/moverse.def
mv moverse.sif "$sif"
cd / && rm -rf "$stage"
ls -lh "$sif"
