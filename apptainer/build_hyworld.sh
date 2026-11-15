#!/usr/bin/env bash
# Build hyworld-pano.sif (HY-Pano 2.0, HY-World 2.0's panorama stage) from
# apptainer/hyworld-pano.def, which mirrors docker/hyworld-pano/Dockerfile. Unprivileged with
# FAKEROOT=1 (works on cougar01), otherwise sudo. The world-generation image
# (docker/hyworld/Dockerfile) has no Apptainer version: world generation was left out on
# this machine by the user's choice (2026-11-07).
#
#   FAKEROOT=1 bash apptainer/build_hyworld.sh hyworld-pano
#
# The images hold HY-World code under its license: keep them on this machine, never push them.
set -euo pipefail
. "$(dirname "$0")/paths.sh"
name=${1:?usage: build_hyworld.sh hyworld-pano [apptainer build args…]}
shift
case $name in
  hyworld-pano)
    ctx=(apptainer/hyworld-pano.def docker/hyworld-pano docker/worldmirror/NOTICE
         HY-World-2.0/License.txt HY-World-2.0/hyworld2/panogen)
    ;;
  *) echo "unknown image '$name' (only hyworld-pano)" >&2; exit 1 ;;
esac
sif=$SIF_DIR/$name.sif
stage=$APPTAINER_TMPDIR/$name-build
rm -rf "$stage" && mkdir -p "$stage"
echo "== copying the build context to $stage"
tar -C "$repo" --exclude=.git -cf - "${ctx[@]}" | tar -C "$stage" -xf -
cd "$stage"                      # %files paths are relative to the repo root
# %post sees the host's /tmp and /var/tmp unless told otherwise (apt and uv stage several GB
# there); point both at a scratch folder next to the build instead.
scratch=$stage/post-tmp
mkdir -p "$scratch"
binds=(--bind "$scratch:/tmp" --bind "$scratch:/var/tmp")
if [[ ${FAKEROOT:-0} == 1 ]]; then
  apptainer build --fakeroot "${binds[@]}" "$@" "$name.sif" "apptainer/$name.def"
else
  sudo APPTAINER_TMPDIR="$APPTAINER_TMPDIR" apptainer build --disable-cache "${binds[@]}" "$@" "$name.sif" "apptainer/$name.def"
  sudo chown "$(id -u):$(id -g)" "$name.sif"
fi
mv "$name.sif" "$sif"
cd / && rm -rf "$stage"
ls -lh "$sif"
