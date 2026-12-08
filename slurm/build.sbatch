#!/bin/bash -l
#SBATCH -J build
#SBATCH -p cpu
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 04:00:00
#SBATCH -o outputs/slurm/%x-%j.out
# Rebuild one image without root in a SLURM CPU job (fakeroot works on the CPU nodes, tested
# 2026-11-16). The new image is built next to the current one; only when the build succeeds is
# the current image kept as <image>-<its date>.sif and the new one moved into its place
# (docs/plan.md: rebuild in place, keep the old .sif). Jobs that start meanwhile use the old one.
#   sbatch -J build-worldmirror  slurm/build.sbatch worldmirror
#   sbatch -J build-hyworld-pano slurm/build.sbatch hyworld-pano
#   sbatch -J build-moverse      slurm/build.sbatch moverse
#   sbatch -J build-postproc     slurm/build.sbatch postproc
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
img=${1:?usage: sbatch slurm/build.sbatch <worldmirror|hyworld-pano|moverse|postproc>}
module load apptainer
. apptainer/paths.sh
final=$SIF_DIR/$img.sif
export SIF_DIR=$SIF_DIR/staging-${SLURM_JOB_ID:-$$}
mkdir -p "$SIF_DIR"
echo "== build $img on $(hostname) at $(date -Is), staging in $SIF_DIR"
t0=$(date +%s)
case $img in
  worldmirror)  FAKEROOT=1 bash apptainer/worldmirror/build.sh ;;
  hyworld-pano) FAKEROOT=1 bash apptainer/hyworld/build.sh hyworld-pano ;;
  moverse)      bash apptainer/moverse/build.sh ;;
  postproc)     bash apptainer/postproc/build.sh ;;
  *) echo "unknown image '$img'" >&2; exit 2 ;;
esac
rc=$?
echo "== build rc=$rc after $(( $(date +%s) - t0 )) s"
[[ $rc == 0 && -f $SIF_DIR/$img.sif ]] || { echo "build failed; $final is unchanged" >&2; exit 1; }
if [[ -f $final ]]; then
  old=${final%.sif}-$(date -r "$final" +%F).sif
  [[ ! -e $old ]] || old=${final%.sif}-$(date -r "$final" +%F)-${SLURM_JOB_ID:-$$}.sif
  mv "$final" "$old" && echo "== kept the previous image as $old"
fi
mv "$SIF_DIR/$img.sif" "$final" && rmdir "$SIF_DIR"
ls -lh "$final"
