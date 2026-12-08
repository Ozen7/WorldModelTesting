# Sourced by the scripts in apptainer/: reads apptainer/config.env, fills in the defaults
# from config.env.example, and exports the result (download_weights.sh and apptainer read it).
repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
set -a
if [[ -f $repo/apptainer/config.env ]]; then . "$repo/apptainer/config.env"; fi
DATA_DIR=${DATA_DIR:-$HOME/worldmodels-data}
WEIGHTS_DIR=${WEIGHTS_DIR:-$DATA_DIR/weights}
SIF_DIR=${SIF_DIR:-$DATA_DIR/sif}
CACHE_DIR=${CACHE_DIR:-$DATA_DIR/cache}
DATASETS_DIR=${DATASETS_DIR:-$DATA_DIR/datasets}
APPTAINER_CACHEDIR=${APPTAINER_CACHEDIR:-$DATA_DIR/apptainer-cache}
APPTAINER_TMPDIR=${APPTAINER_TMPDIR:-/tmp/$(id -un)-apptainer}
TMP_DIR=${TMP_DIR:-$DATA_DIR/tmp}                 # mounted at /tmp inside the containers
set +a
mkdir -p "$SIF_DIR" "$CACHE_DIR" "$DATASETS_DIR" "$APPTAINER_CACHEDIR" "$APPTAINER_TMPDIR" "$TMP_DIR"
# On machines with environment modules (the UVA CS servers: Lmod), apptainer is only on PATH once loaded.
if ! command -v apptainer >/dev/null && command -v module >/dev/null; then
  u=${-//[^u]/}; set +u; module load apptainer 2>/dev/null; [[ -z $u ]] || set -u
fi
command -v apptainer >/dev/null || { echo "apptainer not found (try: module load apptainer)" >&2; exit 1; }
