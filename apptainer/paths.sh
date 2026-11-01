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
set +a
mkdir -p "$SIF_DIR" "$CACHE_DIR" "$DATASETS_DIR" "$APPTAINER_CACHEDIR" "$APPTAINER_TMPDIR"
