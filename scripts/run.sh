#!/usr/bin/env bash
set -euo pipefail

if (( $# < 5 || $# > 6 )); then
    echo "Usage: bash scripts/run.sh BACKBONE DATASET DATA_DIR CHECKPOINT RUN_DIR [CLIP_WEIGHTS]" >&2
    exit 2
fi
args=("$1" "$2" --data "$3" --from-backbone "$4" --out "$5")
if [[ -n "${SEED:-}" ]]; then args+=(--seed "$SEED"); fi
if [[ -n "${TROIKA_CODE:-}" ]]; then args+=(--troika-code "$TROIKA_CODE"); fi
if [[ -n "${6:-}" ]]; then args+=(--clip-weights "$6"); fi
exec python "$(dirname "$0")/../reproduce.py" "${args[@]}"
