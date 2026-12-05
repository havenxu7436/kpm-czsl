#!/usr/bin/env bash
set -euo pipefail

if (( $# < 5 || $# > 6 )); then
    echo "Usage: bash scripts/run.sh BACKBONE DATASET DATA_DIR CHECKPOINT RUN_DIR [CLIP_WEIGHTS]" >&2
    exit 2
fi
backbone=$1
dataset=$2
data=$3
checkpoint=$4
out=$5
clip_weights=${6:-}
code=${TROIKA_CODE:-../Troika/code}
if [[ "$backbone" == troika && ! -f "$code/model/troika.py" ]]; then
    echo "Set TROIKA_CODE to the upstream code directory. See docs/usage.md." >&2
    exit 2
fi
if [[ "$backbone" == troika && ! -f "$clip_weights" ]]; then
    echo "Supply the ViT-L/14 weights as the sixth argument." >&2
    exit 2
fi
if [[ -e "$out" ]]; then
    echo "Choose a new run directory: $out" >&2
    exit 2
fi
mkdir -p "$out"
common=(--backbone "$backbone" --dataset "$dataset" --data "$data" --checkpoint "$checkpoint")
for phase in train val test; do
    for world in cw ow; do
        if [[ "$world" == ow && ( "$phase" == train || ( "$phase" == val && "$backbone" != troika ) ) ]]; then
            continue
        fi
        extra=()
        if [[ "$backbone" == troika ]]; then
            config="$code/config/troika/$dataset.yml"
            if [[ "$world" == ow ]]; then config="$code/config/troika/$dataset-ow.yml"; fi
            extra=(--troika-code "$code" --config "$config" --clip-weights "$clip_weights")
        fi
        python extract.py "${common[@]}" "${extra[@]}" --split "$phase" --world "$world" --out "$out/$phase-$world"
    done
done
seed_flags=()
if [[ -n "${SEED:-}" ]]; then seed_flags=(--seed "$SEED"); fi
python train.py --train "$out/train-cw" --val "$out/val-cw" --out "$out/head.pt" "${seed_flags[@]}"
python evaluate.py --cache "$out/test-cw" --head "$out/head.pt" | tee "$out/test-cw.json"
extra=()
if [[ "$backbone" == troika ]]; then
    extra=(--feasibility "$code/data/feasibility_$dataset.pt")
    python evaluate.py --cache "$out/val-ow" --head "$out/head.pt" "${extra[@]}" > "$out/calibration.json"
    threshold=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["threshold"])' "$out/calibration.json")
    extra+=(--threshold "$threshold")
fi
python evaluate.py --cache "$out/test-ow" --head "$out/head.pt" "${extra[@]}" | tee "$out/test-ow.json"
