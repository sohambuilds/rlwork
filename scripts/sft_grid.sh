#!/usr/bin/env bash
# Train the mirrored warm-start grid on 3 GPUs (one lane per GPU, jobs sequential within a lane).
# Run from the repo root via `uv run bash ...` (puts the project venv on PATH).
#
#   uv run bash scripts/sft_grid.sh L3                 # A/B for 55 60 70 80
#   MIXES="90" uv run bash scripts/sft_grid.sh L3      # add 90/10 later if needed
#   MIXES="" EXTRA="N50" uv run bash scripts/sft_grid.sh L3   # neutral start only
set -euo pipefail

D=${1:?usage: sft_grid.sh <difficulty>}
MIXES=${MIXES-"55 60 70 80"}
EXTRA=${EXTRA-""}

jobs=()
for m in $MIXES; do jobs+=("A$m" "B$m"); done
for x in $EXTRA; do jobs+=("$x"); done

mkdir -p "runs/$D/sft"

lane() {
  local gpu=$1; shift
  for name in "$@"; do
    if [[ -f "runs/$D/sft/$name/final/adapter_model.safetensors" ]]; then
      echo "[gpu $gpu] $name already trained, skipping"
      continue
    fi
    echo "[gpu $gpu] training $name"
    CUDA_VISIBLE_DEVICES=$gpu python scripts/train_sft.py --mode warm --difficulty "$D" --name "$name" \
      > "runs/$D/sft/$name.log" 2>&1
  done
}

lane0=(); lane1=(); lane2=()
for i in "${!jobs[@]}"; do
  case $((i % 3)) in
    0) lane0+=("${jobs[$i]}") ;;
    1) lane1+=("${jobs[$i]}") ;;
    2) lane2+=("${jobs[$i]}") ;;
  esac
done

lane 0 "${lane0[@]}" &
lane 1 "${lane1[@]}" &
lane 2 "${lane2[@]}" &
wait
echo "grid done: ${jobs[*]}"
