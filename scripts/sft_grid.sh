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
    if ! CUDA_VISIBLE_DEVICES=$gpu python scripts/train_sft.py --mode warm --difficulty "$D" --name "$name" \
        > "runs/$D/sft/$name.log" 2>&1; then
      # one write per failure, so parallel lanes don't interleave their reports
      printf '[gpu %s] FAILED %s; last lines of runs/%s/sft/%s.log:\n%s\n' "$gpu" "$name" "$D" "$name" \
        "$(tail -n 25 "runs/$D/sft/$name.log" | sed 's/^/    /')"
      return 1
    fi
    echo "[gpu $gpu] finished $name"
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

pids=()
lane 0 "${lane0[@]}" & pids+=($!)
lane 1 "${lane1[@]}" & pids+=($!)
lane 2 "${lane2[@]}" & pids+=($!)
status=0
for pid in "${pids[@]}"; do
  wait "$pid" || status=1   # a bare `wait` would report success even if every lane failed
done
if [[ $status -ne 0 ]]; then
  echo "grid FAILED (see above); finished adapters are kept and skipped on the next run"
  exit 1
fi
echo "grid done: ${jobs[*]}"
