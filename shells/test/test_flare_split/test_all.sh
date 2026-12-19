#!/usr/bin/env bash
# Evaluate best and last checkpoints for CNN/ViT ratios 10% through 90%.
# Usage: bash shells/test/test_flare_split/test_all.sh [--dry-run]
set -euo pipefail
shopt -s nullglob

flare_dry_run=false
if [[ $# -eq 1 && $1 == --dry-run ]]; then
  flare_dry_run=true
elif [[ $# -ne 0 ]]; then
  echo "Usage: $0 [--dry-run]" >&2
  exit 2
fi

flare_script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
flare_repo_root="$(cd -- "${flare_script_dir}/../../.." && pwd)"
cd "${flare_repo_root}"

# Check every experiment before starting inference. Include all saved runs.
flare_checkpoints=()
for flare_backbone in cnn vit; do
  for flare_ratio in 10 20 30 40 50 60 70 80 90; do
    flare_experiment="logs/flare_split/solar_predictor_${flare_backbone}_ratio${flare_ratio}"
    flare_runs=("${flare_experiment}"/*/)
    if [[ ${#flare_runs[@]} -eq 0 ]]; then
      echo "No training runs found: ${flare_experiment}" >&2
      exit 1
    fi

    for flare_run in "${flare_runs[@]}"; do
      flare_configs=("${flare_run}"configs/*-project.yaml)
      flare_best=("${flare_run}"checkpoints/epoch=*.ckpt)
      if [[ ${#flare_configs[@]} -eq 0 || ${#flare_best[@]} -ne 1 ]]; then
        echo "Expected a saved project config and exactly one best checkpoint: ${flare_run}" >&2
        exit 1
      fi

      for flare_checkpoint in "${flare_best[0]}" "${flare_run}checkpoints/last.ckpt"; do
        if [[ ! -f ${flare_checkpoint} || ! -r ${flare_checkpoint} ]]; then
          echo "Checkpoint is missing or unreadable: ${flare_checkpoint}" >&2
          exit 1
        fi
        flare_checkpoints+=("${flare_checkpoint}")
      done
    done
  done
done

echo "Evaluating ${#flare_checkpoints[@]} checkpoints; results: logs/test_results/"
for flare_checkpoint in "${flare_checkpoints[@]}"; do
  flare_command=(python -m downstream.flare.test
    -r "${flare_checkpoint}" --split validation --metrics all)
  if [[ ${flare_dry_run} == true ]]; then
    printf '%q ' "${flare_command[@]}"
    printf '\n'
  else
    echo "Testing ${flare_checkpoint}"
    "${flare_command[@]}"
  fi
done
