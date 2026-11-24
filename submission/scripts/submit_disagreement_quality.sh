#!/bin/bash
# Freeze the selected package, then replay parents/refit the gate on Slurm.
set -euo pipefail
rs_root=$(git rev-parse --show-toplevel)
if [[ "$1" == init ]]; then
  rs_tag="disagreement_quality_$(date -u +%Y%m%dT%H%M%S)_$$"
  rs_source="$rs_root/snapshots/$rs_tag/submission"
  mkdir -p "$(dirname "$rs_source")" "$rs_root/results/$rs_tag"
  cp -r "$rs_root/submission" "$rs_source"
  printf '%s\n' "$rs_source" "$rs_root/results/$rs_tag"
  exit 0
fi
rs_out="$1"; rs_source="$rs_root/snapshots/$(basename "$rs_out")/submission"
sbatch --parsable --export="ALL,PROJECT_ROOT=$rs_root,SOURCE_ROOT=$rs_source,REFIT_OUTPUT=$rs_out" --output="$rs_root/logs/$(basename "$rs_out")-%j.out" --error="$rs_root/logs/$(basename "$rs_out")-%j.err" "$rs_source/slurm/disagreement_quality.sbatch"
