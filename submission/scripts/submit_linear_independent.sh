#!/bin/bash
# Fixed full-data training and CSV export only; Kaggle upload is separate.
set -euo pipefail
rs_root=$(git rev-parse --show-toplevel)
rs_tag="linear_independent_final_$(date -u +%Y%m%dT%H%M%S)_$$"
rs_source="$rs_root/snapshots/$rs_tag/submission"
mkdir -p "$(dirname "$rs_source")"
cp -r "$rs_root/submission" "$rs_source"
rs_out="$rs_root/results/$rs_tag"
sbatch --parsable --export="ALL,PROJECT_ROOT=$rs_root,SOURCE_ROOT=$rs_source,BOOTSTRAP_OUTPUT=$rs_out" --output="$rs_root/logs/$rs_tag-%j.out" --error="$rs_root/logs/$rs_tag-%j.err" "$rs_source/slurm/linear_independent_refit.sbatch"
printf '%s\n' "$rs_source" "$rs_out"
