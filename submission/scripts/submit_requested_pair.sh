#!/bin/bash
# Snapshot and refit one of the two explicitly selected submission models.
# This script prepares a CSV; Kaggle upload remains a separate explicit step.
set -euo pipefail
rs_model=${1:?Use mixture or pctm}
case "$rs_model" in
  mixture|pctm) ;;
  *) echo 'Use mixture or pctm' >&2; exit 2 ;;
esac
rs_root=$(git rev-parse --show-toplevel)
rs_tag="${rs_model}_$(date -u +%Y%m%dT%H%M%S)_$$"
rs_source="$rs_root/snapshots/$rs_tag/submission"
rs_out="$rs_root/results/$rs_tag"
mkdir -p "$(dirname "$rs_source")" "$rs_root/logs"
cp -r "$rs_root/submission" "$rs_source"
printf '%s\n' "$rs_source" "$rs_out"
sbatch --parsable --export="ALL,PROJECT_ROOT=$rs_root,SOURCE_ROOT=$rs_source,REFIT_OUTPUT=$rs_out" --output="$rs_root/logs/$rs_tag-%j.out" --error="$rs_root/logs/$rs_tag-%j.err" "$rs_source/slurm/${rs_model}_requested_refit.sbatch"
