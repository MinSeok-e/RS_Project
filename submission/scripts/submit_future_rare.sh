#!/bin/bash
set -euo pipefail
rs_root=$(git rev-parse --show-toplevel)
rs_tag="future_rare_$(date -u +%Y%m%dT%H%M%S)_$$"
rs_source="$rs_root/snapshots/$rs_tag/submission"
mkdir -p "$(dirname "$rs_source")"
cp -r "$rs_root/submission" "$rs_source"
rs_future_job=$(sbatch --parsable --export="ALL,PROJECT_ROOT=$rs_root,SOURCE_ROOT=$rs_source,REFIT_OUTPUT=$rs_root/results/$rs_tag" --output="$rs_root/logs/$rs_tag-future-%j.out" --error="$rs_root/logs/$rs_tag-future-%j.err" "$rs_source/slurm/future_rare_features.sbatch")
printf '%s\n' "$rs_future_job"
sbatch --parsable --dependency="afterok:$rs_future_job" --export="ALL,PROJECT_ROOT=$rs_root,SOURCE_ROOT=$rs_source,REFIT_OUTPUT=$rs_root/results/$rs_tag" --output="$rs_root/logs/$rs_tag-refit-%j.out" --error="$rs_root/logs/$rs_tag-refit-%j.err" "$rs_source/slurm/future_rare_refit.sbatch"
printf '%s\n' "$rs_source" "$rs_root/results/$rs_tag"
