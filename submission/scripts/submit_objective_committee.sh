#!/bin/bash
set -euo pipefail
rs_root=$(git rev-parse --show-toplevel)
rs_tag="objective_committee_$(date -u +%Y%m%dT%H%M%S)_$$"
rs_source="$rs_root/snapshots/$rs_tag/submission"
mkdir -p "$(dirname "$rs_source")"
cp -r "$rs_root/submission" "$rs_source"
sbatch --parsable --export="ALL,PROJECT_ROOT=$rs_root,SOURCE_ROOT=$rs_source,REFIT_OUTPUT=$rs_root/results/$rs_tag" --output="$rs_root/logs/$rs_tag-%j.out" --error="$rs_root/logs/$rs_tag-%j.err" "$rs_source/slurm/objective_committee_export.sbatch"
printf '%s\n' "$rs_source" "$rs_root/results/$rs_tag"
