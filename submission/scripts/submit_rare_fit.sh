#!/bin/bash
# Refit one fixed submitted configuration, e.g. v18_fit.json.
set -euo pipefail
rs_config=${1:?configuration filename};shift
rs_root=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
rs_commit=$(git -C "$rs_root" rev-parse HEAD)
rs_snapshot="$rs_root/snapshots/$(date -u +%Y%m%dT%H%M%S)_rare_fit_$$"
mkdir -p "$rs_snapshot"
git -C "$rs_root" archive "$rs_commit" submission | tar -x -C "$rs_snapshot"
sbatch --output="$rs_root/logs/rare-final-%j.out" --error="$rs_root/logs/rare-final-%j.err" --export="ALL,PROJECT_ROOT=$rs_root,SOURCE_ROOT=$rs_snapshot/submission,RS_FIT_CONFIG=$rs_config" "$@" "$rs_snapshot/submission/slurm/rare_ranker_fit.sbatch"
