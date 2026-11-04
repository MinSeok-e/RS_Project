#!/bin/bash
# Freeze the submitted-model package; record both the repository base and exact file hashes.
set -euo pipefail
rs_root=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
rs_commit=$(git -C "$rs_root" rev-parse HEAD)
rs_snapshot="$rs_root/snapshots/$(date -u +%Y%m%dT%H%M%S)_macrid_$$"
mkdir -p "$rs_snapshot" "$rs_root/logs" "$rs_root/results"
cp -a "$rs_root/submission" "$rs_snapshot/submission"
sbatch --output="$rs_root/logs/macrid_full_%j.log" \
 --export="ALL,PROJECT_ROOT=$rs_root,SOURCE_ROOT=$rs_snapshot/submission,RS_SOURCE_COMMIT=$rs_commit" \
 "$@" "$rs_snapshot/submission/slurm/macrid_refit.sbatch"
