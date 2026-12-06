#!/bin/bash
set -euo pipefail
# Run on a Slurm compute node with the frozen config and full-history cache.
config=${1:?configuration JSON}
prepared=${2:?base full-history prepared queries}
output=${3:?new output directory}
python -m submission.rs_project.rating4_bce --config "$config" --prepared "$prepared" --out "$output"
