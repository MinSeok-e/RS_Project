#!/bin/bash
set -euo pipefail
# Execute on a Slurm compute node. See config for frozen data/feature provenance.
config=${1:?configuration JSON}
prepared=${2:?base full-history prepared queries}
output=${3:?new output directory}
python -m submission.rs_project.rating4_zero12 --config "$config" --prepared "$prepared" --out "$output"
