#!/bin/bash
set -euo pipefail
# Execute through srun/sbatch from the project directory.
config=${1:?configuration JSON path}
prepared=${2:?prepared full-history query file}
output=${3:?new output directory}
python -m submission.rs_project.rating4_standalone --config "$config" --prepared "$prepared" --out "$output"
