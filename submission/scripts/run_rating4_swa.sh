#!/bin/bash
set -euo pipefail
# Run on a Slurm compute node. Fixed three seeds; no validation-based selection.
config=${1:?configuration JSON}
prepared=${2:?full-history prepared queries}
output=${3:?new output directory}
for seed in 2020 2021 2022; do
  python -m submission.rs_project.rating4_swa --config "$config" --prepared "$prepared" --seed "$seed" --out "$output/seed$seed"
done
python -m submission.rs_project.rating4_swa --config "$config" --prepared "$prepared" --combine --out "$output"
