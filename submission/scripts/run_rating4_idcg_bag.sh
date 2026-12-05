#!/bin/bash
set -euo pipefail
# Execute through Slurm. Refit all three fixed seeds, then average their scores.
config=${1:?configuration JSON}
prepared=${2:?prepared full-history queries}
output=${3:?output root}
for model_seed in 2020 2021 2022; do
  python -m submission.rs_project.rating4_idcg_bag --config "$config" --prepared "$prepared" --seed "$model_seed" --out "$output/seed$model_seed"
done
python -m submission.rs_project.rating4_idcg_bag --config "$config" --prepared "$prepared" --combine --out "$output"
