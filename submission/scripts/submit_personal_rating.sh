#!/bin/bash
# Refit the fixed v24 model, then export its CSV. Kaggle upload is a separate action.
set -euo pipefail
rs_root=$(git rev-parse --show-toplevel)
rs_tag="v24_$(date -u +%Y%m%dT%H%M%S)_$$"
rs_source="$rs_root/snapshots/$rs_tag/submission"
rs_results="$rs_root/results/$rs_tag"
mkdir -p "$(dirname "$rs_source")" "$rs_results" "$rs_root/logs"
cp -r "$rs_root/submission" "$rs_source"
rs_common=(--parsable --export="ALL,PROJECT_ROOT=$rs_root,SOURCE_ROOT=$rs_source")
rs_script="$rs_source/slurm/personal_rating_refit.sbatch"
rs_linear=$(sbatch "${rs_common[@]}" --time=00:10:00 --output="$rs_root/logs/$rs_tag-linear-%j.out" --error="$rs_root/logs/$rs_tag-linear-%j.err" "$rs_script" --stage linear --out "$rs_results/linear")
rs_personal=$(sbatch "${rs_common[@]}" --output="$rs_root/logs/$rs_tag-personal-%j.out" --error="$rs_root/logs/$rs_tag-personal-%j.err" "$rs_script" --stage personal --out "$rs_results/personal")
rs_rating=$(sbatch "${rs_common[@]}" --dependency="afterok:$rs_linear" --output="$rs_root/logs/$rs_tag-rating-%j.out" --error="$rs_root/logs/$rs_tag-rating-%j.err" "$rs_script" --stage rating --linear "$rs_results/linear" --out "$rs_results/rating")
rs_export=$(sbatch "${rs_common[@]}" --dependency="afterok:$rs_personal:$rs_rating" --gres=none --mem=2G --time=00:03:00 --output="$rs_root/logs/$rs_tag-export-%j.out" --error="$rs_root/logs/$rs_tag-export-%j.err" "$rs_script" --stage export --linear "$rs_results/linear" --personal "$rs_results/personal" --rating "$rs_results/rating" --out "$rs_results/export")
printf 'linear=%s personal=%s rating=%s export=%s\noutput=%s\n' "$rs_linear" "$rs_personal" "$rs_rating" "$rs_export" "$rs_results"
squeue -j "$rs_linear,$rs_personal,$rs_rating,$rs_export"
