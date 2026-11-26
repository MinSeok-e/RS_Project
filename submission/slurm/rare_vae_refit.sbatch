#!/bin/bash
# Run from the project root. Config paths are relative to that root.
# extract: --partition=gpu24 --gres=gpu:nvidia_geforce_rtx_3090:1 --mem=5G
# seed: --partition=gpu24 --gres=gpu:nvidia_geforce_rtx_3090:1 --mem=3G
# serving: --partition=gpu24 --mem=3G (no GPU)
# refit: --partition=gpu24 --gres=gpu:nvidia_titan_rtx:1 --mem=5G
# All stages: --ntasks=1 --cpus-per-task=2; set an appropriate --time.
# Order: extract; seed (array0-4); serving; refit.
#SBATCH --job-name=rs_rare_vae
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --output=submissions/rare_vae_%A_%a.log
set -euo pipefail
mode="${1:?extract, seed, serving, or refit}"
config="${2:?fixed submission config JSON}"
out="${3:?new results directory}"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 CUBLAS_WORKSPACE_CONFIG=:4096:8
export RS_SOURCE_DIR="${RS_SOURCE_DIR:-$PWD/submission}"
py="${RS_PYTHON:-/home/minseok/.venvs/rs-hw2/bin/python}"
if [[ "$mode" == refit ]]; then
  "$py" -c 'import os,sys;sys.path.insert(0,os.environ["RS_SOURCE_DIR"]);from rs_project.rare_vae_refit import main;main()' --config "$config" --out "$out"
elif [[ "$mode" == seed ]]; then
  "$py" -c 'import os,sys;sys.path.insert(0,os.environ["RS_SOURCE_DIR"]);from rs_project.rare_vae_features import main;main()' seed --config "$config" --out "$out" --seed "$((2020 + ${SLURM_ARRAY_TASK_ID:?array0-4}))"
else
  "$py" -c 'import os,sys;sys.path.insert(0,os.environ["RS_SOURCE_DIR"]);from rs_project.rare_vae_features import main;main()' "$mode" --config "$config" --out "$out"
fi
