#!/bin/bash
#SBATCH --job-name=rs-mapped-linear
#SBATCH --partition=gpu48
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:15:00
set -euo pipefail
cd "$PROJECT_ROOT"
export PYTHONPATH="$SOURCE_ROOT" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 CUBLAS_WORKSPACE_CONFIG=:4096:8
for rs_version in 33 34 35 36; do
 /home/minseok/.venvs/rs-hw2/bin/python -c 'import sys; sys.path.pop(0); from rs_project.linear_bootstrap_refit import main; main()' --config "$SOURCE_ROOT/configs/v${rs_version}_fit.json" --out "${MAPPED_OUTPUT}_v${rs_version}"
done
