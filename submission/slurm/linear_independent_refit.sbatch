#!/bin/bash
#SBATCH --job-name=rs-linear-independent
#SBATCH --partition=gpu24
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:05:00
set -euo pipefail
cd "$PROJECT_ROOT"
export PYTHONPATH="$SOURCE_ROOT" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 CUBLAS_WORKSPACE_CONFIG=:4096:8
cd "$SOURCE_ROOT"
/home/minseok/.venvs/rs-hw2/bin/python -m rs_project.linear_bootstrap_refit --help >/dev/null
cd "$PROJECT_ROOT"
/home/minseok/.venvs/rs-hw2/bin/python -c 'import sys; sys.path.pop(0); from rs_project.linear_bootstrap_refit import main; main()' --config "$SOURCE_ROOT/configs/v29_fit.json" --out "$BOOTSTRAP_OUTPUT"
