#!/bin/bash
#SBATCH --job-name=rs-context-refit
#SBATCH --partition=gpu24
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=5G
#SBATCH --time=00:12:00
set -euo pipefail
cd "$PROJECT_ROOT"
export PYTHONPATH="$SOURCE_ROOT" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 CUBLAS_WORKSPACE_CONFIG=:4096:8
cd "$SOURCE_ROOT"
/home/minseok/.venvs/rs-hw2/bin/python -m rs_project.context_refit --help >/dev/null
cd "$PROJECT_ROOT"
/home/minseok/.venvs/rs-hw2/bin/python -c 'import sys; sys.path.pop(0); from rs_project.context_refit import main; main()' --config "$SOURCE_ROOT/configs/v25_v26_fit.json" --out "$CONTEXT_OUTPUT"
