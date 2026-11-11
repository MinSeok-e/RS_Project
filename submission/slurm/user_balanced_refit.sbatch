#!/bin/bash
#SBATCH --job-name=rs-user-balanced
#SBATCH --partition=gpu24
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=6G
#SBATCH --time=00:05:00
set -euo pipefail
cd "$PROJECT_ROOT"
export PYTHONPATH="$SOURCE_ROOT" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
/home/minseok/.venvs/rs-hw2/bin/python -c 'import sys; sys.path.pop(0); from rs_project.user_balanced_refit import main; main()' --config "$SOURCE_ROOT/configs/v41_fit.json" --out "$REFIT_OUTPUT"
