#!/bin/bash
#SBATCH --job-name=rs-pctm-rare
#SBATCH --partition=gpu24
#SBATCH --gres=gpu:nvidia_titan_rtx:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:14:00
set -euo pipefail
cd "$PROJECT_ROOT"
export PYTHONPATH="$SOURCE_ROOT" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 CUBLAS_WORKSPACE_CONFIG=:4096:8
/home/minseok/.venvs/rs-hw2/bin/python -u -c 'import sys;sys.path.pop(0);from rs_project.pctm_rare_refit import main;main()' --config "$SOURCE_ROOT/configs/v75_fit.json" --out "$REFIT_OUTPUT"
