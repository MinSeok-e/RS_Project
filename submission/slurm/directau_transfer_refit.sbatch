#!/bin/bash
#SBATCH --job-name=rs-directau-transfer
#SBATCH --partition=gpu24
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:07:00
set -euo pipefail
cd "$PROJECT_ROOT"
export PYTHONPATH="$SOURCE_ROOT" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 CUBLAS_WORKSPACE_CONFIG=:4096:8
/home/minseok/.venvs/rs-hw2/bin/python -c 'import sys; sys.path.pop(0); from rs_project.directau_transfer_refit import main; main()' --config "$SOURCE_ROOT/configs/v37_v38_fit.json" --out "$TRANSFER_OUTPUT"
