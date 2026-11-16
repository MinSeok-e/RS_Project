#!/bin/bash
#SBATCH --job-name=rs-future-rare-cf
#SBATCH --partition=gpu24
#SBATCH --gres=gpu:nvidia_geforce_rtx_3090:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:05:00
set -euo pipefail
cd "$PROJECT_ROOT"
export PYTHONPATH="$SOURCE_ROOT" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
/home/minseok/.venvs/rs-hw2/bin/python -c 'import sys;sys.path.pop(0);from rs_project.future_rare_refit import main;main()' --stage future --config "$SOURCE_ROOT/configs/v58_fit.json" --out "$REFIT_OUTPUT"
