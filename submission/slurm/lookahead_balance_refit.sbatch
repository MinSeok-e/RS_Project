#!/bin/bash
#SBATCH --job-name=rs-lookahead-balance
#SBATCH --partition=gpu24
#SBATCH --gres=gpu:nvidia_titan_rtx:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:08:00
set -euo pipefail
cd "$PROJECT_ROOT"
export PYTHONPATH="$SOURCE_ROOT" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
/home/minseok/.venvs/rs-hw2/bin/python -c 'import sys;sys.path.pop(0);from rs_project.lookahead_balance_refit import main;main()' --config "$SOURCE_ROOT/configs/v67_fit.json" --out "$REFIT_OUTPUT"
/home/minseok/.venvs/rs-hw2/bin/python -c 'import sys;sys.path.pop(0);from tests.test_lookahead_balance import main;main()' --out "$REFIT_OUTPUT"
