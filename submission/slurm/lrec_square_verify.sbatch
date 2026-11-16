#!/bin/bash
#SBATCH --job-name=rs-lrec-verify
#SBATCH --partition=gpu24
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=2G
#SBATCH --time=00:03:00
set -euo pipefail
cd "$PROJECT_ROOT"
export PYTHONPATH="$SOURCE_ROOT" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
/home/minseok/.venvs/rs-hw2/bin/python -c 'import sys;sys.path.pop(0);from tests.test_lrec_square import main;main()' --out "$REFIT_OUTPUT"
