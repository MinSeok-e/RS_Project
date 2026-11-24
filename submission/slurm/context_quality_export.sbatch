#!/bin/bash
#SBATCH --job-name=rs-quality-export
#SBATCH --partition=gpu24
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:05:00
set -euo pipefail
cd "$PROJECT_ROOT"
export PYTHONPATH="$SOURCE_ROOT" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
/home/minseok/.venvs/rs-hw2/bin/python -u -c 'import sys;sys.path.pop(0);from rs_project.context_quality_export import main;main()' --config "$SOURCE_ROOT/configs/v71_fit.json" --out "$REFIT_OUTPUT"
