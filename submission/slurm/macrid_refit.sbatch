#!/bin/bash
#SBATCH --job-name=rs-macrid-full
#SBATCH --partition=gpu24
#SBATCH --qos=normal
#SBATCH --cpus-per-task=2
#SBATCH --mem=3G
#SBATCH --gres=gpu:1
#SBATCH --time=00:05:00
set -euo pipefail
: "${SOURCE_ROOT:?}" "${PROJECT_ROOT:?}" "${RS_SOURCE_COMMIT:?}"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONUNBUFFERED=1
cd "$SOURCE_ROOT"
/home/minseok/.venvs/rs-hw2/bin/python -m unittest tests.test_macrid -v
/home/minseok/.venvs/rs-hw2/bin/python -m rs_project.macrid_refit \
  --data "$PROJECT_ROOT/../data" --config configs/v23.json \
  --out "$PROJECT_ROOT/results/macrid_full_${SLURM_JOB_ID}"
