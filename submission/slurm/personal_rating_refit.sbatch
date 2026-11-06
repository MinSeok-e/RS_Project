#!/bin/bash
#SBATCH --job-name=rs-personal-rating
#SBATCH --partition=gpu24
#SBATCH --qos=normal
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --gres=gpu:1
#SBATCH --time=00:18:00
set -euo pipefail
: "${PROJECT_ROOT:?}" "${SOURCE_ROOT:?}"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONUNBUFFERED=1
cd "$SOURCE_ROOT"
/home/minseok/.venvs/rs-hw2/bin/python -m rs_project.personal_rating_refit \
    --project "$PROJECT_ROOT" --config configs/v24_fit.json "$@"
