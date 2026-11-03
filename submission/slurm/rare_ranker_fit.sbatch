#!/bin/bash
#SBATCH --partition=gpu24
#SBATCH --qos=normal
#SBATCH --cpus-per-task=2
#SBATCH --mem=3G
#SBATCH --gres=gpu:1
#SBATCH --time=00:06:00
set -euo pipefail
: "${PROJECT_ROOT:?}" "${SOURCE_ROOT:?}" "${RS_FIT_CONFIG:?}"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONUNBUFFERED=1
cd "$SOURCE_ROOT"
/home/minseok/.venvs/rs-hw2/bin/python -m rs_project.rare_ranker_fit --project "$PROJECT_ROOT" --config "configs/$RS_FIT_CONFIG" --out "$PROJECT_ROOT/results/rare_final_${SLURM_JOB_ID}"
