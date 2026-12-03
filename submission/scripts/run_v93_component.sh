#!/bin/bash
# Execute inside a Slurm allocation from the project directory.
set -euo pipefail
: "${SLURM_JOB_ID:?Use srun or sbatch on a compute node}"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 CUBLAS_WORKSPACE_CONFIG=:4096:8
case "${1:-}" in
  prepare) /home/minseok/.venvs/rs-hw2/bin/python -u submission/scripts/prepare_v93.py ;;
  trajectories|bayes|mlp|export) /home/minseok/.venvs/rs-hw2/bin/python -u -m submission.rs_project.confirmed_median_refit "$1" ;;
  *) echo 'Usage: run_v93_component.sh prepare|trajectories|bayes|mlp|export' >&2; exit 2 ;;
esac
