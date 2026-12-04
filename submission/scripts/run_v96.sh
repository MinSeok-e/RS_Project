#!/bin/bash
# Run on compute nodes with the existing v93 data/features and audited parents.
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH=. OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 CUBLAS_WORKSPACE_CONFIG=:4096:8
/home/minseok/.venvs/rs-hw2/bin/python -u -m submission.rs_project.best_cross_refit "$@"
