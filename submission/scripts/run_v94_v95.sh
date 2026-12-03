#!/bin/bash
set -euo pipefail
: "${SLURM_JOB_ID:?Run this command through Slurm with one Titan RTX GPU}"
cd /home/minseok/data/semester/1/RS/project
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONPATH=.
/home/minseok/.venvs/rs-hw2/bin/python -u -m submission.rs_project.top3_dec4_export --configs submission/configs/v94.json submission/configs/v95.json
