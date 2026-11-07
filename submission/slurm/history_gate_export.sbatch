#!/bin/bash
#SBATCH --job-name=rs-history-gate
#SBATCH --partition=gpu48
#SBATCH --cpus-per-task=1
#SBATCH --mem=3G
#SBATCH --time=00:06:00
set -euo pipefail
cd "$PROJECT_ROOT"
export PYTHONPATH="$SOURCE_ROOT" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 CUBLAS_WORKSPACE_CONFIG=:4096:8
cd "$SOURCE_ROOT"
/home/minseok/.venvs/rs-hw2/bin/python -m rs_project.history_gate_export --help >/dev/null
cd "$PROJECT_ROOT"
/home/minseok/.venvs/rs-hw2/bin/python -c 'import sys; sys.path.pop(0); from rs_project.history_gate_export import main; main()' --config "$SOURCE_ROOT/configs/v32.json" --out "$GATE_OUTPUT"
