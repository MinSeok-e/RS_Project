#!/bin/bash
# Recover export metadata after all training and CSV checks have finished.
set -euo pipefail
rs_root=$(git rev-parse --show-toplevel)
rs_out="$1"
rs_fit_source="$rs_root/snapshots/$(basename "$rs_out")/submission"
rs_resume_source="$rs_root/snapshots/$(basename "$rs_out")_finalize_$(date -u +%Y%m%dT%H%M%S)_$$/submission"
mkdir -p "$(dirname "$rs_resume_source")"
cp -r "$rs_root/submission" "$rs_resume_source"
export PROJECT_ROOT="$rs_root" SOURCE_ROOT="$rs_resume_source" FIT_SOURCE="$rs_fit_source" REFIT_OUTPUT="$rs_out"
sbatch --parsable --partition=gpu24 --gres=gpu:nvidia_titan_rtx:1 --cpus-per-task=2 --mem=4G --time=00:06:00 --job-name=rs-tail-finalize --export=ALL --chdir="$rs_root" --output="$rs_root/logs/absolute-tail-finalize-%j.out" --error="$rs_root/logs/absolute-tail-finalize-%j.err" --wrap='export PYTHONPATH="$SOURCE_ROOT" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 CUBLAS_WORKSPACE_CONFIG=:4096:8; /home/minseok/.venvs/rs-hw2/bin/python -u -c '\''import sys;sys.path.pop(0);from rs_project.absolute_tail_finalize import main;main()'\'' --out "$REFIT_OUTPUT" --fit-source "$FIT_SOURCE"'
