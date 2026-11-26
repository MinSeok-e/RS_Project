#!/bin/bash
# Run from project root after the fixed v77 parent refit.
# oof: --gres=gpu:nvidia_titan_rtx:1 --mem=8G --time=00:05:00
# finish: no GPU, --mem=5G --time=00:10:00; start after oof completes.
#SBATCH --partition=gpu24
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --job-name=rs_vae_insert
#SBATCH --output=submissions/vae_insert_%j.log
set -euo pipefail
stage="${1:?oof or finish}"
config="${2:?fixed submission config JSON}"
out="${3:?new results directory}"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 CUBLAS_WORKSPACE_CONFIG=:4096:8
export RS_SOURCE_DIR="${RS_SOURCE_DIR:-$PWD/submission}"
py="${RS_PYTHON:-/home/minseok/.venvs/rs-hw2/bin/python}"
"$py" -c 'import os,sys;sys.path.insert(0,os.environ["RS_SOURCE_DIR"]);from rs_project.vae_insert_refit import main;main()' "$stage" --config "$config" --out "$out"
