#!/bin/bash
#SBATCH --partition=gpu24
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=5G
#SBATCH --gres=gpu:1
#SBATCH --time=00:05:00
#SBATCH --job-name=rs89_features
#SBATCH --output=report/submit89_standalone/logs/prepare-%A_%a.log
set -euo pipefail
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONPATH="$PWD/report/submit89_standalone/source"
stages=(validation full)
 /home/minseok/.venvs/rs-hw2/bin/python -u -c 'import sys,runpy;sys.path.insert(0,"report/submit89_standalone/source");runpy.run_module("rs_project.expanded_linear_features_v2",run_name="__main__")' --config report/submit89_standalone/fit_v2.json --out report/submit89_standalone/features_v2 --stage "${stages[$SLURM_ARRAY_TASK_ID]}"
