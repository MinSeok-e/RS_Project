#!/bin/bash
#SBATCH --partition=gpu24
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=5G
#SBATCH --gres=gpu:1
#SBATCH --time=00:05:00
#SBATCH --job-name=rs89_ema
#SBATCH --output=report/submit89_standalone/logs/fit-%A_%a.log
set -euo pipefail
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 CUBLAS_WORKSPACE_CONFIG=:4096:8
stages=(validation full)
/home/minseok/.venvs/rs-hw2/bin/python -u -c 'import sys,runpy;sys.path.insert(0,"report/submit89_standalone/source");runpy.run_module("rs_project.expanded_ema_refit",run_name="__main__")' --config report/submit89_standalone/fit_v2.json --out results/expanded_ema_20261201_v89 --stage "${stages[$SLURM_ARRAY_TASK_ID]}"
