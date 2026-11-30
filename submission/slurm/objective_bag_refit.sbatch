#!/bin/bash
#SBATCH --partition=gpu24
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=5G
#SBATCH --gres=gpu:1
#SBATCH --time=00:06:00
#SBATCH --job-name=rs_objectivebag_refit
#SBATCH --output=report/submit88_threehead/logs/refit-%A_%a.log
set -euo pipefail
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 CUBLAS_WORKSPACE_CONFIG=:4096:8
: "${RS_SOURCE_ROOT:?}" "${RS_CONFIG:?}" "${RS_OUTPUT:?}"
/home/minseok/.venvs/rs-hw2/bin/python -u -c 'import os,runpy,sys;sys.path.insert(0,os.environ["RS_SOURCE_ROOT"]);runpy.run_module("rs_project.objective_bag_refit",run_name="__main__")' --config "$RS_CONFIG" --out "$RS_OUTPUT" --member "${SLURM_ARRAY_TASK_ID:-0}"
