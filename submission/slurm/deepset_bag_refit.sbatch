#!/bin/bash
#SBATCH --partition=gpu24
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=6G
#SBATCH --gres=gpu:1
#SBATCH --nodelist=a-titanrtx-01
#SBATCH --time=00:05:00
#SBATCH --job-name=rs_deepset_refit
#SBATCH --output=report/round428_session/logs/deepset-refit-%j.log
set -euo pipefail
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 CUBLAS_WORKSPACE_CONFIG=:4096:8
: "${RS_SOURCE_ROOT:?}" "${RS_CONFIG:?}" "${RS_OUTPUT:?}"
/home/minseok/.venvs/rs-hw2/bin/python -u -c 'import os,runpy,sys;sys.path.insert(0,os.environ["RS_SOURCE_ROOT"]);runpy.run_module("rs_project.deepset_bag_refit",run_name="__main__")' --config "$RS_CONFIG" --out "$RS_OUTPUT"
