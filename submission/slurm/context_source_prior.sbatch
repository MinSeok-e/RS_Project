#!/bin/bash
#SBATCH --job-name=rs_contextprior
#SBATCH --partition=gpu24
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=3G
#SBATCH --time=00:05:00
#SBATCH --output=report/round405_session/logs/contextprior-%j.log
set -euo pipefail
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
: "${RS_SOURCE_ROOT:?Set immutable submission source snapshot}"
: "${RS_CONFIG:?Set fixed config path}"
: "${RS_OUTPUT:?Set new output directory}"
/home/minseok/.venvs/rs-hw2/bin/python -u -c 'import os,runpy,sys; sys.path.insert(0,os.environ["RS_SOURCE_ROOT"]); runpy.run_module("rs_project.context_source_prior",run_name="__main__")' --config "$RS_CONFIG" --out "$RS_OUTPUT"
