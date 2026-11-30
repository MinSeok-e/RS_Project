#!/bin/bash
#SBATCH --job-name=rs_portfolio_fit
#SBATCH --partition=gpu24
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=2G
#SBATCH --time=00:03:00
#SBATCH --output=report/round428_session/logs/portfolio-fit-%j.log
set -euo pipefail
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
: "${RS_SOURCE_ROOT:?}" "${RS_CONFIG:?}" "${RS_OUTPUT:?}"
/home/minseok/.venvs/rs-hw2/bin/python -u -c 'import os,runpy,sys;sys.path.insert(0,os.environ["RS_SOURCE_ROOT"]);runpy.run_module("rs_project.score_portfolio",run_name="__main__")' --config "$RS_CONFIG" --out "$RS_OUTPUT"
