#!/bin/bash
# Run from project root after audited v77/v78 parent refits.
#SBATCH --partition=gpu24
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:08:00
#SBATCH --job-name=rs_candidate_weight
#SBATCH --output=submissions/candidate_weight_%j.log
set -euo pipefail
config="${1:?fixed submission config JSON}"
out="${2:?new results directory}"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export RS_SOURCE_DIR="${RS_SOURCE_DIR:-$PWD/submission}"
py="${RS_PYTHON:-/home/minseok/.venvs/rs-hw2/bin/python}"
"$py" -c 'import os,sys;sys.path.insert(0,os.environ["RS_SOURCE_DIR"]);from rs_project.vae_candidate_weight_refit import main;main()' --config "$config" --out "$out"
