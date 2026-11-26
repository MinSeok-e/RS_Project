#!/bin/bash
# Run from the project root after the fixed v73 and v76 parent refits.
# Example: sbatch submission/slurm/vae_agreement_refit.sbatch submission/configs/v77_fit.json results/vae_agreement_new
#SBATCH --partition=gpu24
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --gres=gpu:nvidia_titan_rtx:1
#SBATCH --time=00:15:00
#SBATCH --job-name=rs_vae_agreement
#SBATCH --output=submissions/vae_agreement_%j.log
set -euo pipefail
config="${1:?fixed submission config JSON}"
out="${2:?new results directory}"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 CUBLAS_WORKSPACE_CONFIG=:4096:8
export RS_SOURCE_DIR="${RS_SOURCE_DIR:-$PWD/submission}"
py="${RS_PYTHON:-/home/minseok/.venvs/rs-hw2/bin/python}"
"$py" -c 'import os,sys;sys.path.insert(0,os.environ["RS_SOURCE_DIR"]);from rs_project.vae_agreement_refit import main;main()' --config "$config" --out "$out"
