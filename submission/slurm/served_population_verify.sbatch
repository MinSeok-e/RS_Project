#!/bin/bash
#SBATCH --job-name=rs-served-verify
#SBATCH --partition=gpu24
#SBATCH --gres=gpu:nvidia_titan_rtx:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=5G
#SBATCH --time=00:06:00
set -euo pipefail
cd "$PROJECT_ROOT"
export PYTHONPATH="$SOURCE_ROOT" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
/home/minseok/.venvs/rs-hw2/bin/python -c 'import sys;sys.path.pop(0);from tests.test_served_population import main;main()' --out "$REFIT_OUTPUT"
/home/minseok/.venvs/rs-hw2/bin/python -c 'import json,os;from pathlib import Path;p=Path(os.environ["REFIT_OUTPUT"]);assert all(json.loads((p/f).read_text())["status"]=="passed" for f in ["extraction_audit.json","full_audit.json","independent_replay_audit.json"]);(p/"completion_recovery.json").write_text(json.dumps(dict(status="complete",verification_job=os.environ["SLURM_JOB_ID"],models_retrained=False,prior_job=105426)))'
