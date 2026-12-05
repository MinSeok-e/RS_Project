#!/bin/bash
set -euo pipefail
# Run inside a Slurm GPU allocation after preparing the pinned full-history inputs.
python -m submission.rs_project.rankformer_refit --config "${1:?configuration JSON}" --out "${2:?output directory}"
