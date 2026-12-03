#!/usr/bin/env bash
# Run one fixed v90-v92 component within an allocated Slurm compute job.
set -euo pipefail
: "${SLURM_JOB_ID:?Use sbatch or srun; do not execute on the login node}"
cd "$(dirname "$0")/../.."
export PYTHONPATH="$PWD/submission${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 CUBLAS_WORKSPACE_CONFIG=:4096:8
main_python=${RS_MAIN_PYTHON:-/home/minseok/.venvs/rs-hw2/bin/python}
pfn_python=${RS_PFN_PYTHON:-/home/minseok/.venvs/clustering-vllm-20261101/bin/python}
run_selected() {
  local interpreter=$1 module=$2
  shift 2
  "$interpreter" -c 'import sys,runpy; from pathlib import Path; sys.path.insert(0,str(Path("submission").resolve())); name=sys.argv.pop(1); runpy.run_module(name,run_name="__main__")' "$module" "$@"
}
component=$1
shift
case "$component" in
  teacher) run_selected "$main_python" rs_project.top3_refit_features --index "$1" ;;
  teacher_join) run_selected "$main_python" rs_project.top3_refit_features --join ;;
  auxiliary) run_selected "$main_python" rs_project.top3_aux_features ;;
  expanded) run_selected "$main_python" rs_project.top3_expanded_refit ;;
  expanded_raw) run_selected "$main_python" rs_project.top3_expanded_exact_raw ;;
  trees) run_selected "$main_python" rs_project.top3_rank_heads --head 471 ;;
  graph) run_selected "$main_python" rs_project.top3_rank_heads --head 506 ;;
  mlp) run_selected "$main_python" rs_project.top3_rank_heads --head 620 ;;
  expanded_head) run_selected "$main_python" rs_project.top3_rank_heads --head 556 ;;
  tabicl) run_selected "$main_python" rs_project.top3_tabicl_refit --index "$1" ;;
  mitra) run_selected "$main_python" rs_project.top3_mitra_refit --index "$1" ;;
  tabpfn) run_selected "$pfn_python" rs_project.top3_pfn_refit --fold "$1" ;;
  foundation_join) run_selected "$main_python" rs_project.top3_join_foundations ;;
  idcg_head) run_selected "$main_python" rs_project.top3_rank_heads --head 669 ;;
  shared) run_selected "$main_python" rs_project.top3_export --shared ;;
  export) run_selected "$main_python" rs_project.top3_export --version "$1" ;;
  *) echo "Unknown fixed component: $component" >&2; exit 2 ;;
esac
