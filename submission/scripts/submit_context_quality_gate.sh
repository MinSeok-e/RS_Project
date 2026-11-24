#!/bin/bash
# Prepare a frozen run; subsequent actions use this run's frozen source.
# Usage: bash submission/scripts/submit_context_quality_gate.sh init
# Then: ... RUN_ROOT pairs validation 0
#       ... RUN_ROOT pairs full -1
#       ... RUN_ROOT pairs full '0-14%2'
#       ... RUN_ROOT oof validation '0-9%2'
#       ... RUN_ROOT oof full '0-11%2'
#       ... RUN_ROOT gate validation 0
#       ... RUN_ROOT gate full 0
#       ... RUN_ROOT export
# Wait for successful prerequisite stages before each dependent action.
set -euo pipefail
rs_root=$(git rev-parse --show-toplevel)
if [[ "$1" == init ]]; then
  rs_tag="context_quality_$(date -u +%Y%m%dT%H%M%S)_$$"
  rs_source="$rs_root/snapshots/$rs_tag/submission"
  mkdir -p "$(dirname "$rs_source")" "$rs_root/results/$rs_tag"
  cp -r "$rs_root/submission" "$rs_source"
  printf '%s\n' "$rs_source" "$rs_root/results/$rs_tag"
  exit 0
fi
rs_out="$1"; rs_stage="$2"; rs_source="$rs_root/snapshots/$(basename "$rs_out")/submission"
rs_opts=(--parsable --export="ALL,PROJECT_ROOT=$rs_root,SOURCE_ROOT=$rs_source,REFIT_OUTPUT=$rs_out,REFIT_STAGE=$rs_stage" --output="$rs_root/logs/$(basename "$rs_out")-$rs_stage-%A_%a.out" --error="$rs_root/logs/$(basename "$rs_out")-$rs_stage-%A_%a.err")
if [[ "$rs_stage" == export ]]; then
  sbatch "${rs_opts[@]}" "$rs_source/slurm/context_quality_export.sbatch"
else
  if [[ "$3" == full ]]; then export REFIT_FULL=1; else export REFIT_FULL=0; fi
  if [[ "$4" == -1 ]]; then export REFIT_INDEX=-1; else rs_opts+=(--array="$4"); fi
  # The archived full-data teachers were fitted on TitanRTX. Preserve that
  # device family for exact control replay; validation pair teachers use3090.
  if [[ "$rs_stage" == pairs && "$3" == validation ]]; then rs_opts+=(--gres=gpu:nvidia_geforce_rtx_3090:1); fi
  sbatch "${rs_opts[@]}" "$rs_source/slurm/context_quality_refit.sbatch"
fi
