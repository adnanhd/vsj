#!/usr/bin/env bash
# Fig. 4(a, b): constraint weights, dXPP and the temperature mu on the binary knapsack, seeds 0-9, each trained until
# validation early stopping and scored on the test split once. Strict VSJ of the figure is the strict arm of run_knapsack.sh.
# dxpp runs dXPP's released layer with a 600 s training cap on the CPU, one thread; the first call clones it (MIT) into
# third_party/dXPP.
#   ARMS    a subset, for example ARMS="adaptive dxpp"; dxpp_lr<lr>_d<delta>_z<zeta> is dXPP at another setting
#   SEEDS   default "0 1 2 3 4 5 6 7 8 9"
#   JOBS    runs at a time (default 1)
#   DEVICE  default cuda; dxpp runs on the cpu
# Finished runs are skipped. A run that stopped early keeps its folder: remove that folder to train it again.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; cd "$HERE"
export PY=${PY:-python} OUT=${OUT:-$HERE/runs/ablation} DXPP_ROOT=${DXPP_ROOT:-$HERE/third_party/dXPP} DEVICE=${DEVICE:-cuda}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
ARMS=${ARMS:-adaptive shuffled zero dxpp adaptive_mu0.001 adaptive_mu0.1 adaptive_mu1 adaptive_mu10}
SEEDS=${SEEDS:-0 1 2 3 4 5 6 7 8 9}
if [[ $ARMS == *dxpp* && ! -d $DXPP_ROOT ]]; then
  git clone -q https://github.com/mmmmmmlinghu/dXPP "$DXPP_ROOT"
  git -C "$DXPP_ROOT" checkout -q 9300295
fi
mkdir -p "$OUT/logs"
run () {
  local name=$1 seed=$2 arm=$1 cap=100000 code=0 extra=() trial=$OUT/$1_seed$2 device=$DEVICE
  if [[ $name =~ ^dxpp_lr(.+)_d(.+)_z(.+)$ ]]; then
    arm=dxpp; extra=(--lr "${BASH_REMATCH[1]}" --dxpp-delta "${BASH_REMATCH[2]}" --dxpp-zeta "${BASH_REMATCH[3]}" --validation-only)
  fi
  if [ $arm = dxpp ]; then cap=600; device=cpu; fi
  if [ -s "$trial/result.csv" ]; then return 0; fi
  if [ -d "$trial" ]; then echo "$name seed=$seed unfinished folder $trial"; return 0; fi
  $PY benchmarks/pear/weight_ablation.py --arm $arm "${extra[@]}" --seed $seed --out "$trial" \
    --data-dir "$OUT/data_seed$seed" --device $device --time-cap $cap > "$OUT/logs/${name}_seed$seed.log" 2>&1 || code=$?
  echo "$name seed=$seed exit=$code"
}
export -f run
first=${ARMS%% *}                               # writes each seed's data once, before the arms that share it
for s in $SEEDS; do echo "$first $s"; done | xargs -P "${JOBS:-1}" -L1 bash -c 'run "$@"' _
for a in ${ARMS#"$first"}; do for s in $SEEDS; do echo "$a $s"; done; done | xargs -r -P "${JOBS:-1}" -L1 bash -c 'run "$@"' _
$PY ablation_table.py --out "$OUT"
