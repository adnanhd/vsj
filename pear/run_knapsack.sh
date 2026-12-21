#!/usr/bin/env bash
# Table 5 and App. H.2, binary knapsack (degree 8): nine arms x seeds 0-9, validation-only training,
# then a test-only pass on each saved validation-selected checkpoint.
# The arms of Table 5 train until validation early stopping; the *_matched arms of App. H.2 and the PEAR run they are
# compared with (pear_matched) stop after MAX_SECONDS at the latest. mse is PEAR's released MSE trainer (--method mse)
# with its learning rate 0.01 and its 600 s cap.
#   ARMS         a subset, for example ARMS=mse (default: all nine)
#   SEEDS        default "0 1 2 3 4 5 6 7 8 9"
#   MAX_SECONDS  training cap per run of the matched arms (default 600)
#   GPU          CUDA device id (default 0)
#   PARALLEL=1   run the arms concurrently (shares one GPU)
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; cd "$HERE"
PY=${PY:-python}; GPU=${GPU:-0}; MAX_SECONDS=${MAX_SECONDS:-600}
ARMS=${ARMS:-pear recovery adaptive vjp_cap strict pear_matched adaptive_matched vjp_cap_matched mse}
SEEDS=${SEEDS:-0 1 2 3 4 5 6 7 8 9}
OUT=${OUT:-$HERE/runs/knapsack}; DATA=$HERE/runs/knapsack_data
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
mkdir -p "$OUT/test_cfg" "$DATA"
cpus_for () { local base=$(( $1 * 4 )); echo "$base,$((base+1)),$((base+2)),$((base+3))"; }
lane () {
  local arm=$1 cpus=$2 cap=100000 cfg=${1}
  case $arm in *_matched) cap=$MAX_SECONDS ;; mse) cap=600 ;; esac
  if [ $arm = pear_matched ]; then cfg=pear; fi
  $PY - "$HERE/configs/knapsack/$cfg.json" "$OUT/test_cfg/$arm.json" <<'PYEOF'
import json, sys
c = json.load(open(sys.argv[1])); c["evaluate_test"] = True; json.dump(c, open(sys.argv[2], "w"))
PYEOF
  for seed in $SEEDS; do
    t=$OUT/${arm}_seed$seed; t0=$(date +%s)
    CUDA_VISIBLE_DEVICES=$GPU $PY -B benchmarks/pear/clean_worker.py --arm pear_native \
      --arm-config configs/knapsack/$cfg.json --seed $seed --degree 8 --trial $t --data-dir $DATA \
      --gpu 0 --cpus $cpus --max-seconds $cap --validation-workers 2 --validation-only \
      >> $OUT/train_$arm.log 2>&1
    rc=$?
    $PY -c "import json,sys; json.dump({'returncode':int(sys.argv[1]),'wall_seconds':float(sys.argv[2])},open(sys.argv[3],'w'))" \
      $rc $(( $(date +%s) - t0 )) $t/exit.json
    echo "train $arm seed=$seed exit=$rc"
  done
  for seed in $SEEDS; do
    CUDA_VISIBLE_DEVICES=$GPU $PY -B benchmarks/pear/checkpoint_test.py --source-trial $OUT/${arm}_seed$seed \
      --arm-config $OUT/test_cfg/$arm.json --seed $seed --degree 8 --trial $OUT/test/${arm}_seed$seed \
      --data-dir $DATA --gpu 0 --cpus $cpus --validation-workers 2 >> $OUT/test_$arm.log 2>&1
    echo "test  $arm seed=$seed exit=$?"
  done
}
i=0
for arm in $ARMS; do
  if [ "${PARALLEL:-0}" = 1 ]; then lane $arm $(cpus_for $i) & else lane $arm $(cpus_for 0); fi
  i=$((i+1))
done
wait
