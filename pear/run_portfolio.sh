#!/usr/bin/env bash
# Table 5, time-series portfolio: PEAR / VSJ recovery of PEAR / Strict VSJ / Adaptive VSJ / Adaptive VSJ-PEAR / MSE x
# seeds 0-9, training with validation early stopping, then a test-only pass on each validation-selected model.
# mse is PEAR's released run.py --method mse at its command-line defaults (lr 0.001, batch 64, patience 10, 100 epochs,
# risk aversion 2), which also prints its own test regret; test_portfolio.py scores it as the other arms.
#   ARMS   a subset, for example ARMS=mse (default: all six)
#   SEEDS  default "0 1 2 3 4 5 6 7 8 9"
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; cd "$HERE"
PY=${PY:-python}; GPU=${GPU:-0}; OUT=${OUT:-$HERE/runs/portfolio}
ARMS=${ARMS:-pear recovery strict adaptive vjp mse}; SEEDS=${SEEDS:-0 1 2 3 4 5 6 7 8 9}
mkdir -p "$OUT"; OUT=$(cd "$OUT" && pwd)
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
if [ ! -d "$OUT/data" ]; then
  mkdir -p "$OUT"
  CUDA_VISIBLE_DEVICES='' $PY -B - "$OUT" <<'PYEOF'
import json, sys
from pathlib import Path
from benchmarks.pear.portfolio_queue import prepare_data, source_hashes
out = Path(sys.argv[1])
prepare_data(Path("data/sp100_returns_kaggle.csv"), out / "data")
(out / "source_manifest.json").write_text(json.dumps({"source_sha256": source_hashes()}))
PYEOF
fi
lane () {
  local arm=$1 cpus=$2
  for seed in $SEEDS; do
    t=$OUT/${arm}_seed$seed; t0=$(date +%s)
    if [ $arm = mse ]; then
      mkdir -p $t
      ( cd benchmarks/pear/upstream && CUDA_VISIBLE_DEVICES=$GPU $PY -B -m experiments.qp.run --method mse --seed $seed \
        --data_path $OUT/data/normalized.csv --save_dir $t ) >> $OUT/train_$arm.log 2>&1
    else
      CUDA_VISIBLE_DEVICES=$GPU $PY -B benchmarks/pear/portfolio_search_worker.py --arm-config configs/portfolio/$arm.json \
        --seed $seed --trial $t --data-dir $OUT/data --gpu 0 --cpus $cpus --source-manifest $OUT/source_manifest.json \
        >> $OUT/train_$arm.log 2>&1
    fi
    rc=$?
    $PY -c "import json,sys; json.dump({'returncode':int(sys.argv[1]),'wall_seconds':float(sys.argv[2])},open(sys.argv[3],'w'))" \
      $rc $(( $(date +%s) - t0 )) $t/exit.json
    echo "train $arm seed=$seed exit=$rc"
    CUDA_VISIBLE_DEVICES=$GPU $PY -B test_portfolio.py $OUT $arm $seed >> $OUT/test_$arm.log 2>&1
    echo "test  $arm seed=$seed exit=$?"
  done
}
i=0
for arm in $ARMS; do
  c="$((i*4)),$((i*4+1)),$((i*4+2)),$((i*4+3))"
  if [ "${PARALLEL:-0}" = 1 ]; then lane $arm $c & else lane $arm $c; fi
  i=$((i+1))
done
wait
