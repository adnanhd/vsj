#!/usr/bin/env bash
# Table 5, time-series portfolio: PEAR / VSJ recovery of PEAR / Strict VSJ / Adaptive VSJ / Adaptive VSJ-PEAR x seeds 0-9,
# training with validation early stopping, then a test-only pass on each best.pt.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; cd "$HERE"
PY=${PY:-python}; GPU=${GPU:-0}; OUT=${OUT:-$HERE/runs/portfolio}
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
  for seed in 0 1 2 3 4 5 6 7 8 9; do
    t=$OUT/${arm}_seed$seed; t0=$(date +%s)
    CUDA_VISIBLE_DEVICES=$GPU $PY -B benchmarks/pear/portfolio_search_worker.py --arm-config configs/portfolio/$arm.json \
      --seed $seed --trial $t --data-dir $OUT/data --gpu 0 --cpus $cpus --source-manifest $OUT/source_manifest.json \
      >> $OUT/train_$arm.log 2>&1
    rc=$?
    $PY -c "import json,sys; json.dump({'returncode':int(sys.argv[1]),'wall_seconds':float(sys.argv[2])},open(sys.argv[3],'w'))" \
      $rc $(( $(date +%s) - t0 )) $t/exit.json
    echo "train $arm seed=$seed exit=$rc"
    CUDA_VISIBLE_DEVICES=$GPU $PY -B test_portfolio.py $OUT $arm $seed >> $OUT/test_$arm.log 2>&1
    echo "test  $arm seed=$seed exit=$?"
  done
}
i=0
for arm in pear recovery strict adaptive vjp; do
  c="$((i*4)),$((i*4+1)),$((i*4+2)),$((i*4+3))"
  if [ "${PARALLEL:-0}" = 1 ]; then lane $arm $c & else lane $arm $c; fi
  i=$((i+1))
done
wait
