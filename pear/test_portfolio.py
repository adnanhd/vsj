"""Test-only scoring of one portfolio checkpoint with PEAR's own evaluators.

Calls the vendored upstream evaluate_regret and evaluate_portfolio on the saved
validation-selected best.pt, with the arguments the released evaluator uses
(projection_batch, risk aversion 2, 63-day history, 21-day horizon, transaction
cost 0.001), and records regret, cumulative and annualized return, Sharpe ratio
and maximum drawdown. For the arm mse it scores the model saved by PEAR's
run.py --method mse, with method mse and learning rate 0.001.

    python test_portfolio.py <run_dir> <arm> <seed>
"""
import importlib, json, logging, os, runpy, shutil, sys, time
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
BASE = HERE / "benchmarks/pear/upstream"; QP = BASE / "experiments/qp"
out_root, arm, seed = Path(sys.argv[1]).resolve(), sys.argv[2], int(sys.argv[3])
method = "mse" if arm == "mse" else "projection_batch"
lr = .001 if arm == "mse" else json.loads((HERE / "configs/portfolio" / f"{arm}.json").read_text())["lr"]
src = out_root / f"{arm}_seed{seed}"
assert json.loads((src / "exit.json").read_text())["returncode"] == 0, "training did not finish"
if arm == "mse":
    model = src / f"mvo_mse_lambda2.0_lr{lr}_S{seed}.pt"
    assert json.loads(model.with_suffix(".json").read_text())["method"] == "mse", "training did not complete"
else:
    model = src / "best.pt"
    assert json.loads((src / "result.json").read_text())["status"] == "completed", "training did not complete"
out = out_root / "test" / f"{arm}_seed{seed}"; out.mkdir(parents=True, exist_ok=False)
shutil.copyfile(model, out / f"mvo_{method}_lambda2.0_lr{lr}_S{seed}.pt")
logs = out / "native_logs"; logs.mkdir()
file_handler, makedirs = logging.FileHandler, os.makedirs
def handler(fn, *a, **k): return file_handler(logs / Path(fn).name if Path(fn).parent == BASE / "logs" else fn, *a, **k)
def mkdirs(n, *a, **k): return makedirs(logs if Path(n) == BASE / "logs" else n, *a, **k)
sys.path[:0] = [str(BASE), str(BASE / "pkg")]
args = dict(method=method, seed=seed, risk_aversion=2., lr=lr, model_dir=str(out),
            data_path=str(out_root / "data/normalized.csv"), seq_len=63, pred_len=21, device="cuda")
t0 = time.time()
with patch.object(logging, "FileHandler", handler), patch.object(os, "makedirs", mkdirs):
    for n in ("run", "models", "solvers"):
        importlib.import_module(f"experiments.qp.{n}")
    regret = runpy.run_path(str(QP / "eval_regret.py"), run_name="eval_regret")
    portfolio = runpy.run_path(str(QP / "eval_portfolio.py"), run_name="eval_portfolio")
    seq = regret["evaluate_regret"](**args)
    metrics, _ = portfolio["evaluate_portfolio"](**args, transaction_cost=.001)
assert seq["n_rebalances"] == 32 and metrics["n_days"] == 672
res = dict(arm=arm, seed=seed, lr=lr, regret_percent=100 * seq["normalized_regret"],
           cumulative_return_percent=100 * metrics["total_return"],
           annualized_return_percent=100 * metrics["ann_return"], sharpe=metrics["sharpe_ratio"],
           max_drawdown_percent=100 * metrics["mdd"], test_seconds=time.time() - t0)
(out / "result.json").write_text(json.dumps(res, indent=1))
print(json.dumps(res))
