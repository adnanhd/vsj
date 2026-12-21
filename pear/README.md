# PEAR benchmark: Table 5, Fig. 4, Table 22 and App. H.2

**Setup.** Follows the PEAR release: Python 3.10, a CUDA GPU, and a Gurobi
license (PEAR's binary-knapsack oracle and portfolio evaluator use Gurobi).

```bash
cd pear
python3.10 -m venv .venv && . .venv/bin/activate
pip install -r benchmarks/pear/requirements.txt   # plus a CUDA build of torch
```

**Run.** Knapsack data are generated on first use; portfolio data are prepared from
`data/`. Each script trains all arms on seeds 0-9 with validation early stopping and
then scores the saved validation-selected checkpoint of each run on the test split once.

```bash
./run_knapsack.sh                       # binary knapsack
./run_portfolio.sh                     # time-series portfolio
./run_ablation.sh                      # Fig. 4(a, b): constraint weights, dXPP and mu on the binary knapsack
```

`PARALLEL=1` runs the arms concurrently on one GPU.

The knapsack arms of Table 5 have no time limit: they train until validation early stopping. The matched arms of
App. H.2 stop after `MAX_SECONDS` seconds at the latest (default 600, PEAR's training cap). On a machine slower than
the H100 that cap ends training earlier and the test regret comes out higher; the training log then ends with
`Time limit @ epoch N` instead of `Early stop @ epoch N`.

### Expected results

Values from the PEAR comparison table of the paper: mean +- sample std over seeds
0-9, obtained on an NVIDIA H100.

Binary knapsack (degree 8), test regret (%):

| Arm | Config | Test regret |
|---|---|---|
| PEAR | `configs/knapsack/pear.json` | 0.4436 +- 0.0466 |
| VSJ recovery of PEAR | `configs/knapsack/recovery.json` | 0.4387 +- 0.0451 |
| Strict VSJ | `configs/knapsack/strict.json` | 1.9721 +- 1.2525 |
| Adaptive VSJ | `configs/knapsack/adaptive.json` | 0.3834 +- 0.0284 |
| Adaptive VSJ-PEAR | `configs/knapsack/vjp_cap.json` | 0.3766 +- 0.0293 |

Arms of the matched comparison in App. H.2 of the paper (seeds 0-9, 600 s cap):

| Arm | Config | Test regret |
|---|---|---|
| PEAR | `configs/knapsack/pear.json`, arm `pear_matched` | 0.4416 +- 0.0446 |
| Adaptive VSJ | `configs/knapsack/adaptive_matched.json` | 0.3865 +- 0.0320 |
| Adaptive VSJ-PEAR | `configs/knapsack/vjp_cap_matched.json` | 0.4106 +- 0.0286 |

Time-series portfolio:

| Arm | Config | Regret (%) | Cumulative return (%) | Annualized return (%) | Sharpe | Signed max. drawdown (%) |
|---|---|---|---|---|---|---|
| PEAR | `configs/portfolio/pear.json` | 84.86 +- 5.89 | 224.84 +- 113.57 | 66.79 +- 22.79 | 1.62 +- 0.49 | -29.23 +- 5.66 |
| VSJ recovery of PEAR | `configs/portfolio/recovery.json` | 84.86 +- 5.89 | 224.84 +- 113.57 | 66.79 +- 22.79 | 1.62 +- 0.49 | -29.23 +- 5.66 |
| Strict VSJ | `configs/portfolio/strict.json` | 81.25 +- 3.31 | 284.03 +- 72.56 | 79.96 +- 13.51 | 1.89 +- 0.28 | -27.89 +- 3.56 |
| Adaptive VSJ | `configs/portfolio/adaptive.json` | 81.88 +- 5.03 | 276.75 +- 108.33 | 76.96 +- 21.22 | 1.86 +- 0.43 | -31.74 +- 5.37 |
| Adaptive VSJ-PEAR | `configs/portfolio/vjp.json` | 82.63 +- 5.14 | 257.66 +- 100.89 | 73.71 +- 19.71 | 1.78 +- 0.44 | -27.03 +- 5.52 |

The MSE rows of the table come from PEAR's released code (`--method mse`).

Fig. 4(a, b), binary knapsack, test regret (%) over seeds 0-9:

| Arm of `run_ablation.sh` | Backward | Test regret |
|---|---|---|
| `adaptive` | Adaptive VSJ, mu = 0.01 | 0.3834 +- 0.0284 |
| `dxpp` | dXPP, learning rate 0.01, delta = 0.01, zeta = 10 | 0.4587 +- 0.0346 |
| `strict` of `run_knapsack.sh` | Strict VSJ | 1.9721 +- 1.2525 |
| `shuffled` | adaptive weights permuted among the rows of each constraint type | 2.4204 +- 0.2947 |
| `zero` | no correction | 3.1431 +- 0.8913 |
| `adaptive_mu0.001` | Adaptive VSJ, mu = 0.001 | 0.4558 +- 0.2459 |
| `adaptive_mu0.1` | Adaptive VSJ, mu = 0.1 | 0.4502 +- 0.0406 |
| `adaptive_mu1` | Adaptive VSJ, mu = 1 | 0.5521 +- 0.0561 |
| `adaptive_mu10` | Adaptive VSJ, mu = 10 | 0.6746 +- 0.0707 |

`ablation_table.py` prints the trained arms next to these values. `dxpp` is dXPP's released layer with its own Gurobi
solve; its setting was selected on the mean validation regret of seeds 0-4 among twelve:

```bash
ARMS="$(for lr in 0.003 0.01 0.03; do for d in 1e-6 0.01; do for z in 1 10; do echo dxpp_lr${lr}_d${d}_z${z}; done; done; done | xargs)" \
  SEEDS="0 1 2 3 4" ./run_ablation.sh
```

Fig. 4(c), equal-step diagnostic: after `./run_knapsack.sh`, `python equal_step.py` takes the best-validation models
of the arms `pear`, `adaptive` and `vjp_cap` on the first 32 test instances of each seed, moves every prediction by one
PEAR step and by one Adaptive VSJ step of length alpha times its norm, and prints the test regret (%) each leaves,
mean +- sample std over seeds 0-9. The values plotted in the paper:

| alpha | 0 | 1e-4 | 3e-4 | 1e-3 | 3e-3 | 1e-2 | 3e-2 | 1e-1 |
|---|---|---|---|---|---|---|---|---|
| PEAR | 0.4525 | 0.4522 | 0.4523 | 0.4415 | 0.4266 | 0.3932 | 0.3933 | 0.4687 |
| VSJ | 0.4525 | 0.4522 | 0.4512 | 0.4457 | 0.4301 | 0.3781 | 0.3578 | 0.4050 |

Table 22, binary knapsack row: `relax_agreement.py train` runs Adaptive VSJ-PEAR (arm `vjp_cap` of
`weight_ablation.py`, 1000-epoch cap, no time cap) and keeps the predicted costs of the first 100 training instances at
every validation; `relax_agreement.py read` compares the active rows of the smoothed QP state with those of the exact
0/1 solution at the first validation, the middle one and the best one, and prints precision and recall (%), mean over
instances, then over seeds, as a range over the three checkpoints:

```bash
for s in 0 1 2 3 4 5 6 7 8 9; do
  python relax_agreement.py train --seed $s --out runs/relax/vjp_cap_s$s --data-dir runs/knapsack_data &
done; wait
python relax_agreement.py read --runs runs/relax --data-dir runs/knapsack_data   # paper: 97.2--98.5 and 90.2--91.5
```

### Changes to PEAR's released code

* `benchmarks/pear/portfolio_search_worker.py` prints a warning instead of refusing
  to run on a GPU other than an H100.
* Portfolio checkpoints are scored with `test_portfolio.py`, which calls PEAR's own
  `evaluate_regret` and `evaluate_portfolio` with the released evaluator's
  arguments on each saved checkpoint.

### Notes

* PEAR does not release its daily-return file; it is built from CRSP, which needs a
  WRDS license. `data/` holds our rebuild from public daily prices:
  PEAR's ticker list and date range (2010-01-04 to 2024-08-30), 89 of its 90 stocks
  (WBA is no longer listed in public sources). All arms here use this file, so
  absolute portfolio numbers can differ from those in the PEAR paper.
* The fractional-knapsack benchmark and its baseline implementations are the
  PredOpt benchmark's; their license is in `../knapsack/LICENSE`. PEAR's
  released code and license are in `benchmarks/pear/upstream/`.
