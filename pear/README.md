# PEAR benchmark: Tables 5, 10 and 22, Figs. 4 and 5 and App. H.2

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

`PARALLEL=1` runs the arms concurrently on one GPU; `ARMS` and `SEEDS` select a subset, for example
`ARMS=mse ./run_knapsack.sh`.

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
| MSE | `configs/knapsack/mse.json` | 2.1993 +- 0.3421 |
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
| MSE | arm `mse` | 98.72 +- 1.27 | 40.25 +- 12.00 | 21.94 +- 3.72 | 0.58 +- 0.10 | -51.75 +- 1.97 |
| PEAR | `configs/portfolio/pear.json` | 84.86 +- 5.89 | 224.84 +- 113.57 | 66.79 +- 22.79 | 1.62 +- 0.49 | -29.23 +- 5.66 |
| VSJ recovery of PEAR | `configs/portfolio/recovery.json` | 84.86 +- 5.89 | 224.84 +- 113.57 | 66.79 +- 22.79 | 1.62 +- 0.49 | -29.23 +- 5.66 |
| Strict VSJ | `configs/portfolio/strict.json` | 81.25 +- 3.31 | 284.03 +- 72.56 | 79.96 +- 13.51 | 1.89 +- 0.28 | -27.89 +- 3.56 |
| Adaptive VSJ | `configs/portfolio/adaptive.json` | 81.88 +- 5.03 | 276.75 +- 108.33 | 76.96 +- 21.22 | 1.86 +- 0.43 | -31.74 +- 5.37 |
| Adaptive VSJ-PEAR | `configs/portfolio/vjp.json` | 82.63 +- 5.14 | 257.66 +- 100.89 | 73.71 +- 19.71 | 1.78 +- 0.44 | -27.03 +- 5.52 |

The arm `mse` is PEAR's released two-stage baseline (`--method mse`), which fits the costs or returns by squared error
alone. On the knapsack it is PEAR's MSE trainer with learning rate 0.01, early stopping on validation regret and
PEAR's 600 s cap, run by the same worker and test pass as the other arms. On the portfolio it is PEAR's
`experiments.qp.run --method mse` at its command-line defaults (learning rate 0.001, batch 64, patience 10, 100
epochs, risk aversion 2), scored by `test_portfolio.py` as the other arms.

Fig. 4(a, b), binary knapsack, test regret (%) over seeds 0-9:

| Arm of `run_ablation.sh` | Backward | Test regret |
|---|---|---|
| `adaptive` | Adaptive VSJ, mu = 0.01 | 0.3834 +- 0.0284 |
| `dxpp` | dXPP, learning rate 0.01, delta = 0.01, zeta = 1 | 0.4587 +- 0.0346 |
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
python ablation_table.py   # the last line names the setting with the lowest mean validation regret
```

Run without the time cap on one CPU thread, the grid selects learning rate 0.01, delta = 0.01, zeta = 1 (mean
validation regret 0.4633 over seeds 0-4); its test regret over seeds 0-9 is 0.4505 +- 0.0653 without the cap and
0.4923 +- 0.1345 with the 600 s cap on a loaded host. The paper states zeta = 10 (App. G), which gives 1.2490 +- 0.7760
here. The 600 s cap of `run_ablation.sh` makes dXPP's result depend on the speed of the host.

Fig. 4(c), equal-step diagnostic: after `./run_knapsack.sh`, `python equal_step.py` takes the best-validation models
of the arms `pear`, `adaptive` and `vjp_cap` on the first 32 test instances of each seed, moves every prediction by one
PEAR step and by one Adaptive VSJ step of length alpha times its norm, and prints the test regret (%) each leaves,

Fig. 5, prediction error versus decision quality: after `./run_knapsack.sh`, `python prediction_decision.py` takes the
best-validation models of the arms `mse` and `adaptive` of seeds 0-9, predicts the 500 validation instances and prints,
per seed and as the mean over seeds, the mean squared error of the predicted costs (over all 500 x 100 costs) and the
validation regret (%) of their exact 0/1 optima (Gurobi, zero MIP gap), next to the values drawn in the paper (read from
the marker centres of the figure's PDF):

| Seed | MSE: error | MSE: regret | Adaptive VSJ: error | Adaptive VSJ: regret |
|---|---|---|---|---|
| 0 | 157.53 | 2.0951 | 217.51 | 0.3619 |
| 1 | 104.35 | 2.0766 | 135.50 | 0.4168 |
| 2 | 90.58 | 2.0729 | 125.87 | 0.3952 |
| 3 | 172.16 | 1.9664 | 251.99 | 0.3658 |
| 4 | 115.38 | 2.8081 | 178.56 | 0.4195 |
| 5 | 640.87 | 1.6085 | 700.23 | 0.3295 |
| 6 | 171.25 | 1.9805 | 249.83 | 0.3630 |
| 7 | 113.76 | 2.3053 | 182.66 | 0.3318 |
| 8 | 96.95 | 1.6285 | 111.48 | 0.3622 |
| 9 | 130.84 | 2.1797 | 166.40 | 0.3821 |
| mean | 179.37 | 2.0721 | 232.00 | 0.3728 |
mean +- sample std over seeds 0-9. The values plotted in the paper:

| alpha | 0 | 1e-4 | 3e-4 | 1e-3 | 3e-3 | 1e-2 | 3e-2 | 1e-1 |
|---|---|---|---|---|---|---|---|---|
| PEAR | 0.4525 | 0.4522 | 0.4523 | 0.4415 | 0.4266 | 0.3932 | 0.3933 | 0.4687 |
| VSJ | 0.4525 | 0.4522 | 0.4512 | 0.4457 | 0.4301 | 0.3781 | 0.3578 | 0.4050 |

Table 10 (App. H.3), frozen-state diagnostics of the portfolio composition: after `./run_portfolio.sh`,
`python portfolio_composition.py` takes the best-validation models of the arms `pear` and `vjp` of seeds 0-4, replays
32 evenly spaced validation windows (indices `round(linspace(0, 284, 32))`) as one batch through PEAR's OSQP forward,
its native backward and the correction of the `vjp` arm, and prints the table's rows, mean +- sample std over the
seeds, next to the paper's values, then the counts quoted in App. H.3. No model is trained and no test data are read;
`--device cpu` runs it without a GPU in under a minute. PEAR's OSQP stops at 50 iterations and its backward runs in
float32, so other checkpoints or another device give other states; the rows of `F_P g` and of finite arithmetic are
float32 roundoff and change with the device. The values printed in the paper, from H100 checkpoints:

| Quantity | PEAR checkpoints | Adaptive VSJ-PEAR checkpoints |
|---|---|---|
| norm of g | 1.679 +- 0.250 | 1.156 +- 0.303 |
| norm of F_P g | (4.55 +- 0.68)e-5 | (4.69 +- 0.38)e-5 |
| norm of F_V g | 0.217 +- 0.151 | 0.0498 +- 0.0868 |
| budget residual 100 r_eq | 2.85 +- 0.53 | 2.92 +- 0.48 |
| PEAR-bound residual 100 r_P | 43.90 +- 4.42 | 45.36 +- 5.74 |
| VSJ-bound residual 100 r_V | 46.99 +- 3.82 | 46.07 +- 5.31 |
| total, norm of (A-I) g | 0.1528 +- 0.0708 | 0.0444 +- 0.0688 |
| geometry, norm of (A-I) g_0 | 0.1528 +- 0.0708 | 0.0444 +- 0.0688 |
| ridge, norm of (A-I)(g_eps - g_0) | (3.80 +- 0.85)e-9 | (4.00 +- 0.37)e-9 |
| finite arithmetic, norm of (A-I)(g - g_eps) | (4.02 +- 0.71)e-5 | (4.11 +- 0.30)e-5 |
| PEAR rows, adaptive (%) | 46.80 +- 3.27 | 48.15 +- 6.73 |
| PEAR rows, strict (%) | 55.00 +- 1.71 | 56.88 +- 8.67 |
| VSJ rows, adaptive (%) | 49.04 +- 2.58 | 48.79 +- 6.39 |
| VSJ rows, strict (%) | 59.19 +- 2.47 | 57.92 +- 7.94 |
| strict-adaptive gap, VSJ rows (%) | 17.95 +- 2.89 | 17.71 +- 4.22 |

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
