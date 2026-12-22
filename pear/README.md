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
| MSE | `configs/knapsack/mse.json` | 2.1994 +- 0.3423 |
| PEAR | `configs/knapsack/pear.json` | 0.4416 +- 0.0446 |
| VSJ recovery of PEAR | `configs/knapsack/recovery.json` | 0.4446 +- 0.0438 |
| Strict VSJ | `configs/knapsack/strict.json` | 2.5165 +- 1.3203 |
| Adaptive VSJ | `configs/knapsack/adaptive.json` | 0.3859 +- 0.0352 |
| Adaptive VSJ-PEAR | `configs/knapsack/vjp_cap.json` | 0.3764 +- 0.0295 |

Arms of the matched comparison in App. H.2 of the paper (seeds 0-9, 600 s cap):

| Arm | Config | Test regret |
|---|---|---|
| PEAR | `configs/knapsack/pear.json`, arm `pear_matched` | 0.4416 +- 0.0446 |
| Adaptive VSJ | `configs/knapsack/adaptive_matched.json` | 0.3889 +- 0.0361 |
| Adaptive VSJ-PEAR | `configs/knapsack/vjp_cap_matched.json` | 0.4017 +- 0.0319 |

Time-series portfolio:

| Arm | Config | Regret (%) | Cumulative return (%) | Annualized return (%) | Sharpe | Signed max. drawdown (%) |
|---|---|---|---|---|---|---|
| MSE | arm `mse` | 98.72 +- 1.27 | 40.25 +- 12.00 | 21.94 +- 3.72 | 0.58 +- 0.10 | -51.75 +- 1.97 |
| PEAR | `configs/portfolio/pear.json` | 83.42 +- 5.13 | 242.64 +- 101.69 | 71.18 +- 19.11 | 1.70 +- 0.44 | -30.07 +- 6.83 |
| VSJ recovery of PEAR | `configs/portfolio/recovery.json` | 83.42 +- 5.13 | 242.64 +- 101.69 | 71.18 +- 19.11 | 1.70 +- 0.44 | -30.07 +- 6.83 |
| Strict VSJ | `configs/portfolio/strict.json` | 82.77 +- 6.32 | 266.68 +- 135.46 | 75.25 +- 25.46 | 1.76 +- 0.56 | -31.78 +- 8.65 |
| Adaptive VSJ | `configs/portfolio/adaptive.json` | 81.05 +- 5.32 | 296.24 +- 124.66 | 80.34 +- 22.89 | 1.92 +- 0.47 | -31.94 +- 6.15 |
| Adaptive VSJ-PEAR | `configs/portfolio/vjp.json` | 82.28 +- 6.22 | 271.73 +- 126.40 | 76.04 +- 24.10 | 1.80 +- 0.53 | -29.52 +- 6.96 |

The arm `mse` is PEAR's released two-stage baseline (`--method mse`), which fits the costs or returns by squared error
alone. On the knapsack it is PEAR's MSE trainer with learning rate 0.01, early stopping on validation regret and
PEAR's 600 s cap, run by the same worker and test pass as the other arms. On the portfolio it is PEAR's
`experiments.qp.run --method mse` at its command-line defaults (learning rate 0.001, batch 64, patience 10, 100
epochs, risk aversion 2), scored by `test_portfolio.py` as the other arms.

Fig. 4(a, b), binary knapsack, test regret (%) over seeds 0-9:

| Arm of `run_ablation.sh` | Backward | Test regret |
|---|---|---|
| `adaptive` | Adaptive VSJ, mu = 0.01 | 0.3859 +- 0.0352 |
| `dxpp` | dXPP, learning rate 0.01, delta = 0.01, zeta = 1 | 0.4144 +- 0.0210 |
| `strict` of `run_knapsack.sh` | Strict VSJ | 2.5165 +- 1.3203 |
| `shuffled` | adaptive weights permuted among the rows of each constraint type | 2.4143 +- 0.4025 |
| `zero` | no correction | 3.1417 +- 0.8932 |
| `adaptive_mu0.001` | Adaptive VSJ, mu = 0.001 | 0.5440 +- 0.3028 |
| `adaptive_mu0.1` | Adaptive VSJ, mu = 0.1 | 0.4455 +- 0.0394 |
| `adaptive_mu1` | Adaptive VSJ, mu = 1 | 0.5521 +- 0.0561 |
| `adaptive_mu10` | Adaptive VSJ, mu = 10 | 0.6766 +- 0.0714 |

`ablation_table.py` prints the trained arms next to these values. `dxpp` is dXPP's released layer with its own Gurobi
solve; its setting was selected on the mean validation regret of seeds 0-4 among twelve:

```bash
ARMS="$(for lr in 0.003 0.01 0.03; do for d in 1e-6 0.01; do for z in 1 10; do echo dxpp_lr${lr}_d${d}_z${z}; done; done; done | xargs)" \
  SEEDS="0 1 2 3 4" ./run_ablation.sh
python ablation_table.py   # the last line names the setting with the lowest mean validation regret
```

Run without the time cap on one CPU thread, the grid selects learning rate 0.01, delta = 0.01, zeta = 1 (mean
validation regret 0.4633 over seeds 0-4), the setting of the arm `dxpp`. `run_ablation.sh` trains `dxpp` on the CPU,
one thread per run, since dXPP's layer returns CPU tensors. The 600 s cap of `run_ablation.sh` makes dXPP's result
depend on the speed of the host: the table's value comes from the CPUs of an H100 node, where four of ten seeds reach
the cap; on a loaded host the same setting gave 0.4923 +- 0.1345, and without the cap 0.4505 +- 0.0653. At zeta = 10
it gives 1.2490 +- 0.7760.

Fig. 4(c), equal-step diagnostic: after `./run_knapsack.sh`, `python equal_step.py` takes the best-validation models
of the arms `pear`, `adaptive` and `vjp_cap` on the first 32 test instances of each seed, moves every prediction by one
PEAR step and by one Adaptive VSJ step of length alpha times its norm, and prints the test regret (%) each leaves,
mean +- sample std over seeds 0-9. The values plotted in the paper:

| alpha | 0 | 1e-4 | 3e-4 | 1e-3 | 3e-3 | 1e-2 | 3e-2 | 1e-1 |
|---|---|---|---|---|---|---|---|---|
| PEAR | 0.4291 | 0.4285 | 0.4272 | 0.4133 | 0.3977 | 0.3703 | 0.3853 | 0.4446 |
| VSJ | 0.4291 | 0.4280 | 0.4266 | 0.4116 | 0.3923 | 0.3520 | 0.3343 | 0.3990 |

`plot_fig4.py` draws the three panels of Fig. 4 from the test regret of each arm and seed and from the output of
`equal_step.py`:

```bash
python plot_fig4.py records.tsv equal_step.tsv figures   # records.tsv: arm TAB seed TAB test regret (%) per line
```

Fig. 5, prediction error versus decision quality: after `./run_knapsack.sh`, `python prediction_decision.py` takes the
best-validation models of the arms `mse` and `adaptive` of seeds 0-9, predicts the 500 validation instances and prints,
per seed and as the mean over seeds, the mean squared error of the predicted costs (over all 500 x 100 costs) and the
validation regret (%) of their exact 0/1 optima (Gurobi, zero MIP gap), next to the values drawn in the paper;
`python plot_fig5.py fig5.tsv knapsack_mse_vsj.pdf` draws the figure from that output:

| Seed | MSE: error | MSE: regret | Adaptive VSJ: error | Adaptive VSJ: regret |
|---|---|---|---|---|
| 0 | 157.53 | 2.0951 | 225.23 | 0.3631 |
| 1 | 104.35 | 2.0766 | 129.49 | 0.4168 |
| 2 | 90.58 | 2.0729 | 125.94 | 0.3972 |
| 3 | 172.16 | 1.9664 | 258.16 | 0.3654 |
| 4 | 115.38 | 2.8072 | 170.30 | 0.4232 |
| 5 | 640.87 | 1.6085 | 703.96 | 0.3217 |
| 6 | 171.25 | 1.9805 | 252.23 | 0.3545 |
| 7 | 113.76 | 2.3053 | 177.15 | 0.3335 |
| 8 | 96.95 | 1.6285 | 117.77 | 0.3699 |
| 9 | 130.84 | 2.1797 | 171.24 | 0.3805 |
| mean | 179.37 | 2.0721 | 233.15 | 0.3726 |

Table 10 (App. H.3), frozen-state diagnostics of the portfolio composition: after `./run_portfolio.sh`,
`python portfolio_composition.py` takes the best-validation models of the arms `pear` and `vjp` of seeds 0-4, replays
32 evenly spaced validation windows (indices `round(linspace(0, 284, 32))`) as one batch through PEAR's OSQP forward,
its native backward and the correction of the `vjp` arm, and prints the table's rows, mean +- sample std over the
seeds, next to the paper's values, then the counts quoted in App. H.3. No model is trained and no test data are read;
`--device cpu` runs it without a GPU in under a minute. PEAR's OSQP stops at 50 iterations and its backward runs in
float32, so other checkpoints or another device give other states; the rows of `F_P g` and of finite arithmetic are
float32 roundoff and change with the device. The values printed in the paper, from the H100 checkpoints of
`./run_portfolio.sh`:

| Quantity | PEAR checkpoints | Adaptive VSJ-PEAR checkpoints |
|---|---|---|
| norm of g | 1.387 +- 0.441 | 1.325 +- 0.206 |
| norm of F_P g | (4.69 +- 0.28)e-5 | (4.69 +- 0.13)e-5 |
| norm of F_V g | 0.081 +- 0.106 | 0.0588 +- 0.0810 |
| budget residual 100 r_eq | 2.74 +- 0.32 | 3.43 +- 0.60 |
| PEAR-bound residual 100 r_P | 44.41 +- 4.99 | 44.61 +- 7.41 |
| VSJ-bound residual 100 r_V | 46.13 +- 4.48 | 45.56 +- 7.00 |
| total, norm of (A-I) g | 0.0806 +- 0.1020 | 0.0237 +- 0.0528 |
| geometry, norm of (A-I) g_0 | 0.0805 +- 0.1020 | 0.0236 +- 0.0528 |
| ridge, norm of (A-I)(g_eps - g_0) | (3.91 +- 0.39)e-9 | (3.95 +- 0.34)e-9 |
| finite arithmetic, norm of (A-I)(g - g_eps) | (4.10 +- 0.17)e-5 | (4.05 +- 0.24)e-5 |
| PEAR rows, adaptive (%) | 48.10 +- 5.26 | 48.61 +- 8.33 |
| PEAR rows, strict (%) | 56.88 +- 6.78 | 59.38 +- 10.60 |
| VSJ rows, adaptive (%) | 49.32 +- 5.10 | 48.99 +- 7.59 |
| VSJ rows, strict (%) | 59.18 +- 5.66 | 60.70 +- 10.38 |
| strict-adaptive gap, VSJ rows (%) | 17.84 +- 2.62 | 20.10 +- 4.56 |

Table 22, binary knapsack row: `relax_agreement.py train` runs Adaptive VSJ-PEAR (arm `vjp_cap` of
`weight_ablation.py`, 1000-epoch cap, no time cap) and keeps the predicted costs of the first 100 training instances at
every validation; `relax_agreement.py read` compares the active rows of the smoothed QP state with those of the exact
0/1 solution at the first validation, the middle one and the best one, and prints precision and recall (%), mean over
instances, then over seeds, as a range over the three checkpoints:

```bash
for s in 0 1 2 3 4 5 6 7 8 9; do
  python relax_agreement.py train --seed $s --out runs/relax/vjp_cap_s$s --data-dir runs/knapsack_data &
done; wait
python relax_agreement.py read --runs runs/relax --data-dir runs/knapsack_data   # paper: 97.1--98.6 and 90.2--91.7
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
