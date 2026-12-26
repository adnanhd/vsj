# Travelling salesman problem (Globe TSP, 40 cities): Tables 3, 4, 11, 17 and 22-25

A convolutional network sees the flags of 40 countries and places each country on the globe; the solver returns the
shortest tour through the predicted places. Test regret is the length of that tour under the true distances divided by
the length of the optimal tour, minus one.

**Setup.** CPU and a Gurobi license (free for academic use).

```bash
cd tsp
python3.12 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
```

**Data.** `globe_tsp.tar.gz` of [Differentiation of Blackbox Combinatorial Solvers](https://doi.org/10.17617/3.YJCQ5S)
(405 MB, md5 `5fa6dc422ed47c7db1cf9b964a881bdd`). Unpack it and pass its folder `40_countries_from_100` as `--data`:
10,000 training, 1,000 validation and 1,000 test instances.

**Train.** One run is one row and one seed: 100 epochs, then the validation and the test regret.

```bash
DATA=/path/to/40_countries_from_100
python run_rows.py --data $DATA --rows B1 B2 B3 B4 B5 R1 R2 R3 R4 R5 -j 4 --workers 8   # Tab. 11
python run_rows.py --data $DATA --rows I2 U2 Q5 U3 U4 L5 -j 4 --workers 8               # Tab. 3, with rows B1-B5 above
python run_rows.py --data $DATA --rows 1 4 22 27 -j 4                                   # Tab. 4 and 17
python run_rows.py --data $DATA --rows P-H_Ent_M-I_O-0.01 -j 3                          # one row of Tab. 24
python make_table.py                                                                    # reproduced against the paper
python seed_outcomes.py                                                                 # Tab. 17
```

`--seeds 0` trains one seed, `-j` is the number of runs at a time and `--workers` the number of threads per run. Most of
the paper's runs took between a few hours and two and a half days per seed; OptNet (B3, R3) takes a week or more. A
stopped run continues from its last epoch. `--device cuda` trains row B3 on a GPU: the network and OptNet's quadratic
program run there and the tours are decoded on the CPU. The other rules solve on the CPU and keep the default
`--device cpu`. qpth factors without pivoting on a GPU, so B3's gradients on the first batch differ from a CPU run
by 0.75% of their norm.
`--threads` sets the BLAS and torch threads of each run (default 1; the paper's runs had 16 on other CPUs). The
trained networks tie many edge costs, so a seed's test regret moves with the machine and the thread count:
scoring the paper's seed-0 model of row R1 on another machine gives 0.4087 against its recorded 0.4036. Two saved models
of Tab. 24 place about 15% of the country pairs closer than 0.001 rad; computing the network with SSE4 instead of AVX2
instructions changes no predicted distance by more than 0.0006 rad, and the validation regret goes from 0.1720 to 0.1865
and from 0.1993 to 0.2189. The mean and spread over seeds are what a rerun reproduces.

**Evaluate** a trained predictor, a run's `model.pt` or one of `models/`:

```bash
python evaluate.py --data $DATA models/I2.pt runs/I2/seed0/model.pt
```

It prints the path, the test regret and the share of test instances decoded to the optimal tour. `models/` holds the
seed-0 predictors of the selected VSJ rows. Test regret recorded by the paper's run and given by `evaluate.py` on
another machine (the solver stops at a relative gap, so tours of nearly equal length can differ):

| Model | Row | Paper's run | `evaluate.py` |
|---|---|---|---|
| `I2.pt` | Tab. 3, SparseMAP prior | 0.0933 | 0.0933 |
| `Q5.pt` | Tab. 3, OptNet prior | 0.0925 | 0.0923 |
| `U3.pt` | Tab. 3, Entropy-KKT prior | 0.1043 | 0.1040 |
| `L5.pt` | Tab. 3, Log-barrier KKT prior | 0.1005 | 0.1015 |
| `4.pt` | Tab. 4, SPO+ | 0.0000 | 0.0000 |
| `27.pt` | Tab. 4, Blackbox | 0.0000 | 0.0000 |

### Expected results

Values from the paper: test regret, mean +- sample std over seeds 0-4 (seeds 0-2 for OptNet in Tab. 11, seeds 0-19 in
Tab. 4). Row IDs in parentheses; `tsp_rows.json` holds their configurations.

Tab. 11, TSP rows:

| Rule | Established | Matched VSJ |
|---|---|---|
| Identity | 0.2566 +- 0.1155 (B1) | 0.2514 +- 0.1070 (R1) |
| SparseMAP | 0.1676 +- 0.0041 (B2) | 0.1672 +- 0.0024 (R2) |
| OptNet | 0.2619 +- 0.0738 (B3) | 0.2674 +- 0.0028 (R3) |
| Entropy-KKT | 0.1914 +- 0.0188 (B4) | 0.1771 +- 0.0087 (R4) |
| Log-barrier KKT | 0.2014 +- 0.0112 (B5) | 0.2043 +- 0.0116 (R5) |

Tab. 3, TSP rows:

| Prior | Native | Bare prior | Selected VSJ |
|---|---|---|---|
| SparseMAP | 0.1676 +- 0.0041 (B2) | 0.2566 +- 0.1155 (B1) | 0.0970 +- 0.0081 (I2) |
| OptNet | 0.2619 +- 0.0738 (B3) | 0.1795 +- 0.0131 (U2) | 0.0975 +- 0.0070 (Q5) |
| Entropy-KKT | 0.1914 +- 0.0188 (B4) | 0.1727 +- 0.0502 (U3) | 0.1727 +- 0.0502 (U3) |
| Log-barrier KKT | 0.2014 +- 0.0112 (B5) | 0.3076 +- 0.1614 (U4) | 0.1553 +- 0.0603 (L5) |

Tab. 4, TSP rows:

| Update | Native | Selected VSJ |
|---|---|---|
| SPO+ | 0.0133 +- 0.0148 (1) | 0.0065 +- 0.0129 (4) |
| Blackbox | 0.4549 +- 0.9334 (22) | 0.0030 +- 0.0135 (27) |

Tab. 17, the rows of Tab. 4 over seeds 0-19: a run is collapsed when no test instance is decoded to its optimal tour,
stalled when more than none and fewer than 50% are, and regular when at least 95% are; no run of the paper falls in
between. `train.py` writes the share of test instances decoded to the optimal tour to the column `optimal` of
`metrics.csv`, and `seed_outcomes.py` counts the runs of each row (`--runs` prints every run):

| Update | Collapsed | Stalled | Test regret |
|---|---|---|---|
| Native Blackbox (22) | 4/20 | 0/20 | 0.4549 +- 0.9334 |
| Blackbox + VSJ (27) | 0/20 | 1/20 | 0.0030 +- 0.0135 |
| Native SPO+ (1) | 0/20 | 11/20 | 0.0133 +- 0.0148 |
| SPO+ + VSJ (4) | 0/20 | 5/20 | 0.0065 +- 0.0129 |

On the test metrics of the paper's 80 runs, laid out as `runs/<row>/seed<n>/metrics.csv`, `python seed_outcomes.py`
prints:

```
row  seeds  collapsed  paper      stalled    paper      regret            paper             method
22   20/20   4/20       4/20       0/20       0/20       0.4549+-0.9334    0.4549+-0.9334    Native Blackbox
27   20/20   0/20       0/20       1/20       1/20       0.0030+-0.0135    0.0030+-0.0135    Blackbox + VSJ
1    20/20   0/20       0/20       11/20      11/20      0.0133+-0.0148    0.0133+-0.0148    Native SPO+
4    20/20   0/20       0/20       5/20       5/20       0.0065+-0.0129    0.0065+-0.0129    SPO+ + VSJ
```

A `metrics.csv` written without the column `optimal` is evaluated again, without training, by deleting it and running
`run_rows.py` once more: the run resumes from its checkpoint after the last epoch.

Tab. 22, TSP row: constraint agreement at the Blackbox + VSJ predictor (row 27) after epochs 1, 50 and 100, seeds 0-9.
`relax_agreement.py` solves the first 100 training instances exactly and as the degree-2 LP with subtour rows added
until none is violated, and prints the share of LP edges at their upper bound that lie on the tour (precision) and of
tour edges at their upper bound (recall), mean over instances, then over seeds, as a range over the three epochs:

```bash
python run_rows.py --data $DATA --rows 27 --seeds 0 1 2 3 4 5 6 7 8 9 --out runs/relax --keep-epochs 1 50 100 -j 10
python relax_agreement.py --runs runs/relax/27 --data $DATA --workers 10  # paper: 95.5--96.1 and 85.8--87.9
```

Tabs. 23-25 report the validation regret. Their rows stand in `tsp_rows.json` as `validation_regret`, beside
`test_regret`, and `make_table.py` prints both splits. A row that Tabs. 3, 4 or 11 have too keeps its name there. The
others are named by their setting: `P-H_Ent_M-I_O-0.01` is the prior -H_Ent^-1 with the metric I and adaptive weights of
temperature 0.01, `spo_M-H_Log_O-I` is SPO+ corrected with the metric H_Log and weight 1 on every active row. `seeds` is
the number of seeds in the paper's mean, 1 to 3 for most rows of Tabs. 24 and 25.

### Other settings

`train.py --config CONFIG.json` also trains configurations that `tsp_rows.json` does not list; the prior, the metric and
the constraint weights are chosen apart from each other:

```json
{"vsj": {"forward": "H_Ent", "prior": "H_Ent", "metric": "I", "omega": 0.01, "mu": 10}}
{"vjp": "spo", "metric": "H_Log", "omega": 0.1, "mu": 10}
{"vjp": "blackbox", "forward": "Q", "metric": "Q", "omega": "I"}
```

- `forward`: the program of the layer: `I` (the LP), `P` (the Euclidean QP), `H_Ent`, `H_Log` or `Q` (the QP of the
  learned Q). With `vjp` the exact solver is the forward, and `Q` replaces it with the learned QP.
- `prior`: `I`, `P`, `H_Ent`, `H_Log` or `Q`; without it the prior is the negative inverse of the metric.
- `metric`: `I`, `H_Ent`, `H_Log` or `Q`, and for the loss-dependent rules also a number m, for m I.
- `omega`: 0 (no constraint rows), `"I"` (weight 1 on every active row) or a number, the temperature of the adaptive
  weights.
- `mu`: the strength of the regularizers (default 10).

### Files

- `rules.py`: the established backward rules, and the VSJ layers and projection on the tour polytope.
- `../vsj_rules.py`: the VSJ layers and the VSJ projection that `tsp/` and `matching/` share, from the library in
  `../knapsack/vsj`.
- `train.py`: data, network, training and evaluation. `gurobi_tsp.py`: the exact solver, after
  [blackbox-backprop](https://github.com/martius-lab/blackbox-backprop) (MIT, `LICENSE.blackbox-backprop`).
