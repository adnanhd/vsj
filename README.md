# Variational Surrogate Jacobians

This repository is the official implementation of
[Variational Surrogate Jacobians: A Framework for Constrained Gradient Propagation](https://openreview.net/forum?id=7VGMLbOJSr)
(ICLR 2027). Project page: [adnanhd.github.io/projects/vsj](https://adnanhd.github.io/projects/vsj/).

VSJ builds the backward pass of an optimization layer from three choices: a prior Jacobian, a metric, and the weights of
the constraints. Established backward rules are particular choices; others can be selected on validation data.

The library is the folder [`vsj/`](vsj); every experiment below imports it from there. To use it alone:

```bash
pip install git+https://github.com/adnanhd/vsj
```

To reproduce the paper, clone the repository; the experiments run from the clone and need no installation of `vsj`.

| Folder | Experiment | Paper | Hardware |
|---|---|---|---|
| [`operators/`](operators/README.md) | Exact Jacobians of five native backward rules against VSJ | Tables 12, 13, 18(A) and 19 | CPU, 20 seconds |
| [`tsp/`](tsp/README.md) | Travelling salesman problem, 40 cities | Tables 3, 4, 11, 17 and 22-25 | CPU, Gurobi license |
| [`knapsack/`](knapsack/README.md) | Fractional knapsack of the PredOpt benchmark, 48 items | Tables 2-4, 11, 20 and 23-25 | CPU |
| [`pear/`](pear/README.md) | Binary knapsack and time-series portfolio in PEAR's pipeline; constraint weights and dXPP | Tables 5, 10 and 22, Fig. 4(a, b), App. H.2 | CUDA GPU, Gurobi license |
| [`portfolio/`](portfolio/README.md) | Synthetic portfolio of the PredOpt benchmark, degree 16, noise 2 | Tables 3, 4, 11, 20 and 23-25 | CPU, Gurobi license |
| [`matching/`](matching/README.md) | Perfect matching on 4x4 boards of MNIST digits | Tables 14, 20 and 23-25 | CPU |
| [`graph_matching/`](graph_matching/README.md) | Keypoint matching on Pascal VOC-U | Table 15 | CUDA GPU |
| [`runtime/`](runtime/README.md) | Time and memory of a training batch, native rules against VSJ | Table 21 | CPU, Linux, Gurobi license |
| [`saved_models/`](saved_models/README.md) | Printed TSP and matching numbers scored from the saved models | Tables 3, 4, 11, 17, 20 and 23-25 | CPU |

## Requirements

Each folder pins its own versions; set up one environment per folder.

```bash
cd operators && python3.12 -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt
cd tsp       && python3.12 -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt
cd knapsack  && python3.10 -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt
cd pear      && python3.10 -m venv .venv && . .venv/bin/activate && pip install -r benchmarks/pear/requirements.txt
cd portfolio && python3.10 -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt
cd matching  && python3.12 -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt
cd graph_matching && python3.10 -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt
```

`graph_matching/` also builds the LPMP solver from source, see [`graph_matching/README.md`](graph_matching/README.md).
`runtime/` uses the environments of `knapsack/`, `pear/`, `tsp/` and `matching/`.

`tsp/`, `pear/`, `portfolio/` and `runtime/` need a Gurobi license (free for academic use), and the runs of `pear/` on
the GPU a CUDA build of torch. The TSP data, Pascal VOC and the MNIST files are separate downloads, see the README of
`tsp/`, `graph_matching/` and `matching/`; the other data is in the repository or generated on first use.

## Training

```bash
cd tsp
python run_rows.py --data $DATA --rows B2 I2 -j 2 --workers 8   # native SparseMAP and the selected VSJ of Table 3

cd knapsack
python run_rows.py --rows B1 R1 B2 R2 B3 R3 B4 R4 B5 R5 -j 10   # Table 2
python run_rows.py --rows U1 I5.1 U2 Q6 U3 E9 U4 L14 -j 8       # Table 3, with rows B2-B5 above
python run_rows.py --rows 1 5 22 27 -j 4                        # Table 4

cd pear
./run_knapsack.sh                                               # Table 5, binary knapsack; App. H.2
./run_portfolio.sh                                              # Table 5, time-series portfolio
./run_ablation.sh                                               # Fig. 4(a, b): constraint weights, dXPP, mu

cd portfolio
python run_rows.py -j 8                                         # Tables 3 and 4

cd matching
python run_rows.py --data $DATA --rows 22 25 -j 2 --threads 4   # Table 14

cd graph_matching
python run_rows.py --data $DATA -j 3 --gpus 0 1 2               # Table 15

cd runtime
python run_cells.py --tsp-data $TSP_DATA --matching-data $MATCHING_DATA   # Table 21
```

The README of each folder lists the command for every table row.

[`numbers.tsv`](numbers.tsv) names, for each of the 848 numbers of Tables 2-20 and 22-25 in the version of the paper that
was accepted, the folder, the row and the split it comes from. For example, the line

```
24	Matching	VSJ | - H_Ent^-1 | I | Omega(1)	0.0469+-0.0033	matching	P-H_Ent_M-I_O-1	val	0.0469+-0.0034	3c0fef776cb0,899d3a02d67b	0.0469+-0.0033
```

is trained by `python run_rows.py --data $DATA --rows P-H_Ent_M-I_O-1` in `matching/`, and `make_table.py` prints its
validation regret. In `knapsack/` the row `vsj/L1` is `--table vsj --rows L1`; in `portfolio/` the row is the cell name
for `--cells`; in `pear/` it is the task and the arm. A line with two rows is their difference. The column `value` is what
our runs of this repository gave, or the score of the saved models where the number was checked that way, and `runs` holds
their ids in our records; `-` stands where a run has not ended. The column `recorded` is the number that the regrets
logged by the paper's own runs give, printed by `python saved_models/make_table.py`; `-` stands where these runs are not
listed there. The numbers of Tables 5 and 10 were printed from runs on
another cluster. The scores of the saved TSP models depend on the CPU and differ from the printed ones by at most 0.0105
(`saved_models/README.md`).

## Evaluation

```bash
cd operators && python check_operators.py                       # Tables 12 and 13
cd tsp       && python evaluate.py --data $DATA MODEL.pt         # test regret of a trained predictor
cd tsp       && python make_table.py                            # trained rows against the paper
cd knapsack  && python make_table.py
cd pear      && python ablation_table.py
cd portfolio && python make_table.py
cd matching  && python make_table.py
cd graph_matching && python make_table.py
cd runtime   && python make_table.py
```

The scripts of `pear/` score the validation-selected model of each run on the test split once.

## Pre-trained models

[`tsp/models/`](tsp/models) holds the seed-0 predictor of the selected VSJ rows of Tables 3 and 4 on the TSP;
[`tsp/README.md`](tsp/README.md) lists their test regret.

The release [`models-2026-12-31`](https://github.com/adnanhd/vsj/releases/tag/models-2026-12-31) holds 332 predictors
trained with this code, 97 for the TSP and 235 for the 4x4 matching. Its `models.tsv` lists the table, the setting, the
seed, the regret and the commit of each; `evaluate.py` of `tsp/` and `matching/` scores them.

## Results

Test regret, mean +- sample standard deviation; lower is better. Native is the established backward rule.

| Problem | Backward rule | Native | VSJ | Seeds |
|---|---|---|---|---|
| TSP | SparseMAP prior | 0.1676 +- 0.0041 | 0.0970 +- 0.0081 | 5 |
| TSP | OptNet prior | 0.2619 +- 0.0738 (3 seeds) | 0.0975 +- 0.0070 | 5 |
| TSP | Entropy-KKT prior | 0.1914 +- 0.0188 | 0.1727 +- 0.0502 | 5 |
| TSP | Log-barrier KKT prior | 0.2014 +- 0.0112 | 0.1553 +- 0.0603 | 5 |
| TSP | SPO+ | 0.0133 +- 0.0148 | 0.0065 +- 0.0129 | 20 |
| TSP | Blackbox | 0.4549 +- 0.9334 | 0.0030 +- 0.0135 | 20 |
| Fractional knapsack | SparseMAP prior | 0.0548 +- 0.0124 | 0.0535 +- 0.0049 | 5 |
| Fractional knapsack | OptNet prior | 0.0745 +- 0.0160 | 0.0540 +- 0.0021 | 5 |
| Fractional knapsack | Entropy-KKT prior | 0.0503 +- 0.0037 | 0.0501 +- 0.0034 | 5 |
| Fractional knapsack | Log-barrier KKT prior | 0.0501 +- 0.0040 | 0.0493 +- 0.0033 | 5 |
| Fractional knapsack | SPO+ | 0.0732 +- 0.0453 | 0.0491 +- 0.0035 | 5 |
| Fractional knapsack | Blackbox | 0.0496 +- 0.0031 | 0.0497 +- 0.0030 | 5 |
| Binary knapsack (%) | PEAR | 0.4416 +- 0.0446 | 0.3764 +- 0.0295 | 10 |
| Binary knapsack (%) | dXPP | 0.4144 +- 0.0210 | 0.3859 +- 0.0352 | 10 |
| Time-series portfolio (%) | PEAR | 83.42 +- 5.13 | 81.05 +- 5.32 | 10 |

The VSJ entry is the configuration selected on validation data in the first twelve rows, Adaptive VSJ in the dXPP row
(Fig. 4(a)), and the configuration with the lowest mean test regret of Table 5 in the PEAR rows (Adaptive VSJ-PEAR and
Adaptive VSJ).

## Citation

```bibtex
@inproceedings{dogan2027variational,
  title     = {Variational Surrogate Jacobians: A Framework for Constrained Gradient Propagation},
  author    = {Dogan, Adnan Harun and Arasli, Dogukan and Kalkan, Sinan and Akbas, Emre and Oksuz, Kemal},
  booktitle = {International Conference on Learning Representations},
  year      = {2027},
  url       = {https://openreview.net/forum?id=7VGMLbOJSr}
}
```

## License

The code of this repository is released under the MIT license (`LICENSE`). The third-party code below keeps its
own license.

## Third-party code

- `knapsack/Knapsack/`, `operators/intopt/`, `vsj/vendor/intopt/`, `portfolio/Portfolio/` and its data are of the
  [PredOpt benchmark](https://github.com/PredOpt/predopt-benchmarks) (MIT, `knapsack/LICENSE`,
  `operators/intopt/LICENSE`, `vsj/vendor/intopt/LICENSE`, `portfolio/LICENSE`).
- `pear/benchmarks/pear/upstream/` is PEAR's released code at commit `bb00e7b` (MIT,
  `pear/benchmarks/pear/upstream/LICENSE`); `pear/benchmarks/pear/provenance.json` names the archive and its sha256.
- `pear/run_ablation.sh` downloads [dXPP](https://github.com/mmmmmmlinghu/dXPP) at commit `9300295` (MIT).
- `tsp/gurobi_tsp.py` and the Blackbox rule of `matching/rules.py` follow the solver of
  [blackbox-backprop](https://github.com/martius-lab/blackbox-backprop) (MIT, `tsp/LICENSE.blackbox-backprop`,
  `matching/LICENSE.blackbox-backprop`).
- `perturbations.py` and `fenchel_young.py` in `portfolio/Portfolio/DPO/` are under the Apache License 2.0.
- `graph_matching/` holds no code of [BB-GM](https://github.com/martius-lab/blackbox-deep-graph-matching) or
  [LPMP](https://github.com/LPMP/LPMP), which carry no license; its README
  downloads and builds LPMP at commit `3bd1f27`.
