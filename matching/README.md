# MNIST perfect matching (4x4 boards): Tables 14, 20, 21 and 23-25

A convolutional network reads each 22x22 cell of a 4x4 board of MNIST digits and returns a vertex cost; the edge between
two adjacent cells costs 10 c_u + c_v, u the left or upper cell. The solver returns the minimum-cost perfect matching of
the grid graph (16 vertices, 24 edges, one degree equality per vertex; the 16 equalities have rank 15). Test regret is
the true cost of that matching divided by the optimal cost, minus one, averaged over the 1,000 test boards (none has
optimal cost zero).

**Setup.** CPU.

```bash
cd matching
python3.12 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
```

Row B2, the SparseMAP native, also needs [LP-SparseMAP](https://github.com/deep-spin/lp-sparsemap) (MIT, its AD3 core
LGPL-3.0), which has no wheel for Python 3.12 and is built from source. The build needs a C++ compiler and the Eigen 3
headers (`apt install libeigen3-dev`, or a checkout of Eigen 3.4.0 given as `EIGEN_DIR`); its `setup.py` needs
setuptools < 70, and one of its headers lacks `#include <tuple>`, which `CFLAGS` adds:

```bash
pip install "setuptools<70" wheel Cython==3.0.11
EIGEN_DIR=/path/to/eigen CFLAGS="-include tuple" pip install --no-build-isolation \
    "lp-sparsemap @ git+https://github.com/deep-spin/lp-sparsemap@14bfba0f6fac4467badd7578ab3205a0fe011569"
```

**Data.** The boards are those of the MNIST matching task of
[Differentiation of Blackbox Combinatorial Solvers](https://arxiv.org/abs/1912.02175) at grid size 4. `make_data.py`
writes them from the MNIST training files `train-images-idx3-ubyte.gz` (md5 `f68b3c2dcbeaaa9fbdd348bbdeb94873`) and
`train-labels-idx1-ubyte.gz` (md5 `d53e105ee54ea40749a09fcbcd1e9432`), for example from
`https://ossci-datasets.s3.amazonaws.com/mnist/`: 10,000 training, 1,000 validation and 1,000 test boards drawn from a
pool of 1,000 training digits. A board can have several optimal matchings; `data/4x4_labels.npz` holds the ones the
paper trained on. The script checks each of the nine files against the paper's data (sha256) and takes 30 seconds.

```bash
python make_data.py --mnist /path/to/mnist --out /path/to/data   # prints ok for each file
DATA=/path/to/data/4x4_mnist_nonunique
```

`--data` reads any folder in this layout: `{split}_full_images.npy`, `{split}_board.npy` and
`{split}_perfect_matching.npy` for the splits train, val and test.

**Train.** One run is one row and one seed: 30 epochs of Adam (learning rate 1e-3, divided by 10 after epochs 10 and
20) on batches of 70 boards, then the validation and the test regret.

```bash
python run_rows.py --data $DATA --rows 22 25 -j 2 --threads 4   # Tab. 14
python run_rows.py --data $DATA --rows P-Q_M-Q_O-0.01 -j 2 --threads 4   # one row of Tab. 20
python make_table.py                                             # reproduced against the paper
```

`--seeds 0` trains one seed, `-j` is the number of runs at a time and `--threads` the number of CPU threads per run. On
four threads one epoch took 61 s (row 22) and 79 s (row 25), so a seed takes about 30 and 40 minutes. A stopped run
continues from its last epoch.

**Evaluate** a trained predictor:

```bash
python evaluate.py --data $DATA runs/25/seed0/model.pt
```

### Expected results

Tab. 14, test regret, mean +- sample std over seeds 0-4. Row 25 keeps the Blackbox forward and corrects its update
with M = I, adaptive weights of temperature 1e-2 and strict degree equalities.

| Method | Row | Paper |
|---|---|---|
| Blackbox | 22 | 0.0000 +- 0.0000 |
| Blackbox + Adaptive VSJ | 25 | 0.0000 +- 0.0000 |

The paper's runs gave 2.3e-05, 0, 3.7e-05, 0 and 0 for seeds 0-4 of row 22, and 2.5e-05, 2.5e-05, 2.5e-05, 0 and 0
for row 25.

Rows 1, 9 and 26 of `matching_rows.json` are SPO+ and the VSJ compositions of SPO+ and Blackbox, and rows B1-B5 and
R1-R5 the native explicit rules (Identity, SparseMAP, OptNet, Entropy-KKT, Log-barrier KKT) and their matched VSJ
configurations, whose cost per batch Tab. 21 reports (`../runtime/`, seeds 0-2); the paper reports no regret for them.
In rows B1-B5 and R1-R5 the regularizers have strength 1 (tau of SparseMAP, epsilon of the entropy, mu of the log
barrier), OptNet's Q = L L^T + 1e-4 I is trained with the network (L starts at tril(rand), seed 0), and the programs
drop the one dependent degree row, except LP-SparseMAP, which takes each of the 16 rows as an XOR factor, and the LP of
R1.

Tab. 20 reports the test regret and Tabs. 23-25 the validation regret; `matching_rows.json` holds them as `test_regret`
and `validation_regret`, and `make_table.py` prints both splits. The rows are named by their setting: `P-Q_M-H_Ent_O-0.01`
is the prior -Q^-1 with the metric H_Ent and adaptive weights of temperature 0.01, `spo_M-H_Log_O-I` is SPO+ corrected
with the metric H_Log and weight 1 on every active row. The regularizers have strength 10 there. Three numbers of Tab. 25
in the group M = Q (SPO+ with Omega = 0 and with temperature 1, Blackbox with Omega = 0) come from runs with M = 10 I and
the exact solver: rows `1`, `spo_M-10I_O-1` and `22`.

### Other settings

`train.py --config CONFIG.json` also trains configurations that `matching_rows.json` does not list; the prior, the metric and
the constraint weights are chosen apart from each other:

```json
{"vsj": {"forward": "H_Ent", "prior": "H_Ent", "metric": "I", "omega": 0.01, "mu": 10}}
{"native": "entropy", "mu": 10}
{"native": "quadratic", "mu": 10}
{"update": "spo", "metric": "H_Log", "omega": 0.1, "mu": 10}
{"update": "blackbox", "forward": "Q", "metric": "Q", "omega": "I"}
```

- `forward`: the program of the layer: `I` (the LP), `P` (the Euclidean QP), `H_Ent`, `H_Log` or `Q` (the QP of the
  learned Q). With `update` the exact solver is the forward, and `Q` replaces it with the learned QP.
- `prior`: `I`, `P`, `H_Ent`, `H_Log` or `Q`; without it the prior is the negative inverse of the metric.
- `metric`: `I`, `H_Ent`, `H_Log` or `Q`, and for the loss-dependent rules also a number m, for m I.
- `omega`: 0 (no constraint rows), `"I"` (weight 1 on every active row) or a number, the temperature of the adaptive
  weights.
- `mu`: the strength of the regularizers (default 1; Tabs. 23-25 have 10).
- `native`: `identity`, `optnet`, `entropy`, `logbarrier`, `sparsemap` (LP-SparseMAP) or `quadratic`, the program of
  SparseMAP solved and differentiated by cvxpylayers; the SparseMAP native of Tab. 23 is `quadratic` at mu 10.

### Files

- `grid_matching.py`: the grid graph, its exact matching (an assignment over the checkerboard bipartition, by scipy)
  and the edge costs of the vertex costs.
- `rules.py`: the native explicit rules (Identity; SparseMAP by lp-sparsemap; OptNet by qpth; Entropy-KKT and
  Log-barrier KKT by cvxpylayers); Blackbox, after the solver of
  [blackbox-backprop](https://github.com/martius-lab/blackbox-backprop) (MIT, `LICENSE.blackbox-backprop`), and SPO+;
  the VSJ layers and projection on the matching polytope.
- `../vsj_rules.py`: the VSJ layers and the VSJ projection that `tsp/` and `matching/` share, from the library in
  `../knapsack/vsj`.
- `train.py`: data, network, training and evaluation. `make_data.py`: the boards. `matching_rows.json`: the
  configuration of each row.
