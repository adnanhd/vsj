# MNIST perfect matching (4x4 boards): Table 14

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

Rows 1, 9 and 26 of `matching_rows.json` are SPO+ and the VSJ compositions of SPO+ and Blackbox whose cost per batch
Tab. 21 reports (seeds 0-2); the paper reports no regret for them.

### Files

- `grid_matching.py`: the grid graph, its exact matching (an assignment over the checkerboard bipartition, by scipy)
  and the edge costs of the vertex costs.
- `rules.py`: Blackbox, after the solver of [blackbox-backprop](https://github.com/martius-lab/blackbox-backprop)
  (MIT, `LICENSE.blackbox-backprop`), SPO+, and the VSJ projection of their update, from the library in `../pear/vsj`.
- `train.py`: data, network, training and evaluation. `make_data.py`: the boards. `matching_rows.json`: the
  configuration of each row.
