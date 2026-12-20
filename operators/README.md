# Exact Jacobians: Tables 12 and 13

Compares the full Jacobian of five native backward rules with the matching VSJ configuration at the same state. The
native matrix is assembled with one backward call per output coordinate.

| Approach | Native implementation |
|---|---|
| Identity | straight-through estimation on a shortest-path LP |
| SparseMAP | `entmax.sparsemax` |
| OptNet | `qpth` and `cvxpylayers` |
| Entropy-KKT | `torch.softmax` |
| Log-barrier KKT | IntOpt with `diffKKT` (`intopt/`) |

```bash
cd operators
python3.12 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
python check_operators.py                # both tables, about 20 seconds on one CPU core
```

The script prints the largest spectral, relative and entrywise error of each row next to the paper's value. SparseMAP and
Entropy-KKT agree to float64 rounding, so their errors (1e-16 to 1e-14) depend on the CPU and the library versions. The
errors of OptNet and Log-barrier KKT come from the native code: `qpth` clamps inequality duals and slacks at 1e-8, and
IntOpt returns float32.

`intopt/` is IntOpt as vendored by the PredOpt benchmark (MIT, `intopt/LICENSE`). The VSJ library is `../pear/vsj`.
