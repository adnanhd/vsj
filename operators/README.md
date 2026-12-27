# Exact Jacobians: Tables 12, 13, 18(A) and 19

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
python mechanism.py                      # Tables 18(A) and 19, a few seconds
```

The script prints the largest spectral, relative and entrywise error of each row next to the paper's value. SparseMAP
and Entropy-KKT agree to float64 rounding, so their errors (1e-16 to 1e-14) depend on the CPU and the library versions.
The script therefore sets `MKL_CBWR=COMPATIBLE`, which makes MKL take the same code path on every x86 CPU: with the
versions of `requirements.txt` SparseMAP then gives the paper's 8.36e-16, 2.36e-16 and 4.44e-16 on our Intel and AMD
machines. The spectral error of Entropy-KKT in Table 13 is 4.22e-15 on the AMD CPU and 4.23e-15 on the Intel one. The
errors of OptNet and Log-barrier KKT come from the native code: `qpth` clamps inequality duals and slacks at 1e-8, and
IntOpt returns float32.

`mechanism.py` fixes one simplex state, P = -I and M = I, and changes only the row weighting: no correction, adaptive VSJ
at mu = 1, 0.1 and 0.01, strict VSJ, D = diag(r / lambda) and the uniform gamma that matches each adaptive residual
(Table 18, panel A), then the multiplier, slack, weight, stiffness, d and residual of every row at mu = 0.1 (Table 19).
It prints `yes` beside each row equal to the paper and exits 1 otherwise. Residuals below 1e-12 print as `<1e-12`; the
paper prints the equality residual of Table 19 as 6.632e-16, a float64 rounding residual.

`intopt/` is IntOpt as vendored by the PredOpt benchmark (MIT, `intopt/LICENSE`). The VSJ library is `../pear/vsj`.
