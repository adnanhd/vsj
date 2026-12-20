# Fractional knapsack (PredOpt benchmark): Tables 2, 3 and 4

**Setup.** Python 3.10 is required (the pinned torch 2.0.1 has no wheels for Python 3.12 and
later); CPU is sufficient.

```bash
cd knapsack
python3.10 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
```

**Run.** Each row trains five seeds (0-4) for 30 epochs; one row takes about 5 to
20 minutes on one CPU core.

```bash
python run_rows.py --rows B1 R1 B2 R2 B3 R3 B4 R4 B5 R5 -j 10   # Tab. 2
python run_rows.py --rows U1 I5.1 U2 Q6 U3 E9 U4 L14 -j 8       # Tab. 3, with rows B2-B5 above
python run_rows.py --rows 1 5 22 27 -j 4                        # Tab. 4
python make_table.py                     # reproduced vs reported, mean +- sample std
```

### Expected results

Values from the paper: test regret, mean +- sample std over seeds 0-4.

Tab. 2 (row IDs in parentheses):

| Rule | Established | Matched VSJ |
|---|---|---|
| Identity | 0.1634 +- 0.0050 (B1) | 0.1634 +- 0.0050 (R1) |
| SparseMAP | 0.0548 +- 0.0124 (B2) | 0.0548 +- 0.0124 (R2) |
| OptNet | 0.0745 +- 0.0160 (B3) | 0.0721 +- 0.0153 (R3) |
| Entropy-KKT | 0.0503 +- 0.0037 (B4) | 0.0503 +- 0.0037 (R4) |
| Log-barrier KKT | 0.0501 +- 0.0040 (B5) | 0.0504 +- 0.0034 (R5) |

Tab. 3, Knapsack rows:

| Prior | Native | Bare prior | Selected VSJ |
|---|---|---|---|
| SparseMAP | 0.0548 +- 0.0124 (B2) | 0.1631 +- 0.0056 (U1) | 0.0535 +- 0.0049 (I5.1) |
| OptNet | 0.0745 +- 0.0160 (B3) | 0.4591 +- 0.0181 (U2) | 0.0540 +- 0.0021 (Q6) |
| Entropy-KKT | 0.0503 +- 0.0037 (B4) | 0.1737 +- 0.0047 (U3) | 0.0501 +- 0.0034 (E9) |
| Log-barrier KKT | 0.0501 +- 0.0040 (B5) | 0.1694 +- 0.0416 (U4) | 0.0493 +- 0.0033 (L14) |

Tab. 4, Knapsack rows:

| Update | Native | Selected VSJ |
|---|---|---|
| SPO+ | 0.0732 +- 0.0453 (1) | 0.0491 +- 0.0035 (5) |
| Blackbox | 0.0496 +- 0.0031 (22) | 0.0497 +- 0.0030 (27) |

`make_table.py` prints each trained row next to its value in the paper and reports how
many rows match exactly. Runs are deterministic on a given machine; on other
CPUs, rows using qpth or SCS can differ in the last digits.

