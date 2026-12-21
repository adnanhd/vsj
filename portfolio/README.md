# Synthetic Portfolio (degree 16, noise 2): Tables 3 and 4

The Portfolio cells of the paper's tables, on the synthetic portfolio benchmark of PredOpt
([Mandi et al., 2024](https://github.com/PredOpt/predopt-benchmarks), MIT, `LICENSE`).

- `Portfolio/`: PredOpt's portfolio driver `test_sp.py` and trainers, with the VSJ models in `Trainer/EbR_models.py`
  (EbR is the library's earlier name for VSJ).
- `Portfolio/SyntheticPortfolioData/`: PredOpt's data for 1,000 training instances, noise 2, degree 16.
- `effect_by_residual/`: the VSJ library at the version that produced the tables.
- `portfolio_rows.json`: one entry per cell, its run folder name and its configuration.

**Setup.** Python 3.10, CPU, and a Gurobi license (free for academic use):

```bash
pip install -r requirements.txt
```

**Train and evaluate.** Five seeds per cell, test regret at the best validation epoch:

```bash
python run_rows.py -j 8                                   # every cell
python run_rows.py --cells 'predopt/*/OptNet/*'           # a subset, by glob over the cell names
python make_table.py                                      # test and validation regret per cell
```
