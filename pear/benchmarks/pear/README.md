# PEAR comparison scripts

Training, VSJ and test scripts for the PEAR comparison. The pinned
released PEAR code is in `upstream/` (source and commit in `provenance.json`).
Run everything through the scripts one level up; see the top-level `README.md`.

| File | Role |
|---|---|
| `clean_worker.py`, `clean_config.py`, `vsj.py` | binary knapsack: one training run, arm definitions, VSJ adapter |
| `checkpoint_test.py`, `parallel_score.py` | binary knapsack: test-only scoring of a saved checkpoint |
| `portfolio_search_worker.py`, `portfolio_worker.py`, `portfolio_vsj.py`, `portfolio_search_config.py`, `portfolio_queue.py` | time-series portfolio: one training run, arm definitions, VSJ adapter, data preparation |
| `protocol.py`, `reproduce.py` | shared protocol constants and upstream paths |
