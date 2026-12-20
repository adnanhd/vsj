"""Benchmark protocol: the PEAR authors' seeds 0-4 and PEAR's released settings.

PEAR runs with its released hyperparameters, unchanged. VSJ arms use the fixed
configurations in configs/.
"""

BENCHMARK_SEEDS = (0, 1, 2, 3, 4)
PEAR_LEARNING_RATE = 0.01


def require_current_seeds(seeds):
    if tuple(seeds) != BENCHMARK_SEEDS:
        raise ValueError("Current benchmark policy requires exactly the authors' seeds 0–4, in order")


def reject_historical_search():
    raise RuntimeError(
        "Historical search launcher disabled: current policy is authors' seeds 0–4, "
        "fixed released PEAR settings; "
        "no PEAR tuning. Use report_fixed.py for existing results or search_vsj.py for the new campaign."
    )