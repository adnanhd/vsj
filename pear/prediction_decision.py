"""Fig. 5: prediction error and decision regret of the MSE and Adaptive VSJ models on the 500 validation instances.

For each seed, loads the best-validation model of the arm mse and of the arm adaptive (run_knapsack.sh), predicts the
validation costs (float32, batches of 32) and prints, next to the values drawn in the paper:
  mse     mean over the 500 x 100 validation costs of (prediction - true cost)^2, in float64
  regret  100 * sum(z - c'x) / (sum |z| + 1e-7) over the 500 instances, where x is the exact 0/1 optimum of the
          predicted costs (Gurobi with MIPGap = MIPGapAbs = 0) and z the optimal value of the true costs
Records on stdout, one per line: arm, seed (or mean), mse, regret (%), drawn mse, drawn regret (%).

    python prediction_decision.py [--mse PATTERN] [--adaptive PATTERN] [--data PATTERN] [--seeds 0 1 ...] [--arms ...]

A PATTERN is a path with {seed}; the defaults are the run layout of run_knapsack.sh in this folder.
"""

from __future__ import annotations

import argparse
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
UPSTREAM = HERE / "benchmarks/pear/upstream"

DEFAULTS = {
    "mse": "runs/knapsack/mse_seed{seed}/results/models/ks_mse_d8_seed{seed}.pt",
    "adaptive": "runs/knapsack/adaptive_seed{seed}/results/models/ks_projection_d8_seed{seed}.pt",
    "data": "runs/knapsack_data/ks_seed{seed}_n2000_feat5_deg8_noise0.0_items100.npz",
}
# Per-seed (mse, regret %) of Fig. 5, read from the marker centres of Figures/knapsack_mse_vsj.pdf
DRAWN = {
    "mse": [(157.530, 2.0951), (104.348, 2.0766), (90.576, 2.0729), (172.162, 1.9664), (115.383, 2.8081),
            (640.870, 1.6085), (171.252, 1.9805), (113.764, 2.3053), (96.946, 1.6285), (130.844, 2.1797)],
    "adaptive": [(217.506, 0.3619), (135.500, 0.4168), (125.874, 0.3952), (251.989, 0.3658), (178.557, 0.4195),
                 (700.234, 0.3295), (249.829, 0.3630), (182.659, 0.3318), (111.484, 0.3622), (166.398, 0.3821)],
}


def exact_scorer(weights, caps, workers):
    """BinaryScorer whose Gurobi models stop only at a proven optimum (MIP gaps 0)."""
    from benchmarks.pear.parallel_score import BinaryScorer

    class ExactScorer(BinaryScorer):
        def _initialize(self):
            super()._initialize()
            self.local.model.Params.MIPGap = 0.0
            self.local.model.Params.MIPGapAbs = 0.0

    return ExactScorer(weights, caps, workers)


def measure(model_path, data_path, workers):
    """Validation mse and regret (%) of one saved model."""
    import numpy as np
    import torch
    from experiments.lp.run import OptDatasetCached
    from projection.models import build_network

    with np.load(data_path, allow_pickle=False) as data:
        x, c = data["x"][1000:1500], data["c"][1000:1500]
        dataset = OptDatasetCached(x, c, data["val_sols"], data["val_objs"])
        weights, caps = data["weights"], data["caps"]
    model = build_network(5, 100, None)
    model.load_state_dict(torch.load(model_path, map_location="cpu", weights_only=True))
    loader = torch.utils.data.DataLoader(dataset, batch_size=32, shuffle=False)
    model.eval()
    with torch.no_grad():
        prediction = torch.cat([model(features) for features, *_ in loader]).numpy()
    mse = float(np.square(prediction.astype(np.float64) - c).mean())
    scorer = exact_scorer(weights, caps, workers)
    try:
        regret = 100 * scorer.regret(model, loader)
    finally:
        scorer.close()
    return mse, regret


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for key, pattern in DEFAULTS.items():
        parser.add_argument(f"--{key}", default=str(HERE / pattern), help=f"default {pattern}")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    parser.add_argument("--arms", nargs="+", choices=("mse", "adaptive"), default=["mse", "adaptive"])
    parser.add_argument("--workers", type=int, default=2, help="parallel Gurobi solves of the 0/1 decisions")
    args = parser.parse_args()
    sys.path[:0] = [str(UPSTREAM / "pkg"), str(UPSTREAM)]
    import torch

    torch.set_num_threads(1)
    print("arm\tseed\tmse\tregret_percent\tdrawn_mse\tdrawn_regret_percent", file=sys.stderr)
    for arm in args.arms:
        rows = []
        for seed in args.seeds:
            model = Path(getattr(args, arm).format(seed=seed))
            mse, regret = measure(model, Path(args.data.format(seed=seed)), args.workers)
            drawn = DRAWN[arm][seed] if seed < len(DRAWN[arm]) else (float("nan"), float("nan"))
            rows.append((mse, regret, *drawn))
            print(f"{arm}\t{seed}\t{mse:.3f}\t{regret:.4f}\t{drawn[0]:.3f}\t{drawn[1]:.4f}", flush=True)
        means = [statistics.mean(column) for column in zip(*rows)]
        print(f"{arm}\tmean\t{means[0]:.3f}\t{means[1]:.4f}\t{means[2]:.3f}\t{means[3]:.4f}", flush=True)


if __name__ == "__main__":
    main()
