"""Fig. 4(c), equal-step diagnostic on the binary knapsack: from the same predictions, one PEAR step and one Adaptive
VSJ step of equal length, and the test regret each leaves.

The predictions are those of the best-validation PEAR, Adaptive VSJ and Adaptive VSJ-PEAR models of run_knapsack.sh
(arms pear, adaptive and vjp_cap) on the first 32 test instances of each seed. At every prediction z both updates are
computed with the true costs of its instance (the training losses' gradients, negated), each nonzero update is rescaled
to ||dz|| = alpha ||z||, and the regret of the decision at z + dz is scored. Per seed the regret is a ratio of sums
over its 96 predictions, as the test regret is; printed are its mean and sample std over the seeds, in percent.

    python equal_step.py                                   # runs/knapsack, runs/knapsack_data, seeds 0-9
    python equal_step.py --runs DIR --data-dir DIR --seeds 0 1 2
"""
import argparse, json, statistics, sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
UPSTREAM = HERE / "benchmarks" / "pear" / "upstream"
ALPHAS = (0.0, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1)
SOURCES = ("pear", "adaptive", "vjp_cap")
PER_SEED = 32


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=Path, default=HERE / "runs" / "knapsack")
    ap.add_argument("--data-dir", type=Path, default=HERE / "runs" / "knapsack_data")
    ap.add_argument("--seeds", type=int, nargs="*", default=list(range(10)))
    ap.add_argument("--sources", nargs="*", default=list(SOURCES), help="arms whose predictions are probed")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    sys.path[:0] = [str(HERE), str(UPSTREAM / "pkg"), str(UPSTREAM)]
    import torch
    import pyepo
    from types import SimpleNamespace
    from experiments.lp.run import build_opt_model
    from projection.models import build_network
    from benchmarks.pear.clean_config import cache_name
    from benchmarks.pear.vsj import VSJLoss

    adaptive = SimpleNamespace(**json.loads((HERE / "configs" / "knapsack" / "adaptive.json").read_text()))
    rows = {name: {a: [] for a in ALPHAS} for name in ("PEAR", "VSJ")}
    for seed in args.seeds:
        with np.load(args.data_dir / cache_name(seed, 8), allow_pickle=False) as data:
            x, c = data["x"][-500:][:PER_SEED], data["c"][-500:][:PER_SEED]
            weights, caps = data["weights"], data["caps"]
        opt_model = build_opt_model("ks", weights=weights, caps=caps)
        pear = pyepo.func.NormalInjectionProjection(opt_model, epsilon=0.01, forward_smoothing=0.1, ni_eta=0.1,
                                                    ni_reg=1e-8, ni_delta=1e-6)
        vsj = VSJLoss(pyepo.func.NormalInjectionProjection(opt_model, epsilon=0.01, forward_smoothing=0.1,
                                                           ni_eta=0.1, ni_reg=1e-8, ni_delta=1e-6), adaptive)
        cost = torch.as_tensor(c, dtype=torch.float32, device=args.device)
        z = []
        for source in args.sources:
            result = json.loads((args.runs / f"{source}_seed{seed}" / "result.json").read_text())
            net = build_network(5, 100, None)
            net.load_state_dict(torch.load(result["checkpoint"], map_location="cpu", weights_only=True))
            net.to(args.device).eval()
            with torch.no_grad():
                z.append(net(torch.as_tensor(x, dtype=torch.float32, device=args.device)))
        z = torch.cat(z)
        target = cost.repeat(len(args.sources), 1)
        best = np.array([solve(opt_model, row) @ row for row in target.cpu().numpy()])
        for name, loss_fn in (("PEAR", pear), ("VSJ", vsj)):
            step = []
            for i in range(len(z)):
                zi = z[i:i + 1].clone().requires_grad_(True)
                loss = loss_fn(zi, target[i:i + 1])
                (loss.mean() if loss.dim() else loss).backward()
                step.append(-zi.grad[0])
            step = torch.stack(step)
            norm = step.norm(dim=1, keepdim=True)
            direction = torch.where(norm > 0, step / norm.clamp_min(1e-30), torch.zeros_like(step))
            for alpha in ALPHAS:
                moved = z + alpha * z.norm(dim=1, keepdim=True) * direction
                got = np.array([solve(opt_model, m) @ t for m, t in
                                zip(moved.detach().cpu().numpy(), target.cpu().numpy())])
                rows[name][alpha].append(100 * float((best - got).sum() / np.abs(best).sum()))
        print(f"seed {seed} done", file=sys.stderr, flush=True)
    print("alpha\t" + "\t".join(rows))
    for alpha in ALPHAS:
        cells = [rows[n][alpha] for n in rows]
        print(f"{alpha:g}\t" + "\t".join(f"{statistics.mean(v):.4f} +- {statistics.stdev(v) if len(v) > 1 else 0:.4f}"
                                          for v in cells))


def solve(opt_model, cost):
    opt_model.setObj(cost)
    sol, _ = opt_model.solve()
    return np.asarray(sol, dtype=float)


if __name__ == "__main__":
    main()
