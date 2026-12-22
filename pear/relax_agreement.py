"""Table 22, binary knapsack row: agreement of the active constraints of the smoothed QP state that Adaptive VSJ-PEAR
reads with those of the exact 0/1 solution, at three training checkpoints.

train: one Adaptive VSJ-PEAR run (weight_ablation.py, arm vjp_cap, 1000-epoch cap, no time cap) that also saves the
predicted costs of the first 100 training instances at every validation (pred/epNNNN.npy) and at the best-validation
model (pred/best.npy). read: for each run and checkpoint (start: the first validation after epoch 0; middle: the
validation nearest half the last one; end: the best-validation model), each instance is solved exactly (Gurobi), as
the LP relaxation (Gurobi, 0 <= x <= 1) and as PEAR's smoothed QP (OSQP with the native forward's matrices); a row is
active in the smoothed state by OSQP's dual test and at a 0/1 or LP solution when it is tight. Precision and recall of
the active rows are averaged over the instances of a seed, then over seeds; the table prints their range over the three
checkpoints.

    python relax_agreement.py train --seed 0 --out runs/relax/vjp_cap_s0 --data-dir runs/knapsack_data
    python relax_agreement.py read --runs runs/relax --data-dir runs/knapsack_data [--csv rows.csv]
"""
import argparse, csv, glob, math, os, re, sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
UPSTREAM = HERE / "benchmarks" / "pear" / "upstream"
N = 100  # training instances kept
CURVATURE = 0.1
PAPER = {"osqp_smoothed": ((97.1, 98.6), (90.2, 91.7))}  # precision and recall ranges (%) printed in Table 22


def train(rest):
    sys.path[:0] = [str(HERE), str(UPSTREAM / "pkg"), str(UPSTREAM)]
    import torch
    import experiments.lp.run as native_run
    from benchmarks.pear import weight_ablation

    out = Path(rest[rest.index("--out") + 1]).resolve()
    pred = out / "pred"
    kept, original = {}, native_run.create_trainer

    def create_trainer(*pos, **kw):
        trainer = original(*pos, **kw)
        native_early, native_train = trainer.early_stop.step, trainer.train

        def predict(tag):
            net, mode = trainer.net, trainer.net.training
            net.eval()
            with torch.no_grad():
                c = net(kept["x"].to(next(net.parameters()).device)).cpu().numpy()
            net.train(mode)
            np.save(pred / f"{tag}.npy", c)

        def early(value, epoch, model):
            predict(f"ep{int(epoch):04d}")
            return native_early(value, epoch, model)

        def train_(trainloader, valloader=None):
            pred.mkdir(parents=True, exist_ok=False)
            items = [trainloader.dataset[i] for i in range(N)]
            kept["x"] = torch.stack([torch.as_tensor(item[0]) for item in items]).float()
            np.savez(pred / "instances.npz", x=kept["x"].numpy(), c=np.stack([np.asarray(item[1]) for item in items]))
            return native_train(trainloader, valloader)

        trainer.early_stop.step, trainer.train = early, train_
        kept["predict"] = predict
        return trainer

    native_run.create_trainer = create_trainer
    sys.argv = [sys.argv[0], "--arm", "vjp_cap", "--epochs", "1000", "--time-cap", "1e9", *rest]
    weight_ablation.main()
    kept["predict"]("best")


def phases(pred):
    epochs = sorted(int(re.search(r"ep(\d+)", os.path.basename(f)).group(1)) for f in glob.glob(f"{pred}/ep*.npy"))
    trained = [e for e in epochs if e > 0]
    middle = min(trained, key=lambda e: abs(e - trained[-1] / 2))
    return (("start", f"ep{trained[0]:04d}", trained[0]), ("middle", f"ep{middle:04d}", middle), ("end", "best", -1))


def agreement(active, active_exact):
    both = (active & active_exact).sum()
    return (both / active.sum() if active.any() else math.nan,
            both / active_exact.sum() if active_exact.any() else math.nan)


def read_run(pred, seed, data_dir):
    import gurobipy as gp
    import osqp
    import pyepo
    from pyepo.func.utils import gurobi_to_osqp_matrices

    with np.load(next(Path(data_dir.format(seed=seed)).glob(f"ks_seed{seed}_n*_deg8_*items100.npz")), allow_pickle=False) as data:
        weights, caps = data["weights"], data["caps"]
    model = pyepo.model.grb.knapsackModel(weights, caps)
    P, A, l, u = gurobi_to_osqp_matrices(model._model, CURVATURE)
    qp = osqp.OSQP()
    qp.setup(P=P, q=np.zeros(P.shape[0]), A=A, l=l, u=u, verbose=False, eps_abs=1e-4, eps_rel=1e-4, warm_start=True,
             polish=False, max_iter=1000)
    A = A.toarray()
    lp = gp.Model()
    lp.Params.OutputFlag, lp.Params.Threads = 0, 1
    x_lp = lp.addMVar(weights.shape[1], lb=0.0, ub=1.0)
    lp.addConstr(weights @ x_lp <= caps)
    tight = lambda x: (np.abs(A @ x - u) < 1e-6) | (np.abs(A @ x - l) < 1e-6)  # noqa: E731
    rows = []
    for phase, tag, epoch in phases(pred):
        for i, c in enumerate(np.load(f"{pred}/{tag}.npy").astype(np.float64)):
            model.setObj(c)
            exact = np.round(np.asarray(model.solve()[0], dtype=np.float64))
            lp.setObjective(c @ x_lp, gp.GRB.MAXIMIZE)
            lp.optimize()
            qp.update(q=model.modelSense * c)
            res = qp.solve()
            z, dual = A @ res.x, np.asarray(res.y)
            smoothed = ((z - l) < -dual) | ((u - z) < dual)
            for relaxation, active in (("lp", tight(np.asarray(x_lp.X))), ("osqp_smoothed", smoothed)):
                p, r = agreement(active, tight(exact))
                rows.append(dict(seed=seed, phase=phase, epoch=epoch, instance=i, relaxation=relaxation,
                                 active_precision=p, active_recall=r))
    return rows


def read(args):
    sys.path[:0] = [str(UPSTREAM / "pkg"), str(UPSTREAM)]
    rows = []
    for run in sorted(Path(args.runs).glob("vjp_cap_s*")):
        seed = int(re.search(r"_s(\d+)$", run.name).group(1))
        rows += read_run(run / "pred", seed, args.data_dir)
        print(f"read {run.name}", file=sys.stderr, flush=True)
    if args.csv:
        with open(args.csv, "w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print("relaxation\tcheckpoint\tseeds\tprecision\trecall")
    ok = True
    for relaxation in ("osqp_smoothed", "lp"):
        spans = ([], [])
        for phase in ("start", "middle", "end"):
            per = defaultdict(lambda: ([], []))
            for r in rows:
                if r["relaxation"] == relaxation and r["phase"] == phase:
                    for k, key in enumerate(("active_precision", "active_recall")):
                        if not math.isnan(r[key]):
                            per[r["seed"]][k].append(r[key])
            means = [100 * np.mean([np.mean(v[k]) for v in per.values()]) for k in (0, 1)]
            for k in (0, 1):
                spans[k].append(means[k])
            print(f"{relaxation}\t{phase}\t{len(per)}\t{means[0]:.2f}\t{means[1]:.2f}")
        shown = [f"{min(s):.1f}--{max(s):.1f}" for s in spans]
        line = f"{relaxation}\trange\t-\t{shown[0]}\t{shown[1]}"
        if relaxation in PAPER:
            printed = [f"{a:.1f}--{b:.1f}" for a, b in PAPER[relaxation]]
            equal = shown == printed
            ok &= equal
            line += f"\tpaper {printed[0]} {printed[1]}\t{'yes' if equal else 'no'}"
        print(line)
    return 0 if ok else 1


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "train":
        return train(sys.argv[2:])
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=("train", "read"))
    ap.add_argument("--runs", required=True, help="folder of the vjp_cap_s<seed> runs of train")
    ap.add_argument("--data-dir", required=True, help="the knapsack data cache the runs read; {seed} is replaced")
    ap.add_argument("--csv", help="also write one row per seed, checkpoint, instance and relaxation")
    return read(ap.parse_args())


if __name__ == "__main__":
    sys.exit(main())
