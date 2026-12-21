"""Table 22, TSP row: agreement of the edges at their upper bound in a subtour-strengthened LP with the edges of the
exact tour, at the predictions of Blackbox + VSJ (row 27 of tsp_rows.json) after epochs 1, 50 and 100.

For the first 100 training instances of each run: the predicted distances of the saved model (train.py --keep-epochs),
the exact tour (gurobi_tsp.py) and the LP with the degree-2 rows, 0 <= y <= 1 and violated subtour-elimination rows
added until none remains (a disconnected support gives one row per component, a connected one the exact minimum cuts
from city 0). Precision is the share of edges at y = 1 that are in the tour, recall the share of tour edges at y = 1;
both are averaged over the instances of a run, then over runs; the table prints their range over the three epochs.

    python relax_agreement.py --runs runs/relax --data DIR [--workers 10]
"""
import argparse, os, sys
from multiprocessing import Pool

import numpy as np
import torch
from scipy.optimize import linprog
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, maximum_flow

from gurobi_tsp import exact_tour
from train import ConvNet, load_flags, predicted_distances

TOL = 1e-6
FLOW_SCALE = 10 ** 6  # integer capacities of the max-flow separation
PAPER = ((95.5, 96.1), (85.8, 87.9))  # precision and recall ranges (%) printed in Table 22


def symmetric(y, k):
    w = np.zeros((k, k))
    w[np.triu_indices(k, 1)] = np.maximum(y, 0.0)
    return w + w.T


def violated(y, k):
    """Vertex sets S, 2 <= |S| <= k - 2, whose subtour row sum_{e in E(S)} y_e <= |S| - 1 the point y violates."""
    w = symmetric(y, k)
    count, label = connected_components(csr_matrix(w > TOL), directed=False)
    if count > 1:
        sets = [tuple(np.flatnonzero(label == c)) for c in range(count)]
    else:
        cap = np.rint(w * FLOW_SCALE).astype(np.int64)
        graph, sets = csr_matrix(cap), []
        for v in range(1, k):
            flow = maximum_flow(graph, 0, v)
            if flow.flow_value >= int((2.0 - 1e-4) * FLOW_SCALE):
                continue
            residual, seen, stack = cap - flow.flow.toarray(), {0}, [0]
            while stack:
                for t in np.flatnonzero(residual[stack.pop()] > 0):
                    if int(t) not in seen:
                        seen.add(int(t))
                        stack.append(int(t))
            sets.append(tuple(sorted(seen)))
    return [S for S in dict.fromkeys(sets) if 2 <= len(S) <= max(2, k - 2)]


def subtour_lp(c, k, rounds=1000):
    """The LP optimum with every violated subtour row added, round by round."""
    rows, cols = np.triu_indices(k, 1)
    degree = np.zeros((k, len(rows)))
    degree[rows, np.arange(len(rows))] = degree[cols, np.arange(len(rows))] = 1
    cuts, seen, y = [], set(), None
    for _ in range(rounds):
        A_ub = b_ub = None
        if cuts:
            A_ub = np.stack([np.isin(rows, S) & np.isin(cols, S) for S in cuts]).astype(float)
            b_ub = np.array([len(S) - 1.0 for S in cuts])
        res = linprog(c, A_eq=degree, b_eq=2 * np.ones(k), A_ub=A_ub, b_ub=b_ub, bounds=(0, 1), method="highs")
        if not res.success:
            raise RuntimeError(f"subtour LP failed: {res.message}")
        y = res.x
        new = [S for S in violated(y, k) if frozenset(S) not in seen]
        if not new:
            return y
        seen.update(frozenset(S) for S in new)
        cuts += new
    raise RuntimeError("subtour separation did not converge")


def one_run(task):
    path, data, n = task
    torch.set_num_threads(1)
    flags = load_flags(data)
    indices = np.load(os.path.join(data, "train_indices.npy"))[:n]
    model = ConvNet()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    model.eval()
    with torch.no_grad():
        distances = predicted_distances(model, torch.from_numpy(flags[indices]))[0].double().numpy()
    k = distances.shape[1]
    rows, cols = np.triu_indices(k, 1)
    precision, recall = [], []
    for w in distances:
        tour = exact_tour(w)[rows, cols] > 0.5
        at_one = subtour_lp(w[rows, cols], k) > 1 - TOL
        precision.append(tour[at_one].mean() if at_one.any() else np.nan)
        recall.append(at_one[tour].mean())
    return path, np.nanmean(precision), np.mean(recall)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", required=True, help="folder of train.py runs of row 27 made with --keep-epochs 1 50 100")
    ap.add_argument("--data", required=True, help="folder 40_countries_from_100 of the Globe TSP data")
    ap.add_argument("--epochs", type=int, nargs="*", default=[1, 50, 100])
    ap.add_argument("--instances", type=int, default=100)
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args()
    runs = sorted(d for d in os.listdir(args.runs) if os.path.isdir(os.path.join(args.runs, d)))
    tasks = [(os.path.join(args.runs, d, f"epoch{e:03d}.pt"), args.data, args.instances) for e in args.epochs for d in runs]
    with Pool(args.workers) as pool:
        found = {path: (p, r) for path, p, r in pool.imap_unordered(one_run, tasks)}
    print("epoch\truns\tprecision\trecall")
    spans = ([], [])
    for e in args.epochs:
        values = [found[path] for path, *_ in tasks if path.endswith(f"epoch{e:03d}.pt")]
        means = [100 * np.mean([v[i] for v in values]) for i in (0, 1)]
        spans[0].append(means[0])
        spans[1].append(means[1])
        print(f"{e}\t{len(values)}\t{means[0]:.2f}\t{means[1]:.2f}")
    shown = [f"{min(s):.1f}--{max(s):.1f}" for s in spans]
    printed = [f"{a:.1f}--{b:.1f}" for a, b in PAPER]
    print(f"range\t-\t{shown[0]}\t{shown[1]}\tpaper {printed[0]} {printed[1]}\t{'yes' if shown == printed else 'no'}")
    return 0 if shown == printed else 1


if __name__ == "__main__":
    sys.exit(main())
