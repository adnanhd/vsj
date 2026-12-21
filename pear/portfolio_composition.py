"""Table 10 (App. H.3), frozen-state diagnostics of the time-series portfolio PEAR composition.

Replays 32 evenly spaced validation windows through the best-validation models of the run_portfolio.sh arms pear and
vjp (Adaptive VSJ-PEAR), seeds 0-4, as one batch per checkpoint: PEAR's own OSQP forward (tolerances 1e-6, 50
iterations), its native float32 backward, and the correction A the vjp arm trains with (configs/portfolio/vjp.json:
M = H, mu = 0.1, exact budget). Per state, with g the native update in float64 and the batch factor 1/32 removed:

  ||g||, ||F_P g||, ||F_V g||   F_P: budget and the bounds PEAR keeps (s_i < -y_i+1); F_V: budget and the bounds with a
                                positive dual; budget row 1^T, unit coordinate rows for bounds
  100 r_eq, 100 r_P, 100 r_V    |1^T g| / (sqrt(89) ||g||), and ||g|| on the bounds each row set keeps over ||g||
  ||(A - I) v||                 v = g, g_0, g_eps - g_0, g - g_eps; g_0 is PEAR's exact update (orthonormal basis of
                                ker F_P), g_eps its exact update with PEAR's Schur ridge 1e-8 (whitened SVD)
  100 ||T g - g|| / ||g||       T = adaptive or strict correction on PEAR's or VSJ's rows; the gap row compares the
                                strict and adaptive corrections on VSJ's rows

Windows are averaged within a seed; printed are mean +- sample std over seeds next to the paper's values, then the
counts the paper's text quotes. OSQP stops at 50 iterations, so states replayed on another device are not bit-equal
to the paper's and the last printed digits can differ.

    python portfolio_composition.py                          # runs/portfolio, seeds 0-4, GPU
    python portfolio_composition.py --runs DIR --device cpu
"""
import argparse, json, statistics, sys, tempfile
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.linalg import solve_triangular

HERE = Path(__file__).resolve().parent
ARMS = ("pear", "vjp")
WINDOWS, ASSETS, RISK_AVERSION, RIDGE = 32, 89, 2.0, 1e-8
OSQP_STATUS = {1: "solved", 2: "solved inaccurate", 7: "iteration limit"}
# Table 10: key, label, then (mean, sd, power of ten) on the PEAR and on the Adaptive VSJ-PEAR checkpoints.
PAPER = (
    ("norm", "||g||", ("1.679", "0.250", 0), ("1.156", "0.303", 0)),
    ("res_p", "||F_P g||", ("4.55", "0.68", -5), ("4.69", "0.38", -5)),
    ("res_v", "||F_V g||", ("0.217", "0.151", 0), ("0.0498", "0.0868", 0)),
    ("r_eq", "budget residual 100 r_eq", ("2.85", "0.53", 0), ("2.92", "0.48", 0)),
    ("r_p", "PEAR-bound residual 100 r_P", ("43.90", "4.42", 0), ("45.36", "5.74", 0)),
    ("r_v", "VSJ-bound residual 100 r_V", ("46.99", "3.82", 0), ("46.07", "5.31", 0)),
    ("total", "total ||(A-I) g||", ("0.1528", "0.0708", 0), ("0.0444", "0.0688", 0)),
    ("geometry", "geometry ||(A-I) g_0||", ("0.1528", "0.0708", 0), ("0.0444", "0.0688", 0)),
    ("ridge", "ridge ||(A-I)(g_eps-g_0)||", ("3.80", "0.85", -9), ("4.00", "0.37", -9)),
    ("finite", "finite arithmetic ||(A-I)(g-g_eps)||", ("4.02", "0.71", -5), ("4.11", "0.30", -5)),
    ("p_adaptive", "PEAR rows, adaptive (%)", ("46.80", "3.27", 0), ("48.15", "6.73", 0)),
    ("p_strict", "PEAR rows, strict (%)", ("55.00", "1.71", 0), ("56.88", "8.67", 0)),
    ("v_adaptive", "VSJ rows, adaptive (%)", ("49.04", "2.58", 0), ("48.79", "6.39", 0)),
    ("v_strict", "VSJ rows, strict (%)", ("59.19", "2.47", 0), ("57.92", "7.94", 0)),
    ("gap", "strict-adaptive gap, VSJ rows (%)", ("17.95", "2.89", 0), ("17.71", "4.22", 0)),
)


def kernel(F):
    """Orthonormal basis of ker F, as columns."""
    _, s, vt = np.linalg.svd(F)
    return vt[int((s > s[0] * max(F.shape) * np.finfo(float).eps).sum()):].T


def on_kernel(N, H, w):
    """N (N^T H N)^-1 N^T w: PEAR's exact update for w = e, the strict correction of g for w = H g."""
    return N @ np.linalg.solve(N.T @ H @ N, N.T @ w) if N.shape[1] else np.zeros_like(w)


def ridge_base(F, H, e, ridge):
    """PEAR's update with ridge on every Schur diagonal, through the SVD of the whitened rows F L^-T."""
    L = np.linalg.cholesky(H)
    _, s, vt = np.linalg.svd(solve_triangular(L, F.T, lower=True).T)
    f = np.ones(len(e))
    f[:s.size] = ridge / (s * s + ridge)
    return solve_triangular(L.T, vt.T @ (f * (vt @ solve_triangular(L, e, lower=True))), lower=False)


def dense_correction(F, d, H, v):
    """Independent float64 A v = v - H^-1 F^T (F H^-1 F^T + D)^-1 F v."""
    Hinv = np.linalg.inv(H)
    return v - Hinv @ F.T @ np.linalg.solve(F @ Hinv @ F.T + np.diag(d), F @ v)


def load_checkpoint(runs, name, seed, data_sha, sha256, torch):
    """The trial's best.pt, after its hash, data hash, seed and arm are checked against the run's records."""
    trial = runs / f"{name}_seed{seed}"
    result = json.loads((trial / "result.json").read_text())
    if result["status"] != "completed" or sha256(trial / "best.pt") != result["checkpoint_sha256"]:
        raise SystemExit(f"{trial}: best.pt does not match result.json")
    if result["data_sha256"] != data_sha:
        raise SystemExit(f"{trial}: trained on other data than {runs / 'data'}")
    value = torch.load(trial / "best.pt", map_location="cpu", weights_only=True)
    if value["seed"] != seed or value["arm"] != json.loads((HERE / "configs/portfolio" / f"{name}.json").read_text()):
        raise SystemExit(f"{trial}: seed or arm differs from configs/portfolio/{name}.json")
    return value


def replay(module, checkpoint, X, Y, arm, device, torch):
    """Per-state diagnostics of one checkpoint on one batch of windows."""
    from benchmarks.pear import portfolio_vsj as pv
    from vsj.layers.vsj.params.projector import effect_covector

    model = module.DLinear(seq_len=63, pred_len=21, n_assets=ASSETS)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device).eval()
    with torch.no_grad():
        bx, by = X.to(device), Y.to(device)
        mu_pred, L_pred, _ = module.compute_stats_vectorized(model(bx), bx)
        mu_true = by.mean(dim=1)
    mu_pred.requires_grad_(True)
    out = pv.PortfolioVSJLoss(module.ProjectionLossTorch(ASSETS, RISK_AVERSION), arm)(mu_pred, mu_true, L_pred)
    ctx, n = out.grad_fn, len(X)
    states = ctx.osqp_results
    _, _, cov, mask = ctx.saved_tensors
    with torch.no_grad():
        native = ctx.native_function.backward(ctx, torch.ones_like(out))[0]
    out.backward()

    point = torch.as_tensor(np.stack([s.x for s in states]), dtype=torch.float64, device=device)
    rows, d = pv._batch_rows(states, arm.mu, device)
    minv, prior = pv.build_metric_and_prior(cov, point, RISK_AVERSION, arm.metric, arm.prior)

    def correct(v, F=rows, D=d, M=minv, P=prior):
        return effect_covector(None, F, D, M, P, torch.as_tensor(v, device=device), track="vjp").cpu().numpy()

    g = native.double().cpu().numpy() * n
    trained = mu_pred.grad.double().cpu().numpy() * n
    H = (RISK_AVERSION * cov).double().cpu().numpy()
    e = (mu_pred.detach() - mu_true).double().cpu().numpy()
    mask, ones = mask.cpu().numpy(), np.ones(ASSETS)
    base = np.zeros_like(g)
    ridged = np.zeros_like(g)
    kernels = []
    for i in range(n):
        F_P = np.vstack([ones, np.eye(ASSETS)[mask[i]]])
        kernels.append(kernel(F_P))
        base[i] = on_kernel(kernels[i], H[i], e[i])
        ridged[i] = ridge_base(F_P, H[i], e[i], RIDGE)
    Ag, A0, Ar, Af = (correct(v) for v in (g, base, ridged - base, g - ridged))
    records = []
    for i, state in enumerate(states):
        norm = np.linalg.norm(g[i])
        if norm == 0:
            raise SystemExit("A native update is exactly zero; its relative diagnostics are undefined")
        keep_p, keep_v = mask[i], np.maximum(-state.y[1:], 0.) > 0
        F_V, d_V = pv.build_rows(state.x, state.y, arm.mu)
        bound = np.abs(F_V[1:]).argmax(axis=1)
        pick = np.concatenate([[0], 1 + np.flatnonzero(keep_p[bound])])
        p_adaptive = correct(g[i][None], torch.as_tensor(F_V[pick][None], device=device),
                             torch.as_tensor(d_V[pick][None], device=device), minv[i:i + 1], prior[i:i + 1])[0]
        p_strict = on_kernel(kernels[i], H[i], H[i] @ g[i])
        v_strict = on_kernel(kernel(np.vstack([ones, np.eye(ASSETS)[keep_v]])), H[i], H[i] @ g[i])
        budget = abs(g[i].sum())
        records.append(dict(
            norm=norm, res_p=np.hypot(budget, np.linalg.norm(g[i][keep_p])),
            res_v=np.hypot(budget, np.linalg.norm(g[i][keep_v])), r_eq=100 * budget / (np.sqrt(ASSETS) * norm),
            r_p=100 * np.linalg.norm(g[i][keep_p]) / norm, r_v=100 * np.linalg.norm(g[i][keep_v]) / norm,
            total=np.linalg.norm(Ag[i] - g[i]), geometry=np.linalg.norm(A0[i] - base[i]),
            ridge=np.linalg.norm(Ar[i] - (ridged[i] - base[i])), finite=np.linalg.norm(Af[i] - (g[i] - ridged[i])),
            p_adaptive=100 * np.linalg.norm(p_adaptive - g[i]) / norm,
            p_strict=100 * np.linalg.norm(p_strict - g[i]) / norm,
            v_adaptive=100 * np.linalg.norm(Ag[i] - g[i]) / norm, v_strict=100 * np.linalg.norm(v_strict - g[i]) / norm,
            gap=100 * np.linalg.norm(v_strict - Ag[i]) / norm,
            status=state.status, rows_differ=bool((keep_p != keep_v).any()),
            one_extra_vsj=bool((keep_p <= keep_v).all() and (keep_v & ~keep_p).sum() == 1),
            pear_unpriced=int((keep_p & ~keep_v).sum()), empty_kernel=kernels[i].shape[1] == 0,
            independent=np.linalg.norm(Ag[i] - dense_correction(F_V, d_V, H[i], g[i])) / norm,
            cast=np.linalg.norm(trained[i] - Ag[i]) / norm))
    return records


def cell(values, paper):
    """Mean +- sample std of values, in the paper's digits and power of ten."""
    mean, _, power = paper
    digits, scale = len(mean.partition(".")[2]), 10.0 ** power
    spread = statistics.stdev(values) / scale if len(values) > 1 else float("nan")
    return printed((f"{statistics.mean(values) / scale:.{digits}f}", f"{spread:.{digits}f}", power))


def printed(paper):
    """A (mean, sd, power of ten) cell as the paper prints it."""
    mean, sd, power = paper
    return f"{mean}+-{sd}" if power == 0 else f"({mean}+-{sd})e{power}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=Path, default=HERE / "runs" / "portfolio", help="OUT of run_portfolio.sh")
    ap.add_argument("--seeds", type=int, nargs="*", default=list(range(5)))
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    sys.path.insert(0, str(HERE))
    import torch
    from benchmarks.pear.portfolio_search_worker import trainval_module
    from benchmarks.pear.reproduce import sha256

    arm = SimpleNamespace(**json.loads((HERE / "configs/portfolio/vjp.json").read_text()))
    data = args.runs / "data" / "normalized.csv"
    data_sha = sha256(data)
    states = {name: [] for name in ARMS}
    means = {name: {} for name in ARMS}
    with tempfile.TemporaryDirectory() as logs:
        module = trainval_module(logs)
        try:
            X, Y = module.prepare_data_tensors(module.load_data(str(data)), seq_len=63, pred_len=21,
                                               train_ratio=.7, val_ratio=.1)["val"]
            index = torch.as_tensor(np.rint(np.linspace(0, len(X) - 1, WINDOWS)).astype(int))
            for name in ARMS:
                for seed in args.seeds:
                    checkpoint = load_checkpoint(args.runs, name, seed, data_sha, sha256, torch)
                    records = replay(module, checkpoint, X[index], Y[index], arm, args.device, torch)
                    states[name] += records
                    for key, *_ in PAPER:
                        means[name].setdefault(key, []).append(float(np.mean([r[key] for r in records])))
                    print(f"{name} seed {seed}: checkpoint verified, {len(records)} states", file=sys.stderr)
        finally:
            module.close_logging()

    print(f"{len(index)} of {len(X)} validation windows, seeds {' '.join(map(str, args.seeds))}, device {args.device}")
    print(f"{'quantity':<38}{'PEAR':<20}{'paper':<20}{'Adaptive VSJ-PEAR':<20}paper")
    for key, label, *paper in PAPER:
        line = f"{label:<38}"
        for name, value in zip(ARMS, paper):
            line += f"{cell(means[name][key], value):<20}{printed(value):<20}"
        print(line.rstrip())
    print("text of App. H.3 (paper value in brackets)")
    every = states["pear"] + states["vjp"]
    counts = Counter(OSQP_STATUS.get(r["status"], str(r["status"])) for r in every)
    print("  OSQP status: " + ", ".join(f"{k} {v}" for k, v in counts.most_common())
          + " [iteration limit 318, solved inaccurate 1, solved 1]")
    differ = [sum(r["rows_differ"] for r in states[name]) for name in ARMS]
    print(f"  states whose PEAR and VSJ rows differ: {sum(differ)} (pear {differ[0]}, vjp {differ[1]}), "
          f"one extra VSJ bound in {sum(r['rows_differ'] and r['one_extra_vsj'] for r in every)} [16 (12, 4), all]")
    print(f"  PEAR bounds without a positive dual: {sum(r['pear_unpriced'] for r in every)}")
    empty = [r for r in every if r["empty_kernel"]]
    if empty:
        print(f"  states with ker F_P = 0: {len(empty)} [179], mean ||g|| there "
              f"{np.mean([r['norm'] for r in empty]):.3g} [5.31e-05], mean VSJ-rows adaptive correction there "
              f"{np.mean([r['v_adaptive'] for r in empty]):.1f}% [84.9%]")
    print(f"  max ||A g - independent A g|| / ||g||: {max(r['independent'] for r in every):.2g} [1e-14]")
    print(f"  max ||float32 cast of A g - A g|| / ||g||, as training applies it: "
          f"{max(r['cast'] for r in every):.3g} [4.45e-08]")


if __name__ == "__main__":
    main()
