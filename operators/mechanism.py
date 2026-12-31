"""Table 18(A) and Table 19: the enforcement of each constraint weighting at one fixed simplex state.

The state is argmin c^T s over the 5-simplex with c = (0.3, 0.3, 0.9, 0.5, 0.7); P = -I and M = I, and only the row
weighting changes. Table 18(A) prints ||F J||_F and rho_k = ||f_k^T J||_2 of the equality and of the active bounds
sorted by their multipliers 0.2, 0.4, 0.6; a uniform gamma is the one whose ||F J||_F equals that of adaptive VSJ at
the same mu. Table 19 prints lambda_k, r_k, w_k, gamma_k, d_k and rho_k of each row at mu = 0.1, and two probes of the
weighting rule. Residuals below 1e-12 print as <1e-12. usage: python mechanism.py; exits 1 when a printed value of the
paper differs."""
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # the vsj library

from vsj.layers import VSJLayer  # noqa: E402
from vsj.layers.vsj.params.projector import relaxation_D, set_schur_method  # noqa: E402
from vsj.programs.lp import LP  # noqa: E402

set_schur_method("inverse")  # as in the runs of the paper

COST = np.array([0.3, 0.3, 0.9, 0.5, 0.7])
TINY = 1e-12
PAPER_18 = {  # correction: ||FJ||_F, rho_eq, rho_.2, rho_.4, rho_.6
    "None": (2.828, 2.236, 1.000, 1.000, 1.000),
    "Adapt. (mu=1)": (1.164, 0, 0.749, 0.664, 0.595),
    "Adapt. (mu=.1)": (0.433, 0, 0.342, 0.215, 0.156),
    "Adapt. (mu=.01)": (0.067, 0, 0.057, 0.029, 0.020),
    "Strict": (0, 0, 0, 0, 0),
    "D=diag(r/lambda)": (0, 0, 0, 0, 0),
    "Uniform gamma=0.378": (1.164, 0, 0.672, 0.672, 0.672),
    "Uniform gamma=3.233": (0.433, 0, 0.250, 0.250, 0.250),
    "Uniform gamma=30.00": (0.067, 0, 0.039, 0.039, 0.039),
}
PAPER_19 = {  # row: lambda, r, w, gamma, d, rho (None: printed as omitted or --)
    "Equality": (0.300, 0.000, 1.000, np.inf, 0.000, 6.632e-16),
    "Active bound s4=0": (0.200, 0.000, 0.667, 2.000, 0.500, 0.342),
    "Active bound s5=0": (0.400, 0.000, 0.800, 4.000, 0.250, 0.215),
    "Active bound s3=0": (0.600, 0.000, 0.857, 6.000, 0.167, 0.156),
    "Zero-dual limit": (0.000, 0.000, 0.000, 0.000, np.inf, None),
    "Positive-slack probe": (0.600, 0.300, 0.600, 1.500, 0.667, None),
}


def program():
    return LP(A_eq=np.ones((1, COST.size)), b_eq=np.ones(1), bounds=(0, None), goal="minimize", backend="scipy")


def residuals(layer, order, F):
    """||F J||_F and the row norms of F J for the fixed rows F, the equality first, then the bounds in order."""
    R = F @ layer.jacobian(COST).numpy()
    rho = np.linalg.norm(R, axis=1)
    return np.linalg.norm(R), rho[0], rho[1:][order]


def table18(order, F):
    lp = program()
    layers = {
        "None": VSJLayer(lp, metric="euclidean", omega_eq=0.0, omega_ub=0.0),
        **{f"Adapt. (mu={format(mu, 'g').removeprefix('0')})": VSJLayer(lp, metric="euclidean", mu=mu)
           for mu in (1.0, 0.1, 0.01)},
        "Strict": VSJLayer(lp, metric="euclidean", omega_eq=1.0, omega_ub=1.0),
        "D=diag(r/lambda)": VSJLayer(lp, metric="euclidean", mu=0.0),
    }
    rows = {name: residuals(layer, order, F) for name, layer in layers.items()}
    for mu in ("1", ".1", ".01"):
        target = rows[f"Adapt. (mu={mu})"][0]
        uniform = lambda g: VSJLayer(lp, metric="euclidean", omega_ub=g / (1.0 + g))  # noqa: E731  d = 1/gamma
        gamma = brentq(lambda g: residuals(uniform(g), order, F)[0] - target, 1e-6, 1e6, xtol=1e-14, rtol=1e-14)
        rows[f"Uniform gamma={gamma:.2f}" if gamma >= 10 else f"Uniform gamma={gamma:.3f}"] = residuals(uniform(gamma), order, F)
    return {name: (g, eq, *b) for name, (g, eq, b) in rows.items()}


def table19(order):
    layer = VSJLayer(program(), metric="euclidean", mu=0.1)
    F = layer.active_rows(COST)
    rho = np.linalg.norm(F @ layer.jacobian(COST).numpy(), axis=1)
    d = layer.relaxation(COST)
    lam = np.r_[COST.min(), (COST - COST.min())[COST - COST.min() > 0]]  # the duals of the simplex LP
    rows = {"Equality": (lam[0], 0.0, 1.0, np.inf, d[0], rho[0])}
    names = [f"Active bound s{i + 1}=0" for i in np.flatnonzero(COST - COST.min() > 0)]
    for k in order:
        gamma = 1.0 / d[1 + k]
        rows[names[k]] = (lam[1 + k], 0.0, gamma / (1 + gamma), gamma, d[1 + k], rho[1 + k])
    for name, (y, r) in {"Zero-dual limit": (0.0, 0.0), "Positive-slack probe": (0.6, 0.3)}.items():
        dk = float(relaxation_D(np.array([y]), np.array([r]), 0.1)[0])
        gamma = 0.0 if np.isinf(dk) else 1.0 / dk
        rows[name] = (y, r, gamma / (1 + gamma), gamma, dk, None)
    return rows


def shown(x, digits=3):
    if x is None:
        return "-"
    if np.isinf(x):
        return "inf"
    return "<1e-12" if abs(x) < TINY else f"{x:.{digits}f}"


def equal(got, printed):
    if printed is None or got is None:
        return got is None and printed is None
    if np.isinf(printed) or np.isinf(got):
        return np.isinf(printed) and np.isinf(got)
    if printed == 0:
        return abs(got) < TINY or shown(got) == "0.000"
    if abs(printed) < 1e-3:  # a printed rounding residual: the same order of magnitude
        return abs(got) < 1e-12
    return shown(got) == shown(printed)


def main():
    F = VSJLayer(program(), metric="euclidean", mu=0.1).active_rows(COST)
    lam = (COST - COST.min())[COST - COST.min() > 0]
    assert F.shape == (4, 5) and np.allclose(sorted(lam), (0.2, 0.4, 0.6)), "unexpected active set"
    order = np.argsort(lam)
    bad = 0
    print("table\trow\tvalues\tequal")
    for table, rows, paper in (("18A", table18(order, F), PAPER_18), ("19", table19(order), PAPER_19)):
        for name, values in rows.items():
            printed = paper.get(name)
            ok = printed is not None and all(equal(g, p) for g, p in zip(values, printed))
            bad += not ok
            print(f"{table}\t{name}\t{' '.join(shown(v) for v in values)}\t{'yes' if ok else 'no'}")
    print(f"{bad} rows differ from the paper", file=sys.stderr)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
