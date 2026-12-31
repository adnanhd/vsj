"""Tables 12 and 13: the full Jacobian of each native backward rule against the matching VSJ configuration.

Every native Jacobian is assembled with one backward call per output coordinate, at the state the native solver
returns. usage: python check_operators.py [--table 12|13]"""
import argparse
import os
import sys
import warnings
from pathlib import Path

os.environ.setdefault("MKL_CBWR", "COMPATIBLE")  # before torch: the same code path of MKL on every x86 CPU

import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # the vsj library

import cvxpy as cp  # noqa: E402
import entmax  # noqa: E402
from cvxpylayers.torch import CvxpyLayer  # noqa: E402
from intopt.intopt import intopt_nonbacthed  # noqa: E402  (PredOpt's IntOpt)
from intopt.solveLP import solveLP  # noqa: E402
from qpth.qp import QPFunction  # noqa: E402
from vsj.layers import VSJLayer  # noqa: E402
from vsj.layers.vsj.params.projector import set_schur_method  # noqa: E402
from vsj.programs.base import Program  # noqa: E402
from vsj.programs.interior import QP, LogBarrierLP, LogEntropyLP  # noqa: E402
from vsj.programs.lp import LP  # noqa: E402

set_schur_method("inverse")  # as in the runs of the paper

N = 6
BOX = (0.0, 1.0)
THRESHOLD = 0.5  # IntOpt's stopping threshold
F64 = torch.float64
SIMPLEX_COST = np.array([-0.55, 0.35, -1.05, 0.72, 0.14, -0.91])
ARC_COST = np.array([1.330269, 1.405177, 1.574738, 1.5064, 1.564213, 1.569687, 1.874117, 1.08643])
QP_COST_INTERIOR = np.array([0.108934, 0.208575, -0.041391, -0.162703, 0.06953, 0.049509])  # every bound slack
QP_COST_BINDING = np.array([-2.0, 3.0, 0.1, 0.2, 2.5, -0.3])  # one lower bound active

# approach: (e_spec, e_rel, e_max) as printed in the paper
PAPER = {
    12: {"Identity": (0, 0, 0), "SparseMAP": (8.36e-16, 2.36e-16, 4.44e-16), "OptNet": (5.13e-9, 3.11e-8, 4.13e-9),
         "Entropy-KKT": (1.11e-14, 6.68e-11, 1.11e-14), "Log-barrier KKT": (1.32e-8, 1.02e-8, 9.38e-9)},
    13: {"Identity": (0, 0, 0), "SparseMAP": (8.36e-16, 2.36e-16, 4.44e-16), "OptNet": (6.51e-8, 6.85e-8, 3.83e-8),
         "Entropy-KKT": (4.22e-15, 7.32e-8, 4.22e-15), "Log-barrier KKT": (3.94e-8, 3.70e-8, 3.16e-8)},
}


def jacobian(out, inp):
    """d out / d inp, one backward call per output coordinate."""
    flat = out.reshape(-1)
    rows = [torch.autograd.grad(flat, inp, e, retain_graph=True)[0].reshape(-1) for e in torch.eye(len(flat), dtype=flat.dtype)]
    return torch.stack(rows).numpy()


def leaf(x):
    return torch.tensor(x, dtype=F64, requires_grad=True)


def errors(ours, native):
    """Spectral, relative (nan at a zero native Jacobian) and entrywise error."""
    gap, size = np.linalg.norm(ours - native, 2), np.linalg.norm(native, 2)
    return gap, gap / size if size > 0 else np.nan, np.abs(ours - native).max()


def vsj(method, program, cost, **settings):
    return VSJLayer.subsume(method, program, **settings).jacobian(cost).numpy()


# ---- Identity: straight-through estimation on a shortest-path LP over eight arcs ----

ARCS = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 2), (1, 6), (6, 3)]  # source 0, sink 4


class StraightThrough(torch.autograd.Function):
    @staticmethod
    def forward(ctx, cost, program):
        return torch.as_tensor(np.asarray(program(cost.detach().numpy())), dtype=cost.dtype)

    @staticmethod
    def backward(ctx, grad):
        return -grad, None  # a minimization: the decision moves against the cost


def identity(cost):
    flow, demand = np.zeros((7, len(ARCS))), np.zeros(7)
    demand[0], demand[4] = 1, -1
    for j, (tail, head) in enumerate(ARCS):
        flow[tail, j], flow[head, j] = 1, -1
    program = LP(A_eq=flow, b_eq=demand, bounds=BOX, goal="minimize", backend="scipy")
    c = leaf(cost)
    return errors(vsj("ste", program, cost), jacobian(StraightThrough.apply(c, program), c))


# ---- SparseMAP: entmax.sparsemax on the simplex ----

class SparsemaxSimplex(Program):
    """The simplex with entmax's own projection as the forward, so only the backward differs."""

    def __init__(self):
        super().__init__(fn=lambda c: entmax.sparsemax(torch.as_tensor(np.asarray(c, float)), dim=-1).numpy(), goal="maximize")
        self.A_eq, self.b_eq, self.A_ub, self.b_ub, self.bounds = np.ones((1, N)), np.ones(1), None, None, (0.0, None)
        self.self_certificate = self.active_set_certificate


def sparsemap(score, support=None):
    z = leaf(score)
    plan = entmax.sparsemax(z, dim=-1)
    assert support in (None, int((plan > 0).sum())), "the score does not have the intended support"
    return errors(vsj("sparsemax", SparsemaxSimplex(), score), jacobian(plan, z))


def ladder_score(size):
    return -(2.0 / (size * (size + 0.5))) * np.arange(N)


def random_score(seed):
    rng = np.random.default_rng(seed)
    return rng.standard_normal(N) * rng.uniform(0.2, 3.0)


def support_score(size, replicate):
    rng = np.random.default_rng([20260821, size, replicate])
    support = rng.choice(N, size=size, replace=False)
    weights = rng.uniform(0.5, 1.5, size=size)
    threshold = rng.uniform(-0.75, 0.75)
    score = np.full(N, threshold - rng.uniform(0.25, 1.0))
    score[support] = threshold + weights / weights.sum()
    return score


# ---- OptNet: qpth and cvxpylayers on a QP over the simplex in the unit box ----

def qpth_jacobian(Q, cost):
    c, t = leaf(cost), lambda x: torch.tensor(x, dtype=F64)
    G, h = np.vstack([-np.eye(N), np.eye(N)]), np.concatenate([np.zeros(N), np.ones(N)])
    return jacobian(QPFunction(verbose=-1, eps=1e-14, maxIter=100)(t(Q), c, t(G), t(h), t(np.ones((1, N))), t(np.ones(1))), c)


def cvxpylayers_jacobian(Q, cost):
    q, x, c = cp.Parameter(N), cp.Variable(N), leaf(cost)
    problem = cp.Problem(cp.Minimize(q @ x + 0.5 * cp.quad_form(x, cp.psd_wrap(Q))), [cp.sum(x) == 1, x >= 0, x <= 1])
    (out,) = CvxpyLayer(problem, [q], [x])(c, solver_args={"eps": 1e-12, "max_iters": 100_000, "mode": "dense"})
    return jacobian(out, c)


def optnet(Q, cost, native):
    program = QP(Q=Q, A_eq=np.ones((1, N)), b_eq=np.ones(1), bounds=BOX, goal="minimize")
    return errors(vsj("optnet", program, cost), native(Q, cost))


def fixed_curvature():
    root = np.random.default_rng(11).standard_normal((N, N))
    return root @ root.T + N * np.eye(N)


def qp_state(active, condition):
    """A curvature of the given condition number and a cost whose solution has `active` coordinates at zero."""
    rng = np.random.default_rng([20260822, active, int(condition)])
    basis, _ = np.linalg.qr(rng.standard_normal((N, N)))
    Q = basis @ np.diag(np.geomspace(1.0, condition, N)) @ basis.T
    pinned = rng.choice(N, size=active, replace=False)
    free = np.setdiff1d(np.arange(N), pinned)
    solution, multipliers = np.zeros(N), np.zeros(N)
    weights = rng.uniform(0.5, 1.5, size=free.size)
    solution[free] = weights / weights.sum()
    multipliers[pinned] = rng.uniform(0.5, 1.5, size=active)
    return Q, -Q @ solution + multipliers


# ---- Entropy-KKT: torch.softmax ----

def entropy(cost, temperature):
    program = LogEntropyLP(A_eq=np.ones((1, N)), b_eq=np.ones(1), mu=temperature, goal="minimize")
    c = leaf(cost)
    return errors(vsj("fyent", program, cost), jacobian(torch.softmax(-c / temperature, dim=-1), c))


# ---- Log-barrier KKT: IntOpt's backward at its own central-path point ----

def intopt(cost):
    A, b, c = np.ones((1, N)), np.ones(1), leaf(cost)
    x, _, z, tau, _, _ = solveLP(cost.copy(), A, b, THRESHOLD)
    layer = intopt_nonbacthed(A_trch=torch.tensor(A), b_trch=torch.tensor(b), thr=THRESHOLD, damping=0.0, diffKKT=True, dopresolve=False)
    program = LogBarrierLP(A_eq=A, b_eq=b, goal="minimize")
    return errors(vsj("intopt", program, cost, metric=np.diag((z / tau) / (x / tau))), jacobian(layer(c), c))


def path_cost(scale, replicate):
    cost = scale * np.random.default_rng([20260823, int(100 * scale), replicate]).standard_normal(N)
    return cost - cost.mean()


def table12():
    Q = fixed_curvature()
    return {
        "Identity": [identity(ARC_COST)],
        "SparseMAP": [sparsemap(ladder_score(k), k) for k in range(1, N + 1)] + [sparsemap(random_score(s)) for s in range(4)],
        "OptNet": [optnet(Q, c, f) for c in (QP_COST_INTERIOR, QP_COST_BINDING) for f in (qpth_jacobian, cvxpylayers_jacobian)],
        "Entropy-KKT": [entropy(SIMPLEX_COST, mu) for mu in (1.0, 0.5, 0.2, 0.1, 1e-2)],
        "Log-barrier KKT": [intopt(SIMPLEX_COST)],
    }


def table13():
    costs = [ARC_COST, *np.random.default_rng(20260820).uniform(0.5, 2.5, size=(2, len(ARCS)))]
    direction = np.array([-1.4, -0.7, -0.2, 0.2, 0.8, 1.3])
    return {
        "Identity": [identity(c) for c in costs],
        "SparseMAP": [sparsemap(support_score(k, r), k) for k in range(1, N + 1) for r in range(2)],
        "OptNet": [optnet(*qp_state(a, k), qpth_jacobian) for a in (0, 1, 2) for k in (3.0, 10.0, 30.0)],
        "Entropy-KKT": [entropy(s * direction, mu) for mu in (1.0, 0.2, 0.05) for s in (0.2, 0.7, 1.5)],
        "Log-barrier KKT": [intopt(path_cost(s, r)) for s in (0.25, 1.0, 2.0) for r in range(2)],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table", type=int, choices=(12, 13))
    only = parser.parse_args().table
    warnings.filterwarnings("ignore")
    for number, table in ((12, table12), (13, table13)):
        if only in (None, number):
            print(f"Table {number}: maximum over the states, reproduced (paper)")
            for name, rows in table().items():
                cells = zip(np.nanmax(np.array(rows), axis=0), PAPER[number][name])
                print(f"  {name:<16}{len(rows):>3} states  " + "  ".join(f"{e} {v:.2e} ({p:.2e})" for e, (v, p) in zip(("spec", "rel", "max"), cells)))


if __name__ == "__main__":
    main()
