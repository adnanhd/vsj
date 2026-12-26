"""The backward rules of the matching rows. The decision is the 0/1 edge vector of a perfect matching on the k x k grid
graph; the polytope is {s in [0, 1]^E: every vertex has degree one}. An explicit rule maps edge costs [B, E] to a point
of the polytope; a loss-dependent rule returns the exact matching and replaces or corrects its update."""
import sys
from pathlib import Path

import cvxpy as cp
import numpy as np
import torch
from cvxpylayers.torch import CvxpyLayer
from qpth.qp import QPFunction

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # vsj_rules

import vsj_rules  # noqa: E402
from vsj_rules import LearnedForward, Project  # noqa: E402

from grid_matching import degree_rows, perfect_matchings  # noqa: E402

STRENGTH = 1.0  # mu of the regularized programs: tau of SparseMAP, epsilon of the entropy, mu of the log barrier


def independent_rows(k):
    """A, b of the degree rows without the last one; the rows of the two colour classes have equal sums, so the first
    k * k - 1 rows are independent."""
    A, b = degree_rows(k)
    return A[:-1], b[:-1]


class LearnedQ(torch.nn.Module):
    """OptNet's Q = L L^T + 1e-4 I with a trained lower-triangular L, drawn from tril(rand) with seed 0."""

    def __init__(self, n):
        super().__init__()
        draw = torch.rand(n, n, generator=torch.Generator().manual_seed(0))
        self.L = torch.nn.Parameter(torch.tril(draw).double())
        self.register_buffer("mask", torch.tril(torch.ones(n, n, dtype=torch.float64)))
        self.register_buffer("eye", torch.eye(n, dtype=torch.float64))

    def forward(self):
        L = self.mask * self.L
        return L @ L.T + 1e-4 * self.eye


def learns_q(config):
    """True for the rows that train OptNet's Q with the network."""
    return config.get("native") == "optnet" or config.get("forward") == "Q" or "Q" in config.get("vsj", {}).values()


# ---- established explicit rules ----

class Identity(torch.autograd.Function):
    """The exact matching forward, minus the identity backward."""

    @staticmethod
    def forward(ctx, costs, k):
        return torch.from_numpy(perfect_matchings(costs.detach().numpy(), k)).to(costs.dtype)

    @staticmethod
    def backward(ctx, grad):
        return -grad, None


class SparseMAP(torch.nn.Module):
    """LP-SparseMAP: min c.x + (tau / 2) ||x||^2 over the polytope, one XOR factor per degree row, solved and
    differentiated by lpsmap (see README for its build)."""

    def __init__(self, k, mu=STRENGTH):
        super().__init__()
        try:
            from lpsmap import TorchFactorGraph, Xor
        except ImportError as error:
            raise ImportError("the SparseMAP native needs lp-sparsemap, built as README.md describes") from error
        self.graph, self.xor, self.mu = TorchFactorGraph, Xor, mu
        self.rows = [np.nonzero(row)[0] for row in degree_rows(k)[0]]

    def solve(self, c):
        graph = self.graph()
        u = graph.variable_from(-c / self.mu)
        for row in self.rows:
            graph.add(self.xor(u[row]))
        graph.solve(max_iter=50000, max_inner_iter=100, tol=1e-10)
        return u.value

    def forward(self, costs, Q=None):
        return torch.stack([self.solve(c) for c in costs.double()]).to(costs.dtype)


class OptNet(torch.nn.Module):
    """qpth on 0.5 x^T Q x + c^T x over the polytope with the learned Q."""

    def __init__(self, k):
        super().__init__()
        A, b = independent_rows(k)
        eye = np.eye(A.shape[1])
        self.A, self.b = torch.from_numpy(A), torch.from_numpy(b)
        self.G = torch.from_numpy(np.concatenate([eye, -eye]))
        self.h = torch.from_numpy(np.concatenate([np.ones(len(eye)), np.zeros(len(eye))]))
        self.solve = QPFunction()

    def forward(self, costs, Q):
        Q = Q.double().unsqueeze(0).expand(len(costs), *Q.shape)
        return self.solve(Q, costs.double(), self.G, self.h, self.A, self.b).to(costs.dtype)


class Regularized(torch.nn.Module):
    """Entropy-KKT, Log-barrier KKT and the quadratic program of SparseMAP: cvxpylayers on min c.x - mu sum entr(x),
    c.x - mu sum log(x) or c.x + (mu / 2) ||x||^2 over the polytope; the entropy program is solved to 1e-9 with the
    dense derivative."""

    TERMS = {"entropy": lambda x: cp.sum(cp.entr(x)), "logbarrier": lambda x: cp.sum(cp.log(x)),
             "quadratic": lambda x: -0.5 * cp.sum_squares(x)}
    SOLVER = {"entropy": dict(eps_abs=1e-9, eps_rel=1e-9, max_iters=200000, mode="dense"), "logbarrier": {},
              "quadratic": {}}

    def __init__(self, rule, k, mu=STRENGTH):
        super().__init__()
        A, b = independent_rows(k)
        x, c = cp.Variable(A.shape[1]), cp.Parameter(A.shape[1])
        objective = cp.Minimize(c @ x + -mu * self.TERMS[rule](x))
        self.layer = CvxpyLayer(cp.Problem(objective, [x >= 0, x <= 1, A @ x == b]), parameters=[c], variables=[x])
        self.solver_args = dict(self.SOLVER[rule])

    def forward(self, costs, Q=None):
        return self.layer(costs.double(), solver_args=self.solver_args)[0].to(costs.dtype)


# ---- explicit VSJ configurations ----

def explicit_rule(k, config):
    """rule(costs [B, E], Q) -> points [B, E] of one native or VSJ row; mu is the strength of its regularizer."""
    if "vsj" in config:
        return vsj_rules.VSJ(degree_rows(k), independent_rows(k), **{"mu": STRENGTH, **config["vsj"]})
    native, mu = config["native"], config.get("mu", STRENGTH)
    if native == "identity":
        return lambda costs, Q=None: Identity.apply(costs, k)
    if native == "optnet":
        return OptNet(k)
    return SparseMAP(k, mu) if native == "sparsemap" else Regularized(native, k, mu)


# ---- loss-dependent rules ----

class Blackbox(torch.autograd.Function):
    """Differentiation of blackbox solvers, after blackbox-backprop (MIT, LICENSE.blackbox-backprop): the matching at
    the costs shifted by lambda times the incoming gradient. The shifted costs are not clipped at zero; a perfect
    matching is defined for costs of any sign."""

    @staticmethod
    def forward(ctx, costs, strength, solve):
        ctx.costs, ctx.strength, ctx.solve = costs.detach().numpy(), strength, solve
        ctx.matchings = solve(ctx.costs)
        return torch.from_numpy(ctx.matchings).to(costs.dtype)

    @staticmethod
    def backward(ctx, grad):
        shifted = ctx.solve(ctx.costs + ctx.strength * grad.numpy())
        return torch.from_numpy(-(ctx.matchings - shifted) / ctx.strength).to(grad.dtype), None, None


class SPOPlus(torch.autograd.Function):
    """The SPO+ loss of each sample; its backward is 2 (y - y(2 c_hat - c))."""

    @staticmethod
    def forward(ctx, predicted, true, matching, solve):
        reflected = (2.0 * predicted - true).detach()
        found = torch.as_tensor(solve(reflected.numpy()), dtype=predicted.dtype)
        ctx.save_for_backward(matching, found)
        return -(reflected * found).sum(1) + 2.0 * (predicted * matching).sum(1) - (true * matching).sum(1)

    @staticmethod
    def backward(ctx, grad):
        matching, found = ctx.saved_tensors
        return grad[:, None] * (2.0 * (matching - found)), None, None, None


def projection(k, config):
    """The correction of the update that reaches the edge costs, or None. The degree rows are rank deficient by one, and
    the library's Schur solve takes the pseudoinverse."""
    if config.get("omega", 0) == 0:
        return None
    return vsj_rules.Projection(degree_rows(k), config["omega"], config.get("metric", 1.0), config.get("mu", STRENGTH))
