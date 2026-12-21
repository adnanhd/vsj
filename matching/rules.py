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

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "knapsack"))  # the vsj library

from vsj.layers import VSJLayer  # noqa: E402
from vsj.layers.vsj.params.omega import normalize_constraints  # noqa: E402
from vsj.layers.vsj.params.projector import certificate_D, projected_update  # noqa: E402
from vsj.programs import LP, QP  # noqa: E402
from vsj.programs.interior import LogBarrierLP, LogEntropyLP  # noqa: E402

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
    return config.get("native") == "optnet" or config.get("vsj", {}).get("forward") == "Q"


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

    def __init__(self, k):
        super().__init__()
        try:
            from lpsmap import TorchFactorGraph, Xor
        except ImportError as error:
            raise ImportError("the SparseMAP native needs lp-sparsemap, built as README.md describes") from error
        self.graph, self.xor = TorchFactorGraph, Xor
        self.rows = [np.nonzero(row)[0] for row in degree_rows(k)[0]]

    def solve(self, c):
        graph = self.graph()
        u = graph.variable_from(-c / STRENGTH)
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
    """Entropy-KKT and Log-barrier KKT: cvxpylayers on min c.x - mu sum entr(x) or c.x - mu sum log(x) over the
    polytope; the entropy program is solved to 1e-9 with the dense derivative."""

    TERMS = {"entropy": lambda x: cp.sum(cp.entr(x)), "logbarrier": lambda x: cp.sum(cp.log(x))}
    SOLVER = {"entropy": dict(eps_abs=1e-9, eps_rel=1e-9, max_iters=200000, mode="dense"), "logbarrier": {}}

    def __init__(self, rule, k):
        super().__init__()
        A, b = independent_rows(k)
        x, c = cp.Variable(A.shape[1]), cp.Parameter(A.shape[1])
        objective = cp.Minimize(c @ x + -STRENGTH * self.TERMS[rule](x))
        self.layer = CvxpyLayer(cp.Problem(objective, [x >= 0, x <= 1, A @ x == b]), parameters=[c], variables=[x])
        self.solver_args = dict(self.SOLVER[rule])

    def forward(self, costs, Q=None):
        return self.layer(costs.double(), solver_args=self.solver_args)[0].to(costs.dtype)


# ---- matched VSJ configurations ----

def vsj_program(k, forward):
    """The forward program: I the LP, P the Euclidean QP of SparseMAP, Q the QP of the learned Q, H_Ent and H_Log the
    entropy and log-barrier programs, all but the LP on the independent degree rows."""
    if forward == "I":
        A, b = degree_rows(k)
        return LP(A_eq=A, b_eq=b, goal="minimize", bounds=(0, 1))
    A, b = independent_rows(k)
    block = dict(A_eq=A, b_eq=b, goal="minimize", bounds=(0, 1))
    if forward in ("P", "Q"):
        return QP(Q=(STRENGTH if forward == "P" else 1.0) * np.eye(A.shape[1]), backend="osqp", **block)
    program = {"H_Ent": LogEntropyLP, "H_Log": LogBarrierLP}[forward](mu=STRENGTH, **block)
    program._conic_cache[A.shape[1]] = None  # cvxpy rebuilds the problem for every solve instead of compiling it once
    return program


class SolveEach(torch.autograd.Function):
    """The VSJ layer on every sample; the learned Q gets 0.5 (G + G^T) with G = sum_i (dL/dc_i) s_i^T."""

    @staticmethod
    def forward(ctx, costs, Q, layer):
        if Q is not None:
            layer.solver.set_q(Q.detach().numpy())
        ctx.costs = [c.detach().double().requires_grad_() for c in costs]
        with torch.enable_grad():
            ctx.points = [layer(c) for c in ctx.costs]
        ctx.learned = Q is not None
        return torch.stack([s.detach() for s in ctx.points]).to(costs.dtype)

    @staticmethod
    def backward(ctx, grad):
        grads = [torch.autograd.grad(s, c, g.double())[0] for s, c, g in zip(ctx.points, ctx.costs, grad)]
        G = sum(torch.outer(g, s.detach()) for g, s in zip(grads, ctx.points)) if ctx.learned else None
        return torch.stack(grads).to(grad.dtype), None if G is None else 0.5 * (G + G.T), None


class VSJ(torch.nn.Module):
    """One VSJ layer. forward: the program of vsj_program; metric: I, or the forward's own Hessian; omega: 0 or I."""

    def __init__(self, k, forward, metric, omega):
        super().__init__()
        program = vsj_program(k, forward)
        metric = "euclidean" if metric == "I" else program.metric if forward == "Q" else "auto"
        weight = 0.0 if omega == 0 else 1.0
        self.layer = VSJLayer(program, metric=metric, mu=0.1, omega_eq=weight, omega_ub=weight)

    def forward(self, costs, Q=None):
        return SolveEach.apply(costs, Q, self.layer)


def explicit_rule(k, config):
    """rule(costs [B, E], Q) -> points [B, E] of one native or VSJ row."""
    if "vsj" in config:
        return VSJ(k, **config["vsj"])
    native = config["native"]
    if native == "identity":
        return lambda costs, Q=None: Identity.apply(costs, k)
    return {"sparsemap": SparseMAP, "optnet": OptNet}.get(native, lambda k: Regularized(native, k))(k)


# ---- loss-dependent rules ----

class Blackbox(torch.autograd.Function):
    """Differentiation of blackbox solvers, after blackbox-backprop (MIT, LICENSE.blackbox-backprop): the matching at
    the costs shifted by lambda times the incoming gradient. The shifted costs are not clipped at zero; a perfect
    matching is defined for costs of any sign."""

    @staticmethod
    def forward(ctx, costs, strength, k):
        ctx.costs, ctx.strength, ctx.k = costs.detach().numpy(), strength, k
        ctx.matchings = perfect_matchings(ctx.costs, k)
        return torch.from_numpy(ctx.matchings)

    @staticmethod
    def backward(ctx, grad):
        shifted = perfect_matchings(ctx.costs + ctx.strength * grad.numpy(), ctx.k)
        return torch.from_numpy(-(ctx.matchings - shifted) / ctx.strength), None, None


class SPOPlus(torch.autograd.Function):
    """The SPO+ loss of each sample; its backward is 2 (y - y(2 c_hat - c))."""

    @staticmethod
    def forward(ctx, predicted, true, matching, k):
        reflected = (2.0 * predicted - true).detach()
        found = torch.as_tensor(perfect_matchings(reflected.numpy(), k), dtype=predicted.dtype)
        ctx.save_for_backward(matching, found)
        return -(reflected * found).sum(1) + 2.0 * (predicted * matching).sum(1) - (true * matching).sum(1)

    @staticmethod
    def backward(ctx, grad):
        matching, found = ctx.saved_tensors
        return grad[:, None] * (2.0 * (matching - found)), None, None, None


class Projection:
    """Pi g at 0/1 matchings y for the metric M = scale I, adaptive weights of temperature mu and strict degree
    equalities; the degree rows are rank deficient by one, and the library's Schur solve takes the pseudoinverse."""

    def __init__(self, k, mu, scale=1.0):
        A, b = degree_rows(k)
        self.n, self.mu, self.scale = A.shape[1], mu, scale
        self.program = LP(A_eq=A, b_eq=b, goal="minimize", bounds=(0.0, 1.0))
        p = self.program
        self.constraints = normalize_constraints(p.A_eq, p.b_eq, p.A_ub, p.b_ub, p.bounds, self.n)

    def rows(self, y):
        """The active rows F and their weights d at one matching."""
        certificate = self.program.active_set_certificate(np.zeros(self.n), y, tol=1e-6)
        return certificate_D(certificate, self.constraints, self.mu, 1.0, None)

    def __call__(self, g, y):
        pieces = [self.rows(s) for s in y.double().numpy()]
        w = g.double()
        if len({F.shape[0] for F, _ in pieces}) == 1:
            F = torch.as_tensor(np.stack([F for F, _ in pieces]), dtype=torch.float64)
            d = torch.as_tensor(np.stack([d for _, d in pieces]), dtype=torch.float64)
            return projected_update(None, F, d, torch.full_like(w, 1.0 / self.scale), w)
        return torch.stack([projected_update(None, torch.as_tensor(F, dtype=torch.float64)[None],
                                             torch.as_tensor(d, dtype=torch.float64)[None],
                                             torch.full_like(w[i:i + 1], 1.0 / self.scale), w[i:i + 1])[0]
                            for i, (F, d) in enumerate(pieces)])


class Project(torch.autograd.Function):
    """The identity forward; the backward projects the update that reaches the edge costs, at the decision."""

    @staticmethod
    def forward(ctx, costs, projection, decision):
        ctx.projection, ctx.decision = projection, decision
        return costs.view_as(costs)

    @staticmethod
    def backward(ctx, grad):
        return ctx.projection(grad, ctx.decision["matchings"]).to(grad.dtype), None, None
