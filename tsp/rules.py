"""The backward rules of the TSP rows. An explicit rule maps edge costs [B, E] to a point of the degree-2 polytope
{x in [0, 1]^E: every city has degree two}; a loss-dependent rule works on distance matrices and exact tours."""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cvxpy as cp
import numpy as np
import torch
from cvxpylayers.torch import CvxpyLayer
from qpth.qp import QPFunction

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "knapsack"))  # the vsj library

from vsj.layers import VSJLayer  # noqa: E402
from vsj.layers.vsj.params.omega import normalize_constraints  # noqa: E402
from vsj.layers.vsj.params.projector import certificate_D  # noqa: E402
from vsj.programs import LP, QP  # noqa: E402
from vsj.programs.base import goal_sign  # noqa: E402
from vsj.programs.interior import LogBarrierLP, LogEntropyLP  # noqa: E402

from gurobi_tsp import exact_tours  # noqa: E402

STRENGTH = 10.0  # mu of the regularized programs


def degree_rows(k):
    """A, b of the degree constraints over the edges (i, j), i < j."""
    i, j = np.triu_indices(k, 1)
    A = np.zeros((k, len(i)))
    A[i, np.arange(len(i))] = A[j, np.arange(len(i))] = 1.0
    return A, np.full(k, 2.0)


def to_edges(matrix):
    i, j = torch.triu_indices(*matrix.shape[-2:], offset=1)
    return matrix[:, i, j]


def to_matrix(edges, k):
    i, j = torch.triu_indices(k, k, offset=1)
    matrix = edges.new_zeros(len(edges), k, k)
    matrix[:, i, j] = edges
    return matrix + matrix.transpose(1, 2)


class LearnedQ(torch.nn.Module):
    """Q = L L^T + 1e-4 I with a trained lower-triangular L."""

    def __init__(self, n):
        super().__init__()
        draw = torch.rand(n, n, generator=torch.Generator().manual_seed(0))
        self.L = torch.nn.Parameter(torch.tril(draw).double())
        self.register_buffer("eye", torch.eye(n, dtype=torch.float64))

    def forward(self):
        L = torch.tril(self.L)
        return L @ L.T + 1e-4 * self.eye


# ---- established explicit rules ----

class Identity(torch.autograd.Function):
    """The exact tour forward, minus the identity backward."""

    @staticmethod
    def forward(ctx, costs, k):
        return to_edges(torch.as_tensor(exact_tours(to_matrix(costs, k).numpy()), dtype=costs.dtype))

    @staticmethod
    def backward(ctx, grad):
        return -grad, None


class Regularized(torch.nn.Module):
    """SparseMAP, Entropy-KKT and Log-barrier KKT: cvxpylayers on the regularized program."""

    TERMS = {"sparsemap": lambda x: 0.5 * cp.sum_squares(x), "entropy": lambda x: -cp.sum(cp.entr(x)),
             "logbarrier": lambda x: -cp.sum(cp.log(x))}

    def __init__(self, rule, k):
        super().__init__()
        A, b = degree_rows(k)
        x, c = cp.Variable(A.shape[1]), cp.Parameter(A.shape[1])
        objective = cp.Minimize(c @ x + STRENGTH * self.TERMS[rule](x))
        self.layer = CvxpyLayer(cp.Problem(objective, [x >= 0, x <= 1, A @ x == b]), parameters=[c], variables=[x])

    def forward(self, costs, Q=None):
        return self.layer(costs.double())[0].to(costs.dtype)


class OptNet(torch.nn.Module):
    """qpth on 0.5 x^T Q x + c^T x with the learned Q."""

    def __init__(self, k, device="cpu"):
        super().__init__()
        A, b = (torch.as_tensor(m, device=device) for m in degree_rows(k))
        eye = torch.eye(A.shape[1], dtype=torch.float64, device=device)
        self.A, self.b, self.G = A, b, torch.cat([eye, -eye])
        self.h = torch.cat([eye.new_ones(len(eye)), eye.new_zeros(len(eye))])

    def forward(self, costs, Q):
        return QPFunction()(Q.expand(len(costs), *Q.shape), costs.double(), self.G, self.h, self.A, self.b).to(costs.dtype)


# ---- explicit VSJ configurations ----

def with_prior(program, prior):
    """The program with prior -I, -H_Ent^-1, -H_Log^-1 or -Q^-1 at its solution, independent of the metric."""
    base = type(program)

    class WithPrior(base):
        Q_learned = Q_inverse = None

        def prior_jacobian(self, s, z, metric_inverse):
            s = np.asarray(s, dtype=np.float64).ravel()
            if prior == "Q":
                return goal_sign(self.goal) * self.Q_inverse
            diagonal = {"I": np.ones_like(s), "H_Ent": s / STRENGTH, "H_Log": s * s / STRENGTH}[prior]
            return goal_sign(self.goal) * np.diag(diagonal)

        def learned_metric(self, s, z=None):
            return self.Q_learned

    program.__class__ = WithPrior
    return program


def vsj_layer(k, forward, metric, omega, prior=None):
    """One VSJ layer. forward: I (the LP), P (the Euclidean QP), H_Ent, H_Log or Q (the learned QP); omega: 0, "I", or the
    mu of the adaptive weights; prior: None for -M^-1, or the name of another one."""
    A, b = degree_rows(k)
    n = A.shape[1]
    block = dict(A_eq=A, b_eq=b, goal="minimize", bounds=(0, 1))
    if forward == "I":
        program = LP(**block)
    elif forward in ("P", "Q"):
        program = QP(Q=STRENGTH * np.eye(n) if forward == "P" else np.eye(n), backend="osqp", **block)
    else:
        program = {"H_Ent": LogEntropyLP, "H_Log": LogBarrierLP}[forward](mu=STRENGTH, **block)
        program._conic_cache[n] = None  # the library's own interior-point solver
    if prior is not None:
        program = with_prior(program, prior)
    if metric == "I":
        metric = "euclidean"
    elif metric == "Q" and prior not in (None, "Q"):
        metric = program.learned_metric
    else:
        metric = "auto"
    weights = {0: dict(omega_eq=0.0, omega_ub=0.0), "I": dict(omega_eq=1.0, omega_ub=1.0)}.get(
        omega, dict(omega_eq=1.0, omega_ub=None, mu=omega))
    return VSJLayer(program, metric=metric, **weights)


def each(function, count, layers):
    """function(i, layer) for i < count, spread over one thread per layer."""
    if len(layers) == 1 or count == 1:
        return [function(i, layers[0]) for i in range(count)]
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with ThreadPoolExecutor(len(layers)) as pool:
            parts = list(pool.map(lambda w: [function(i, layers[w]) for i in range(w, count, len(layers))], range(len(layers))))
    finally:
        torch.set_num_threads(threads)
    return [parts[i % len(layers)][i // len(layers)] for i in range(count)]


class SolveEach(torch.autograd.Function):
    """The VSJ layer on every sample; the learned Q gets 0.5 (G + G^T) with G = sum_i (dL/dc_i) x_i^T."""

    @staticmethod
    def forward(ctx, costs, Q, layers):
        if Q is not None:
            value = Q.numpy()
            inverse = np.linalg.inv(value)
            for layer in layers:
                layer.solver.Q_learned, layer.solver.Q_inverse = value, inverse
                if isinstance(layer.solver, QP):
                    layer.solver.set_q(value)
        ctx.costs = [c.detach().double().requires_grad_() for c in costs]

        def solve(i, layer):
            with torch.enable_grad():
                return layer(ctx.costs[i])

        ctx.points, ctx.layers, ctx.learned = each(solve, len(costs), layers), layers, Q is not None
        return torch.stack([x.detach() for x in ctx.points]).to(costs.dtype)

    @staticmethod
    def backward(ctx, grad):
        grads = each(lambda i, _: torch.autograd.grad(ctx.points[i], ctx.costs[i], grad[i].double())[0], len(grad), ctx.layers)
        G = sum(torch.outer(g, x.detach()) for g, x in zip(grads, ctx.points)) if ctx.learned else None
        return torch.stack(grads).to(grad.dtype), None if G is None else 0.5 * (G + G.T), None


class VSJ(torch.nn.Module):
    def __init__(self, k, workers=1, **configuration):
        super().__init__()
        self.layers = [vsj_layer(k, **configuration) for _ in range(workers)]

    def forward(self, costs, Q=None):
        return SolveEach.apply(costs, Q, self.layers)


def explicit_rule(k, config, workers, device="cpu"):
    if "vsj" in config:
        return VSJ(k, workers, **config["vsj"])
    if config["native"] == "identity":
        return lambda costs, Q=None: Identity.apply(costs, k)
    return OptNet(k, device) if config["native"] == "optnet" else Regularized(config["native"], k)


# ---- loss-dependent rules ----

class SPOPlus(torch.autograd.Function):
    """The SPO+ loss of each sample; its backward is 2 (y - y(2 c_hat - c))."""

    @staticmethod
    def forward(ctx, predicted, true, tour):
        reflected = 2.0 * predicted - true
        ctx.grad = 2.0 * (tour - torch.as_tensor(exact_tours(reflected.numpy()), dtype=predicted.dtype))
        found = tour - 0.5 * ctx.grad
        return -(reflected * found).sum((1, 2)) + 2.0 * (predicted * tour).sum((1, 2)) - (true * tour).sum((1, 2))

    @staticmethod
    def backward(ctx, grad):
        return grad[:, None, None] * ctx.grad, None, None


class Blackbox(torch.autograd.Function):
    """Differentiation of blackbox solvers: the tour at the costs shifted by lambda times the incoming gradient."""

    @staticmethod
    def forward(ctx, predicted, strength):
        ctx.costs, ctx.strength = predicted.numpy(), strength
        ctx.tours = exact_tours(ctx.costs)
        return torch.as_tensor(ctx.tours, dtype=predicted.dtype)

    @staticmethod
    def backward(ctx, grad):
        shifted = exact_tours(ctx.costs + ctx.strength * grad.numpy())
        return torch.as_tensor((shifted - ctx.tours) / ctx.strength, dtype=grad.dtype), None


class Projection:
    """Pi g at a 0/1 tour, for M = I and adaptive weights of temperature mu."""

    def __init__(self, k, mu):
        self.A, b = degree_rows(k)
        self.mu, self.program = mu, LP(A_eq=self.A, b_eq=b, goal="minimize", bounds=(0.0, 1.0))
        p = self.program
        self.constraints = normalize_constraints(p.A_eq, p.b_eq, p.A_ub, p.b_ub, p.bounds, self.A.shape[1])

    def __call__(self, g, tour):
        k, n = self.A.shape
        certificate = self.program.active_set_certificate(np.zeros(n), tour, tol=1e-6)
        F, d = certificate_D(certificate, self.constraints, self.mu, 1.0, None)
        shrink = np.ones(n)  # of each coordinate, by its active bound: d / (1 + d)
        shrink[np.abs(F[k:]).argmax(1)] = d[k:] / (1.0 + d[k:])
        g = shrink * g
        dual = np.linalg.lstsq(self.A @ (shrink[:, None] * self.A.T), self.A @ g, rcond=None)[0]
        return g - shrink * (self.A.T @ dual)


class Project(torch.autograd.Function):
    """The identity forward; the backward projects the update that reaches the predicted distances."""

    @staticmethod
    def forward(ctx, predicted, projection, decision):
        ctx.projection, ctx.decision = projection, decision
        return predicted.view_as(predicted)

    @staticmethod
    def backward(ctx, grad):
        edges, tours = to_edges(grad).double().numpy(), to_edges(ctx.decision["tours"]).double().numpy()
        projected = np.stack([ctx.projection(g, y) for g, y in zip(edges, tours)])
        return to_matrix(torch.as_tensor(projected, dtype=grad.dtype), grad.shape[-1]), None, None
