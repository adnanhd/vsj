"""The backward rules of the TSP rows. An explicit rule maps edge costs [B, E] to a point of the degree-2 polytope
{x in [0, 1]^E: every city has degree two}; a loss-dependent rule works on distance matrices and exact tours."""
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

def explicit_rule(k, config, workers, device="cpu"):
    if "vsj" in config:
        return vsj_rules.VSJ(degree_rows(k), degree_rows(k), workers, **{"mu": STRENGTH, **config["vsj"]})
    if config["native"] == "identity":
        return lambda costs, Q=None: Identity.apply(costs, k)
    return OptNet(k, device) if config["native"] == "optnet" else Regularized(config["native"], k)


# ---- loss-dependent rules ----

class SPOPlus(torch.autograd.Function):
    """The SPO+ loss of each sample; its backward is 2 (y - y(2 c_hat - c))."""

    @staticmethod
    def forward(ctx, predicted, true, tour, solve=exact_tours):
        reflected = 2.0 * predicted - true
        ctx.grad = 2.0 * (tour - torch.as_tensor(solve(reflected.numpy()), dtype=predicted.dtype))
        found = tour - 0.5 * ctx.grad
        return -(reflected * found).sum((1, 2)) + 2.0 * (predicted * tour).sum((1, 2)) - (true * tour).sum((1, 2))

    @staticmethod
    def backward(ctx, grad):
        return grad[:, None, None] * ctx.grad, None, None, None


class Blackbox(torch.autograd.Function):
    """Differentiation of blackbox solvers: the tour at the costs shifted by lambda times the incoming gradient."""

    @staticmethod
    def forward(ctx, predicted, strength, solve=exact_tours):
        ctx.costs, ctx.strength, ctx.solve = predicted.numpy(), strength, solve
        ctx.tours = solve(ctx.costs)
        return torch.as_tensor(ctx.tours, dtype=predicted.dtype)

    @staticmethod
    def backward(ctx, grad):
        shifted = ctx.solve(ctx.costs + ctx.strength * grad.numpy())
        return torch.as_tensor((shifted - ctx.tours) / ctx.strength, dtype=grad.dtype), None, None


class ProjectMatrix(Project):
    """Project on distance matrices: the update of the upper triangle, projected and written to both triangles."""

    @staticmethod
    def backward(ctx, grad):
        edges, *others = Project.backward(ctx, to_edges(grad))
        return to_matrix(edges, grad.shape[-1]), *others


def learned_solver(k, workers):
    """The learned QP as a solver on distance matrices."""
    forward = LearnedForward(degree_rows(k), workers)
    return forward, lambda costs: to_matrix(torch.as_tensor(forward(to_edges(torch.as_tensor(costs)))), k).numpy()


def learns_q(config):
    """True for the rows that train OptNet's Q with the network."""
    return config.get("native") == "optnet" or config.get("forward") == "Q" or "Q" in config.get("vsj", {}).values()


def projection(k, config):
    """The correction of the update that reaches the edge costs; None leaves the update as it is."""
    if config.get("omega", 0) == 0:
        return None
    return vsj_rules.Projection(degree_rows(k), config["omega"], config.get("metric", 1.0), config.get("mu", STRENGTH),
                                reduced=True)
