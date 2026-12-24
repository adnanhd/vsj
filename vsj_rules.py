"""The VSJ backward of the tsp/ and matching/ rows, on a polytope {x in [0, 1]^n: A x = b}: the explicit layer with its
prior, metric and constraint weights chosen apart from each other, and the projection of a loss-dependent update."""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent / "knapsack"))  # the vsj library

from vsj.layers import VSJLayer  # noqa: E402
from vsj.layers.vsj.params.omega import normalize_constraints  # noqa: E402
from vsj.layers.vsj.params.projector import certificate_D, projected_update  # noqa: E402
from vsj.programs import LP, QP  # noqa: E402
from vsj.programs.base import goal_sign  # noqa: E402
from vsj.programs.interior import LogBarrierLP, LogEntropyLP  # noqa: E402

BOX = dict(goal="minimize", bounds=(0, 1))


def inverse_hessian(name, x, mu):
    """The diagonal at x of the inverse Hessian of a regularizer: I, P (mu I), H_Ent (mu / x) or H_Log (mu / x^2)."""
    ones = torch.ones_like(x) if isinstance(x, torch.Tensor) else np.ones_like(x)
    return {"I": lambda: ones, "P": lambda: ones / mu, "H_Ent": lambda: x / mu, "H_Log": lambda: x * x / mu}[name]()


def weights_of(omega):
    """The weights of the equality and of the active bound rows: 0, "I", or the mu of the adaptive ones."""
    return {0: dict(omega_eq=0.0, omega_ub=0.0), "I": dict(omega_eq=1.0, omega_ub=1.0)}.get(
        omega, dict(omega_eq=1.0, omega_ub=None, mu=omega))


# ---- explicit VSJ configurations ----

def with_choices(program, prior, metric, mu):
    """The program with the prior -I, -P^-1, -H_Ent^-1, -H_Log^-1 or -Q^-1 and any of these metrics at its solution."""
    base = type(program)

    class WithChoices(base):
        Q_learned = Q_inverse = None

        def prior_jacobian(self, s, z, metric_inverse):
            if prior == "Q":
                return goal_sign(self.goal) * self.Q_inverse
            return goal_sign(self.goal) * np.diag(inverse_hessian(prior, np.asarray(s, dtype=np.float64).ravel(), mu))

        def chosen_metric(self, s, z=None):
            if metric == "Q":
                return self.Q_learned
            with np.errstate(divide="ignore"):
                return np.diag(1.0 / inverse_hessian(metric, np.asarray(s, dtype=np.float64).ravel(), mu))

        def chosen_inverse(self, s=None):
            return inverse_hessian(metric, s.reshape(-1), mu)

    program.__class__ = WithChoices
    return program


def vsj_layer(rows, solved_rows, forward, metric, omega, prior=None, mu=1.0):
    """One VSJ layer. rows and solved_rows: A, b of the LP and of the regularized programs; forward: I (the LP), P (the
    Euclidean QP), H_Ent, H_Log or Q (the learned QP); metric: I, or one of these names; omega: 0, "I", or the mu of the
    adaptive weights; prior: None for -M^-1, or the name of another one; mu: the strength of the regularizers."""
    A, b = rows if forward == "I" else solved_rows
    block, n = dict(A_eq=A, b_eq=b, **BOX), A.shape[1]
    if forward == "I":
        program = LP(**block)
    elif forward in ("P", "Q"):
        program = QP(Q=mu * np.eye(n) if forward == "P" else np.eye(n), backend="osqp", **block)
    else:
        program = {"H_Ent": LogEntropyLP, "H_Log": LogBarrierLP}[forward](mu=mu, **block)
        program._conic_cache[n] = None  # the library's own interior-point solver
    if prior is not None:
        program = with_choices(program, prior, metric, mu)
    if metric == "I":
        chosen = dict(metric="euclidean")
    elif metric == forward and not (metric == "Q" and prior not in (None, "Q")):
        chosen = dict(metric="auto")  # the Hessian of the forward program
    elif prior is None:
        raise ValueError(f"metric {metric} is not the Hessian of forward {forward}: name the prior")
    else:
        chosen = dict(metric=program.chosen_metric)
        if metric != "Q":
            chosen["metric_inverse_diagonal"] = program.chosen_inverse
    return VSJLayer(program, **chosen, **weights_of(omega))


def each(function, count, layers):
    """function(i, layer) for i < count, spread over one thread per layer."""
    if len(layers) == 1 or count == 1:
        return [function(i, layers[0]) for i in range(count)]
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with ThreadPoolExecutor(len(layers)) as pool:
            share = lambda w: [function(i, layers[w]) for i in range(w, count, len(layers))]
            parts = list(pool.map(share, range(len(layers))))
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
                if layer.learned_forward:
                    layer.solver.set_q(value)
        ctx.costs = [c.detach().double().requires_grad_() for c in costs]

        def solve(i, layer):
            with torch.enable_grad():
                return layer(ctx.costs[i])

        ctx.points, ctx.layers, ctx.learned = each(solve, len(costs), layers), layers, Q is not None
        return torch.stack([x.detach() for x in ctx.points]).to(costs.dtype)

    @staticmethod
    def backward(ctx, grad):
        pull = lambda i, _: torch.autograd.grad(ctx.points[i], ctx.costs[i], grad[i].double())[0]
        grads = each(pull, len(grad), ctx.layers)
        G = sum(torch.outer(g, x.detach()) for g, x in zip(grads, ctx.points)) if ctx.learned else None
        return torch.stack(grads).to(grad.dtype), None if G is None else 0.5 * (G + G.T), None


class VSJ(torch.nn.Module):
    """rule(costs [B, n], Q) -> points [B, n]; configuration: the arguments of vsj_layer."""

    def __init__(self, rows, solved_rows, workers=1, **configuration):
        super().__init__()
        self.layers = [vsj_layer(rows, solved_rows, **configuration) for _ in range(workers)]
        for layer in self.layers:
            layer.learned_forward = configuration["forward"] == "Q"

    def forward(self, costs, Q=None):
        return SolveEach.apply(costs, Q, self.layers)


# ---- loss-dependent rules ----

class LearnedForward:
    """The exact solver replaced by min c.x + 0.5 x.Q x over the polytope, at the Q last set."""

    def __init__(self, solved_rows, workers=1):
        A, b = solved_rows
        self.program, self.workers = QP(Q=np.eye(A.shape[1]), A_eq=A, b_eq=b, backend="osqp", **BOX), workers

    def set_q(self, Q):
        self.program.set_q(Q.detach().double().numpy())

    def __call__(self, costs):
        costs = np.asarray(costs, dtype=np.float64)
        solve = lambda c: np.asarray(self.program._numpy_fn(c), dtype=np.float64)
        with ThreadPoolExecutor(self.workers) as pool:
            return np.stack(list(pool.map(solve, costs)))


class Projection:
    """Pi g at the decisions y, for strict equality rows and the metric M: a number m (M = m I), H_Ent, H_Log (at y, of
    strength mu) or Q. omega: "I", or the mu of the adaptive weights. reduced: solve the equality rows alone, by least
    squares, in place of all active rows; it needs 0/1 decisions and a diagonal metric."""

    def __init__(self, rows, omega, metric=1.0, mu=1.0, reduced=False):
        self.A, b = rows
        self.metric, self.mu, self.reduced = 1.0 if metric == "I" else metric, mu, reduced and metric != "Q"
        weights = weights_of(omega)
        self.weights = weights.get("mu", 0.1), weights["omega_eq"], weights["omega_ub"]
        self.program = p = LP(A_eq=self.A, b_eq=b, goal="minimize", bounds=(0.0, 1.0))
        self.constraints = normalize_constraints(p.A_eq, p.b_eq, p.A_ub, p.b_ub, p.bounds, self.A.shape[1])

    def active(self, y):
        """The active rows F and their weights d at one decision."""
        certificate = self.program.active_set_certificate(np.zeros(len(y)), y, tol=1e-6)
        return certificate_D(certificate, self.constraints, *self.weights)

    def inverse(self, y, Q):
        """M^-1 at each decision, its diagonal unless M is Q."""
        if self.metric == "Q":
            return torch.linalg.inv(Q.double()).expand(len(y), *Q.shape)
        if isinstance(self.metric, str):
            return inverse_hessian(self.metric, y, self.mu)
        return torch.full_like(y, 1.0 / self.metric)

    def __call__(self, g, y, Q=None):
        g, y = g.double(), y.double()
        pieces, inverse = [self.active(s) for s in y.numpy()], self.inverse(y, Q)
        if self.reduced:
            return torch.as_tensor(np.stack([self.least_squares(d, w, v) for (_, d), w, v in
                                             zip(self.by_edge(pieces), inverse.numpy(), g.numpy())]))
        same = len({len(d) for _, d in pieces}) == 1
        batches = [pieces] if same else [[piece] for piece in pieces]
        out, at = [], 0
        for batch in batches:
            F, d = (torch.as_tensor(np.stack(part), dtype=torch.float64) for part in zip(*batch))
            part = slice(at, at := at + len(batch))
            out.append(projected_update(None, F, d, inverse[part], g[part]))
        return torch.cat(out)

    def by_edge(self, pieces):
        """The weights of the active bounds, in the order of the edges."""
        for F, d in pieces:
            k = len(self.A)
            weights = np.full(self.A.shape[1], np.inf)
            weights[np.abs(F[k:]).argmax(1)] = d[k:]
            yield F, weights

    def least_squares(self, d, w, g):
        """Pi g for weights d on the bounds and M^-1 = diag(w), the bounds eliminated."""
        with np.errstate(divide="ignore", invalid="ignore"):
            keep = np.nan_to_num(np.where(np.isinf(d), 1.0, d / (w + d)))
            q = np.nan_to_num(np.where(np.isinf(d), w, w * d / (w + d)))
        g = keep * g
        dual = np.linalg.lstsq(self.A @ (q[:, None] * self.A.T), self.A @ g, rcond=None)[0]
        return g - q * (self.A.T @ dual)


class Project(torch.autograd.Function):
    """The identity forward; the backward projects the update that reaches the costs, at the decisions, and gives the
    learned Q 0.5 (G + G^T) with G = sum_i (Pi g_i) y_i^T."""

    @staticmethod
    def forward(ctx, costs, Q, projection, decision):
        ctx.Q, ctx.projection, ctx.decision = Q, projection, decision
        return costs.view_as(costs)

    @staticmethod
    def backward(ctx, grad):
        y = ctx.decision["y"].double()
        out = ctx.projection(grad, y, ctx.Q)
        G = None if ctx.Q is None else out.T @ y
        return out.to(grad.dtype), None if G is None else 0.5 * (G + G.T), None, None
