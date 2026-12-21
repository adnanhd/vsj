"""The loss-dependent updates of the matching rows and their VSJ correction. The decision is the 0/1 edge vector of a
perfect matching on the k x k grid graph; the polytope is {s in [0, 1]^E: every vertex has degree one}."""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pear"))  # the vsj library

from vsj.layers.vsj.params.omega import normalize_constraints  # noqa: E402
from vsj.layers.vsj.params.projector import certificate_D, projected_update  # noqa: E402
from vsj.programs import LP  # noqa: E402

from grid_matching import degree_rows, perfect_matchings  # noqa: E402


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
