"""Row 1 -- Straight-Through Estimator.

    TRIPLE  (P, M, Omega) = (-I, I, 0)

The forward is the exact LP relaxation, unregularised, so there is no
H_R and the prior is asserted rather than derived: raising a cost lowers its own
decision and touches no other. Omega = 0 sends every d_i to infinity, no row
enters F, Pi = I, and J = P = -I.

This is the only row on which the two arms are bit-identical by construction,
and the only one that reproduces to 0.00%. It tests the plumbing, not the
operator.
"""
import numpy as np
import torch

from Trainer.PO_models import baseline_mse
from Trainer.comb_solver import knapsack_solver
from Trainer.VSJ_models import VSJ, regret_loss


class _StraightThrough(torch.autograd.Function):
    """Exact solve forward, identity backward."""

    @staticmethod
    def forward(ctx, costs, solver):
        sol = [solver.solve(c.detach().cpu().numpy()) for c in costs]
        return torch.tensor(np.array(sol), dtype=costs.dtype, device=costs.device)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output, None


class STE(baseline_mse):
    """Straight-Through Estimator: (P, M, Omega) = (-I, I, 0).

    The exact knapsack solve on the forward, the identity on the backward. It is
    the one row of the table whose Omega is zero: no constraint is enforced on
    the surrogate Jacobian at all, which is what makes the identity admissible.
    """

    def __init__(self, weights, capacity, n_items, lr=1e-1, seed=0, scheduler=False, **kwd):
        super().__init__(weights, capacity, n_items, lr, seed, scheduler)
        self.comblayer = knapsack_solver(weights, capacity, n_items)

    def training_step(self, batch, batch_idx):
        x, y, sol = batch
        y_hat = self(x).squeeze()
        sol_hat = _StraightThrough.apply(y_hat, self.comblayer)
        loss = regret_loss(sol_hat, sol, y)
        self.log("train_loss", loss, prog_bar=True, on_step=True, on_epoch=True)
        return loss


PROGRAM = "lp"
PRIOR   = "-I"
METRIC  = "I"
OMEGA   = 0   # omega_ub = omega_eq = 0: F stays empty, Pi = I
TRIPLE  = (PRIOR, METRIC, OMEGA)


def vendor(weights, capacity, n_items, **kw):
    """predopt's own straight-through arm: the exact solve, identity backward."""
    return STE(weights, capacity, n_items, **kw)


def vsj(weights, capacity, n_items, **kw):
    """As the runner builds it, from CLI arguments. Does NOT go through subsume."""
    return VSJ(weights, capacity, n_items, program=PROGRAM, metric=METRIC,
               omega_inequality=OMEGA, omega_equality=OMEGA, **kw)
