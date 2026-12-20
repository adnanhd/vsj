"""Row 5 -- Log-barrier regularization, the clean cvxpy argmax.

    TRIPLE  (P, M, Omega) = (-H_Log^-1, H_Log, I)

R(s) = -mu sum_i log s_i, so grad R = -mu/s and H_Log = mu diag(1/s_i^2),
giving P = -(1/mu) diag(s_i^2) and M = H_Log.

THE BARRIER IS ONE-SIDED. It acts on log(x_i) only: it holds x_i > 0 from the
inside but does nothing about x_i <= 1, so upper box rows really do become
active and enter F. That is the one part of this row's geometry the barrier does
not smooth away, and it is where the two arms have the most room to differ.

Row 7 reaches this same corner through predopt's HSD interior-point solver
instead; one operator, two vendors.
"""
import numpy as np

from Trainer.PO_models import baseline_mse
from Trainer.comb_solver import logbarrier_knapsack_solver
from Trainer.VSJ_models import VSJ, regret_loss


class LogBarrier(baseline_mse):
    """Log-Barrier Regularization: (P, M, Omega) =
    (-H_Log^-1, H_Log, I).

    A cvxpy log-barrier argmax -- max c.x + mu*sum(log(x)) over the knapsack LP
    relaxation -- whose Hessian is H_Log = diag(mu/x^2). This is the operator's
    own vendor, distinct from IntOpt above: IntOpt reaches the same corner
    through predopt's HSD interior-point LP (capacity as the equality block) and
    rides on its own row, while this is the clean cvxpy solve the Log-Barrier
    Regularization row is paired with.
    """

    def __init__(self, weights, capacity, n_items, mu=1., lr=1e-1, seed=0,
                 scheduler=False, **kwd):
        super().__init__(weights, capacity, n_items, lr, seed, scheduler)
        self.comblayer = logbarrier_knapsack_solver(weights, capacity, n_items, mu=mu)

    def training_step(self, batch, batch_idx):
        x, y, sol = batch
        y_hat = self(x).squeeze()
        sol_hat = self.comblayer(y_hat)
        loss = regret_loss(sol_hat, sol, y)
        self.log("train_loss", loss, prog_bar=True, on_step=True, on_epoch=True)
        return loss


PROGRAM = "log_barrier"
PRIOR   = "-H_Log^-1"
METRIC  = "H_Log"
OMEGA   = 1   # omega_ub = 1: every active row is hard, d = 0
TRIPLE  = (PRIOR, METRIC, OMEGA)


def vendor(weights, capacity, n_items, *, mu=1.0, **kw):
    return LogBarrier(weights, capacity, n_items, mu=mu, **kw)


def vsj(weights, capacity, n_items, *, metric_mu=1.0, **kw):
    return VSJ(weights, capacity, n_items, program=PROGRAM, metric=METRIC,
               metric_mu=metric_mu, omega_inequality=OMEGA, **kw)
