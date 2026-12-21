"""Row 5 -- Log-barrier regularization, the clean cvxpy argmax.

    (P, M, Omega) = (-H_Log^-1, H_Log, I)

R = -mu sum log s_i, H_Log = mu diag(1/s_i^2), so P = -(1/mu) diag(s_i^2).

Unlike Knapsack, there is no ceiling for the barrier to miss: the feasible set
is the budget row and x >= 0, and the barrier holds the floor from the inside.
So F here is the budget row alone, and this row is the closest the two problems
come to the same geometry.

Row 7 reaches this same corner through predopt's HSD interior-point solver.
"""
import numpy as np

from ._common import _SolverArm, blocks
from Trainer.EbR_models import EbR


class LogBarrier(_SolverArm):
    """Log-Barrier Regularization: (P, M, Omega) =
    (-H_log^-1, H_log, I).

    The operator's OWN cvxpy vendor -- ``cvx_logbarrier_solver`` solves
    max price.x + mu*sum(log(x)) over sum(x) <= 1, x >= 0, the log-barrier
    regularized argmax over the budget blocks. Distinct from :class:`IntOpt`,
    which reaches the same corner through predopt's HSD interior-point solver
    and rides on its own row; this is the clean cvxpy solve the Log-Barrier
    Regularization row is paired with. No risk cone here -- the training forward
    is over the linear blocks, the same feasible set its VSJ twin projects
    through.
    """

    def __init__(self, net, exact_solver, cov, gamma, lr=1e-1, l1_weight=1e-5,
                 max_epochs=30, seed=20, scheduler=False, mu=1.0, **kwd):
        super().__init__(net, exact_solver, cov, gamma, lr, l1_weight,
                         max_epochs, seed, scheduler)
        from Trainer.optimizer_module import cvx_logbarrier_solver

        n = np.asarray(cov, dtype=np.float64).shape[0]
        self.comblayer = cvx_logbarrier_solver(n_stocks=n, mu=mu)

    def _decision(self, y_hat):
        return self.comblayer.solution(y_hat)


PROGRAM = "log_barrier"
PRIOR   = "-H_Log^-1"
METRIC  = "H_Log"
OMEGA   = 1   # omega_ub = 1: every active row is hard, d = 0
TRIPLE  = (PRIOR, METRIC, OMEGA)


def vendor(net, exact_solver, cov, gamma, *, mu=1.0, **kw):
    return LogBarrier(net, exact_solver, cov=cov, gamma=gamma, mu=mu, **kw)


def vsj(net, exact_solver, cov, gamma, *, metric_mu=1.0, **kw):
    return EbR(net, exact_solver, cov=cov, gamma=gamma, program=PROGRAM, metric=METRIC,
               metric_mu=metric_mu, omega_inequality=OMEGA, **kw)
