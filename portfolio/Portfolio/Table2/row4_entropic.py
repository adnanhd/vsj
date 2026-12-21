"""Row 4 -- Entropy-regularized simplex / softmax.

    (P, M, Omega) = (-H_Ent^-1, H_Ent, I)

R = mu sum s_i log s_i, H_Ent = mu diag(1/s_i), so P = -(1/mu) diag(s_i).
The entropy barriers s > 0, so no lower bound row is active and F is the budget
row alone.

The paper's entropy is sum s log s; the other convention, s(log s - 1), is
optimal transport's. Both have Hessian mu/s, so no curvature test separates
them, and under an equality that pins sum s they share an argmin -- but the
budget here is an INEQUALITY, so the extra -mu sum(s) shifts the optimum. The
vendor is on the paper's form.

There is no 'entropic' key in the shipped table; 'sinkhorn' names the same
corner.
"""
import numpy as np

from ._common import _SolverArm, blocks, _no_equalities
from Trainer.EbR_models import EbR


class EntropyReg(_SolverArm):
    """Entropy-Regularized Simplex: (P, M, Omega) =
    (-H_Ent^-1, H_Ent, I).

    max price.x + mu*sum(entr(x)) over the budget and box rows, solved and
    differentiated by cvxpylayers. predopt's cvxsolver already knows this
    regulariser, but it carries the risk cone with it; this one is over the
    linear blocks, which is the forward its VSJ twin runs.
    """

    def __init__(self, net, exact_solver, cov, gamma, lr=1e-1, l1_weight=1e-5,
                 max_epochs=30, seed=20, scheduler=False, mu=1.0,
                 max_iters=50000, **kwd):
        super().__init__(net, exact_solver, cov, gamma, lr, l1_weight,
                         max_epochs, seed, scheduler)
        from effect_by_residual.layers.dcol import DCOL as _DCOL

        n = np.asarray(cov, dtype=np.float64).shape[0]
        A, b = _no_equalities(n)
        G, h = blocks(n)
        self.comblayer = _DCOL(A, b, G, h, mu=mu, regularizer="entropic",
                               solver_args={"max_iters": int(max_iters)})

    def _decision(self, y_hat):
        return self.comblayer(-y_hat.cpu()).to(y_hat.device)


PROGRAM = "entropy"
PRIOR   = "-H_Ent^-1"
METRIC  = "H_Ent"
OMEGA   = 1   # omega_ub = 1: every active row is hard, d = 0
TRIPLE  = (PRIOR, METRIC, OMEGA)


def vendor(net, exact_solver, cov, gamma, *, mu=1.0, **kw):
    return EntropyReg(net, exact_solver, cov=cov, gamma=gamma, mu=mu, **kw)


def vsj(net, exact_solver, cov, gamma, *, metric_mu=1.0, **kw):
    return EbR(net, exact_solver, cov=cov, gamma=gamma, program=PROGRAM, metric=METRIC,
               metric_mu=metric_mu, omega_inequality=OMEGA, **kw)
