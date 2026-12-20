"""Row 6 -- Second-order-cone (pnorm) regularization, predopt's DCOL.

    TRIPLE  (P, M, Omega) = (-H_pn^-1, H_pn, I)
    OMEGA the cell runs: adaptive, omega_inequality=cert with omega_mu=1e-4

THE PENALTY IS THE NORM, NOT ITS SQUARE. predopt writes
``cp.Maximize(c @ x - mu*cp.pnorm(x, p=2))`` and repeats it in all six of its
problems, and upstream predopt-benchmarks main is identical. So the forward is a
second-order CONE, not a QP, and this is NOT Wilder et al. 2019, which penalises
gamma ||x||^2 with Hessian -2 gamma I and is the quadratic row.

    H_pn = (mu/||s||)(I - s_hat s_hat'),   s_hat = s/||s||

||s|| is homogeneous of degree one, so H_pn s_hat = 0: the curvature is SINGULAR
along s, H_R > 0 fails, and -H_pn^-1 does not exist as written. ``PNormLP.metric``
returns H_pn + mu I -- the row's own mu, the same weight the penalty carries and
the same one the vendor cell runs, not a constant from nowhere. The eigenvalues
are then mu/||s|| + mu and mu, a condition number 1 + 1/||s|| independent of mu.

TRIPLE AND OMEGA DISAGREE HERE, on purpose and not silently. The paper's row is
strict. At Omega = I every kept row takes d_i = 0, and on Portfolio F comes out
52 x 50 at rank 50 -- 50 box rows, the budget, the cone tangent -- so the hard
block spans R^50 and Pi is EXACTLY zero. The cell therefore runs the adaptive
weighting. That is this paper's own proposal and not what the published method
does, so the row as run is not a strict reproduction of it.
"""
import numpy as np

from Trainer.PO_models import baseline_mse
from Trainer.comb_solver import cvx_knapsack_solver
from Trainer.VSJ_models import VSJ, regret_loss


class DCOL(baseline_mse):
    '''
    Implementation oF QPTL using cvxpyayers
    '''
    def __init__(self,weights,capacity,n_items,mu=1.,lr=1e-1,seed=0,scheduler=False, **kwd):
        super().__init__(weights,capacity,n_items,lr,seed, scheduler)
        self.comblayer = cvx_knapsack_solver(weights,capacity,n_items,mu=mu)
    def training_step(self, batch, batch_idx):
        x,y,sol = batch
        y_hat =  self(x).squeeze()
        sol_hat = self.comblayer(y_hat)
        loss = regret_loss(sol_hat, sol, y)
        self.log("train_loss",loss, prog_bar=True, on_step=True, on_epoch=True, )
        return loss


PROGRAM = "cone"
PRIOR   = "-H_pn^-1"
METRIC  = "H_pn"
OMEGA   = None   # adaptive: omega_ub unset, D = (r + mu)/lambda
TRIPLE  = (PRIOR, METRIC, OMEGA)


def vendor(weights, capacity, n_items, *, mu=10.0, **kw):
    return DCOL(weights, capacity, n_items, mu=mu, **kw)


def vsj(weights, capacity, n_items, *, metric_mu=10.0, omega_mu=1e-4, **kw):
    """As the cell runs it: adaptive weighting, so omega_ub is left unset."""
    return VSJ(weights, capacity, n_items, program=PROGRAM, metric=METRIC, metric_mu=metric_mu,
               omega_mu=omega_mu, **kw)


def vsj_strict(weights, capacity, n_items, *, metric_mu=10.0, **kw):
    """The TRIPLE's own weighting, for the comparison the paper's row asks for."""
    return VSJ(weights, capacity, n_items, program=PROGRAM, metric=METRIC, metric_mu=metric_mu,
               omega_inequality=OMEGA, **kw)
