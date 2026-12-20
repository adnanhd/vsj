"""Row 4 -- Entropy-regularized simplex / softmax.

    TRIPLE  (P, M, Omega) = (-H_Ent^-1, H_Ent, I)

R(s) = mu sum_i s_i log s_i, so grad R = mu (log s + 1) and
H_Ent = mu diag(1/s_i), giving P = -(1/mu) diag(s_i) and M = H_Ent.

The entropy is a barrier for s > 0, so no lower box row is ever active and F
reduces to the capacity row alone.

WHICH ENTROPY. The paper states R_Ent(s) = eps sum s_i log s_i, which is what
upstream predopt solves and what ``LogEntropyLP`` is built for here. The other
convention, s(log s - 1), is optimal transport's (Peyre & Cuturi, Def 4.1). Both
have Hessian mu/s, so no curvature test separates them, and under an EQUALITY
that pins sum s they share an argmin -- but the capacity here is an inequality,
so the extra -mu sum(s) shifts the optimum. The vendor was briefly carrying the
transport form; it is back on the paper's.

There is no 'entropic' key in the shipped configuration table. 'sinkhorn' names
the same corner (metric auto, omega_ub 1), so that is what ``corner_subsume``
asks for, and the mismatch in NAME is worth knowing when reading the table.
"""
import numpy as np

from Trainer.PO_models import baseline_mse
from Trainer.comb_solver import ent_knapsack_solver
from Trainer.VSJ_models import VSJ, regret_loss


class EntropyReg(baseline_mse):
    """Entropy-Regularized Simplex: (P, M, Omega) =
    (-H_Ent^-1, H_Ent, I).

    predopt shipped no entropic vendor for knapsack: FenchelYoung is the
    euclidean corner (the registry maps its key to the euclidean program), and
    IntOpt is the log barrier. The entropy is a third regularised forward, so
    this row gets an implementation of its own rather than being checked against
    row 5's log-barrier vendor.
    """

    def __init__(self, weights, capacity, n_items, mu=1., lr=1e-1, seed=0, scheduler=False, **kwd):
        super().__init__(weights, capacity, n_items, lr, seed, scheduler)
        self.comblayer = ent_knapsack_solver(weights, capacity, n_items, mu=mu)

    def training_step(self, batch, batch_idx):
        x, y, sol = batch
        y_hat = self(x).squeeze()
        sol_hat = self.comblayer(y_hat)
        loss = regret_loss(sol_hat, sol, y)
        self.log("train_loss", loss, prog_bar=True, on_step=True, on_epoch=True)
        return loss


PROGRAM = "entropy"
PRIOR   = "-H_Ent^-1"
METRIC  = "H_Ent"
OMEGA   = 1   # omega_ub = 1: every active row is hard, d = 0
TRIPLE  = (PRIOR, METRIC, OMEGA)


def vendor(weights, capacity, n_items, *, mu=1.0, **kw):
    return EntropyReg(weights, capacity, n_items, mu=mu, **kw)


def vsj(weights, capacity, n_items, *, metric_mu=1.0, **kw):
    return VSJ(weights, capacity, n_items, program=PROGRAM, metric=METRIC,
               metric_mu=metric_mu, omega_inequality=OMEGA, **kw)
