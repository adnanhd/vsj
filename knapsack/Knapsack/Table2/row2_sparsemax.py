"""Row 2 -- the Euclidean cost prior, which is what sparsemax is here.

    TRIPLE  (P, M, Omega) = (-Q^-1, Q, I),  Q = mu I fixed

R(s) = mu/2 ||s||^2: the forward is the Euclidean projection of the cost onto
the feasible set (scaled by mu), and the backward is the projector onto ker F.
The twin reads M = Q, the program's OWN Hessian, so P = -Q^-1 = -(1/mu) I.
Pi_M is invariant to a scalar in M, so the direction is the same orthogonal
projector either way; what M = Q adds is the 1/mu the vendor's backward
carries, because the vendor differentiates the map it solves. At metric "I"
the twin returned Pi g at cos 1.0 but magnitude exactly mu x the vendor's
(measured at mu = 10 on the preflight toys); vendor parity was chosen
INCLUDING magnitude, which is this token.

WHY ONE ROW AND NOT TWO. The paper lists Sparsemax and the Euclidean cost prior
separately. sparsemax IS that projection -- onto the simplex, where it has a
closed form -- so on one feasible set the two are the same operator and must
give the same number. Both arms therefore project onto the SAME set, the
knapsack LP relaxation; their agreement is something to show, not two cells.

WHAT SPARSEMAP WOULD HAVE BEEN, and why it is not this row. Taking sparsemax's
definition to the MARGINAL polytope conv{x in {0,1}^n : w.x <= cap} gives
SparseMAP, which is implemented in ``comb_solver.sparsemap_knapsack_solver``
and checked against brute force over all 94 vertices of a 10-item instance
(forward 3e-09, backward cos 1.000000 against finite differences). It is NOT
used here, for two measured reasons. It changes the feasible set, so the two
arms would no longer project onto one set. And at this benchmark's scale it is
dead: |y| averages 315 while ||mu||^2 <= n = 48, so the linear term swamps the
quadratic, the solve lands on ONE vertex (1.20 active on average) and the
Jacobian is exactly zero. It only comes alive at mu ~ 100 (21.75 active
vertices at c/100, which by homogeneity is the same thing).

Its backward is also nothing new: in the vertex coordinates mu = V'a the
restricted problem is min_a 1/2 a'(VV')a - (Vc)'a s.t. 1'a = 1, a >= 0, and
differentiating that KKT system is OptNet's own move at Q = VV', A = 1'.
"""
from Trainer.PO_models import baseline_mse
from Trainer.comb_solver import qp_knapsack_solver
from Trainer.VSJ_models import VSJ, regret_loss


class Sparsemax(baseline_mse):
    """The Euclidean projection of the cost onto the knapsack LP relaxation:
    argmax c.x - (1/2)||x||^2 over it, which is the QP at Q = I."""

    def __init__(self, weights, capacity, n_items, mu=1.0, lr=1e-1, seed=0,
                 scheduler=False, **kwd):
        super().__init__(weights, capacity, n_items, lr, seed, scheduler)
        self.comblayer = qp_knapsack_solver(weights, capacity, n_items, mu=mu)

    def training_step(self, batch, batch_idx):
        x, y, sol = batch
        y_hat = self(x).squeeze()
        sol_hat = self.comblayer(y_hat)
        loss = regret_loss(sol_hat, sol, y)
        self.log("train_loss", loss, prog_bar=True, on_step=True, on_epoch=True)
        return loss


PROGRAM = "qp"
PRIOR   = "-Q^-1"
METRIC  = "Q"   # the QP's own Hessian, Q = metric_mu * I: build_metric hands
                # the layer forward.metric, and P = -M^-1 follows, so the
                # backward carries the vendor's 1/mu
OMEGA   = 1   # omega_ub = 1: every active row is hard, d = 0
TRIPLE  = (PRIOR, METRIC, OMEGA)


def vendor(weights, capacity, n_items, *, mu=1.0, **kw):
    return Sparsemax(weights, capacity, n_items, mu=mu, **kw)


def vsj(weights, capacity, n_items, *, metric_mu=1.0, **kw):
    return VSJ(weights, capacity, n_items, program=PROGRAM, metric=METRIC,
               metric_mu=metric_mu, omega_inequality=OMEGA, **kw)
