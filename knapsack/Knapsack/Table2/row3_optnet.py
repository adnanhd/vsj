"""Row 3 -- Quadratic regularization with a LEARNED Q (OptNet).

    TRIPLE  (P, M, Omega) = (-Q^-1, Q, I)

R(s) = 1/2 s'Qs with Q = L L' + eps I learned, so stationarity
Q s* - c + F' lambda = 0 gives ds*/dc = Q^-1 on ker F, hence P = -Q^-1, M = Q.

Because Q is learned there is a SECOND gradient the fixed-Q rows do not have.
Differentiating the same stationarity by Q_ij instead of by the cost returns the
identical system with -e_i s_j on the right where the cost gives +I, so

    dL/dQ = -g s*'          dL/dL = -(g s*' + s* g') L,   g = dL/dc

which is the gradient Eq. 14 already returns. The sign is what the pairing
caught: with +g s*' the weight gradient reads cos = -1.000000 at matching
magnitude.

eps is not a modelling choice. In float64 the two arms agree at cos 1.00000 at
every eps from 1e-4 up; eps is there to keep cond(Q) inside float32's range for
the vendor's qpth solve.
"""
from Trainer.PO_models import baseline_mse
from Trainer.comb_solver import optnet_knapsack_solver
from Trainer.VSJ_models import VSJOptNet, regret_loss


class OptNet(baseline_mse):
    """OptNet with the LEARNED Q it is written with: (P, M, Omega) =
    (-Q^-1, Q, I) at Q = L L^T + eps I.

    The triple is row 2's. What is different is that Q is not a hyperparameter
    here: ``L`` is a Parameter, so M changes every step and the backward's metric
    is whatever the model has learned by then. Row 2 fixes Q = mu*I at mu = 1;
    this row lets the QP pick its own quadratic and reports what that does.

    The layer is Amos & Kolter's own (``optnet_knapsack_solver``, the masked
    lower-triangular L and eps = 1e-4 of ``optnet/cls/models.py``) differentiated
    by qpth, so nothing about the reference is reimplemented here. ``L`` sits
    under ``self.comblayer``, and ``baseline_mse.configure_optimizers`` builds
    Adam over ``self.parameters()``, so the predictor and the quadratic train
    jointly on one lr -- as they do in OptNet's own training script.
    """

    def __init__(self, weights, capacity, n_items, eps=1e-4, lr=1e-1, seed=0,
                 scheduler=False, **kwd):
        super().__init__(weights, capacity, n_items, lr, seed, scheduler)
        self.comblayer = optnet_knapsack_solver(weights, capacity, n_items, eps=eps)

    def training_step(self, batch, batch_idx):
        x, y, sol = batch
        y_hat = self(x).squeeze()
        sol_hat = self.comblayer(y_hat)
        loss = regret_loss(sol_hat, sol, y)
        self.log("train_loss", loss, prog_bar=True, on_step=True, on_epoch=True)
        return loss


PROGRAM = "qp"
PRIOR   = "-Q^-1"
METRIC  = "Q"
OMEGA   = 1   # omega_ub = 1: every active row is hard, d = 0
TRIPLE  = (PRIOR, METRIC, OMEGA)


def vendor(weights, capacity, n_items, *, eps=1e-4, **kw):
    return OptNet(weights, capacity, n_items, eps=eps, **kw)


def vsj(weights, capacity, n_items, *, eps=1e-4, **kw):
    """The VSJ twin carries its own L, so the pair is only fair once both hold
    the same Q -- verify_subsume copies the vendor's L across before comparing."""
    return VSJOptNet(weights, capacity, n_items, eps=eps, omega_inequality=OMEGA, **kw)
