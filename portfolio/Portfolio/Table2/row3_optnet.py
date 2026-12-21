"""Row 3 -- Quadratic regularization with a learned Q (OptNet).

    (P, M, Omega) = (-Q^-1, Q, I)

Q = L L' + eps I is LEARNED, so M is time-varying and there is a second gradient
the fixed-Q rows do not have: dL/dQ = -g s*' and dL/dL = -(g s*' + s* g') L,
with g = dL/dz the gradient the projection already returns.

eps = 0.1 here, not Knapsack's 1e-4, and it is not a modelling choice: in
float64 the arms agree at cos 1.00000 at every eps from 1e-4 up. eps keeps
cond(Q) inside float32's range for the vendor's qpth solve -- measured
threshold cos32 >= 0.996 once cond(Q) <= 3e4, which is eps >= 0.0092 at init
and 0.075 at the trained L. 0.1 holds throughout.
"""
import numpy as np
import torch

from ._common import _SolverArm, blocks
from Trainer.EbR_models import EbROptNet


class OptNet(_SolverArm):
    """Quadratic Regularization with a LEARNED Q: (P, M, Omega) = (-Q^-1, Q, I)
    at ``Q = L L^T + eps I``.

    Amos & Kolter's own construction (``optnet/cls/models.py``): a masked
    lower-triangular Parameter ``L``, the mask re-applied every forward so no
    gradient reaches the upper triangle, and ``eps = 1e-4`` keeping Q positive
    definite where ``L L^T`` is singular -- qpth factors Q by Cholesky and would
    fail otherwise.

    This is the same CORNER as :class:`QPTL` above, ``M = Q``. What differs is
    that Q is not a hyperparameter: it is a parameter of the model, so the metric
    the backward reads changes every step. Both are kept as one Table 2 row, this
    one, because the learned-Q version is the stronger claim.

    The polytope is exactly what the QPTL layer builds from the same blocks --
    ``x >= 0`` prepended as ``-I x <= 0`` in front of the budget row -- so this
    arm and its VSJ twin project through one feasible set. No risk cone here; see
    the module docstring.
    """

    def __init__(self, net, exact_solver, cov, gamma, lr=1e-1, l1_weight=1e-5,
                 max_epochs=30, seed=20, scheduler=False, eps=1e-4,
                 solve_f64=True, **kwd):
        super().__init__(net, exact_solver, cov, gamma, lr, l1_weight,
                         max_epochs, seed, scheduler)
        n = np.asarray(cov, dtype=np.float64).shape[0]
        G_budget, h_budget = blocks(n)
        G = np.concatenate((-np.eye(n), G_budget)).astype(np.float32)
        h = np.concatenate((np.zeros(n), h_budget)).astype(np.float32)
        self.n_stocks = n
        self.eps = float(eps)
        self.solve_f64 = bool(solve_f64)
        self.register_buffer("G", torch.from_numpy(G))
        self.register_buffer("h", torch.from_numpy(h))
        self.register_buffer("mask", torch.tril(torch.ones(n, n)))
        self.register_buffer("eye", torch.eye(n))
        self.L = torch.nn.Parameter(torch.tril(torch.rand(n, n)))

    def weight(self):
        """This step's ``Q = L L^T + eps I``, L masked lower-triangular."""
        low = self.mask * self.L
        return low.mm(low.t()) + self.eps * self.eye

    def _decision(self, y_hat):
        from qpth.qp import QPFunction

        n_batch = y_hat.shape[0]
        Q = self.weight().unsqueeze(0).expand(n_batch, self.n_stocks, self.n_stocks)
        if not self.solve_f64:
            empty = torch.Tensor()
            # qpth minimises; the portfolio maximises, so the sense rides on the cost.
            return QPFunction()(Q, -y_hat, self.G, self.h, empty, empty)
        in_dtype = y_hat.dtype
        empty = torch.tensor([], dtype=torch.float64)
        sol = QPFunction()(Q.double(), -y_hat.double(),
                           self.G.double(), self.h.double(), empty, empty)
        return sol.to(in_dtype)


#: Everything above this line is the cell the frozen result set was produced
#: with: ``solve_f64`` defaults False, so the buffers stay float32 and the qpth
#: solve runs at the vendor's own precision.
#:
#: The flag exists because the float32 solve is measurably the whole gap on this
#: row. Same L, same leaf, same batch, one batch of 8 live instances:
#:
#:     vendor dtype   fwd max|d|   grad cos   ||g_v||/||g_j||
#:     float32         2.139e-05   0.996319       1.058946
#:     float64         2.386e-08   1.000000       1.000137
#:
#: cond(Q) = 2716 and cond(Q)*eps_f32 = 3.24e-04, which bounds the measured
#: forward gap. Knapsack settled the same question the same way and then moved
#: its layer to float64 outright (``optnet_knapsack_solver``: draw L in float32,
#: solve in float64). This one is left at float32 by default so the frozen row 3
#: cell still reproduces; the flag is how the control is run.


PROGRAM = "qp"
PRIOR   = "-Q^-1"
METRIC  = "Q"
OMEGA   = 1   # omega_ub = 1: every active row is hard, d = 0
TRIPLE  = (PRIOR, METRIC, OMEGA)


def vendor(net, exact_solver, cov, gamma, *, eps=0.1, **kw):
    return OptNet(net, exact_solver, cov=cov, gamma=gamma, eps=eps, **kw)


def vsj(net, exact_solver, cov, gamma, *, eps=0.1, **kw):
    """Both arms draw their own L, so the operator test is only fair once
    verify_subsume copies the vendor's L across."""
    return EbROptNet(net, exact_solver, cov=cov, gamma=gamma, eps=eps,
                     omega_inequality=OMEGA, **kw)
