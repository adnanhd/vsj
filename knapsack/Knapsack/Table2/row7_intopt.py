"""Row 7 -- Log-barrier reached through predopt's HSD interior-point solver.

    TRIPLE  (P, M, Omega) = (-M^-1, diag(z/x) at the thr-stopped iterate, I)
    OMEGA the cell runs: adaptive, omega_inequality=cert with omega_mu=0

Same corner as row 5, a different implementation: the metric is the solver's own
stopped iterate rather than a closed form, M = diag(z_i/x_i)|_thr and P = -M^-1.

WHERE THIS ROW'S OMEGA COMES FROM, AND WHY IT IS NOT A FREE CHOICE.
``standardizeLP`` appends one slack VARIABLE per inequality row, and that
variable and its reduced cost are the framework's r and lambda in original
units, r = x_s/tau and lambda = z_s/tau. So at mu = 0

    d = (r + mu)/lambda = (x_s/tau)/(z_s/tau) = x_s/z_s

the slack's own barrier curvature. Measured: F M^-1 F' = G Mx^-1 G' + x_s/z_s,
and that second term is 100% of the Schur complement where the row is slack and
0.0% where it binds, so the row leaves and returns with no threshold.

THE TWO CONSTRUCTIONS DISAGREE, AND THIS IS THE ROW WHERE IT MATTERS.
``vsj`` is what the runner builds from CLI arguments; it never calls subsume, so
``VSJ_CONFIGURATIONS`` is bypassed and omega_mu defaults to 0.1 unless the cell
sets it. ``corner_subsume`` reads the table, where 'intopt' ships
omega_inequality=None and mu=0.0 -- the ADAPTIVE weighting. Neither is the TRIPLE's
strict I. Measured on Portfolio, 8 live instances: omega_mu 0.1 gives cos
0.42847 with a gradient 2100x too large, 1e-4 gives 0.81254, and 0 gives
0.99747. The cell runs omega_mu = 0.

WHAT THE VENDOR ITSELF RELAXES BY. Its backward adds a CONSTANT to the KKT
diagonal (``M.diagonal() + damping``, damping = 1e-3), i.e. D = delta I --
uniform, not slack-dependent. So the published method is strict up to a constant
ridge, and none of the seven methods weights an inequality by its slack.

EQ. 8 AGAINST EQ. 12. The vendor's published default is the Eq. 12 self-dual
backward, which is measurably NOT in the image of the projection:
||F J||_inf ~ 1e2 against 1e-13 for Eq. 8 on the same instances. The cell
therefore runs diffKKT=True. Eq. 12 is recovered only on the enlarged system
whose metric is indefinite, so M > 0 fails -- an extension, not a configuration.

THE WIRING IS ASYMMETRIC AND DELIBERATE. Every other row hands the capacity in
as A_ub with bounds (0, 1); this one hands it in as the EQUALITY block with
bounds (0, None), because that is what the vendor's standardised form does.
"""
import numpy as np

from Trainer.PO_models import baseline_mse
from Trainer.comb_solver import (intopt_knapsack_solver,
                                 INTOPT_PAPER_KNAPSACK_THR,
                                 INTOPT_PAPER_KNAPSACK_DAMPING)
from Trainer.VSJ_models import VSJ, regret_loss


class IntOpt(baseline_mse):
    """
    Implementation of
    Homogeneous Selfdual Embedding 
    (Ref: https://proceedings.neurips.cc/paper/2020/hash/51311013e51adebc3c34d2cc591fefee-Abstract.html)
    Args:
        weights (np.ndarray): Array of item weights
        capacity (float): Knapsack capacity
        n_items (int): Number of items
        thr: the threshold for the 
        damping: the damping parameter for the solver
        lr: learning rate
        l1_weight: the lasso regularization weight
        max_epoch: maximum number of epcohs
        seed: seed for reproducibility 
        scheduler: the scheduler for learning rate
    """
    def __init__(self,weights,capacity,n_items,
                 thr=INTOPT_PAPER_KNAPSACK_THR,
                 damping=INTOPT_PAPER_KNAPSACK_DAMPING,
                 lr=1e-1,seed=0,scheduler=False,
                 diffKKT=False, dopresolve=True, box=True, **kwd):
        super().__init__(weights,capacity,n_items,lr,seed, scheduler)
        # diffKKT/dopresolve/box keep their vendor defaults, so this row is the
        # benchmark's IntOpt unchanged. The subsumption harness overrides them to
        # reach the shape the operator is compared on -- see comb_solver.
        self.comblayer = intopt_knapsack_solver(weights,capacity,n_items, thr= thr,damping= damping,
                                                diffKKT=diffKKT, dopresolve=dopresolve, box=box)
    def training_step(self, batch, batch_idx):
        x,y,sol = batch
        y_hat =  self(x).squeeze()
        sol_hat = self.comblayer(y_hat)
        loss = regret_loss(sol_hat, sol, y)

        self.log("train_loss",loss, prog_bar=True, on_step=True, on_epoch=True, )
        return loss


PROGRAM = "interior_point"
PRIOR   = "-M^-1"
METRIC  = "H_IP"   # diag(nu/s) at the thr-stopped iterate
OMEGA   = 1   # omega_ub = 1: every active row is hard, d = 0
TRIPLE  = (PRIOR, METRIC, OMEGA)


def vendor(weights, capacity, n_items, *, thr=INTOPT_PAPER_KNAPSACK_THR,
           damping=INTOPT_PAPER_KNAPSACK_DAMPING, **kw):
    """diffKKT=True is Eq. 8. The default False is the Eq. 12 HSD backward."""
    kw.setdefault("diffKKT", True)
    kw.setdefault("dopresolve", False)
    kw.setdefault("box", False)
    return IntOpt(weights, capacity, n_items, thr=thr, damping=damping, **kw)


def vsj(weights, capacity, n_items, *, metric_mu=1.0, omega_mu=0.0,
        thr=INTOPT_PAPER_KNAPSACK_THR, damping=INTOPT_PAPER_KNAPSACK_DAMPING,
        **kw):
    """Omega = I on both blocks -- the paper's own setting. Eq. adaptive_weight
    fixes w_k = 1 for equality rows, unconditionally.

    What separates the two arms is IntOpt's Tikhonov `damping`, which it adds to
    its Schur matrix and Eq.14 does not carry. The residual is EXACTLY linear in
    it. Measured at cap 120, n 48, batch 8, seed 0, forward identical
    (max|d| = 0.000e+00) at every point:

        damping   1e-3      1e-4      1e-5      1e-6      1e-8      0
        grad |d|  9.21e-03  9.21e-04  9.21e-05  9.21e-06  9.21e-08  6.56e-11
        cos min   0.99229   0.99949   0.99999   1.00000   1.00000   1.00000

    At damping = 0 the two arms are the same operator to 6.6e-11 with Omega
    untouched, and the vendored solve does not fail there. `damping` is that
    solver's numerical-stability constant (its own signature defaults to 1e-5),
    not part of the published Jacobian.

    omega_equality = 1/(1+damping) is the DERIVED seat of the vendor's damping
    inside Eq.14, not a fitted value: the vendor's backward solves
    (A diag(x/z) A^T + damping I) and Eq.14's Schur is F M^-1 F^T + D with
    D = diag((1-w)/w), so d = damping on the equality row IS w = 1/(1+damping).
    The paper's own L657-668 frames D as the Tikhonov regulariser of that Schur
    complement. Measured at the config's settings (thr 1e-4,
    damping 1e-3): the shared-trajectory pair reads cos min 0.999996 mean
    0.9999999 over 32 toy steps with the mapping, min -0.663 mean 0.622
    without it (subsume/check_row7_damping_as_D.py reproduces both).
    """
    if kw.get("omega_equality") is None:
        kw["omega_equality"] = 1.0
    return VSJ(weights, capacity, n_items, program=PROGRAM, metric=METRIC,
               metric_mu=metric_mu, omega_mu=omega_mu, thr=thr, damping=damping,
               omega_inequality=OMEGA, **kw)
