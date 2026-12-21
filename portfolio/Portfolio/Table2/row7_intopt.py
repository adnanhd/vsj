"""Row 7 -- Log-barrier reached through predopt's HSD interior-point solver.

    TRIPLE  (P, M, Omega) = (-M^-1, diag(z/x) at the thr-stopped iterate, I)
    OMEGA the cell runs: adaptive, omega_inequality=cert with omega_mu=0

Same corner as row 5, a different implementation. M is the solver's own stopped
iterate, not a closed form.

WHERE OMEGA COMES FROM HERE, AND WHY IT IS NOT A FREE CHOICE. standardizeLP
appends one slack VARIABLE per inequality row; that variable and its reduced
cost are r = x_s/tau and lambda = z_s/tau, so at mu = 0

    d = (r + mu)/lambda = x_s/z_s

the slack's own barrier curvature. Measured on this problem:
F M^-1 F' = G Mx^-1 G' + x_s/z_s, the second term 100% of the Schur complement
where the budget is slack and 0.0% where it binds.

OMEGA_MU IS WHAT BROKE THIS ROW. predopt's EbR wrapper defaults omega_mu to 0.1
and passes it straight into EffectByResidual, overriding the intopt
configuration's own mu = 0.0. On a binding budget the carried slack is ~7e-06,
four orders smaller, so d stopped depending on the program. Measured on 8 live
instances, vendor |g|inf = 1.8954e-05:

    omega_mu   cos       |g_vsj|inf
    0.1        0.42847   3.972e-02      <- the shipped default, 2100x too large
    1e-2       0.43444   3.983e-03
    1e-3       0.49117   4.091e-04
    1e-4       0.81254   5.172e-05
    1e-6       0.99769   1.895e-05
    0          0.99747   1.895e-05

The cell runs omega_mu = 0. Knapsack is insensitive to it -- 0.99867 at every
value -- because its capacity enters as the equality block.

THE CLI PATH NEVER CALLS SUBSUME. ``vsj`` is what the runner builds from
arguments; ``corner_subsume`` reads the shipped table, where 'intopt' is
omega_inequality=None with mu=0.0. Neither is the TRIPLE's strict I, and the two can
drift apart without anything saying so.

EQ. 8 AGAINST EQ. 12. The vendor's published default is the Eq. 12 self-dual
backward, measurably NOT in the image of the projection: ||F J||_inf ~ 1e2
against 1e-13 for Eq. 8. The cell runs diffKKT=True.
"""
import numpy as np

from ._common import _SolverArm, blocks, _no_equalities
from Trainer.EbR_models import EbR


class IntOpt(_SolverArm):
    """IntOpt (HSD log-barrier): (P, M, Omega) =
    (-H_log^-1, H_log, I).

    ``optimizer_module`` records that IntOpt cannot run on Portfolio, and on the
    risk-capped cone it cannot: an interior-point LP has nowhere to put
    x'Sigma x <= gamma. Over the linear blocks the training forward actually
    uses, it runs -- which is the same feasible set its VSJ twin projects
    through, so the pair is well posed even though neither arm sees the cap.

    Same log-barrier corner as :class:`LogBarrier` above, reached through
    predopt's HSD interior-point solver rather than the clean cvxpy argmax; the
    two rows measure one operator against two vendors.
    """

    def __init__(self, net, exact_solver, cov, gamma, lr=1e-1, l1_weight=1e-5,
                 max_epochs=30, seed=20, scheduler=False, thr=0.1, diffKKT=False,
                 damping=1e-2, **kwd):
        super().__init__(net, exact_solver, cov, gamma, lr, l1_weight,
                         max_epochs, seed, scheduler)
        from effect_by_residual.layers.intopt import IntOpt as _IntOpt

        n = np.asarray(cov, dtype=np.float64).shape[0]
        A, b = _no_equalities(n)
        G, h = blocks(n)
        self.comblayer = _IntOpt(A, b, G, h, thr=thr, damping=damping, diffKKT=diffKKT)

    def _decision(self, y_hat):
        return self.comblayer(-y_hat)


PROGRAM = "interior_point"
PRIOR   = "-M^-1"
METRIC  = "H_IP"   # diag(nu/s) at the thr-stopped iterate
OMEGA   = 1   # omega_ub = 1: every active row is hard, d = 0
TRIPLE  = (PRIOR, METRIC, OMEGA)


def vendor(net, exact_solver, cov, gamma, *, thr=1e-4, damping=1e-3, **kw):
    kw.setdefault("diffKKT", True)
    return IntOpt(net, exact_solver, cov=cov, gamma=gamma, thr=thr,
                  damping=damping, **kw)


def vsj(net, exact_solver, cov, gamma, *, metric_mu=1.0, omega_mu=0.0,
        thr=1e-4, damping=1e-3, **kw):
    """Omega = I on both blocks -- the paper's own setting.

    Portfolio carries no equality block at all (`_common._no_equalities`; the
    budget is an inequality), so omega_equality is inert here either way.

    The residual against the vendor is NOT the damping: swept over
    damping 1e-3 .. 0 it does not move (constant grad max|d| = 1.112e-05,
    forward 2.84e-08 throughout). It is the vendor's own violation of the
    paper's Local Feasibility Characterization, F J = 0. Per sample, deg16,
    batch 8, live instances, damping = 0:

        i          0         1         2         3         4         5         6         7
        max|d|  6.05e-08  6.63e-09  3.73e-06  8.11e-09  2.75e-08  1.11e-05  5.38e-08  1.12e-06
        |F gv|  6.05e-08  6.63e-09  3.73e-06  8.11e-09  2.75e-08  1.11e-05  5.38e-08  1.12e-06
        |F gj|  9.79e-14  3.84e-13  8.85e-12  4.37e-14  6.62e-14  3.22e-21  1.61e-13  3.30e-12

    8/8 the arm-to-arm gap equals the vendor's infeasibility to every digit. The
    batch cosine reads 0.787 because sample 5 carries 98% of the vendor's
    gradient as an infeasible component; per sample the median cos is 0.99997.
    """
    return EbR(net, exact_solver, cov=cov, gamma=gamma, program=PROGRAM,
               metric=METRIC, metric_mu=metric_mu, omega_mu=omega_mu, thr=thr,
               damping=damping, omega_inequality=OMEGA, omega_equality=1.0, **kw)
