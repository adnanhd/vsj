"""Row 2 -- Sparsemax / Euclidean cost prior.   (P, M, Omega) = (-Q^-1, Q, I)

R = mu/2 ||s||^2 with Q = mu I fixed: the forward is the QP at Q = mu I and
the twin reads M = Q, the program's own Hessian, so P = -Q^-1 = -(1/mu) I.
Pi_M does not see a scalar in M, so the direction is the orthogonal projector
either way; M = Q adds the 1/mu the vendor's backward carries because qpth
differentiates the map it solves. At metric "I" the twin returned Pi g at
cos 1.0 but magnitude exactly mu x the vendor's (measured at mu = 10 on the
preflight toy); the lead decided vendor parity INCLUDING magnitude. This row
and the Euclidean cost prior stay one cell and not two: sparsemax IS that
projection.

QPTL and KKT ride along on this row because both are the same corner: QPTL is
the qpth arm of the QP that Sparsemax is at mu = 1, and KKT is the cvxpylayers
arm of the same program (``regularizer='squared'``). Neither is a Table 2 row of
its own and no cell runs either.
"""

import numpy as np

from Trainer.PO_modelsSP import baseline
from ._common import _SolverArm, blocks, _no_equalities
from Trainer.EbR_models import EbR
from effect_by_residual.programs import QP


class QPTL(_SolverArm):
    """Quadratic Regularization: (P, M, Omega) = (-Q^-1, Q, I).

    Q = mu*I over the budget and box rows, differentiated through the KKT system
    by qpth. Distinct from predopt's DCOL cell, which penalises the NORM rather
    than its square and so differentiates a second-order cone.
    """

    def __init__(self, net, exact_solver, cov, gamma, lr=1e-1, l1_weight=1e-5,
                 max_epochs=30, seed=20, scheduler=False, mu=1.0, **kwd):
        super().__init__(net, exact_solver, cov, gamma, lr, l1_weight,
                         max_epochs, seed, scheduler)
        from effect_by_residual.layers.qptl import QPTL as _QPTL

        n = np.asarray(cov, dtype=np.float64).shape[0]
        A, b = _no_equalities(n)
        G, h = blocks(n)
        self.comblayer = _QPTL(A, b, G, h, mu=mu)

    def _decision(self, y_hat):
        # qpth minimises; the portfolio maximises, so the sense rides on the cost.
        return self.comblayer(-y_hat)


class Sparsemax(QPTL):
    """Sparsemax: (P, M, Omega) = (-I, I, I).

    The Euclidean projection of the predicted price onto the budget polytope,
    which is the quadratic program above; at mu = 1 it is sparsemax exactly, and
    the config's mu moves BOTH arms of a pair together so the pair still solves
    one program. mu is threaded through, not pinned: this class used to swallow
    it into **kwd and hand QPTL a hardcoded 1.0, so the configTable2 cell paired
    the vendor's QP at mu = 1 against the twin's QP at metric_mu = 10
    (measured: fwd 2.736e-01 ref / 6.138e-01 init before the thread).
    """

    def __init__(self, net, exact_solver, cov, gamma, lr=1e-1, l1_weight=1e-5,
                 max_epochs=30, seed=20, scheduler=False, mu=1.0, **kwd):
        super().__init__(net, exact_solver, cov, gamma, lr=lr, l1_weight=l1_weight,
                         max_epochs=max_epochs, seed=seed, scheduler=scheduler, mu=mu)


class KKT(QPTL):
    """Implicit KKT Differentiation: (P, M, Omega) = (-H_f^-1, H_f, I).

    The table gives implicit KKT differentiation one row and names DCOL, OptNet
    and QPTL as three implementations of it. This is the cvxpylayers arm of that
    row on the SAME quadratic program the QPTL cell solves with qpth, so the two
    vendors bracket one configuration from two libraries.
    """

    def __init__(self, net, exact_solver, cov, gamma, lr=1e-1, l1_weight=1e-5,
                 max_epochs=30, seed=20, scheduler=False, mu=1.0, **kwd):
        baseline.__init__(self, net, exact_solver, cov, gamma, lr, l1_weight,
                          max_epochs, seed, scheduler)
        from effect_by_residual.layers.dcol import DCOL as _DCOL

        n = np.asarray(cov, dtype=np.float64).shape[0]
        A, b = _no_equalities(n)
        G, h = blocks(n)
        self.comblayer = _DCOL(A, b, G, h, mu=mu, regularizer="squared")

    def _decision(self, y_hat):
        return self.comblayer(-y_hat.cpu()).to(y_hat.device)


PROGRAM = "qp"
PRIOR   = "-Q^-1"
METRIC  = "Q"   # the QP's own Hessian, Q = metric_mu * I: build_metric hands
                # the layer forward.metric, and P = -M^-1 follows, so the
                # backward carries the vendor's 1/mu
OMEGA   = 1   # omega_ub = 1: every active row is hard, d = 0
TRIPLE  = (PRIOR, METRIC, OMEGA)


def vendor(net, exact_solver, cov, gamma, *, mu=1.0, **kw):
    return Sparsemax(net, exact_solver, cov=cov, gamma=gamma, mu=mu, **kw)


def vsj(net, exact_solver, cov, gamma, *, metric_mu=1.0, **kw):
    return EbR(net, exact_solver, cov=cov, gamma=gamma, program=PROGRAM, metric=METRIC,
               metric_mu=metric_mu, omega_inequality=OMEGA, **kw)
