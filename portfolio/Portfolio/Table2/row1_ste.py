"""Row 1 -- Straight-Through Estimator.   (P, M, Omega) = (-I, I, 0)

No regulariser, so the prior is asserted and not derived. Omega = 0 sends every
d_i to infinity, F stays empty, Pi = I and J = P = -I. Bit-identical arms, and
the only row that reproduces to 0.00% on this problem too.
"""

import numpy as np
import torch

from ._common import _SolverArm, blocks
from Trainer.EbR_models import EbR
from effect_by_residual.programs import LP


class STE(_SolverArm):
    """Straight-Through Estimator: (P, M, Omega) = (-I, I, 0).

    The LP forward with the identity backward. Omega = 0 drops every
    certificate row, so the projector is the identity and the update passes
    through untouched.

    The forward is the LINEAR program -- max price.x over sum(x) <= 1, x >= 0 --
    and not ``exact_solver``, even though the exact solver is the cheaper call
    and was what this cell first used. The exact solver carries the risk cone
    ``x'Sigma x <= gamma``; the VSJ arm this row is read against carries none,
    because the training forward is the linear relaxation. Pairing a cone
    forward against a linear one measured 0.89 relative in test_abs_regret and
    a 40x gap in test_mse: the two arms were fitting different problems. Regret
    is still scored on the cone by both, which is the eval both share.
    """

    def __init__(self, net, exact_solver, cov, gamma, lr=1e-1, l1_weight=1e-5,
                 max_epochs=30, seed=20, scheduler=False, **kwd):
        super().__init__(net, exact_solver, cov, gamma, lr, l1_weight,
                         max_epochs, seed, scheduler)
        from effect_by_residual.programs import LP

        n = np.asarray(cov, dtype=np.float64).shape[0]
        G, h = blocks(n)
        self._lp = LP(A_ub=G, b_ub=h, bounds=(0, None), goal="maximize",
                      backend="scipy")

    def _decision(self, y_hat):
        z = y_hat.detach().cpu().numpy()
        rows = z if z.ndim > 1 else z[None]
        sol = np.stack([np.asarray(self._lp(r), dtype=float) for r in rows])
        sol = torch.as_tensor(sol.reshape(y_hat.shape), dtype=y_hat.dtype,
                              device=y_hat.device)
        # Straight-through: the value is the solver's, the gradient is the
        # identity, which is what writing it as y_hat + (sol - y_hat).detach()
        # gets without a custom autograd Function.
        return y_hat + (sol - y_hat).detach()


PROGRAM = "lp"
PRIOR   = "-I"
METRIC  = "I"
OMEGA   = 0   # omega_ub = omega_eq = 0: F stays empty, Pi = I
TRIPLE  = (PRIOR, METRIC, OMEGA)


def vendor(net, exact_solver, cov, gamma, **kw):
    return STE(net, exact_solver, cov=cov, gamma=gamma, **kw)


def vsj(net, exact_solver, cov, gamma, **kw):
    return EbR(net, exact_solver, cov=cov, gamma=gamma, program=PROGRAM, metric=METRIC,
               omega_inequality=OMEGA, omega_equality=OMEGA, **kw)
