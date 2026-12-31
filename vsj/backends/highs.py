"""HiGHS warm-start LP backend."""

from typing import Literal, Optional

import highspy
import numpy as np
from numpy.typing import NDArray

Goal = Literal["minimize", "maximize"]

_INF = 1e20


class HiGHSModel:
    """Persistent HiGHS model for warm-started LP solves.

    Builds the model (F, b, bounds) once. Each ``solve(c)`` changes the
    cost vector and re-solves from the previous basis.

    Parameters
    ----------
    F : NDArray[np.float64], shape (nV, nE)
        Equality constraint matrix.
    b : NDArray[np.float64], shape (nV,)
        RHS of equality constraints.
    goal : "minimize" or "maximize"
    bounds : NDArray[np.float64], shape (nE, 2)
        Per-variable bounds. Column 0 = lower, column 1 = upper.
        Use -inf/inf for unbounded.
    """

    def __init__(
        self,
        F: NDArray[np.float64],
        b: NDArray[np.float64],
        goal: Goal = "maximize",
        bounds: Optional[NDArray[np.float64]] = None,
    ):
        nV, nE = F.shape
        self._nE = nE
        self._idx = np.arange(nE, dtype=np.int32)
        self._h = highspy.Highs()
        self._h.silent()

        if bounds is None:
            bounds = np.broadcast_to([[0.0, 1.0]], (nE, 2))
        lo = np.where(np.isfinite(bounds[:, 0]), bounds[:, 0], -_INF).astype(np.float64)
        hi = np.where(np.isfinite(bounds[:, 1]), bounds[:, 1], _INF).astype(np.float64)
        self._h.addVars(nE, lo, hi)

        # Cost-flip for the minimizing backend: maximize c^T x is solved as
        # minimize -c^T x. This is the objective direction, not the Jacobian
        # orientation goal_sign -- it is HiGHSModel-internal warm-start state.
        self._cost_sign = -1 if goal == "maximize" else 1
        for i in range(nV):
            nz = np.nonzero(F[i])[0].astype(np.int32)
            self._h.addRow(b[i], b[i], len(nz), nz, F[i, nz])

    def solve(self, c: NDArray[np.float64]) -> NDArray[np.float64]:
        """Change costs and re-solve (warm-start from previous basis)."""
        self._h.changeColsCost(
            self._nE, self._idx, self._cost_sign * c.astype(np.float64)
        )
        self._h.run()
        x = np.array(self._h.getSolution().col_value)
        snapped = np.round(x)
        # Snap solver noise off integral vertices; fractional vertices must
        # come back untouched -- rounding them would be infeasible.
        if np.max(np.abs(x - snapped)) <= 1e-9:
            x = snapped
        return x.astype(c.dtype)
