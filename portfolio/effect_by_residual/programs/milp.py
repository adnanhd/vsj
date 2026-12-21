"""Mixed-Integer Linear Program — explicit per-variable integrality mask.

A MILP differs from a continuous :class:`~effect_by_residual.programs.lp.LP`
only by the ``integrality`` array: ``integrality[i] == 1`` forces the
``i``-th variable to take integer values; ``integrality[i] == 0`` leaves
it continuous. Same scipy.optimize-style argument shape otherwise.

Used as the parent of :class:`~effect_by_residual.programs.ilp.ILP`
(all-integer) — a future BIP refactor may also subclass MILP for the
constrained-binary case.
"""

from functools import partial
from typing import Callable, Optional

import numpy as np
from numpy.typing import NDArray

from ..backends.scipy import solve_milp
from .base import BoundsInput, Goal
from .lp import LP


class MILP(LP):
    """Mixed-integer linear program with explicit ``integrality`` mask.

    Solves ``min/max c^T x  s.t.  A_eq x = b_eq, A_ub x <= b_ub,
    bounds[:, 0] <= x <= bounds[:, 1]`` with
    ``x[i] in Z`` for every ``i`` where ``integrality[i] == 1``.

    Parameters
    ----------
    integrality : NDArray[np.float64], shape (nE,)
        Per-variable integrality flag: 0 = continuous, 1 = integer.
        Required and stored on ``self.integrality``.
    A_eq, b_eq, A_ub, b_ub : optional
        Linear constraint matrices and right-hand sides
        (scipy.optimize.linprog convention).
    goal : "minimize" or "maximize"
    bounds : scalar, list, or (nE, 2) array
        Variable bounds. Default ``(None, None)`` (unbounded).
    backend : "scipy"
        Currently only ``scipy.optimize.milp`` is wired up. HiGHS
        native MIP is staged but not yet plumbed.
    """

    def __init__(
        self,
        integrality: NDArray[np.float64],
        A_eq: Optional[NDArray[np.float64]] = None,
        b_eq: Optional[NDArray[np.float64]] = None,
        A_ub: Optional[NDArray[np.float64]] = None,
        b_ub: Optional[NDArray[np.float64]] = None,
        *,
        goal: Goal = "minimize",
        bounds: BoundsInput = (None, None),
        backend: str = "scipy",
    ):
        if A_eq is not None:
            nE = A_eq.shape[1]
        elif A_ub is not None:
            nE = A_ub.shape[1]
        else:
            nE = len(integrality)
        integrality = np.asarray(integrality, dtype=np.int64)
        if integrality.shape != (nE,):
            raise ValueError(
                f"integrality must have shape ({nE},); got {integrality.shape}"
            )
        self.integrality = integrality
        super().__init__(
            A_eq=A_eq,
            b_eq=b_eq,
            A_ub=A_ub,
            b_ub=b_ub,
            goal=goal,
            bounds=bounds,
            backend=backend,
        )

    def _build_solver_fn(
        self, goal: Goal, backend: str
    ) -> Callable[[NDArray[np.float64]], NDArray[np.float64]]:
        """Route to ``scipy.optimize.milp`` with the integrality mask."""
        if backend != "scipy":
            raise ValueError(
                f"Unknown MILP backend: {backend!r}. Only 'scipy' is "
                + f"supported in this version."
            )
        return partial(
            solve_milp,
            A_eq=self.A_eq,
            b_eq=self.b_eq,
            A_ub=self.A_ub,
            b_ub=self.b_ub,
            bounds=self.bounds,
            integrality=self.integrality,
            goal=goal,
        )
