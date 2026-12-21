"""Binary Integer Program — argmax/argmin one-hot solver.

A *binary integer program* (BIP) restricts every variable to ``{0, 1}``.
This module implements the *constraint-free* case, where the only
implicit constraint is ``sum(x) == 1`` (one-hot output): the solution
to ``argmax_x c^T x`` over the simplex vertices is the one-hot vector
at ``argmax(c)``. Thus the ``BIP()`` solver is a closed-form fast path
for an otherwise NP-hard problem class.

For binary integer programs *with* explicit constraints (``A_eq x = b``,
``A_ub x <= b``), use the upcoming general MIP solvers via the same
class with non-trivial constraint matrices, or the standalone
:class:`~effect_by_residual.programs.ilp.ILP` wrapper for arbitrary
combinatorial solvers.
"""

import numpy as np
from numpy.typing import NDArray

from .base import Goal, Program


def _one_hot_argmax(c: NDArray[np.float64]) -> NDArray[np.float64]:
    return np.asarray(np.eye(len(c), dtype=c.dtype)[np.argmax(c)])


def _one_hot_argmin(c: NDArray[np.float64]) -> NDArray[np.float64]:
    return np.asarray(np.eye(len(c), dtype=c.dtype)[np.argmin(c)])


class BIP(Program):
    """Constraint-free binary integer program: argmin/argmax over ``{0,1}^nE``.

    Solves ``argmax_x c^T x`` (or ``argmin``) over one-hot vectors via
    ``np.argmax`` / ``np.argmin``. This is the closed-form solution to
    the simplex-vertex case of a binary integer program.

    Parameters
    ----------
    goal : "minimize" or "maximize"
    """

    def __init__(self, goal: Goal = "maximize"):
        fn = _one_hot_argmax if goal == "maximize" else _one_hot_argmin
        super().__init__(fn, goal=goal)
