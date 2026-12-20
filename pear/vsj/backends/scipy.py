"""Scipy LP / MILP backend (cold-start via scipy.optimize)."""

from typing import Any, List, Literal, Optional

import numpy as np
from scipy.optimize import (
    Bounds,
    LinearConstraint,
    linprog,
    milp,
)

from .._typing import NDArray

Goal = Literal["minimize", "maximize"]


def _snap_integral(x: NDArray, dtype: Any) -> NDArray:
    """Snap solver noise off integral vertices (the combinatorial case);
    fractional vertices must come back untouched -- rounding them would
    return an infeasible point."""
    snapped = np.round(x)
    if np.max(np.abs(x - snapped)) <= 1e-9:
        x = snapped
    result: NDArray = x.astype(dtype)
    return result


def _minimize_lp(
    c: NDArray,
    F: NDArray,
    b: NDArray,
    bounds: NDArray,
) -> NDArray:
    """Minimize c^T s  s.t. Fs = b, bounds[:, 0] <= s <= bounds[:, 1]."""
    res = linprog(c, A_eq=F, b_eq=b, bounds=bounds.tolist(), method="highs")
    if res.x is None:
        raise ValueError(f"LP infeasible or unbounded: {res.message}")
    return _snap_integral(np.asarray(res.x), c.dtype)


def _maximize_lp(
    c: NDArray,
    F: NDArray,
    b: NDArray,
    bounds: NDArray,
) -> NDArray:
    """Maximize c^T s  s.t. Fs = b, bounds[:, 0] <= s <= bounds[:, 1]."""
    res = linprog(-c, A_eq=F, b_eq=b, bounds=bounds.tolist(), method="highs")
    if res.x is None:
        raise ValueError(f"LP infeasible or unbounded: {res.message}")
    return _snap_integral(np.asarray(res.x), c.dtype)


def solve_lp(
    c: NDArray,
    F: NDArray,
    b: NDArray,
    goal: Goal = "minimize",
    bounds: Optional[NDArray] = None,
) -> NDArray:
    """Solve LP via scipy: min/max c^T s  s.t. Fs = b, bounds.

    Parameters
    ----------
    bounds : NDArray, shape (nE, 2), optional
        Per-variable bounds. Column 0 = lower, column 1 = upper.
        Defaults to [[0, 1]] broadcast to all variables.
    """
    if bounds is None:
        nE = len(c)
        bounds = np.broadcast_to([[0.0, 1.0]], (nE, 2))
    if goal == "maximize":
        return _maximize_lp(c=c, F=F, b=b, bounds=bounds)
    else:
        return _minimize_lp(c=c, F=F, b=b, bounds=bounds)


def _milp_constraints(
    A_eq: Optional[NDArray],
    b_eq: Optional[NDArray],
    A_ub: Optional[NDArray],
    b_ub: Optional[NDArray],
) -> List[Any]:
    """Build a list of ``LinearConstraint`` for ``scipy.optimize.milp``.

    scipy.milp uses lower/upper bounds per row. Equality is encoded as
    ``b_eq <= A x <= b_eq``; inequality as ``-inf <= A x <= b_ub``.
    """
    constraints: List[Any] = []
    if A_eq is not None and b_eq is not None:
        constraints.append(LinearConstraint(A_eq, lb=b_eq, ub=b_eq))
    if A_ub is not None and b_ub is not None:
        constraints.append(LinearConstraint(A_ub, lb=-np.inf, ub=b_ub))
    return constraints


def solve_milp(
    c: NDArray,
    *,
    A_eq: Optional[NDArray] = None,
    b_eq: Optional[NDArray] = None,
    A_ub: Optional[NDArray] = None,
    b_ub: Optional[NDArray] = None,
    bounds: NDArray,
    integrality: NDArray,
    goal: Goal = "minimize",
) -> NDArray:
    """Solve a (mixed-)integer LP via ``scipy.optimize.milp``.

    Parameters
    ----------
    c : NDArray (nE,)
        Objective coefficients.
    A_eq, b_eq, A_ub, b_ub : optional
        Linear equality / inequality constraints.
    bounds : NDArray (nE, 2)
        Per-variable bounds.
    integrality : NDArray (nE,)
        0 = continuous, 1 = integer (any value), 2 = "semicontinuous"
        (scipy convention). For BIP / IP set ``integrality == 1`` and
        ``bounds == [0, 1]``.
    goal : "minimize" or "maximize"
    """
    sign = -1.0 if goal == "maximize" else 1.0
    res = milp(
        c=sign * c.astype(np.float64),
        constraints=_milp_constraints(A_eq, b_eq, A_ub, b_ub),
        bounds=Bounds(lb=bounds[:, 0], ub=bounds[:, 1]),
        integrality=integrality,
    )
    if not res.success:
        raise RuntimeError(f"scipy.optimize.milp failed: {res.message}")
    return _snap_integral(np.asarray(res.x), c.dtype)
