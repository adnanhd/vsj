"""Gurobi backend — requires the ``[gurobi]`` extra.

This module is imported by :mod:`effect_by_residual.backends` ONLY when
``importlib.util.find_spec("gurobipy")`` returns a real module spec.
The ``import gurobipy`` line below is therefore unconditional; if the
optional dep is not installed the module is never imported in the
first place, and users without ``[gurobi]`` see a friendly error from
:func:`effect_by_residual.backends.unknown_backend_error` instead of
a stack trace at LP-construction time.

Concrete LP / MILP / QP / MIQP implementations are TODO. The skeleton
below registers the import and exposes ``solve_lp`` /
``solve_milp`` entry points that raise a clear error pointing at the
follow-up. PRs welcome.
"""

from typing import Optional

import gurobipy  # noqa: F401  -- top-level import; gated by find_spec
import numpy as np
from numpy.typing import NDArray

_NOT_IMPLEMENTED = (
    "The Gurobi backend skeleton is registered (gurobipy is importable) "
    + "but the {kind} solve path has not been wired up yet. Use "
    + "``backend='highs'`` or ``backend='scipy'`` for now, or contribute "
    + "an implementation."
)


def solve_lp(
    c: NDArray[np.float64],
    *,
    A_eq: Optional[NDArray[np.float64]] = None,
    b_eq: Optional[NDArray[np.float64]] = None,
    A_ub: Optional[NDArray[np.float64]] = None,
    b_ub: Optional[NDArray[np.float64]] = None,
    bounds: Optional[NDArray[np.float64]] = None,
    goal: str = "minimize",
) -> NDArray[np.float64]:
    raise NotImplementedError(_NOT_IMPLEMENTED.format(kind="LP"))


def solve_milp(
    c: NDArray[np.float64],
    *,
    A_eq: Optional[NDArray[np.float64]] = None,
    b_eq: Optional[NDArray[np.float64]] = None,
    A_ub: Optional[NDArray[np.float64]] = None,
    b_ub: Optional[NDArray[np.float64]] = None,
    bounds: Optional[NDArray[np.float64]] = None,
    integrality: Optional[NDArray[np.float64]] = None,
    goal: str = "minimize",
) -> NDArray[np.float64]:
    raise NotImplementedError(_NOT_IMPLEMENTED.format(kind="MILP"))
