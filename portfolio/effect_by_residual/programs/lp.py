"""Linear Program: ``min/max c^T x s.t. A_eq x = b_eq, A_ub x <= b_ub, x in bounds``.

This is the canonical LP solver class. Variables are continuous unless
the bounds and integrality of subclasses say otherwise (see
:class:`~effect_by_residual.programs.ilp.ILP`,
:class:`~effect_by_residual.programs.bip.BIP`,
:class:`~effect_by_residual.programs.milp.MILP`).

Argument shape mirrors :func:`scipy.optimize.linprog` — ``A_eq, b_eq,
A_ub, b_ub, bounds`` — so a user familiar with scipy can swap LPs with
no translation overhead.
"""

import types
from functools import partial
from typing import Callable, Literal, Optional

import numpy as np
from numpy.typing import NDArray

from .. import backends
from ..backends import BACKENDS, unknown_backend_error
from ..backends.highs import HiGHSModel
from ..backends.highs_retry import linprog_highs
from .base import BoundsInput, Goal, Program, _normalize_bounds

Backend = Literal["highs", "scipy"]


def _scipy_lp(
    c: NDArray[np.float64],
    *,
    A_eq: Optional[NDArray[np.float64]],
    b_eq: Optional[NDArray[np.float64]],
    A_ub: Optional[NDArray[np.float64]],
    b_ub: Optional[NDArray[np.float64]],
    bounds: NDArray[np.float64],
    goal: Goal,
) -> NDArray[np.float64]:
    """scipy.optimize.linprog wrapper accepting both equality and inequality."""
    sign = -1.0 if goal == "maximize" else 1.0
    res = linprog_highs(
        sign * c,
        A_eq=A_eq,
        b_eq=b_eq,
        A_ub=A_ub,
        b_ub=b_ub,
        bounds=bounds.tolist(),
    )
    if res.x is None or res.status != 0:
        raise ValueError(f"LP infeasible or unbounded: {res.message}")
    x = np.asarray(res.x)
    snapped = np.round(x)
    # Snap solver noise off integral vertices (the combinatorial case);
    # fractional vertices must come back untouched -- rounding them would
    # return an infeasible point.
    if np.max(np.abs(x - snapped)) <= 1e-9:
        x = snapped
    result: NDArray[np.float64] = x.astype(c.dtype)
    return result


class LP(Program):
    """Linear program with equality and/or inequality constraints.

    Solves ``min/max c^T x  s.t.  A_eq x = b_eq, A_ub x <= b_ub,
    bounds[:, 0] <= x <= bounds[:, 1]``.

    Parameters
    ----------
    A_eq : NDArray[np.float64], shape (nV, nE), optional
        Equality constraint matrix. Stored as ``self.A_eq``.
    b_eq : NDArray[np.float64], shape (nV,), optional
        Equality RHS. Stored as ``self.b_eq``.
    A_ub : NDArray[np.float64], shape (mV, nE), optional
        Inequality constraint matrix. Stored as ``self.A_ub``.
    b_ub : NDArray[np.float64], shape (mV,), optional
        Inequality RHS. Stored as ``self.b_ub``.
    goal : "minimize" or "maximize"
    bounds : scalar (lo, hi), list of (lo, hi) per variable, or (nE, 2) array
        Variable bounds. Default ``(0, 1)``. Use ``None`` for unbounded.
    backend : "highs" or "scipy"
        ``"highs"`` uses a persistent HiGHS model with warm-starting
        (equality-only). ``"scipy"`` uses ``scipy.optimize.linprog``
        cold-start; required when ``A_ub`` / ``b_ub`` are present.

    Notes
    -----
    The HiGHS warm-start path currently supports only equality
    constraints. When ``A_ub`` / ``b_ub`` is given the solver auto-falls
    back to ``"scipy"``.
    """

    def __init__(
        self,
        A_eq: Optional[NDArray[np.float64]] = None,
        b_eq: Optional[NDArray[np.float64]] = None,
        A_ub: Optional[NDArray[np.float64]] = None,
        b_ub: Optional[NDArray[np.float64]] = None,
        *,
        goal: Goal = "minimize",
        bounds: BoundsInput = (0, 1),
        backend: str = "highs",
    ):
        if A_eq is None and A_ub is None:
            raise ValueError(
                "LP requires at least one of A_eq / A_ub. For the "
                + "constraint-free argmax/argmin case use BIP instead."
            )
        self.A_eq = A_eq
        self.b_eq = b_eq
        self.A_ub = A_ub
        self.b_ub = b_ub
        ref = A_eq if A_eq is not None else A_ub
        assert ref is not None  # guaranteed by the A_eq/A_ub check above
        nE = ref.shape[1]
        self.bounds = _normalize_bounds(bounds, nE)
        self.backend = backend

        fn = self._build_solver_fn(goal, backend)
        super().__init__(fn=fn, goal=goal)

    def _build_solver_fn(
        self, goal: Goal, backend: str
    ) -> Callable[[NDArray[np.float64]], NDArray[np.float64]]:
        """Resolve ``backend`` to a ``c -> s`` callable.

        Subclasses override to dispatch to their own solver families
        (e.g. :class:`MILP` routes through ``scipy.optimize.milp``).
        """
        has_ineq = self.A_ub is not None
        if backend == "highs" and not has_ineq:
            assert self.A_eq is not None and self.b_eq is not None
            self._model = HiGHSModel(
                F=self.A_eq, b=self.b_eq, goal=goal, bounds=self.bounds
            )
            return self._model.solve
        if backend in ("highs", "scipy"):
            # HiGHS warm-start path doesn't yet plumb A_ub; route to scipy.
            # One entrypoint for every scipy case: uniform keyword names, so
            # per-call overrides (b_eq=..., A_eq=...) work via the partial.
            return partial(
                _scipy_lp,
                A_eq=self.A_eq,
                b_eq=self.b_eq,
                A_ub=self.A_ub,
                b_ub=self.b_ub,
                bounds=self.bounds,
                goal=goal,
            )
        if backend in BACKENDS:
            # Optional backend (gurobi / scip) registered behind find_spec.
            # BACKENDS membership implies ``backends/__init__`` imported the
            # module behind its gate, so it is read off the package -- no
            # import happens here.
            backend_mod: types.ModuleType
            if backend == "gurobi":
                backend_mod = backends.gurobi
            elif backend == "scip":
                backend_mod = backends.scip
            else:  # pragma: no cover  -- defensive; BACKENDS only adds these
                raise unknown_backend_error(backend)
            return partial(
                backend_mod.solve_lp,
                A_eq=self.A_eq,
                b_eq=self.b_eq,
                A_ub=self.A_ub,
                b_ub=self.b_ub,
                bounds=self.bounds,
                goal=goal,
            )
        raise unknown_backend_error(backend)
