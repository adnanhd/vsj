"""CustomSolver — the loosest solver contract.

A ``CustomSolver`` is anything callable from a cost vector to a solution
vector. It carries **no** notion of optimization direction (no
``goal`` / ``sign``): this is the type for arbitrary user-supplied
solvers (Dijkstra, Hungarian, learned heuristics, …) where direction may
not even be a meaningful concept.

Layers and losses that genuinely only need ``solver(c)`` (Monte-Carlo /
least-squares / unscented numerical differentiation, IMLE, DPO, …) take
``CustomSolver`` as their parameter type. Layers that additionally need
``solver.goal`` (STE, EffectAll, DBB, SPO+, FY, CachingPO,
IdentityUpdate) take :class:`~effect_by_residual.programs.base.Program`.
Layers that need full constraint structure (EBR) take
:class:`~effect_by_residual.programs.lp.LP`.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
from numpy.typing import NDArray


class CustomSolver:
    """Wrap any ``fn(c: NDArray[np.float64]) -> NDArray[np.float64]`` as a Solver.

    Parameters
    ----------
    fn : callable
        ``fn(c)`` returns a solution given a cost vector. The output
        shape and dtype are entirely defined by ``fn``; ``CustomSolver``
        is a transparent passthrough.

    Examples
    --------
    >>> from effect_by_residual.programs import CustomSolver
    >>> import numpy as np
    >>> argmax = CustomSolver(fn=lambda c: np.eye(len(c))[np.argmax(c)])
    >>> argmax(np.array([1.0, 3.0, 2.0]))
    array([0., 1., 0.])
    """

    def __init__(
        self, fn: Callable[[NDArray[np.float64]], NDArray[np.float64]]
    ) -> None:
        self._fn = fn

    def __call__(
        self, c: NDArray[np.float64], **solver_kwargs: object
    ) -> NDArray[np.float64]:
        # Per-call keyword overrides (e.g. b_eq=..., endpoints) pass through
        # to fn; solvers that accept none keep the plain fn(c) contract.
        if solver_kwargs:
            return self._fn(c, **solver_kwargs)
        return self._fn(c)
