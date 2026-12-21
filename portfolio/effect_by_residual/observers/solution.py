"""Solution-level observers — invoked manually with ground truth + cost.

Layer hooks fire automatically with what the layer has on hand
(``J`` from forward, ``grad`` from backward). They cannot supply the
ground-truth solution ``s_star`` or the cost vector ``c`` that
solution-quality metrics need. This module provides observers driven
by manual ``update(...)`` calls in the training loop instead.

Three metrics replicate the pre-0.6 ``SolutionMonitor`` (with the
single-class state split into one observer per metric):

- :class:`RegretObserver` — relative-cost regret
  ``(c^T s_hat − c^T s*) / |c^T s*|``.
- :class:`FeasibilityObserver` — equality-constraint residual
  ``‖F s_hat − b‖``.
- :class:`IntegralityGapObserver` — distance from binary
  ``mean(min(|s_hat|, |1 − s_hat|))``.

Usage
-----

.. code-block:: python

    regret = RegretObserver()
    feas = FeasibilityObserver(F=A_eq, b=b_eq)
    gap = IntegralityGapObserver()
    for x, y, c in loader:
        s_hat = layer(x).detach().cpu().numpy()
        s_star = y.cpu().numpy()
        cost = c.cpu().numpy()
        regret.update(s_hat=s_hat, s_star=s_star, cost=cost)
        feas.update(s_hat=s_hat)
        gap.update(s_hat=s_hat)
    regret.snapshot()  # {"count", "max", "min", "mean", "var", "history"}
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..programs.base import Goal, goal_sign
from .base import SolutionObserver


class RegretObserver(SolutionObserver):
    """Relative-cost regret: the signed suboptimality of ``s_hat`` against
    the optimum ``s*``, normalized by ``|c^T s*|``, oriented so that a worse
    decision reads positive under either goal.

    For ``goal="minimize"`` this is ``(c^T s_hat - c^T s*) / |c^T s*|``
    (a costlier decision is positive regret); for ``goal="maximize"`` the
    sign is flipped so a lower-value decision is positive regret. The
    orientation is ``-goal_sign(goal)``.

    Skips updates when the optimal cost is below ``zero_tol`` (avoids
    division by zero on degenerate problems).
    """

    name = "regret"

    def __init__(
        self, zero_tol: float = 1e-10, goal: Goal = "minimize", **kwargs: Any
    ) -> None:
        super().__init__(**kwargs)
        self._zero_tol = zero_tol
        self._goal = goal

    def update(
        self,
        *,
        s_hat: NDArray[np.float64],
        s_star: NDArray[np.float64],
        cost: NDArray[np.float64],
    ) -> None:
        opt = float(np.dot(cost, s_star))
        if abs(opt) < self._zero_tol:
            return
        hat = float(np.dot(cost, s_hat))
        # minimize: regret = (hat - opt); maximize: regret = (opt - hat).
        # Both are -goal_sign(goal) * (hat - opt).
        self._record(-goal_sign(self._goal) * (hat - opt) / abs(opt))


class FeasibilityObserver(SolutionObserver):
    """Equality-constraint residual ``‖F s_hat − b‖``.

    Pass the constraint matrix ``F`` (typically ``solver.A_eq``) and
    the RHS ``b`` (``solver.b_eq``) at construction.
    """

    name = "feasibility"

    def __init__(
        self, F: NDArray[np.float64], b: NDArray[np.float64], **kwargs: Any
    ) -> None:
        super().__init__(**kwargs)
        # Copy: asarray would alias a float64 input, letting later caller-side
        # mutation silently change the residuals this observer reports.
        self._F = np.array(F, dtype=float)
        self._b = np.array(b, dtype=float)

    def update(self, *, s_hat: NDArray[np.float64]) -> None:
        self._record(float(np.linalg.norm(self._F @ s_hat - self._b)))


class IntegralityGapObserver(SolutionObserver):
    """Distance from binary: ``mean(min(|s|, |1 − s|))``.

    Zero when ``s_hat`` is binary (every component in ``{0, 1}``);
    larger values flag fractional / continuous solutions.
    """

    name = "integrality_gap"

    def update(self, *, s_hat: NDArray[np.float64]) -> None:
        s = np.asarray(s_hat, dtype=float)
        self._record(float(np.mean(np.minimum(np.abs(s), np.abs(1.0 - s)))))
