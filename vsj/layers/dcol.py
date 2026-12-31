"""DCOL: Differentiable Convex Optimization Layer.

Wraps :mod:`cvxpylayers` to differentiate through a regularized LP.
The LP is made strictly convex by adding a quadratic or entropic
regularizer; gradients then come from implicit differentiation of
KKT conditions inside cvxpy.

Requires the ``native`` extra::

    pip install 'vsj[native]'

Without it, importing this module raises a clean ``ModuleNotFoundError``
on the top-level ``cvxpy`` / ``cvxpylayers`` imports.
"""

from typing import Any, Dict, Optional, cast

import cvxpy as cp
import numpy as np
import torch
from cvxpylayers.torch import CvxpyLayer
from numpy.typing import NDArray

from .base import DifferentiableSolverLayer


class DCOL(DifferentiableSolverLayer):
    """Differentiable Convex Optimization Layer via cvxpylayers.

    Adds a regularizer to make the LP strictly convex, then differentiates
    through the KKT conditions.

    Solves ``min c^T x + mu * R(x)`` subject to ``A x = b``,
    ``G x <= h``, ``x >= 0``. If ``G`` and ``h`` are ``None``, the
    inequality constraint is omitted. ``R(x)`` is one of

    ``"quadratic"``
        the NORM ``||x||_2``, which is predopt's DCOL cell and a
        second-order cone, not a QP;
    ``"squared"``
        the squared norm ``(1/2)||x||^2``, the QP ``Q = mu*I``. This is
        the program the implicit-KKT row of the paper's table states,
        so it is the cvxpylayers arm to read that row against: paired
        with ``"quadratic"`` instead, the two differentiate different
        cones and disagree by ~0.58 relative where this agrees to
        diffcp's own accuracy;
    ``"entropic"``
        ``-sum(x*log(x))``, the entropy-regularized simplex.

    Args:
        A: Equality constraint matrix, shape (m, n).
        b: Equality RHS, shape (m,).
        G: Inequality constraint matrix, shape (p, n), optional.
        h: Inequality RHS, shape (p,), optional.
        mu: Regularization strength.
        regularizer: ``"quadratic"``, ``"squared"`` or ``"entropic"``.
        nonneg: Whether to impose ``x >= 0``; see the note on the
            constraint list. False for a free-variable program.
        solver_args: Passed to the cvxpylayers call. The entropic
            objective is an exponential cone, and as the predicted costs
            grow over training the default iteration budget stops
            reaching a solution -- a mid-run "re-formulate your problem
            so it is always solvable" failure rather than a bad answer.
            Raising ``max_iters`` there keeps the vendor arm alive.
    """

    def __init__(
        self,
        A: NDArray[np.float64],
        b: NDArray[np.float64],
        G: Optional[NDArray[np.float64]] = None,
        h: Optional[NDArray[np.float64]] = None,
        mu: float = 1e-6,
        regularizer: str = "quadratic",
        solver_args: Optional[Dict[str, Any]] = None,
        nonneg: bool = True,
    ):
        super().__init__(solver=None)  # type: ignore[arg-type]
        self.A_np = A
        self.b_np = b
        self.G_np = G
        self.h_np = h
        self.mu = mu
        self.regularizer = regularizer
        self.solver_args = dict(solver_args or {})
        self.nonneg = nonneg
        self._layer: Optional["CvxpyLayer"] = None

    def _make_layer(self, n: int) -> "CvxpyLayer":
        """Build cvxpy problem and wrap as CvxpyLayer."""
        c_param = cp.Parameter(n)
        x = cp.Variable(n)
        # x >= 0 belongs to a program whose variables INDICATE a decision. One
        # over free variables -- the vertex-space dual shortest path, whose x
        # are potentials -- has no sign condition, and adding one solves a
        # different problem rather than failing.
        constraints = [x >= 0] if self.nonneg else []
        # A program with no equality block reaches here with a (0, n) matrix --
        # the portfolio's budget is an inequality, so it has none -- and cvxpy
        # rejects a zero-row constraint outright ("Invalid dimensions (0, n)")
        # rather than treating it as vacuous. Omitting it is what it means.
        if self.A_np is not None and np.shape(self.A_np)[0] > 0:
            constraints.append(self.A_np @ x == self.b_np)
        # Same zero-row story as the equality block above: a program with no
        # inequality row reaches here with a (0, n) G, which cvxpy rejects.
        if self.G_np is not None and np.shape(self.G_np)[0] > 0:
            constraints.append(self.G_np @ x <= self.h_np)

        if self.regularizer == "quadratic":
            objective = cp.Minimize(c_param @ x + self.mu * cp.pnorm(x, p=2))
        elif self.regularizer == "squared":
            objective = cp.Minimize(c_param @ x + 0.5 * self.mu * cp.sum_squares(x))
        elif self.regularizer == "entropic":
            objective = cp.Minimize(c_param @ x - self.mu * cp.sum(cp.entr(x)))
        else:
            raise ValueError(f"Unknown regularizer: {self.regularizer!r}")

        problem = cp.Problem(objective, constraints)
        return CvxpyLayer(problem, parameters=[c_param], variables=[x])

    def forward(self, c: torch.Tensor) -> torch.Tensor:
        """Solve regularized LP and return optimal solution.

        Args:
            c: Cost vector, shape (B, n) or (n,).

        Returns:
            Solution tensor, same shape as c.
        """
        if self._layer is None:
            self._layer = self._make_layer(c.shape[-1])
        (sol,) = self._layer(c, solver_args=self.solver_args)
        return cast(torch.Tensor, sol)

    def extra_repr(self) -> str:
        return f"mu={self.mu}, regularizer={self.regularizer!r}"


__all__ = ["DCOL"]
