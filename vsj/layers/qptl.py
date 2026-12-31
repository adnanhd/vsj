"""QPTL: differentiable LP relaxation via :mod:`qpth`.

Adds a quadratic regularizer ``mu * ||x||^2`` to make the LP strictly
convex, then solves via ``qpth``'s QP solver and differentiates
through the resulting KKT conditions.

Requires the ``native`` extra::

    pip install 'vsj[native]'

Without it, importing this module raises a clean ``ModuleNotFoundError``
on the top-level ``qpth`` import.
"""

from typing import Optional, cast

import numpy as np
import torch
from numpy.typing import NDArray
from qpth.qp import QPFunction

from .base import DifferentiableSolverLayer


class QPTL(DifferentiableSolverLayer):
    """QP-based differentiable solver via qpth.

    Solves ``min c^T x + mu * x^T x`` subject to ``A x = b``,
    ``G x <= h`` and, when ``nonneg``, ``x >= 0``. If ``G`` and ``h``
    are ``None``, the inequality constraint defaults to ``x <= 1``.

    Args:
        A: Equality constraint matrix, shape (m, n).
        b: Equality RHS, shape (m,).
        G: Inequality constraint matrix, shape (p, n), optional.
        h: Inequality RHS, shape (p,), optional.
        mu: Quadratic regularization strength.
        nonneg: Whether to add the ``x >= 0`` rows. True is the usual
            case, where ``x`` indicates a decision. A program over FREE
            variables — the vertex-space dual shortest path, whose ``x``
            are potentials rather than indicators — has no such sign
            condition, and imposing one silently solves a different
            problem: paired against the configuration for that program
            it read a cosine of 0.79 rather than 1.
    """

    def __init__(
        self,
        A: NDArray[np.float64],
        b: NDArray[np.float64],
        G: Optional[NDArray[np.float64]] = None,
        h: Optional[NDArray[np.float64]] = None,
        mu: float = 1e-6,
        nonneg: bool = True,
    ):
        super().__init__(solver=None)  # type: ignore[arg-type]
        n = A.shape[1]

        if G is not None:
            assert h is not None
            G_user = G.astype(np.float32)
            h_user = h.astype(np.float32)
        else:
            G_user = np.eye(n, dtype=np.float32)
            h_user = np.ones(n, dtype=np.float32)
        if nonneg:
            G_user = np.concatenate((-np.eye(n, dtype=np.float32), G_user))
            h_user = np.concatenate((np.zeros(n, dtype=np.float32), h_user))

        self.register_buffer("Q", mu * torch.eye(n).float())
        self.register_buffer("A_t", torch.from_numpy(A.astype(np.float32)))
        self.register_buffer("b_t", torch.from_numpy(b.astype(np.float32)))
        self.register_buffer("G_ineq", torch.from_numpy(G_user))
        self.register_buffer("h_ineq", torch.from_numpy(h_user))
        self._qp = QPFunction()
        self.mu = mu

    def forward(self, c: torch.Tensor) -> torch.Tensor:
        """Solve regularized QP and return optimal solution.

        Args:
            c: Cost vector, shape (B, n).

        Returns:
            Solution tensor, shape (B, n).
        """
        return cast(
            torch.Tensor,
            self._qp(self.Q, c, self.G_ineq, self.h_ineq, self.A_t, self.b_t),
        )

    def extra_repr(self) -> str:
        return f"mu={self.mu}"


__all__ = ["QPTL"]
