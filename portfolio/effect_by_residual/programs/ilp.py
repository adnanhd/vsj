"""Integer Linear Program solver."""

from typing import Callable, Optional

import numpy as np
from numpy.typing import NDArray

from .base import Goal, Program


class ILP(Program):
    """Integer Linear Program: min/max c^T x s.t. Fx = b, x in {0,1}^n.

    Stores constraint matrix F and RHS b needed by EBR.

    Parameters
    ----------
    F : NDArray[np.float64], shape (nV, nE)
        Equality constraint matrix. Stored on the instance as ``self.A_eq``.
    b : NDArray[np.float64], shape (nV,)
        RHS of equality constraints. Stored on the instance as ``self.b_eq``.
    fn : callable
        ``fn(c: NDArray[np.float64]) -> NDArray[np.float64]`` mapping cost vector to solution.
    goal : "minimize" or "maximize"
    """

    def __init__(
        self,
        F: NDArray[np.float64],
        b: NDArray[np.float64],
        fn: Callable[[NDArray[np.float64]], NDArray[np.float64]],
        *,
        goal: Goal = "minimize",
    ):
        self.A_eq = F
        self.b_eq = b
        # No inequality rows or explicit bounds (equality-constrained, {0,1}).
        self.A_ub: Optional[NDArray[np.float64]] = None
        self.b_ub: Optional[NDArray[np.float64]] = None
        self.bounds: Optional[NDArray[np.float64]] = None
        super().__init__(fn=fn, goal=goal)
