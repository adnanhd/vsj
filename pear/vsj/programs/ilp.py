"""Integer Linear Program solver."""

from typing import Callable, Optional

from .._typing import NDArray
from .base import Goal, Program


class ILP(Program):
    """Integer Linear Program: min/max c^T x s.t. Fx = b, x in {0,1}^n.

    Stores constraint matrix F and RHS b needed by VSJ.

    Parameters
    ----------
    F : NDArray, shape (nV, nE)
        Equality constraint matrix. Stored on the instance as ``self.A_eq``.
    b : NDArray, shape (nV,)
        RHS of equality constraints. Stored on the instance as ``self.b_eq``.
    fn : callable
        ``fn(c: NDArray) -> NDArray`` mapping cost vector to solution.
    goal : "minimize" or "maximize"
    """

    def __init__(
        self,
        F: NDArray,
        b: NDArray,
        fn: Callable[[NDArray], NDArray],
        *,
        goal: Goal = "minimize",
    ):
        self.A_eq = F
        self.b_eq = b
        # No inequality rows or explicit bounds (equality-constrained, {0,1}).
        self.A_ub: Optional[NDArray] = None
        self.b_ub: Optional[NDArray] = None
        self.bounds: Optional[NDArray] = None
        super().__init__(fn=fn, goal=goal)
