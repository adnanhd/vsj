"""Conic programs — base class + SOCP and SDP scaffolds.

Conic programs generalise :class:`~effect_by_residual.programs.lp.LP`
and :class:`~effect_by_residual.programs.interior.QP` by replacing the
linear-/quadratic-objective + linear-constraints structure with a
*conic* feasibility region:

    min / max  c^T x   s.t.   x ∈ K

where ``K`` is a product of cones. The two most common choices are
the second-order cone (SOCP) and the positive-semidefinite cone (SDP).

Concrete differentiable solvers for SOCP / SDP would ride on top of
``cvxpy`` + ``cvxpylayers`` (for KKT-based gradients) and are out of
scope for the current LP-family rename. The classes below define the
API surface so users can discover the planned hierarchy and import
paths; instantiation currently raises
:class:`NotImplementedError`.
"""

from abc import abstractmethod
from typing import Any, List, Optional

import numpy as np
from numpy.typing import NDArray

from .base import Goal, Program

_CONIC_NOT_IMPLEMENTED = (
    "{cls} is a public-API scaffold. Conic-program backends "
    + "(``cvxpy`` + ``cvxpylayers`` for differentiable training) are "
    + "planned for a follow-up; for now use ``LP`` / ``QP`` for the "
    + "linear / quadratic special cases."
)


class ConicProgram(Program):
    """Abstract base for conic optimization programs.

    Subclasses (:class:`SOCP`, :class:`SDP`) declare specific cone
    structure. The only attribute on this base is ``self.goal``;
    concrete subclasses add their own constraint
    matrices and cone-membership data.
    """

    @abstractmethod
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        raise NotImplementedError(
            _CONIC_NOT_IMPLEMENTED.format(cls=type(self).__name__)
        )


class SOCP(ConicProgram):
    """Second-Order Cone Program (scaffold).

    A SOCP minimizes ``c^T x`` subject to a list of second-order cone
    constraints ``||A_i x + b_i||_2 <= c_i^T x + d_i`` and optional
    linear equality / inequality constraints.

    Currently raises :class:`NotImplementedError` on instantiation;
    will be backed by ``cvxpy`` + ``cvxpylayers`` in a future release.
    """

    def __init__(
        self,
        c: Optional[NDArray[np.float64]] = None,
        soc_constraints: Optional[List[Any]] = None,
        A_eq: Optional[NDArray[np.float64]] = None,
        b_eq: Optional[NDArray[np.float64]] = None,
        *,
        goal: Goal = "minimize",
    ):
        raise NotImplementedError(
            _CONIC_NOT_IMPLEMENTED.format(cls=type(self).__name__)
        )


class SDP(ConicProgram):
    """Semi-Definite Program (scaffold).

    An SDP minimizes ``trace(C @ X)`` over symmetric ``X`` subject to
    ``trace(A_i @ X) = b_i`` and ``X ⪰ 0``.

    Currently raises :class:`NotImplementedError` on instantiation;
    will be backed by ``cvxpy`` + ``cvxpylayers`` in a future release.
    """

    def __init__(
        self,
        C: Optional[NDArray[np.float64]] = None,
        A_list: Optional[List[Any]] = None,
        b: Optional[NDArray[np.float64]] = None,
        *,
        goal: Goal = "minimize",
    ):
        raise NotImplementedError(
            _CONIC_NOT_IMPLEMENTED.format(cls=type(self).__name__)
        )
