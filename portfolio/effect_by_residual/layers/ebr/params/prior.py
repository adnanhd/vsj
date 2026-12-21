"""VSJ prior ``P``, the factor ``Pi`` multiplies in ``J = Pi P``.

The prior belongs to the program:
:meth:`~effect_by_residual.programs.base.Program.prior_jacobian` returns it at
``(s*, z)`` over the metric inverse the backward resolved -- the same ``M``
that sits inside ``Pi`` -- and that is ``-M^-1`` to minimize, ``+M^-1`` to
maximize, unless the program supplies a matrix of its own. Euclidean ``M = I``
gives the STE prior ``P = -I``, a program Hessian the OptNet prior
``P = -H^-1``.

:func:`prior_from_solver` is the independent reading of the same quantity: it
takes ``M`` from the program's own Hessian and ignores any configured metric,
so the two can be held against each other. Either way ``P`` is the
unconstrained argmin sensitivity: every constraint enters through ``Pi``, none
through ``P``.

Not every method has one. :data:`Track` is that distinction, and it is the one
axis of the operator that is not a matrix.
"""

from typing import Literal, Optional, cast

import numpy as np
from numpy.typing import NDArray

from ....programs.base import Program

#: Which of the paper's two constructions a configuration is.
#:
#: ``"jacobian"`` is Section 4.1: the method states a prior surrogate Jacobian,
#: VSJ corrects it to ``J = Pi P``, and a covector is pulled back through it as
#: ``w J``.
#:
#: ``"vjp"`` is Section 4.2: the method propagates its own update ``g`` and is
#: assigned no explicit prior, so the operator is the projection alone and it
#: acts on that update from the left, ``g* = Pi g``.  The two differ in more
#: than the missing factor: ``Pi`` is self-adjoint under ``M`` and not under the
#: identity, so ``Pi g`` and ``w J`` coincide at ``M = I`` and part at every
#: other metric.  Only the left form keeps the paper's own invariance,
#: ``F g = 0 => g* = g``, at a metric that is not the identity.
Track = Literal["jacobian", "vjp"]


def _to_numpy(H: object) -> NDArray[np.float64]:
    """Dense float64 array from a numpy or (cpu) torch Hessian."""
    if hasattr(H, "detach"):  # torch tensor
        H = H.detach().cpu().numpy()
    return np.asarray(H, dtype=np.float64)


def _solver_hessian(
    solver: Program, s_star: Optional[NDArray[np.float64]]
) -> Optional[NDArray[np.float64]]:
    """The solver's own Hessian ``M`` as a dense array, or ``None`` if it has
    none.

    Read from ``solver.hessian`` only: a QP's ``hessian`` ignores ``s*``
    (constant ``Q``); the interior-point programs evaluate it at ``s*``; a plain
    LP defines no ``hessian`` (or one that cannot be evaluated) -> ``None``.
    """
    hessian = getattr(solver, "hessian", None)
    if not callable(hessian):
        return None
    try:
        H = hessian(s_star)
    except (TypeError, ValueError, NotImplementedError):
        return None
    if H is None:
        return None
    return _to_numpy(H)


def prior_from_solver(
    solver: Program, sign: float, s_star: Optional[NDArray[np.float64]], n: int
) -> NDArray[np.float64]:
    """``P = sign * M^-1`` built from the solver's OWN curvature (dense).

    ``M`` is taken from ``solver.hessian`` (never a passed metric): a program
    with no positive Hessian -- an exact or linear LP -- has ``M = I`` so
    ``P = sign * I`` (the STE corner); a QP's constant Hessian ``Q`` gives
    ``P = sign * Q^-1``; a regularized barrier / entropy program's Hessian at
    ``s*`` gives ``P = sign * H(s*)^-1``. Falls back to ``M = I`` whenever the
    program exposes no usable Hessian. Carries no ``partition``: this is the
    undivided prior, and the constraints compose onto it separately as
    ``J = Pi P``.
    """
    H = _solver_hessian(solver, s_star)
    if H is None:
        return sign * np.eye(n)
    # cast: H is float64 (via _to_numpy) and inv keeps it; the stubs widen to floating[Any]
    return cast("NDArray[np.float64]", sign * np.linalg.inv(H))


__all__ = ["Track", "prior_from_solver"]
