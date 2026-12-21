"""Effect-by-Residual (EbR): certificate-weighted partial projection.

A single class :class:`EffectByResidual` carries the backward. Per sample it
is the VSJ Jacobian (Eq.14)

    ``J = Pi_{M,Omega} P``,
    ``Pi_{M,Omega} = I - M^-1 F^T (F M^-1 F^T + D)^-1 F``,

with ``F`` the program's active constraint rows, ``M`` the metric, and ``P``
the program's own unconstrained argmin sensitivity -- ``-M^-1 / partition`` to
minimize and ``+M^-1 / partition`` to maximize, unless the program supplies a
matrix of its own (every constraint enters through ``Pi``, none through
``P``).  The damping
``D = Gamma^-1`` is diagonal and read off the certificate -- the program's own
when it declares a ``self_certificate``, its LP relaxation's otherwise --
``d = (1 - omega)/omega = (r + mu)/y`` per row from the multiplier ``y``, the
residual ``r`` and the smoothing ``mu``: an equality row at ``omega_eq = 1``
has ``d = 0`` and is deleted exactly, and takes the same ``(r + mu)/y``
quotient off its own dual when no weight names it; a slack row has
``d -> inf`` and passes through untouched.
The class docstring carries the parameter semantics and the org doc the
theory.  The free-standing helper ``ebr`` provides the function form.

Package layout: :mod:`.layer` (the class and the function form ``ebr``),
:mod:`.configuration` (the resolved axes both of them hand to the forward, and
the solve itself), :mod:`.params` (one module per axis: metric, omega,
prior, projector, smoothing), :mod:`.backward` (the dense Jacobian and the
accessors that read it), :mod:`.fast_paths` (the torch-family forward, solved
on the cost's own device), :mod:`.duality` (the RHS sensitivity, the vertex
basis carrying ``dL/dA`` and the KKT checks, and the per-call constraints both
of those read), :mod:`.autograd` (the two autograd Functions: Eq.14 alone, and
Eq.14 plus the repo's extensions of it; each forward solves and saves the cost
and the solution, and each backward differentiates on the cost's own device).
"""

from ..base import _make_solver_functor
from .duality import rhs_sensitivity, validate_rhs_map  # noqa: F401
from .layer import EffectByResidual, ebr
from .params.metric import Metric, MetricName, resolved_metric  # noqa: F401
from .params.omega import (  # noqa: F401
    CertificateError,
    CertificateSolver,
    normalize_constraints,
    solve_certificate,
)
from .params.projector import certificate_D, projector_K, projector_Pi  # noqa: F401
from .params.smoothing import _cycle_laplacian, build_smoothing_kernels  # noqa: F401

# Short-form aliases.
EbR = EffectByResidual
EBR = EffectByResidual

#: ``ebr_functor(my_lp, mu=0.1)`` wraps an LP/ILP solver with the EbR backward.
ebr_functor = _make_solver_functor(EffectByResidual)


__all__ = [
    # Canonical unified class
    "EffectByResidual",
    "EbR",
    "EBR",
    # Function form and the projector machinery
    "ebr",
    "ebr_functor",
    "projector_Pi",
    "projector_K",
    "certificate_D",
    "solve_certificate",
    "CertificateError",
]
