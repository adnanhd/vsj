"""RHS / constraint duality of the EbR layer: the RHS-sensitivity backward
(:mod:`.sensitivity`), the vertex basis that carries ``dL/dA`` and the KKT
checks (:mod:`.basis`), and the per-call constraints both of them read
(:mod:`.parametrized`)."""

from .basis import augmented_basis, basis_vjp, check_optimality
from .parametrized import (
    ParametrizedConstraints,
    basis_gradient,
    call_constraints,
    check_batch,
    parametrized_solve,
    require_standard_form,
    rhs_gradient,
)
from .sensitivity import certificate_lift, rhs_sensitivity, validate_rhs_map

__all__ = [
    "ParametrizedConstraints",
    "augmented_basis",
    "basis_vjp",
    "rhs_sensitivity",
    "call_constraints",
    "certificate_lift",
    "check_batch",
    "check_optimality",
    "basis_gradient",
    "parametrized_solve",
    "require_standard_form",
    "rhs_gradient",
    "validate_rhs_map",
]
