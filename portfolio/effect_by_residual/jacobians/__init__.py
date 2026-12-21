"""EBR solver and null-space re-exports."""

# Re-export solvers so `from effect_by_residual.jacobians import *` gets everything
from .algo import effect_by_residual_algo
from .dual import effect_by_residual_dual
from .linalg import effect_by_residual_linalg
from .nullspace import (
    build_cycle_basis,
    null_space_projection,
    null_space_projector_diagonal,
    sparse_null_space_projection,
    spectral_normalize,
)

__all__ = [
    # Solvers
    "effect_by_residual_algo",
    "effect_by_residual_dual",
    "effect_by_residual_linalg",
    # Alpha strategies
    "null_space_projector_diagonal",
    "null_space_projection",
    "spectral_normalize",
]
