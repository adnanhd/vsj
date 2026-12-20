"""VSJ solver and null-space re-exports."""

# Re-export solvers so `from vsj.jacobians import *` gets everything
from .algo import vsj_algo
from .dual import vsj_dual
from .linalg import vsj_linalg
from .nullspace import (
    build_cycle_basis,
    null_space_projection,
    null_space_projector_diagonal,
    sparse_null_space_projection,
    spectral_normalize,
)

__all__ = [
    # Solvers
    "vsj_algo",
    "vsj_dual",
    "vsj_linalg",
    # Alpha strategies
    "null_space_projector_diagonal",
    "null_space_projection",
    "spectral_normalize",
]
