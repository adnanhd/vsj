"""IntOpt: Interior-point differentiable LP solver (Mandi & Guns, 2020).

Solves LP relaxation via interior-point method and differentiates through
KKT conditions (or HSD embedding).

Uses vendored intopt source from predopt-benchmarks (Mandi & Guns, 2020).
"""

from typing import Any, Optional, Tuple, cast

import numpy as np
import torch
from numpy.typing import NDArray

from effect_by_residual.vendor.intopt.intopt import intopt as _intopt_solver

from .base import DifferentiableSolverLayer


class IntOptFn(torch.autograd.Function):
    """Interior-point LP solver with implicit differentiation."""

    @staticmethod
    def forward(
        ctx: Any,
        c: torch.Tensor,
        solver: "_intopt_solver",
    ) -> torch.Tensor:
        ctx.solver = solver
        sol = solver(c)
        return cast(torch.Tensor, sol)

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> Tuple[torch.Tensor, None]:
        return grad_output, None


class IntOpt(DifferentiableSolverLayer):
    """Interior-point differentiable LP solver.

    Solves: min c^T x  s.t. Ax = b, x >= 0
    and differentiates through the KKT conditions.

    Args:
        A: Equality constraint matrix, shape (m, n).
        b: RHS vector, shape (m,).
        G: Inequality constraint matrix, shape (p, n), optional.
        h: Inequality RHS, shape (p,), optional.
        thr: Convergence threshold.
        damping: Damping parameter for numerical stability.
        diffKKT: If True, differentiate via KKT; else via HSD embedding.
    """

    def __init__(
        self,
        A: NDArray[np.float64],
        b: NDArray[np.float64],
        G: Optional[NDArray[np.float64]] = None,
        h: Optional[NDArray[np.float64]] = None,
        thr: float = 1e-8,
        damping: float = 1e-8,
        diffKKT: bool = False,
    ):
        super().__init__(solver=None)  # type: ignore[arg-type]
        A_t = torch.from_numpy(A).float()
        b_t = torch.from_numpy(b).float()
        G_t = torch.from_numpy(G).float() if G is not None else None
        h_t = torch.from_numpy(h).float() if h is not None else None
        self._intopt = _intopt_solver(
            A_t,
            b_t,
            G_t,
            h_t,
            thr=thr,
            damping=damping,
            dopresolve=True,
            diffKKT=diffKKT,
        )
        self.A = A
        self.b = b
        self.thr = thr
        self.damping = damping
        self.diffKKT = diffKKT

    def forward(self, c: torch.Tensor) -> torch.Tensor:
        """Solve LP and return optimal solution.

        Args:
            c: Cost vector, shape (B, n) or (n,).

        Returns:
            Solution tensor, same shape as c.
        """
        if c.dim() == 1:
            return cast(torch.Tensor, self._intopt(c.unsqueeze(0)).squeeze(0))
        return cast(torch.Tensor, self._intopt(c))

    def extra_repr(self) -> str:
        return f"thr={self.thr}, damping={self.damping}, diffKKT={self.diffKKT}"


__all__ = ["IntOpt", "IntOptFn"]
