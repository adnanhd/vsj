"""Effect-All: uniform off-diagonal Jacobian gradient estimation layer.

J = diag(sign) + off-diag(-sign * beta)

Forward pass: solver(x).
Backward pass: dL/dx = sign * (dL/dy + beta * (mean(dL/dy) - dL/dy))
"""

from typing import Any, Optional, Tuple, Union

import numpy as np
import torch
from numpy.typing import NDArray

from effect_by_residual.layers.base import (
    FixedJacobianLayer,
    _make_solver_functor,
    _vectorize,
    apply_fn,
)
from effect_by_residual.programs import BIP, Program, goal_sign

_ARGMAX = BIP(goal="maximize")


# ---------------------------------------------------------------------------
# Jacobian builder
# ---------------------------------------------------------------------------


def effectall_jacobian(
    nE: int, beta: float = 1.0, *, sign: float = 1.0
) -> torch.Tensor:
    """Effect-All Jacobian: uniform mean coupling.

    ``J[i, j] = sign * beta / nE`` for ``i != j`` and
    ``J[i, i] = sign * ((1 - beta) + beta / nE)``.

    This matches the PyTorch EffectAllFn backward pass:
    ``g_out = sign * (g + beta * (mean(g) - g))``, i.e. each coordinate is
    pulled toward the mean gradient with strength ``beta``.

    Parameters
    ----------
    nE : int
        Number of edges / decision variables.
    beta : float
        Coupling strength toward the mean (>= 0).
    sign : float
        Diagonal sign: ``+1`` for maximize and ``-1`` for minimize. Pass
        ``goal_sign(solver.goal)`` directly when calling from a layer that owns a
        :class:`Program`.

    Returns
    -------
    J : torch.Tensor, shape (nE, nE), dtype float64
    """
    J = torch.full((nE, nE), sign * beta / nE, dtype=torch.float64)
    J.fill_diagonal_(sign * ((1.0 - beta) + beta / nE))
    return J


# ---------------------------------------------------------------------------
# PyTorch
# ---------------------------------------------------------------------------


def _effectall_grad(
    g: torch.Tensor, beta: float, sign: float, dim: int
) -> torch.Tensor:
    """Effect-All gradient: J^T @ g = sign * (g + beta * (mean(g) - g))."""
    out = g + beta * (g.mean(dim=dim, keepdim=True) - g) if beta != 0.0 else g
    return sign * out


class EffectAllFn(torch.autograd.Function):
    """Solver with Effect-All gradient estimation.

    Forward: y = solver(x)
    Backward: dL/dx = sign * (dL/dy + beta * (mean(dL/dy) - dL/dy)) / partition

    diagonal=sign, off-diagonal=-sign*beta
    """

    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        beta: float,
        solver: Program,
        dim: int = -1,
        partition: float = 1.0,
    ) -> torch.Tensor:
        ctx.beta = beta
        ctx.sign = goal_sign(solver.goal)
        ctx.dim = dim
        ctx.partition = partition
        c_np = x.detach().cpu().numpy()
        s_np = _vectorize(solver, c_np)
        return torch.from_numpy(s_np).to(x.device, x.dtype)

    @staticmethod
    def backward(
        ctx: Any, grad_output: torch.Tensor
    ) -> Tuple[torch.Tensor, None, None, None, None]:
        g = _effectall_grad(grad_output, ctx.beta, ctx.sign, ctx.dim) / ctx.partition
        return g, None, None, None, None


def effectall(
    logits: torch.Tensor,
    beta: float = 0.0,
    solver: Program = _ARGMAX,
    dim: int = -1,
    partition: float = 1.0,
) -> torch.Tensor:
    """Apply Effect-All gradient estimation.

    Args:
        logits: Input tensor.
        beta: Off-diagonal magnitude (>= 0).
        solver: LP solver (default: unconstrained argmax).
        dim: Dimension for argmax.
        partition: Gradient scaling factor.
    """
    return apply_fn(EffectAllFn, logits, beta, solver, dim, partition)


class EffectAll(FixedJacobianLayer):
    """Effect-All layer with uniform off-diagonal Jacobian.

    The Jacobian is fixed and computed once.

    Args:
        beta: Off-diagonal magnitude (>= 0).
        solver: LP solver (default: unconstrained argmax).
        dim: Dimension for argmax.
        partition: Gradient scaling factor.
    """

    #: Narrows the inherited solver union to the Program this layer needs.
    solver: Program

    def __init__(
        self,
        beta: float = 0.0,
        solver: Program = _ARGMAX,
        dim: int = -1,
        partition: float = 1.0,
        observe_every: int = 1,
    ) -> None:
        super().__init__(solver, partition=partition, observe_every=observe_every)
        self.beta = beta
        self.dim = dim

    def jacobian(
        self, z: Optional[Union[int, NDArray[np.float64], torch.Tensor]] = None
    ) -> torch.Tensor:
        """Effect-All Jacobian: ``sign * (I + beta * off-diag) / partition``.

        Accepts the uniform ``jacobian(z)`` form (z=None / int / array);
        the result is z-independent so all three produce the same J.
        """
        nE = self._resolve_nE(z)
        return (
            effectall_jacobian(nE, self.beta, sign=goal_sign(self.solver.goal))
            / self.partition
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return effectall(
            x,
            beta=self.beta,
            solver=self.solver,
            dim=self.dim,
            partition=self.partition,
        )

    def extra_repr(self) -> str:
        return f"beta={self.beta}, partition={self.partition}, dim={self.dim}"


#: Decorator factory: ``@effectall_functor(**kwargs) def my_solver(z): ...``
effectall_functor = _make_solver_functor(EffectAll)


__all__ = [
    "EffectAll",
    "EffectAllFn",
    "effectall",
    "effectall_functor",
    "effectall_jacobian",
]
