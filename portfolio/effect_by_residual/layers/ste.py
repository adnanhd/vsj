"""Straight-Through Estimator (STE) layer.

J = sign * I. Equivalent to EffectByResidual with omega_eq=omega_ub=0.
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


def ste_jacobian(nE: int, sign: float = 1.0) -> torch.Tensor:
    """STE Jacobian: ``sign * I``.

    Parameters
    ----------
    nE : int
        Number of edges / decision variables.
    sign : float
        Diagonal sign: ``+1`` for maximize and ``-1`` for minimize. Pass
        ``goal_sign(solver.goal)`` directly when calling from a layer that owns a
        :class:`Program`.

    Returns
    -------
    J : torch.Tensor, shape (nE, nE), dtype float64
    """
    return sign * torch.eye(nE, dtype=torch.float64)


# ---------------------------------------------------------------------------
# PyTorch
# ---------------------------------------------------------------------------


class StraightThroughEstimatorFn(torch.autograd.Function):
    """Solver with Straight-Through Estimator gradient.

    Forward: y = solver(x)
    Backward: dL/dx = sign * dL/dy / partition
    """

    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        solver: Program,
        partition: float = 1.0,
    ) -> torch.Tensor:
        ctx.solver = solver
        ctx.partition = partition
        c_np = x.detach().cpu().numpy()
        s_np = _vectorize(solver, c_np)
        return torch.from_numpy(s_np).to(x.device, x.dtype)

    @staticmethod
    def backward(
        ctx: Any, grad_output: torch.Tensor
    ) -> Tuple[torch.Tensor, None, None]:
        return goal_sign(ctx.solver.goal) * grad_output / ctx.partition, None, None


# Short-form alias for the canonical autograd.Function.
STEFn = StraightThroughEstimatorFn


def ste(
    logits: torch.Tensor,
    solver: Program = _ARGMAX,
    partition: float = 1.0,
) -> torch.Tensor:
    """Apply STE gradient estimation.

    Args:
        logits: Input tensor.
        solver: ``Program`` whose ``goal`` gives the gradient sign.
        partition: Gradient scaling factor.
    """
    return apply_fn(StraightThroughEstimatorFn, logits, solver, partition)


class StraightThroughEstimator(FixedJacobianLayer):
    """Straight-Through Estimator layer.

    The Jacobian (``sign / partition * I``) is shape-dependent — it
    needs ``nE`` to materialise the identity. The forward dispatches
    to :class:`StraightThroughEstimatorFn` (closed-form sign-scaling
    backward); call :meth:`jacobian(nE)` directly when an explicit J
    matrix is needed.

    Args:
        solver: ``Program`` (default: unconstrained argmax via ``BIP``).
        partition: Gradient scaling factor.
    """

    #: Narrows the inherited solver union to the Program this layer needs.
    solver: Program

    def __init__(
        self,
        solver: Program = _ARGMAX,
        partition: float = 1.0,
        observe_every: int = 1,
    ) -> None:
        super().__init__(solver, partition=partition, observe_every=observe_every)

    def jacobian(
        self, z: Optional[Union[int, NDArray[np.float64], torch.Tensor]] = None
    ) -> torch.Tensor:
        """STE Jacobian: ``sign * I / partition``.

        Accepts the uniform ``jacobian(z)`` form (z=None / int / array);
        the result is z-independent so all three produce the same J.
        """
        nE = self._resolve_nE(z)
        return ste_jacobian(nE, sign=goal_sign(self.solver.goal)) / self.partition

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return ste(x, solver=self.solver, partition=self.partition)

    def extra_repr(self) -> str:
        return f"partition={self.partition}, goal={self.solver.goal!r}"


# Short-form alias for the canonical class.
STE = StraightThroughEstimator


#: Decorator factory: ``@ste_functor(**kwargs) def my_solver(z): ...``
ste_functor = _make_solver_functor(StraightThroughEstimator)


__all__ = [
    "StraightThroughEstimator",
    "STE",
    "StraightThroughEstimatorFn",
    "STEFn",
    "ste",
    "ste_functor",
    "ste_jacobian",
]
