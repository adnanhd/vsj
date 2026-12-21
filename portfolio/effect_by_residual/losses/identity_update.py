"""Identity Update loss: gradient = sign * (s_hat - s*) / Z.

This is a *loss* -- the backward pass produces a fixed update vector
that is independent of the incoming gradient direction.  It is not a
true Jacobian; the gradient ignores the upstream direction entirely.

Forward: y = solver(x)
Backward: dL/dx = sign * (y - target) / partition
"""

from typing import Any, Tuple

import numpy as np
import torch
import torch.nn as nn
from numpy.typing import NDArray

from effect_by_residual.layers.base import _vectorize, apply_fn
from effect_by_residual.programs import BIP, Program, goal_sign

_ARGMAX = BIP(goal="maximize")


# ---------------------------------------------------------------------------
# NumPy
# ---------------------------------------------------------------------------


def identity_update_gradient(
    s_hat: NDArray[np.float64],
    s_star: NDArray[np.float64],
    solver: Program = _ARGMAX,
    partition: float = 1.0,
) -> NDArray[np.float64]:
    """Identity Update: gradient = sign * (s_hat - s*) / partition.

    Not a Jacobian --- the gradient is independent of the incoming
    gradient direction. It's a fixed update vector.

    Parameters
    ----------
    s_hat : NDArray[np.float64], shape (nE,)
        Predicted solution from the solver.
    s_star : NDArray[np.float64], shape (nE,)
        Ground truth solution.
    solver : LP
        Solver whose ``goal`` gives the diagonal sign (+1 or -1).
    partition : float
        Gradient scaling divisor (larger = smaller gradient).

    Returns
    -------
    grad_z : NDArray[np.float64], shape (nE,)
    """
    return goal_sign(solver.goal) * (s_hat - s_star) / partition


# ---------------------------------------------------------------------------
# PyTorch
# ---------------------------------------------------------------------------


class IdentityUpdateFn(torch.autograd.Function):
    """Solver with Identity Update gradient.

    Forward: y = solver(x)
    Backward: dL/dx = (y - target) / K   (ignores incoming gradient)
    """

    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        target: torch.Tensor,
        solver: Program,
        dim: int = -1,
        partition: float = 1.0,
    ) -> torch.Tensor:
        c_np = x.detach().cpu().numpy()
        s_np = _vectorize(solver, c_np)
        y = torch.from_numpy(s_np).to(x.device, x.dtype)
        ctx.save_for_backward(y, target)
        ctx.dim = dim
        ctx.solver = solver
        ctx.partition = partition
        return y

    @staticmethod
    def backward(
        ctx: Any, grad_output: torch.Tensor
    ) -> Tuple[torch.Tensor, None, None, None, None]:
        y, target = ctx.saved_tensors
        grad = goal_sign(ctx.solver.goal) * (y - target) / ctx.partition
        return grad, None, None, None, None


def identity_update(
    logits: torch.Tensor,
    target: torch.Tensor,
    solver: Program = _ARGMAX,
    dim: int = -1,
    partition: float = 1.0,
) -> torch.Tensor:
    """Apply Identity Update gradient estimation.

    Args:
        logits: Input tensor.
        target: Ground-truth one-hot solution (same shape as logits).
        solver: LP solver (default: unconstrained argmax).
        dim: Dimension for argmax.
        partition: Gradient scaling divisor (larger = smaller gradient).
    """
    return apply_fn(IdentityUpdateFn, logits, target, solver, dim, partition)


class IdentityUpdate(nn.Module):
    """Identity Update module for use in neural networks.

    The forward method requires the ground-truth target as a second argument.

    Args:
        solver: LP solver (default: unconstrained argmax).
        dim: Dimension for argmax.
        partition: Gradient scaling divisor (larger = smaller gradient).
    """

    def __init__(
        self, solver: Program = _ARGMAX, dim: int = -1, partition: float = 1.0
    ):
        super().__init__()
        self.solver = solver
        self.dim = dim
        self.partition = partition

    def forward(self, x: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return identity_update(
            x, target, solver=self.solver, dim=self.dim, partition=self.partition
        )

    def extra_repr(self) -> str:
        return f"dim={self.dim}, partition={self.partition}"
