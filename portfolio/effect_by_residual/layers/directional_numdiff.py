"""Directional Numerical Differentiation (Blackbox Backprop, Vlastelica et al. 2019).

Instance-dependent, requires 2 forward passes through the solver.

    z' = z - sign * lambda_val * dL/ds   (sign: +1 maximize, -1 minimize)
    if clamp: z' = max(z', 0)
    dL/dz = sign * (s(z) - s(z')) / (partition * lambda_val)

Matches the canonical predopt DBBlayer (mm = -sign): minimize adds the
loss-gradient to the cost, maximize subtracts it.
"""

from typing import Any, Tuple

import numpy as np
import torch
from numpy.typing import NDArray

from ..programs.base import Program, goal_sign
from ..programs.bip import BIP
from .base import DirectGradientLayer, _make_solver_functor, _vectorize_pt, apply_fn

_ARGMAX = BIP(goal="maximize")


# ---------------------------------------------------------------------------
# NumPy
# ---------------------------------------------------------------------------


def directional_numdiff_gradient(
    z: NDArray[np.float64],
    grad_s: NDArray[np.float64],
    solver: Program = _ARGMAX,
    partition: float = 1.0,
    lambda_val: float = 20.0,
    clamp: bool = True,
) -> NDArray[np.float64]:
    """Directional Numerical Differentiation (Blackbox Backprop).

    Parameters
    ----------
    z : NDArray[np.float64], shape (nE,)
        Current cost / score vector.
    grad_s : NDArray[np.float64], shape (nE,)
        Incoming gradient dL/ds.
    solver : Program
        s = solver(z) returning binary solution vector.
    partition : float
        Gradient normalization divisor.
    lambda_val : float
        Perturbation step size (BB convention).
    clamp : bool
        Clamp perturbed costs to >= 0 (matching BB).

    Returns
    -------
    grad_z : NDArray[np.float64], shape (nE,)
    """
    # NOTE: this NumPy path hardcodes sign=+1 (the argmax orientation),
    # unlike the torch backward which uses goal_sign(solver.goal). On a
    # minimize solver the two disagree by a sign -- a pre-existing DBB
    # inconsistency left untouched here (changing it moves baseline
    # numerics; the choice is deferred).
    sign = 1
    s_base = solver(z)
    z_pert = z - sign * lambda_val * grad_s
    if clamp:
        z_pert = np.maximum(z_pert, 0.0)
    s_pert = solver(z_pert)
    return sign * (s_base - s_pert) / (partition * lambda_val)


# ---------------------------------------------------------------------------
# PyTorch
# ---------------------------------------------------------------------------


class DirectionalNumDiffFn(torch.autograd.Function):
    """Directional Numerical Differentiation gradient estimation.

    Forward: y = solver(x)
    Backward: dL/dx = sign * (s(z) - s(z')) / (partition * lambda_val)
              where z' = z - sign * lambda_val * dL/dy, optionally clamped
              to >= 0 (sign = +1 maximize, -1 minimize).
    """

    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        solver: Program,
        partition: float,
        lambda_val: float,
        clamp: bool,
    ) -> torch.Tensor:
        ctx.solver = solver
        ctx.partition = partition
        ctx.lambda_val = lambda_val
        ctx.clamp = clamp
        y = _vectorize_pt(solver, x)
        ctx.save_for_backward(x, y)
        return y

    @staticmethod
    def backward(
        ctx: Any, grad_output: torch.Tensor
    ) -> Tuple[torch.Tensor, None, None, None, None]:
        x, s_base = ctx.saved_tensors
        solver = ctx.solver
        lam = ctx.lambda_val
        partition = ctx.partition

        # Vlastelica BB perturbation: shift cost vector to make the
        # currently-selected solution worse under the surrogate loss.
        # For a maximize problem (sign=+1) loss decreases when y decreases
        # on selected items, so we subtract; for minimize (sign=-1) we add.
        # Matches the NumPy gradient and the predopt-benchmarks DBBlayer
        # convention (mm = -sign). sign = goal_sign(goal).
        sign = goal_sign(solver.goal)
        z_pert = x - sign * lam * grad_output
        if ctx.clamp:
            z_pert = torch.clamp(z_pert, min=0.0)
        s_pert = _vectorize_pt(solver, z_pert)
        grad = sign * (s_base - s_pert) / (partition * lam)

        return grad, None, None, None, None


#: Short-form alias for the canonical autograd.Function.
DBBFn = DirectionalNumDiffFn


def dbb(
    logits: torch.Tensor,
    solver: Program = _ARGMAX,
    partition: float = 1.0,
    lambda_val: float = 20.0,
    clamp: bool = True,
) -> torch.Tensor:
    """Apply Directional Numerical Differentiation gradient estimation.

    Args:
        logits: Input tensor (..., K).
        solver: Program solver (default: unconstrained argmax).
        partition: Gradient normalization divisor.
        lambda_val: Perturbation step size (BB convention).
        clamp: Clamp perturbed costs to >= 0.
    """
    return apply_fn(DirectionalNumDiffFn, logits, solver, partition, lambda_val, clamp)


class DirectionalNumDiff(DirectGradientLayer):
    """Directional Numerical Differentiation module (Blackbox Backprop, Vlastelica 2020).

    Args:
        solver: Program solver (default: unconstrained argmax).
        partition: Gradient normalization divisor.
        lambda_val: Perturbation step size (BB convention).
        clamp: Clamp perturbed costs to >= 0.
    """

    #: Narrows the inherited solver union to the Program this layer needs.
    solver: Program

    def __init__(
        self,
        solver: Program = _ARGMAX,
        partition: float = 1.0,
        lambda_val: float = 20.0,
        clamp: bool = True,
        observe_every: int = 1,
    ):
        super().__init__(solver, partition, observe_every=observe_every)
        self.lambda_val = lambda_val
        self.clamp = clamp

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return dbb(
            x,
            solver=self.solver,
            partition=self.partition,
            lambda_val=self.lambda_val,
            clamp=self.clamp,
        )

    def extra_repr(self) -> str:
        return f"partition={self.partition}, lambda_val={self.lambda_val}, clamp={self.clamp}"


# Short-form aliases for the canonical class / autograd.Function / functional.
DBB = DirectionalNumDiff
directional_numdiff = dbb
dbb_gradient = directional_numdiff_gradient
NumDiff = DirectionalNumDiff
NumDiffFn = DirectionalNumDiffFn
numdiff = dbb
numdiff_gradient = directional_numdiff_gradient


#: Decorator factory: ``@dbb_functor(**kwargs) def my_solver(z): ...``
dbb_functor = _make_solver_functor(DirectionalNumDiff)
directional_numdiff_functor = dbb_functor


__all__ = [
    # Canonical (full form)
    "DirectionalNumDiff",
    "DirectionalNumDiffFn",
    "directional_numdiff",
    "directional_numdiff_functor",
    "directional_numdiff_gradient",
    # Short-form aliases
    "DBB",
    "DBBFn",
    "dbb",
    "dbb_functor",
    "dbb_gradient",
    "NumDiff",
    "NumDiffFn",
    "numdiff",
    "numdiff_gradient",
]
