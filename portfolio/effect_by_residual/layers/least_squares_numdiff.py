"""Least Squares Numerical Differentiation layer.

Estimates the Jacobian by solving a linear system of multiple random perturbations:
    Y ~ J E  ==>  J = Y E^+
where E is the matrix of random perturbations and Y is the matrix of output differences.
"""

from typing import Any, Callable, Tuple, Union, cast

import numpy as np
import torch
import torch.nn as nn
from numpy.typing import NDArray

from effect_by_residual.layers.base import (
    EstimatedJacobianLayer,
    _make_solver_functor,
    _vectorize_pt,
    apply_fn,
)
from effect_by_residual.programs import BIP, Program

Solver = Union[Program, Callable[[NDArray[np.float64]], NDArray[np.float64]]]

_ARGMAX = BIP(goal="maximize")


# ---------------------------------------------------------------------------
# NumPy
# ---------------------------------------------------------------------------


def lsnd_jacobian(
    z: NDArray[np.float64],
    solver: Solver = _ARGMAX,
    sigma: float = 1.0,
    n_perturbations: int = 100,
) -> NDArray[np.float64]:
    """Estimate Jacobian ds/dz via Least Squares fitting of random perturbations.

    Parameters
    ----------
    z : NDArray[np.float64], shape (nE,)
        Current cost / score vector.
    solver : LP
        s = solver(z) returning binary solution vector.
    sigma : float
        Standard deviation of Gaussian perturbations.
    n_perturbations : int
        Number of random perturbation samples.

    Returns
    -------
    J : NDArray[np.float64], shape (nE, nE)
        Estimated Jacobian matrix.
    """
    nE = len(z)
    s_base = solver(z)

    # E: perturbations, shape (nE, n_perturbations)
    E = np.random.randn(nE, n_perturbations) * sigma

    # Y: output differences, shape (nE, n_perturbations)
    Y = np.zeros((nE, n_perturbations))
    for k in range(n_perturbations):
        s_pert = solver(z + E[:, k])
        Y[:, k] = s_pert - s_base

    # J = Y @ pinv(E)
    J = Y @ np.linalg.pinv(E)
    return J


#: Alias for backward compatibility.
least_squares_numdiff_jacobian = lsnd_jacobian


def lsnd_jacobian_batched(
    z: torch.Tensor,
    solver: nn.Module,
    sigma: float = 1.0,
    n_perturbations: int = 100,
) -> torch.Tensor:
    """GPU-batched LSND Jacobian: one batched solver call instead of N sequential.

    Requires a solver that accepts batched input (B, nE), e.g. TorchSimplexLP.

    Parameters
    ----------
    z : torch.Tensor, shape (nE,)
        Cost vector (on GPU or CPU).
    solver : nn.Module
        Batched solver: ``solver(c)`` with ``c`` shape ``(B, nE)`` -> ``(B, nE)``.
    sigma : float
        Perturbation standard deviation.
    n_perturbations : int
        Number of random perturbation samples.

    Returns
    -------
    J : torch.Tensor, shape (nE, nE)
    """
    K = z.shape[0]
    with torch.no_grad():
        s_base = solver(z.unsqueeze(0)).squeeze(0)  # (K,)
    E = (
        torch.randn(n_perturbations, K, device=z.device, dtype=z.dtype) * sigma
    )  # (N, K)
    with torch.no_grad():
        S_pert = solver(z.unsqueeze(0) + E)  # (N, K)
    Y = (S_pert - s_base.unsqueeze(0)).T  # (K, N)
    return cast(torch.Tensor, Y @ torch.linalg.pinv(E.T))  # (K, K)


#: Alias for backward compatibility.
least_squares_numdiff_jacobian_batched = lsnd_jacobian_batched


# ---------------------------------------------------------------------------
# PyTorch autograd.Function
# ---------------------------------------------------------------------------


class LeastSquaresNumDiffFn(torch.autograd.Function):
    """Solver with least squares numerical differentiation gradient.

    Forward: y = solver(x)
    Backward: dL/dx = dL/dy @ J_hat
              where J_hat is estimated via solving Y = J E using pseudoinverse.
    """

    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        solver: Solver,
        sigma: float,
        n_perturbations: int,
        partition: float,
    ) -> torch.Tensor:
        ctx.solver = solver
        ctx.sigma = sigma
        ctx.n_perturbations = n_perturbations
        ctx.partition = partition
        y = _vectorize_pt(solver, x)
        ctx.save_for_backward(x, y)
        return y

    @staticmethod
    def backward(
        ctx: Any, grad_output: torch.Tensor
    ) -> Tuple[torch.Tensor, None, None, None, None]:
        x, s_base = ctx.saved_tensors
        solver = ctx.solver
        sigma = ctx.sigma
        n_perturbations = ctx.n_perturbations
        partition = ctx.partition

        # E shape: (..., nE, n_perturbations)
        E = (
            torch.randn(*x.shape, n_perturbations, device=x.device, dtype=x.dtype)
            * sigma
        )

        # Y shape: (..., nE, n_perturbations)
        Y = torch.zeros_like(E)

        for k in range(n_perturbations):
            r_k = E[..., :, k]
            s_pert = _vectorize_pt(solver, x + r_k)
            Y[..., :, k] = s_pert - s_base

        # J = Y @ pinv(E), shape (..., nE, nE)
        E_pinv = torch.linalg.pinv(E)
        J = Y @ E_pinv

        # grad = grad_output @ J
        grad = (grad_output.unsqueeze(-2) @ J).squeeze(-2)
        grad /= partition

        return grad, None, None, None, None


#: Short-form alias for the canonical autograd.Function.
LSNDFn = LeastSquaresNumDiffFn


# ---------------------------------------------------------------------------
# Layer (nn.Module)
# ---------------------------------------------------------------------------


class LeastSquaresNumDiff(EstimatedJacobianLayer):
    """Least Squares Numerical Differentiation layer.

    Estimates the Jacobian by fitting random Gaussian perturbations,
    inheriting caching/pooling from :class:`JacobianLayer`.

    Args:
        solver: LP solver (default: unconstrained argmax).
        sigma: Perturbation standard deviation.
        n_perturbations: Number of random perturbation samples.
        partition: Gradient scaling factor (divides the gradient).
        refresh_interval: How often to recompute J (default 1 = every step).
        n_cost_samples: Number of Jacobians to keep in the pool.
        trust_radius: Force refresh if ||z - z_cached|| exceeds this.
    """

    def __init__(
        self,
        solver: Solver = _ARGMAX,
        sigma: float = 1.0,
        n_perturbations: int = 100,
        partition: float = 1.0,
        refresh_interval: int = 1,
        n_cost_samples: int = 1,
        trust_radius: float = float("inf"),
        observe_every: int = 1,
    ) -> None:
        super().__init__(
            solver,
            partition,
            refresh_interval=refresh_interval,
            n_cost_samples=n_cost_samples,
            trust_radius=trust_radius,
            observe_every=observe_every,
        )
        self.sigma = sigma
        self.n_perturbations = n_perturbations

    def _compute_jacobian(self, z: NDArray[np.float64]) -> NDArray[np.float64]:
        return lsnd_jacobian(
            z,
            solver=self.solver,
            sigma=self.sigma,
            n_perturbations=self.n_perturbations,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return apply_fn(
            LeastSquaresNumDiffFn,
            x,
            self.solver,
            self.sigma,
            self.n_perturbations,
            self.partition,
        )

    def extra_repr(self) -> str:
        return (
            f"sigma={self.sigma}, n_perturbations={self.n_perturbations}, "
            + f"partition={self.partition}"
        )


#: Short-form alias for the canonical class.
LSND = LeastSquaresNumDiff


def least_squares_numdiff(
    logits: torch.Tensor,
    solver: Program = _ARGMAX,
    sigma: float = 1.0,
    n_perturbations: int = 100,
    partition: float = 1.0,
) -> torch.Tensor:
    return apply_fn(
        LeastSquaresNumDiffFn, logits, solver, sigma, n_perturbations, partition
    )


#: Decorator factory: ``@lsnd_functor(**kwargs) def my_solver(z): ...``
lsnd_functor = _make_solver_functor(LeastSquaresNumDiff)
least_squares_numdiff_functor = lsnd_functor


__all__ = [
    "LeastSquaresNumDiff",
    "LSND",
    "LeastSquaresNumDiffFn",
    "LSNDFn",
    "least_squares_numdiff",
    "least_squares_numdiff_functor",
    "lsnd_functor",
    "lsnd_jacobian",
    "lsnd_jacobian_batched",
    "least_squares_numdiff_jacobian",
    "least_squares_numdiff_jacobian_batched",
]
