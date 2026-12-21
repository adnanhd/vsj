"""Monte Carlo Numerical Differentiation layer.

Estimates the Jacobian ds/dz by sampling Gaussian perturbations:

    r_k ~ N(0, sigma^2 I),  k = 1..N
    J ~ (1/N) sum_k  (s(z + r_k) - s(z)) r_k^T / sigma^2

The backward pass uses dL/dz = dL/ds @ J.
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


def mcnd_jacobian(
    z: NDArray[np.float64],
    solver: Solver = _ARGMAX,
    sigma: float = 1.0,
    n_perturbations: int = 100,
) -> NDArray[np.float64]:
    """Estimate Jacobian ds/dz via Monte Carlo perturbations.

    Parameters
    ----------
    z : NDArray[np.float64], shape (nE,)
        Current cost / score vector.
    solver : LP
        s = solver(z) returning binary solution vector.
    sigma : float
        Standard deviation of Gaussian perturbations.
    n_perturbations : int
        Number of Monte Carlo samples.

    Returns
    -------
    J : NDArray[np.float64], shape (nE, nE)
        Estimated Jacobian matrix.
    """
    nE = len(z)
    s_base = solver(z)
    J = np.zeros((nE, nE))
    for _ in range(n_perturbations):
        r = np.random.randn(nE) * sigma
        s_pert = solver(z + r)
        ds = s_pert - s_base
        J += np.outer(ds, r)
    J /= n_perturbations * sigma**2
    return J


#: Alias for backward compatibility.
monte_carlo_numdiff_jacobian = mcnd_jacobian


def mcnd_jacobian_batched(
    z: torch.Tensor,
    solver: nn.Module,
    sigma: float = 1.0,
    n_perturbations: int = 100,
) -> torch.Tensor:
    """GPU-batched MC-ND Jacobian: one batched solver call instead of N sequential.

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
        Number of Monte Carlo samples.

    Returns
    -------
    J : torch.Tensor, shape (nE, nE)
    """
    K = z.shape[0]
    with torch.no_grad():
        s_base = solver(z.unsqueeze(0)).squeeze(0)  # (K,)
    R = (
        torch.randn(n_perturbations, K, device=z.device, dtype=z.dtype) * sigma
    )  # (N, K)
    with torch.no_grad():
        S_pert = solver(z.unsqueeze(0) + R)  # (N, K)
    DS = S_pert - s_base.unsqueeze(0)  # (N, K)
    return cast(torch.Tensor, (DS.T @ R) / (n_perturbations * sigma**2))  # (K, K)


#: Alias for backward compatibility.
monte_carlo_numdiff_jacobian_batched = mcnd_jacobian_batched


# ---------------------------------------------------------------------------
# PyTorch autograd.Function
# ---------------------------------------------------------------------------


class MonteCarloNumDiffFn(torch.autograd.Function):
    """Solver with stochastic numerical differentiation gradient.

    Forward: y = solver(x)
    Backward: dL/dx = dL/dy @ J_hat
              where J_hat is estimated via N Gaussian perturbations.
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

        # Estimate J^T @ g directly (avoids materializing full J)
        grad = torch.zeros_like(x)
        for _ in range(n_perturbations):
            r = torch.randn_like(x) * sigma
            s_pert = _vectorize_pt(solver, x + r)
            ds = s_pert - s_base
            dot = (ds * grad_output).sum(dim=-1, keepdim=True)
            grad += dot * r
        grad /= n_perturbations * sigma**2 * partition
        return grad, None, None, None, None


#: Short-form alias for the canonical autograd.Function.
MCNDFn = MonteCarloNumDiffFn


# ---------------------------------------------------------------------------
# Layer (nn.Module)
# ---------------------------------------------------------------------------


class MonteCarloNumDiff(EstimatedJacobianLayer):
    """Monte Carlo Numerical Differentiation layer.

    Estimates the Jacobian via Monte Carlo Gaussian perturbations,
    inheriting caching/pooling from :class:`JacobianLayer`.

    Args:
        solver: ``Program`` (default: unconstrained argmax via ``BIP``).
        sigma: Perturbation standard deviation.
        n_perturbations: Number of Monte Carlo samples.
        partition: Gradient scaling factor (divides the gradient).
        refresh_interval: How often to recompute J (default 1 = every step).
        n_cost_samples: Number of Jacobians to keep in the pool.
        trust_radius: Force refresh if ``‖z − z_cached‖`` exceeds this.
        observe_every: Fire attached observers every N steps (default 1).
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
        return mcnd_jacobian(
            z,
            solver=self.solver,
            sigma=self.sigma,
            n_perturbations=self.n_perturbations,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return apply_fn(
            MonteCarloNumDiffFn,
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
MCND = MonteCarloNumDiff


def monte_carlo_numdiff(
    logits: torch.Tensor,
    solver: Program = _ARGMAX,
    sigma: float = 1.0,
    n_perturbations: int = 100,
    partition: float = 1.0,
) -> torch.Tensor:
    return apply_fn(
        MonteCarloNumDiffFn, logits, solver, sigma, n_perturbations, partition
    )


#: Decorator factory: ``@mcnd_functor(**kwargs) def my_solver(z): ...``
mcnd_functor = _make_solver_functor(MonteCarloNumDiff)
monte_carlo_numdiff_functor = mcnd_functor


__all__ = [
    "MonteCarloNumDiff",
    "MCND",
    "MonteCarloNumDiffFn",
    "MCNDFn",
    "monte_carlo_numdiff",
    "monte_carlo_numdiff_functor",
    "mcnd_functor",
    "mcnd_jacobian",
    "mcnd_jacobian_batched",
    "monte_carlo_numdiff_jacobian",
    "monte_carlo_numdiff_jacobian_batched",
]
