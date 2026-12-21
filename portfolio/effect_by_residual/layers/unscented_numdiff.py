"""Unscented Numerical Differentiation layer (axis-wise central differences).

Estimates the Jacobian ds/dz using 2K sigma points (K = dimension):

    J[:, k] = (s(z + sigma * e_k) - s(z - sigma * e_k)) / (2 * sigma)

Deterministic, no random sampling. Uses large sigma (default 30)
since the solver is piecewise-affine (LP).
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


def und_jacobian(
    z: NDArray[np.float64],
    solver: Solver = _ARGMAX,
    sigma: float = 30.0,
) -> NDArray[np.float64]:
    """Estimate Jacobian ds/dz via axis-wise central differences.

    Parameters
    ----------
    z : NDArray[np.float64], shape (nE,)
        Current cost / score vector.
    solver : LP
        s = solver(z) returning binary solution vector.
    sigma : float
        Perturbation magnitude per axis (large for affine solvers).

    Returns
    -------
    J : NDArray[np.float64], shape (nE, nE)
        Estimated Jacobian matrix.
    """
    K = len(z)
    J = np.zeros((K, K))
    for k in range(K):
        e_k = np.zeros(K)
        e_k[k] = sigma
        s_plus = solver(z + e_k)
        s_minus = solver(z - e_k)
        J[:, k] = (s_plus - s_minus) / (2.0 * sigma)
    return J


#: Alias for backward compatibility.
unscented_numdiff_jacobian = und_jacobian


def und_jacobian_batched(
    z: torch.Tensor,
    solver: nn.Module,
    sigma: float = 30.0,
) -> torch.Tensor:
    """GPU-batched UND Jacobian: one batched solver call instead of 2K sequential.

    Requires a solver that accepts batched input (B, nE), e.g. TorchSimplexLP.

    Parameters
    ----------
    z : torch.Tensor, shape (nE,)
        Cost vector (on GPU or CPU).
    solver : nn.Module
        Batched solver: ``solver(c)`` with ``c`` shape ``(B, nE)`` -> ``(B, nE)``.
    sigma : float
        Perturbation magnitude per axis.

    Returns
    -------
    J : torch.Tensor, shape (nE, nE)
    """
    K = z.shape[0]
    eye = torch.eye(K, device=z.device, dtype=z.dtype)
    Z_plus = z.unsqueeze(0) + sigma * eye  # (K, K)
    Z_minus = z.unsqueeze(0) - sigma * eye  # (K, K)
    Z_all = torch.cat([Z_plus, Z_minus])  # (2K, K)
    with torch.no_grad():
        S_all = solver(Z_all)  # (2K, K)
    return cast(torch.Tensor, (S_all[:K] - S_all[K:]).T / (2.0 * sigma))  # (K, K)


#: Alias for backward compatibility.
unscented_numdiff_jacobian_batched = und_jacobian_batched


# ---------------------------------------------------------------------------
# PyTorch autograd.Function
# ---------------------------------------------------------------------------


def _robust_central_diff_column(
    solver: Solver, x: torch.Tensor, k: int, sigma: float, n_halve: int = 4
) -> torch.Tensor:
    """k-th central-difference Jacobian column, robust to solver failures.

    Fast path: batch-solve s(x +/- sigma e_k). A perturbed cost can make the
    LP numerically degenerate (e.g. HiGHS status 15: feasible-but-uncertified),
    which the solver wrapper raises as RuntimeError and which otherwise kills
    the whole backward. On a batch failure we fall back per-sample: halve sigma
    up to n_halve times until both perturbed solves succeed (using the matched
    halved denominator), and exclude the sample (zero column) only if every
    attempt fails -- so an arbitrary perturbation landing on a bad vertex costs
    one column entry, not the run.
    """
    unit = torch.zeros_like(x)
    unit[..., k] = 1.0
    e = sigma * unit
    try:
        s_plus = _vectorize_pt(solver, x + e)
        s_minus = _vectorize_pt(solver, x - e)
        return (s_plus - s_minus) / (2.0 * sigma)
    except RuntimeError:
        pass
    xf = x.reshape(-1, x.shape[-1]).detach().cpu().numpy()
    uf = unit.reshape(-1, unit.shape[-1]).detach().cpu().numpy()
    col = np.zeros_like(xf)
    for i in range(xf.shape[0]):
        sg = float(sigma)
        for _ in range(n_halve + 1):
            try:
                sp = np.asarray(solver(xf[i] + sg * uf[i]))
                sm = np.asarray(solver(xf[i] - sg * uf[i]))
                col[i] = (sp - sm) / (2.0 * sg)
                break
            except RuntimeError:
                sg *= 0.5
    return torch.from_numpy(col.reshape(x.shape)).to(x.device, x.dtype)


class UnscentedNumDiffFn(torch.autograd.Function):
    """Solver with unscented numerical differentiation gradient.

    Forward: y = solver(x)
    Backward: dL/dx = dL/dy @ J_hat
              where J_hat[:, k] = (s(z + sigma*e_k) - s(z - sigma*e_k)) / (2*sigma).
    """

    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        solver: Solver,
        sigma: float,
        partition: float,
    ) -> torch.Tensor:
        ctx.solver = solver
        ctx.sigma = sigma
        ctx.partition = partition
        y = _vectorize_pt(solver, x)
        ctx.save_for_backward(x)
        return y

    @staticmethod
    def backward(
        ctx: Any, grad_output: torch.Tensor
    ) -> Tuple[torch.Tensor, None, None, None]:
        (x,) = ctx.saved_tensors
        solver = ctx.solver
        sigma = ctx.sigma
        partition = ctx.partition

        K = x.shape[-1]

        J = torch.zeros(*x.shape, K, device=x.device, dtype=x.dtype)
        for k in range(K):
            J[..., :, k] = _robust_central_diff_column(solver, x, k, sigma)

        grad = (grad_output.unsqueeze(-2) @ J).squeeze(-2)
        grad /= partition

        return grad, None, None, None


#: Short-form alias for the canonical autograd.Function.
UNDFn = UnscentedNumDiffFn


# ---------------------------------------------------------------------------
# Layer (nn.Module)
# ---------------------------------------------------------------------------


class UnscentedNumDiff(EstimatedJacobianLayer):
    """Unscented Numerical Differentiation layer.

    Estimates the Jacobian via axis-wise central differences using 2K
    sigma points. Deterministic -- no random sampling. Inherits
    caching/pooling from :class:`JacobianLayer`.

    Args:
        solver: LP solver (default: unconstrained argmax).
        sigma: Perturbation magnitude per axis (default 30, large for affine).
        partition: Gradient scaling factor (divides the gradient).
        refresh_interval: How often to recompute J (default 1 = every step).
        n_cost_samples: Number of Jacobians to keep in the pool.
        trust_radius: Force refresh if ||z - z_cached|| exceeds this.
    """

    def __init__(
        self,
        solver: Solver = _ARGMAX,
        sigma: float = 30.0,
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

    def _compute_jacobian(self, z: NDArray[np.float64]) -> NDArray[np.float64]:
        return und_jacobian(z, solver=self.solver, sigma=self.sigma)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return apply_fn(UnscentedNumDiffFn, x, self.solver, self.sigma, self.partition)

    def extra_repr(self) -> str:
        return f"sigma={self.sigma}, partition={self.partition}"


#: Short-form alias for the canonical class.
UND = UnscentedNumDiff


def unscented_numdiff(
    logits: torch.Tensor,
    solver: Program = _ARGMAX,
    sigma: float = 30.0,
    partition: float = 1.0,
) -> torch.Tensor:
    return apply_fn(UnscentedNumDiffFn, logits, solver, sigma, partition)


#: Decorator factory: ``@und_functor(**kwargs) def my_solver(z): ...``
und_functor = _make_solver_functor(UnscentedNumDiff)
unscented_numdiff_functor = und_functor


__all__ = [
    "UnscentedNumDiff",
    "UND",
    "UnscentedNumDiffFn",
    "UNDFn",
    "unscented_numdiff",
    "unscented_numdiff_functor",
    "und_functor",
    "und_jacobian",
    "und_jacobian_batched",
    "unscented_numdiff_jacobian",
    "unscented_numdiff_jacobian_batched",
]
