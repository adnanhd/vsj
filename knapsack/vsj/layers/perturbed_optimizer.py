"""Differentiable Perturbed Optimizer (Berthet et al., NeurIPS 2020).

Forward:  E[solver(c + sigma * eps)] over `num_samples` Monte Carlo draws.
Backward: score-function estimator
              g = (1 / (sigma * N)) * sum_n noise_grad_n * <solver(c + sigma*eps_n), dy>
          where noise_grad = 1 - exp(-eps) for Gumbel, eps for Normal
          (matches the convention in
          github.com/PredOpt/predopt-benchmarks/.../DPO/perturbations.py).

The gradient depends on the incoming `dy`, so this is a DirectGradientLayer.
"""

from typing import Any, Callable, Literal, Tuple, Union, cast

import numpy as np
import torch
import torch.nn as nn
from numpy.typing import NDArray
from torch import Tensor
from torch.distributions.gumbel import Gumbel
from torch.distributions.normal import Normal

from .base import DirectGradientLayer, _make_solver_functor, _vectorize_pt, apply_fn

_GUMBEL = "gumbel"
_NORMAL = "normal"
SUPPORTED_NOISES: Tuple[str, ...] = (_GUMBEL, _NORMAL)
NoiseStr = Literal["gumbel", "normal"]


Solver = Union[Callable[[NDArray[np.float64]], NDArray[np.float64]], nn.Module]


def sample_noise_with_gradients(
    noise: NoiseStr,
    shape: torch.Size,
    loc: float = 0.0,
    scale: float = 1.0,
) -> Tuple[Tensor, Tensor]:
    """Sample noise plus its score-function term.

    For Gumbel(0,1), log p(eps) = -eps - exp(-eps), so the score term used
    by Berthet's estimator is `1 - exp(-eps)`. For N(0,1) it is `eps` itself.
    """
    if noise == _GUMBEL:
        samples = cast(torch.Tensor, Gumbel(loc, scale).sample(shape))  # type: ignore[no-untyped-call]
        gradients = 1.0 - torch.exp(-samples)
    elif noise == _NORMAL:
        samples = cast(torch.Tensor, Normal(loc, scale).sample(shape))  # type: ignore[no-untyped-call]
        gradients = samples
    else:
        raise ValueError(
            f"{noise!r} noise is not supported. Use one of {SUPPORTED_NOISES}"
        )
    return samples, gradients


class PerturbedOptimizerFn(torch.autograd.Function):
    """Differentiable perturbed solver via Monte Carlo + score-function gradient."""

    @staticmethod
    def forward(
        ctx: Any,
        c: Tensor,
        solver: Solver,
        num_samples: int,
        sigma: float,
        noise: NoiseStr,
    ) -> Tensor:
        batched = c.dim() >= 2
        c_b = c if batched else c.unsqueeze(0)
        B = c_b.shape[0]
        D = c_b.shape[1:]

        sample_shape = torch.Size([num_samples, B, *D])
        eps, noise_grad = sample_noise_with_gradients(noise, sample_shape)
        eps = eps.to(c.device, c.dtype)
        noise_grad = noise_grad.to(c.device, c.dtype)

        # (N, B, D) = (1, B, D) + sigma * (N, B, D)
        perturbed = c_b.unsqueeze(0) + sigma * eps
        flat = perturbed.reshape(num_samples * B, *D)
        sols_flat = _vectorize_pt(solver, flat)
        sols = sols_flat.reshape(num_samples, B, *D)

        out = sols.mean(dim=0)  # E[solver(c + sigma*eps)] -> (B, D)
        if not batched:
            out = out.squeeze(0)

        ctx.save_for_backward(sols, noise_grad)
        ctx.sigma = sigma
        ctx.num_samples = num_samples
        ctx.batched = batched
        return out

    @staticmethod
    def backward(ctx: Any, dy: Tensor) -> Tuple[Tensor, None, None, None, None]:
        sols, noise_grad = ctx.saved_tensors
        sigma = ctx.sigma
        N = ctx.num_samples
        batched = ctx.batched

        if not batched:
            dy = dy.unsqueeze(0)

        # Flatten feature dims to a single D
        N_, B = sols.shape[0], sols.shape[1]
        sols_flat = sols.reshape(N_, B, -1)  # (N, B, D)
        noise_grad_flat = noise_grad.reshape(N_, B, -1)  # (N, B, D)
        dy_flat = dy.reshape(B, -1)  # (B, D)

        # inner[n, b] = <sols[n, b, :], dy[b, :]>
        inner = torch.einsum("nbd,bd->nb", sols_flat, dy_flat)
        # g[b, d] = sum_n noise_grad[n, b, d] * inner[n, b]
        g = torch.einsum("nbd,nb->bd", noise_grad_flat, inner)
        g = g / (sigma * N)

        g = g.reshape(B, *sols.shape[2:])
        if not batched:
            g = g.squeeze(0)
        return g, None, None, None, None


def perturbed_optimizer(
    c: Tensor,
    solver: Solver,
    num_samples: int = 10,
    sigma: float = 0.1,
    noise: str = "gumbel",
) -> Tensor:
    """Functional form of :class:`PerturbedOptimizer`."""
    return apply_fn(PerturbedOptimizerFn, c, solver, num_samples, sigma, noise)


class PerturbedOptimizer(DirectGradientLayer):
    """Differentiable Perturbed Optimizer module (DPO; Berthet et al., 2020).

    Args:
        solver: piecewise-affine solver (callable on numpy or Solver instance).
        num_samples: Monte Carlo samples for the perturbation expectation.
        sigma: perturbation scale.
        noise: ``"gumbel"`` or ``"normal"``.
    """

    def __init__(
        self,
        solver: Solver,
        num_samples: int = 10,
        sigma: float = 0.1,
        noise: NoiseStr = "gumbel",
        observe_every: int = 1,
    ):
        super().__init__(solver, partition=1.0, observe_every=observe_every)
        self.num_samples = num_samples
        self.sigma = sigma
        self.noise = noise

    def forward(self, c: Tensor) -> Tensor:
        return perturbed_optimizer(
            c, self.solver, self.num_samples, self.sigma, self.noise
        )

    def extra_repr(self) -> str:
        return (
            f"num_samples={self.num_samples}, sigma={self.sigma}, noise={self.noise!r}"
        )


# Aliases
DPO = PerturbedOptimizer
DPOFn = PerturbedOptimizerFn


#: Decorator factory: ``@dpo_functor(**kwargs) def my_solver(z): ...``
dpo_functor = _make_solver_functor(PerturbedOptimizer)


__all__ = [
    "PerturbedOptimizer",
    "PerturbedOptimizerFn",
    "perturbed_optimizer",
    "dpo_functor",
    "sample_noise_with_gradients",
    "SUPPORTED_NOISES",
    "DPO",
    "DPOFn",
]
