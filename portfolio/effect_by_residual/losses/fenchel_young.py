"""Fenchel-Young loss via perturbation-based gradients (Berthet et al., 2020).

Samples random perturbations, solves perturbed problems, and uses the
averaged perturbed solutions to provide gradients through the
combinatorial solver.

Forward:  per-example loss = ||E[solver(y_hat + sigma*eps)] - sol_true||^2
          returned shape (B,) for batched input, scalar for unbatched.
Backward: grad = dy * (E[solver(y_hat + sigma*eps)] - sol_true)
          dy is broadcast from (B,) to diff's shape, so the /B factor
          from an outer .mean() reaches the per-edge gradient correctly.
"""

from __future__ import annotations

from typing import Any, cast

import torch
import torch.nn as nn

from effect_by_residual.layers.base import _vectorize_pt, apply_fn
from effect_by_residual.losses._reduction import Reduction, reduce_loss
from effect_by_residual.programs.base import Program, goal_sign


class FenchelYoungFn(torch.autograd.Function):
    """Fenchel-Young loss with perturbation-based backward pass."""

    @staticmethod
    def forward(
        ctx: Any,
        y_hat: torch.Tensor,
        sol_true: torch.Tensor,
        solver: Program,
        num_samples: int,
        sigma: float,
        noise: str,
    ) -> torch.Tensor:
        """Compute Fenchel-Young loss.

        Parameters
        ----------
        y_hat : torch.Tensor, shape (B, D)
            Predicted costs.
        sol_true : torch.Tensor, shape (B, D)
            True optimal solutions.
        solver : Program
            Combinatorial solver with a ``goal``.
        num_samples : int
            Number of perturbation samples.
        sigma : float
            Perturbation scale.
        noise : str
            Noise distribution: ``"gumbel"`` or ``"normal"``.

        Returns
        -------
        loss : torch.Tensor (scalar)
            Fenchel-Young loss averaged over the batch.
        """
        sign = goal_sign(solver.goal)

        # Sample perturbations and solve perturbed problems.
        # Single-shot draw of shape (num_samples, *y_hat.shape) — matches the
        # RNG draw order in predopt-benchmarks DPO/perturbations.py
        # (sample_noise_with_gradients(noise, [N, *input_shape])), so that
        # under identical torch.manual_seed both implementations produce
        # bit-for-bit identical noise → identical perturbed solutions →
        # identical ``diff``.
        sample_shape = (num_samples,) + tuple(y_hat.shape)
        if noise == "gumbel":
            eps = cast(
                torch.Tensor,
                torch.distributions.Gumbel(0.0, 1.0).sample(sample_shape),  # type: ignore[no-untyped-call]
            )
        else:
            eps = torch.randn(sample_shape)
        eps = eps.to(y_hat.device, y_hat.dtype)
        perturbed_inputs = y_hat.unsqueeze(0) + sigma * eps  # (N, *y_hat.shape)
        feat_dim = y_hat.shape[-1]
        flat = perturbed_inputs.reshape(-1, feat_dim)
        sols_flat = _vectorize_pt(solver, flat)
        perturbed_sols = sols_flat.reshape(perturbed_inputs.shape).mean(dim=0)

        # diff = perturbed_sol - sol_true, sign-adjusted
        diff = perturbed_sols - sol_true.to(y_hat.dtype)
        if sign < 0:
            diff = -diff

        # Return per-example loss (Berthet et al. 2020; predopt-benchmarks convention).
        # The outer caller (Module/functional) applies .mean() so autograd's /B factor
        # reaches our custom backward via dy.
        if y_hat.ndim >= 2:
            loss = (diff**2).reshape(y_hat.shape[0], -1).sum(dim=-1)
        else:
            loss = (diff**2).sum()

        ctx.save_for_backward(diff)
        return loss

    @staticmethod
    def backward(
        ctx: Any, dy: torch.Tensor
    ) -> tuple[torch.Tensor, None, None, None, None, None]:
        (diff,) = ctx.saved_tensors
        # For batched input, dy has shape (B,). Broadcast to diff's shape (B, ...)
        # so the 1/B factor from the outer .mean() reaches each edge.
        if dy.ndim > 0:
            dy = dy.reshape(dy.shape[0], *([1] * (diff.dim() - 1)))
        return dy * diff, None, None, None, None, None


def fenchel_young_loss(
    y_hat: torch.Tensor,
    sol_true: torch.Tensor,
    solver: Program,
    num_samples: int = 10,
    sigma: float = 0.1,
    noise: str = "gumbel",
    reduction: Reduction = "mean",
) -> torch.Tensor:
    """Functional interface for Fenchel-Young loss.

    Parameters
    ----------
    y_hat : torch.Tensor, shape (B, D)
        Predicted costs.
    sol_true : torch.Tensor, shape (B, D)
        True optimal solutions.
    solver : Program
        Combinatorial solver with a ``goal``.
    num_samples : int
        Number of perturbation samples.
    sigma : float
        Perturbation scale.
    noise : str
        Noise distribution: ``"gumbel"`` or ``"normal"``.
    reduction : "sum", "mean", or None, default "mean"
        How to reduce the per-example loss vector. ``None`` returns the
        ``(B,)`` per-example tensor unchanged.

    Returns
    -------
    loss : torch.Tensor
        Scalar for ``"sum"`` / ``"mean"``; shape ``(B,)`` for ``None``.
    """
    loss = apply_fn(FenchelYoungFn, y_hat, sol_true, solver, num_samples, sigma, noise)
    return reduce_loss(loss, reduction)


class FenchelYoung(nn.Module):
    """Fenchel-Young loss module.

    Parameters
    ----------
    solver : Program
        Combinatorial solver with a ``goal``.
    sigma : float
        Perturbation scale.
    num_samples : int
        Number of perturbation samples.
    noise : str
        Noise distribution: ``"gumbel"`` or ``"normal"``.
    reduction : "sum", "mean", or None, default "mean"
        Per-batch reduction applied to the per-example loss vector.
    """

    def __init__(
        self,
        solver: Program,
        sigma: float = 0.1,
        num_samples: int = 10,
        noise: str = "gumbel",
        reduction: Reduction = "mean",
    ):
        super().__init__()
        self.solver = solver
        self.sigma = sigma
        self.num_samples = num_samples
        self.noise = noise
        self.reduction = reduction

    def forward(
        self,
        y_hat: torch.Tensor,
        sol_true: torch.Tensor,
    ) -> torch.Tensor:
        return fenchel_young_loss(
            y_hat,
            sol_true,
            self.solver,
            self.num_samples,
            self.sigma,
            self.noise,
            self.reduction,
        )

    def extra_repr(self) -> str:
        return (
            f"solver={self.solver}, sigma={self.sigma}, "
            + f"num_samples={self.num_samples}, noise={self.noise!r}, "
            + f"reduction={self.reduction!r}"
        )
