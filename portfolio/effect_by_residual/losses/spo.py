"""SPO+ surrogate loss (Elmachtoub & Grigas, 2021).

Computes the SPO+ loss with a custom backward pass that provides
subgradients through the combinatorial solver.

Forward:  per-example loss = -sign * ((sol_hat - sol_true) * y_true).sum(-1)
          with sign = goal_sign(solver.goal) (-1 minimize, +1 maximize); -sign
          predopt's mm. Returned shape (B,) for batched input, scalar
          for unbatched.
Backward: grad = -sign * (sol_true - sol(2*y_hat - y_true))
          The upstream ``grad_output`` is **deliberately ignored** (the
          subgradient is returned verbatim regardless of the outer chain
          rule). This matches predopt-benchmarks
          ShortestPath/Trainer/diff_layer.py::SPOlayer, where the
          backward also discards ``grad_output``. Practical effect: the
          gradient direction is independent of whether the outer
          reduction is ``.sum()``, ``.mean()``, or any linear scaling —
          the subgradient is what SPO+ defines and we hand it through
          unchanged.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from effect_by_residual.layers.base import _vectorize_pt, apply_fn
from effect_by_residual.losses._reduction import Reduction, reduce_loss
from effect_by_residual.programs.base import Program, goal_sign


class SPOFn(torch.autograd.Function):
    """SPO+ surrogate loss with custom backward."""

    @staticmethod
    def forward(
        ctx: Any,
        y_hat: torch.Tensor,
        y_true: torch.Tensor,
        sol_true: torch.Tensor,
        solver: Program,
    ) -> torch.Tensor:
        """Compute SPO+ loss.

        Parameters
        ----------
        y_hat : torch.Tensor, shape (B, D)
            Predicted costs.
        y_true : torch.Tensor, shape (B, D)
            True costs.
        sol_true : torch.Tensor, shape (B, D)
            True optimal solutions.
        solver : Program
            Combinatorial solver with a ``goal``.

        Returns
        -------
        loss : torch.Tensor (scalar)
            SPO+ surrogate loss.
        """
        sign = goal_sign(solver.goal)
        sol_hat = _vectorize_pt(solver, y_hat)
        ctx.save_for_backward(y_hat, y_true, sol_true)
        ctx.solver = solver
        # Match predopt-benchmarks: mm = 1 if minimize else -1. goal_sign is
        # the opposite convention (-1 minimize, +1 maximize), so -sign here.
        per_example = (-sign) * (sol_hat - sol_true) * y_true
        if y_hat.ndim >= 2:
            return per_example.reshape(y_hat.shape[0], -1).sum(dim=-1)
        return per_example.sum()

    @staticmethod
    def backward(
        ctx: Any, grad_output: torch.Tensor
    ) -> tuple[torch.Tensor, None, None, None]:
        # ``grad_output`` is intentionally unused — see module docstring and
        # predopt-benchmarks ShortestPath/Trainer/diff_layer.py::SPOlayer.
        del grad_output
        y_hat, y_true, sol_true = ctx.saved_tensors
        solver = ctx.solver
        sign = goal_sign(solver.goal)
        y_spo = 2 * y_hat - y_true
        sol_spo = _vectorize_pt(solver, y_spo)
        return (-sign) * (sol_true - sol_spo), None, None, None


def spo_loss(
    y_hat: torch.Tensor,
    y_true: torch.Tensor,
    sol_true: torch.Tensor,
    solver: Program,
    reduction: Reduction = "mean",
) -> torch.Tensor:
    """Functional interface for SPO+ loss.

    Parameters
    ----------
    y_hat : torch.Tensor, shape (B, D)
        Predicted costs.
    y_true : torch.Tensor, shape (B, D)
        True costs.
    sol_true : torch.Tensor, shape (B, D)
        True optimal solutions.
    solver : Program
        Combinatorial solver with a ``goal``.
    reduction : "sum", "mean", or None, default "mean"
        How to reduce the per-example loss vector. ``None`` returns the
        ``(B,)`` per-example tensor unchanged.

    Returns
    -------
    loss : torch.Tensor
        Scalar for ``"sum"`` / ``"mean"``; shape ``(B,)`` for ``None``.
    """
    loss = apply_fn(SPOFn, y_hat, y_true, sol_true, solver)
    return reduce_loss(loss, reduction)


class SPO(nn.Module):
    """SPO+ surrogate loss module.

    Parameters
    ----------
    solver : Program
        Combinatorial solver with a ``goal``.
    reduction : "sum", "mean", or None, default "mean"
        Per-batch reduction applied to the per-example loss vector.
    """

    def __init__(self, solver: Program, reduction: Reduction = "mean"):
        super().__init__()
        self.solver = solver
        self.reduction = reduction

    def forward(
        self,
        y_hat: torch.Tensor,
        y_true: torch.Tensor,
        sol_true: torch.Tensor,
    ) -> torch.Tensor:
        return spo_loss(y_hat, y_true, sol_true, self.solver, self.reduction)

    def extra_repr(self) -> str:
        return f"solver={self.solver}, reduction={self.reduction!r}"
