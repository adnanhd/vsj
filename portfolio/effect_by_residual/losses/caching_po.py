"""Cache-based Predict-then-Optimize surrogate losses (Mulamba et al., 2021).

Maintains a cache of previously seen solutions and computes various
surrogate losses (pointwise, pairwise, listwise, NCE, MAP, etc.)
that compare predicted costs against cached solutions.

The cache grows stochastically: at each training step, with probability
``growth``, the solver is called on the current predictions and the
resulting solutions are added to the cache (de-duplicated).
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from effect_by_residual.layers.base import _vectorize_pt
from effect_by_residual.losses._reduction import Reduction, reduce_loss
from effect_by_residual.programs import Program, goal_sign


def _grow_cache(
    solver: Program,
    cache: torch.Tensor,
    y_hat: torch.Tensor,
) -> torch.Tensor:
    """Solve for current predictions and append unique solutions to cache.

    Parameters
    ----------
    solver : Program
        Combinatorial solver.
    cache : torch.Tensor, shape (C, D)
        Current solution cache.
    y_hat : torch.Tensor, shape (B, D)
        Predicted cost vectors.

    Returns
    -------
    cache : torch.Tensor, shape (C', D)
        Updated cache with new unique solutions appended.
    """
    new_sols = _vectorize_pt(solver, y_hat)  # (B, D)
    combined = torch.cat([cache, new_sols.detach().cpu()], dim=0)
    combined_np = combined.numpy()
    unique_np = np.unique(combined_np, axis=0)
    return torch.from_numpy(unique_np).float()


# ──────────────────────────────────────────────────────────────────────────────
# Individual loss functions
# ──────────────────────────────────────────────────────────────────────────────


def _nce_loss(
    y_hat: torch.Tensor,
    sol_true: torch.Tensor,
    cache: torch.Tensor,
    sign: float,
) -> torch.Tensor:
    """NCE per-example: mean over cache of sign*(sol_true - cache_sol) . y_hat."""
    mm = -sign  # package convention: predopt's mm = -our sign (see losses/spo.py)
    per_example = [
        (mm * (sol_true[i] - cache) * y_hat[i]).sum(dim=1).mean()
        for i in range(len(y_hat))
    ]
    return torch.stack(per_example)


def _nce_c_loss(
    y_hat: torch.Tensor,
    y_true: torch.Tensor,
    sol_true: torch.Tensor,
    cache: torch.Tensor,
    sign: float,
) -> torch.Tensor:
    """NCE with cost residual correction (per-example)."""
    mm = -sign  # package convention: predopt's mm = -our sign (see losses/spo.py)
    per_example = [
        (mm * (sol_true[i] - cache) * (y_hat[i] - y_true[i])).sum(dim=1).mean()
        for i in range(len(y_hat))
    ]
    return torch.stack(per_example)


def _map_loss(
    y_hat: torch.Tensor,
    sol_true: torch.Tensor,
    cache: torch.Tensor,
    sign: float,
) -> torch.Tensor:
    """MAP per-example: max over cache instead of mean."""
    mm = -sign  # package convention: predopt's mm = -our sign (see losses/spo.py)
    per_example = [
        (mm * (sol_true[i] - cache) * y_hat[i]).sum(dim=1).max()
        for i in range(len(y_hat))
    ]
    return torch.stack(per_example)


def _map_c_loss(
    y_hat: torch.Tensor,
    y_true: torch.Tensor,
    sol_true: torch.Tensor,
    cache: torch.Tensor,
    sign: float,
) -> torch.Tensor:
    """MAP with cost residual correction (per-example)."""
    mm = -sign  # package convention: predopt's mm = -our sign (see losses/spo.py)
    per_example = [
        (mm * (sol_true[i] - cache) * (y_hat[i] - y_true[i])).sum(dim=1).max()
        for i in range(len(y_hat))
    ]
    return torch.stack(per_example)


def _pointwise_loss(
    y_hat: torch.Tensor,
    y_true: torch.Tensor,
    cache: torch.Tensor,
) -> torch.Tensor:
    """Pointwise per-example: squared difference of cache-weighted costs."""
    per_example = [
        ((cache * y_hat[i]) - (cache * y_true[i])).square().mean()
        for i in range(len(y_hat))
    ]
    return torch.stack(per_example)


def _pairwise_loss(
    y_hat: torch.Tensor,
    y_true: torch.Tensor,
    cache: torch.Tensor,
    sign: float,
    margin: float,
) -> torch.Tensor:
    """Pairwise hinge (margin) ranking loss (per-example)."""
    mm = -sign  # package convention: predopt's mm = -our sign (see losses/spo.py)
    relu = torch.nn.ReLU()
    per_example: list[torch.Tensor] = []
    # zero_like_yhat keeps the autograd graph attached even for short-circuit
    # samples; without this, when every sample takes the < 2-indices branch
    # the stacked loss has no grad_fn and backward crashes.
    zero_like_yhat = (
        (y_hat * 0.0).sum(dim=1)
        if y_hat.dim() >= 2
        else (y_hat * 0.0).sum().unsqueeze(0)
    )
    for i in range(len(y_hat)):
        _, indices = np.unique(
            (mm * y_true[i] * cache).sum(dim=1).detach().cpu().numpy(),
            return_index=True,
        )
        if len(indices) < 2:
            per_example.append(zero_like_yhat[i])
            continue
        big_ind = [indices[0] for _ in range(len(indices) - 1)]
        small_ind = [indices[p + 1] for p in range(len(indices) - 1)]
        per_example.append(
            relu(
                margin
                + mm
                * (cache[big_ind] * y_hat[i] - cache[small_ind] * y_hat[i]).sum(dim=1)
            ).mean()
        )
    return torch.stack(per_example)


def _pairwise_diff_loss(
    y_hat: torch.Tensor,
    y_true: torch.Tensor,
    cache: torch.Tensor,
    sign: float,
) -> torch.Tensor:
    """Pairwise difference ranking loss (per-example)."""
    mm = -sign  # package convention: predopt's mm = -our sign (see losses/spo.py)
    per_example: list[torch.Tensor] = []
    # zero_like_yhat keeps the autograd graph attached even for short-circuit
    # samples; without this, when every sample takes the < 2-indices branch
    # the stacked loss has no grad_fn and backward crashes.
    zero_like_yhat = (
        (y_hat * 0.0).sum(dim=1)
        if y_hat.dim() >= 2
        else (y_hat * 0.0).sum().unsqueeze(0)
    )
    for i in range(len(y_hat)):
        _, indices = np.unique(
            (mm * y_true[i] * cache).sum(dim=1).detach().cpu().numpy(),
            return_index=True,
        )
        if len(indices) < 2:
            per_example.append(zero_like_yhat[i])
            continue
        big_ind = [indices[0] for _ in range(len(indices) - 1)]
        small_ind = [indices[p + 1] for p in range(len(indices) - 1)]
        per_example.append(
            (
                (cache[big_ind] * y_hat[i] - cache[small_ind] * y_hat[i]).sum(dim=1)
                - (cache[big_ind] * y_true[i] - cache[small_ind] * y_true[i]).sum(dim=1)
            )
            .square()
            .mean()
        )
    return torch.stack(per_example)


def _listwise_loss(
    y_hat: torch.Tensor,
    y_true: torch.Tensor,
    cache: torch.Tensor,
    sign: float,
    temperature: float,
) -> torch.Tensor:
    """Listwise ranking loss using softmax cross-entropy over cache scores (per-example)."""
    mm = -sign  # package convention: predopt's mm = -our sign (see losses/spo.py)
    per_example: list[torch.Tensor] = []
    for i in range(len(y_hat)):
        pred_scores = (-mm * y_hat[i] * cache / temperature).sum(dim=1)
        true_scores = (-mm * y_true[i] * cache / temperature).sum(dim=1)
        per_example.append(
            -(F.log_softmax(pred_scores, dim=0) * F.softmax(true_scores, dim=0)).mean()
        )
    return torch.stack(per_example)


# ──────────────────────────────────────────────────────────────────────────────
# Loss type registry
# ──────────────────────────────────────────────────────────────────────────────

_LOSS_TYPES = {
    "pointwise",
    "pairwise",
    "pairwise_diff",
    "listwise",
    "NCE",
    "MAP",
    "NCE_c",
    "MAP_c",
    "MAP_c_actual",
}


# ──────────────────────────────────────────────────────────────────────────────
# Module
# ──────────────────────────────────────────────────────────────────────────────


class CachingPO(nn.Module):
    """Cache-based Predict-then-Optimize surrogate loss module.

    Maintains an internal cache of solutions and computes a chosen
    surrogate loss against that cache. The cache grows stochastically
    during training.

    Parameters
    ----------
    solver : Program
        Combinatorial solver with a ``goal``.
    init_cache : torch.Tensor, shape (C, D)
        Initial solution cache.
    loss : str
        Loss variant. One of: ``"pointwise"``, ``"pairwise"``,
        ``"pairwise_diff"``, ``"listwise"``, ``"NCE"``, ``"MAP"``,
        ``"NCE_c"``, ``"MAP_c"``, ``"MAP_c_actual"``.
    tau : float
        Margin (for pairwise) or temperature (for listwise). Default: ``0.0``.
    growth : float
        Probability of growing the cache at each forward call.
        Default: ``0.1``.
    reduction : "sum", "mean", or None, default "mean"
        Per-batch reduction applied to the per-example loss vector.
    """

    def __init__(
        self,
        solver: Program,
        init_cache: torch.Tensor,
        loss: str = "NCE",
        tau: float = 0.0,
        growth: float = 0.1,
        reduction: Reduction = "mean",
    ):
        super().__init__()
        if loss not in _LOSS_TYPES:
            raise ValueError(
                f"Invalid loss {loss!r}. Choose from: {sorted(_LOSS_TYPES)}"
            )
        self.solver = solver
        self.loss_type = loss
        self.tau = tau
        self.growth = growth
        self.reduction = reduction

        # De-duplicate initial cache
        cache_np = init_cache.detach().cpu().numpy()
        cache_np = np.unique(cache_np, axis=0)
        self.cache = torch.from_numpy(cache_np).float()

    def forward(
        self,
        y_hat: torch.Tensor,
        y_true: torch.Tensor,
        sol_true: torch.Tensor,
    ) -> torch.Tensor:
        """Compute cache-based surrogate loss.

        Parameters
        ----------
        y_hat : torch.Tensor, shape (B, D)
            Predicted costs.
        y_true : torch.Tensor, shape (B, D)
            True costs.
        sol_true : torch.Tensor, shape (B, D)
            True optimal solutions.

        Returns
        -------
        loss : torch.Tensor (scalar)
            Surrogate loss.
        """
        # Stochastic cache growth
        if np.random.random() < self.growth or len(self.cache) == 0:
            self.cache = _grow_cache(self.solver, self.cache, y_hat)

        cache = self.cache.to(y_hat.device, y_hat.dtype)
        sign = goal_sign(self.solver.goal)
        loss_type = self.loss_type

        if loss_type == "NCE":
            per_example = _nce_loss(y_hat, sol_true, cache, sign)
        elif loss_type == "NCE_c":
            per_example = _nce_c_loss(y_hat, y_true, sol_true, cache, sign)
        elif loss_type == "MAP":
            per_example = _map_loss(y_hat, sol_true, cache, sign)
        elif loss_type in ("MAP_c", "MAP_c_actual"):
            per_example = _map_c_loss(y_hat, y_true, sol_true, cache, sign)
        elif loss_type == "pointwise":
            per_example = _pointwise_loss(y_hat, y_true, cache)
        elif loss_type == "pairwise":
            per_example = _pairwise_loss(y_hat, y_true, cache, sign, self.tau)
        elif loss_type == "pairwise_diff":
            per_example = _pairwise_diff_loss(y_hat, y_true, cache, sign)
        elif loss_type == "listwise":
            per_example = _listwise_loss(y_hat, y_true, cache, sign, self.tau)
        else:
            raise ValueError(f"Unknown loss type: {loss_type!r}")
        # ``reduction="mean"`` / ``"sum"`` use a sequential ``acc + per_example[i]``
        # accumulation rather than ``per_example.mean()`` / ``.sum()`` so the
        # float32 rounding order matches predopt-benchmarks
        # ``Trainer/CacheLosses.py`` bit-for-bit (its ``loss += ... ; loss /= B``
        # idiom). Pairwise summation reductions diverge by ~1 ulp from this
        # which is enough to fail bit-for-bit parity tests on certain seeds.
        if self.reduction == "none" or per_example.ndim == 0:
            return per_example
        if self.reduction in ("mean", "sum"):
            # Sequential ``acc + per_example[i]`` accumulation matches
            # predopt-benchmarks' ``loss += ... ; loss /= B`` idiom
            # bit-for-bit. Pairwise summation reductions diverge by ~1
            # ulp which is enough to fail bit-for-bit parity tests on
            # certain seeds.
            acc = per_example.new_zeros(())
            for i in range(per_example.shape[0]):
                acc = acc + per_example[i]
            if self.reduction == "mean":
                return acc / per_example.shape[0]
            return acc
        # Other reductions ("max", "min", "median", "prod", "std", "var",
        # "logsumexp") delegate to the shared helper. They are not part of
        # the predopt parity surface, so float-order matching does not
        # apply.
        return reduce_loss(per_example, self.reduction)

    def extra_repr(self) -> str:
        return (
            f"solver={self.solver}, loss={self.loss_type!r}, "
            + f"tau={self.tau}, growth={self.growth}, "
            + f"reduction={self.reduction!r}, cache_size={len(self.cache)}"
        )
