"""Shared reduction helper for loss modules.

Mirrors PyTorch's ``reduction=`` convention on built-in losses (see e.g.
``nn.MSELoss``): the no-reduction case is the **string** ``"none"``, not
the Python sentinel ``None``.
"""

from __future__ import annotations

from typing import Literal

import torch

Reduction = Literal[
    "sum", "mean", "none", "max", "min", "median", "prod", "std", "var", "logsumexp"
]
"""Type alias accepted by every loss in this package."""


def reduce_loss(loss: torch.Tensor, reduction: Reduction, dim: int = 0) -> torch.Tensor:
    """Apply ``reduction`` to a per-example loss tensor.

    Parameters
    ----------
    loss : torch.Tensor
        Per-example loss values, typically shape ``(B,)`` for batched
        input or scalar for unbatched.
    reduction : str
        - ``"mean"``: average over ``dim`` (returns a scalar for 1D input).
        - ``"sum"``: sum over ``dim``.
        - ``"max"`` / ``"min"`` / ``"median"``: order-statistic reduction.
        - ``"prod"``: product over ``dim``.
        - ``"std"`` / ``"var"``: dispersion reduction.
        - ``"logsumexp"``: numerically-stable ``log(sum(exp(loss)))``.
        - ``"none"``: pass the per-example tensor through unchanged.
    dim : int, default 0
        Axis along which to reduce. Ignored when ``reduction="none"``
        or when ``loss`` is a scalar tensor.

    Returns
    -------
    torch.Tensor
    """
    if reduction == "mean":
        return loss.mean(dim=dim) if loss.ndim > 0 else loss
    if reduction == "sum":
        return loss.sum(dim=dim) if loss.ndim > 0 else loss
    if reduction == "max":
        return loss.max(dim=dim).values if loss.ndim > 0 else loss
    if reduction == "min":
        return loss.min(dim=dim).values if loss.ndim > 0 else loss
    if reduction == "median":
        return loss.median(dim=dim).values if loss.ndim > 0 else loss
    if reduction == "prod":
        return loss.prod(dim=dim) if loss.ndim > 0 else loss
    if reduction == "std":
        return loss.std(dim=dim) if loss.ndim > 0 else loss
    if reduction == "var":
        return loss.var(dim=dim) if loss.ndim > 0 else loss
    if reduction == "logsumexp":
        return loss.logsumexp(dim=dim) if loss.ndim > 0 else loss
    if reduction == "none":
        return loss
    raise ValueError(
        "reduction must be one of "
        + "'sum', 'mean', 'none', 'max', 'min', 'median', "
        + "'prod', 'std', 'var', 'logsumexp'; "
        + f"got {reduction!r}"
    )
