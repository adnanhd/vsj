"""Ranking loss (RS / AP / aLRP) as a loss-track EbR estimator.

The directed relation ``R = I - W`` lives in the loss, not the layer: its VJP
``r^T R`` is fed through the euclidean mean-centring projector. Because ``R`` has
zero row sums, ``R Pi_I = R`` (B.13), so the layer reproduces ``r^T R``.

``argsort_relation`` is the uniform competition; ``error_driven_relation`` builds
``R`` from per-pair comparison weights (AP / aLRP).
"""

from typing import Any

import numpy as np
import torch
import torch.nn as nn
from numpy.typing import NDArray

from ._cotangent import cotangent


def argsort_relation(n: int) -> NDArray[np.float64]:
    """Uniform competition ``R_ij = delta_ij - (1 - delta_ij)/(n-1)``.

    The one canonical seat: ``functional.argsort_relation`` (torch) delegates
    here, since functional imports the layer tree and not the reverse.
    """
    if n < 2:
        raise ValueError(f"argsort relation needs n >= 2, got {n}")
    out: NDArray[np.float64] = np.eye(n) - (np.ones((n, n)) - np.eye(n)) / (n - 1)
    return out


def error_driven_relation(weights: NDArray[np.float64]) -> NDArray[np.float64]:
    """Error-driven ``R_ij = delta_ij - p(j|i)``, rows summing to zero.

    ``weights`` are nonnegative off-diagonal comparison weights; the diagonal is
    discarded and each row normalized to a conditional ``p(.|i)``.
    """
    W = np.asarray(weights, dtype=float).copy()
    if W.ndim != 2 or W.shape[0] != W.shape[1]:
        raise ValueError(f"weights must be square, got {W.shape}")
    np.fill_diagonal(W, 0.0)
    if (W < 0).any():
        raise ValueError("weights must be nonnegative")
    rowsum = W.sum(axis=1, keepdims=True)
    if (rowsum == 0).any():
        raise ValueError("every row needs at least one nonzero weight")
    out: NDArray[np.float64] = np.eye(W.shape[0]) - W / rowsum
    return out


class EbRRank(nn.Module):
    """RS / AP / aLRP ranking: feed the ranking update through the euclidean
    projector. Build the layer with ``EffectByResidual.subsume("rank", solver)``.

    ``item_error`` is the per-item error and ``relation`` the ranking relation,
    from :func:`argsort_relation` or :func:`error_driven_relation`. Their product
    is the update the ranking method would apply on its own.

    The scalar this returns is a carrier, not a loss value. Its gradient is the
    method's own update; the number itself is ``(s * w).sum()`` and it takes the
    sign of the VJP track's covector, which is the negation of the Jacobian
    track's (:func:`~._cotangent.cotangent`). Log the decision regret if you want
    a curve that descends.
    """

    def __init__(self, layer: Any) -> None:
        super().__init__()
        self.layer = layer

    def forward(
        self,
        *,
        predicted_cost: torch.Tensor,
        item_error: torch.Tensor,
        relation: NDArray[np.float64],
    ) -> torch.Tensor:
        relation_t = torch.as_tensor(
            np.asarray(relation, dtype=float),
            dtype=predicted_cost.dtype,
            device=predicted_cost.device,
        )
        update = item_error @ relation_t  # feasible, because relation @ 1 == 0
        solution: torch.Tensor = self.layer(predicted_cost)
        w = cotangent(self.layer, update)
        return (solution * w).reshape(predicted_cost.shape[0], -1).sum(-1).sum()


__all__ = ["argsort_relation", "error_driven_relation", "EbRRank"]
