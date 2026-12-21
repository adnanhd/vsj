"""Forward-side observers: derive scalars from the layer's Jacobian.

Attach to any :class:`~effect_by_residual.layers.base.JacobianLayer`
via ``layer.attach(obs)``; the layer's forward hook calls
``obs.on_forward(J=...)`` once per observed step.

J arrives as a torch.Tensor (the JacobianLayer contract); the observers
operate on it directly via torch ops and never round-trip through numpy.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Optional, Union

import numpy as np
import torch
from numpy.typing import NDArray

from .base import LayerObserver

if TYPE_CHECKING:
    from ..layers.base import Layer


_JLike = Union[NDArray[np.float64], torch.Tensor]


def _as_tensor(J: _JLike) -> torch.Tensor:
    """Coerce numpy or torch input to a float64 torch tensor on CPU.

    Observers stay tolerant of either input flavour so legacy callers
    (that hand them a numpy array directly) still work; the layer hook
    path always supplies a Tensor.
    """
    if isinstance(J, torch.Tensor):
        return J.detach().to(dtype=torch.float64)
    return torch.as_tensor(np.asarray(J), dtype=torch.float64)


class SpectralNormObserver(LayerObserver):
    """Top singular value of J: ``sigma_max(J) = ||J||_2``.

    One SVD per recorded step. Use ``ewma_alpha`` and ``history=False``
    for bounded memory at long training runs.
    """

    name = "spectral_norm"

    def on_forward(self, *, J: _JLike, layer: "Layer", step: int) -> None:
        J_t = _as_tensor(J)
        self._record(float(torch.linalg.matrix_norm(J_t, ord=2).item()))


class RankObserver(LayerObserver):
    """Numerical rank of J via :func:`torch.linalg.matrix_rank`.

    Pass ``tol`` to override the default singular-value cutoff.
    """

    name = "rank"

    def __init__(self, tol: Optional[float] = None, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._tol = tol

    def on_forward(self, *, J: _JLike, layer: "Layer", step: int) -> None:
        J_t = _as_tensor(J)
        if self._tol is None:
            r = int(torch.linalg.matrix_rank(J_t).item())
        else:
            r = int(torch.linalg.matrix_rank(J_t, atol=self._tol).item())
        self._record(float(r))


class ConstraintViolationObserver(LayerObserver):
    """Frobenius norm of ``F @ J``.

    For Effect-by-Residual the design target is ``F @ J = 0``; the
    Frobenius norm here measures how far the realised Jacobian
    deviates. Pass the equality constraint matrix ``F`` (typically
    ``solver.A_eq``) at construction.
    """

    name = "constraint_violation"

    def __init__(self, F: _JLike, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._F = _as_tensor(F)

    def on_forward(self, *, J: _JLike, layer: "Layer", step: int) -> None:
        J_t = _as_tensor(J)
        self._record(float(torch.linalg.norm(self._F @ J_t).item()))


class DriftObserver(LayerObserver):
    """Frobenius norm of ``J - J_prev``: step-to-step Jacobian change.

    Skips the first call (no previous J). Holds one ``J_prev`` matrix
    on the observer; :meth:`reset` releases that memory.
    """

    name = "drift"

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._prev: Optional[torch.Tensor] = None

    def on_forward(self, *, J: _JLike, layer: "Layer", step: int) -> None:
        J_t = _as_tensor(J)
        if self._prev is not None and self._prev.shape == J_t.shape:
            self._record(float(torch.linalg.norm(J_t - self._prev).item()))
        self._prev = J_t.clone()

    def reset(self) -> None:
        super().reset()
        self._prev = None
