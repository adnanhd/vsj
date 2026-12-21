"""Backward-side observers — derive scalars from the layer's input gradient.

Attach to any :class:`~effect_by_residual.layers.base.Layer` via
``layer.attach(obs)``; the layer's backward hook calls
``obs.on_backward(grad=…)`` once per observed step with ``grad`` set
to the gradient w.r.t. the layer's input (``dL/dz``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Union

import numpy as np
import torch
from numpy.typing import NDArray

from .base import LayerObserver

if TYPE_CHECKING:
    from ..layers.base import Layer

_GLike = Union[NDArray[np.float64], torch.Tensor]


class GradNormObserver(LayerObserver):
    """L2 norm of ``dL/dz``: the gradient the layer hands back to its input."""

    name = "grad_norm"

    def on_backward(self, *, grad: _GLike, layer: "Layer", step: int) -> None:
        self._record(float(np.linalg.norm(np.asarray(grad))))


class DeadRatioObserver(LayerObserver):
    """Fraction of gradient entries with absolute value below ``tol``.

    Useful for spotting "dead-neuron" / saturated-region symptoms in
    the backward signal.
    """

    name = "dead_ratio"

    def __init__(self, tol: float = 1e-8, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._tol = tol

    def on_backward(self, *, grad: _GLike, layer: "Layer", step: int) -> None:
        self._record(float(np.mean(np.abs(np.asarray(grad)) < self._tol)))
