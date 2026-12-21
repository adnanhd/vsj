"""Observer base classes.

Two observer flavours, both built on the same scalar-stream accumulator:

- :class:`LayerObserver` — attaches to a :class:`~effect_by_residual.layers.base.Layer`
  via ``layer.attach(obs)``; fires automatically from forward / backward hooks.
- :class:`SolutionObserver` — invoked manually in the training loop with the
  data needed to compute the metric (typically ``s_hat``, ``s_star``, ``cost``).
  Layer hooks can't supply ground truth, so this flavour stays manual.

Both share the :class:`_ScalarStreamObserver` mixin which keeps a per-metric
record (history + running max/min/mean/var, optional EWMA, optional ring
buffer). Subclasses just override the appropriate signal method (``on_forward``
/ ``on_backward`` / ``update``) and call ``self._record(value)``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, List, Optional, Union

import numpy as np
import torch
from numpy.typing import NDArray

if TYPE_CHECKING:
    from ..layers.base import Layer

# Jacobian and gradient may arrive as numpy (legacy SolutionObserver paths)
# or torch (the unified Layer.jacobian contract).
_JLike = Union[NDArray[np.float64], torch.Tensor]


class _ScalarStreamObserver:
    """Per-metric scalar accumulator — shared by every concrete observer.

    Keeps a full history (or ring-buffered ``max_history``), running
    ``max`` / ``min`` / ``mean`` / ``var`` (Welford-style via
    ``E[X²] − E[X]²`` plus a non-negative clamp), and an optional
    exponential moving average. Subclasses extract one scalar per
    signal and call :meth:`_record`.
    """

    name: str = "_scalar_stream"

    def __init__(
        self,
        history: bool = True,
        ewma_alpha: float = 0.0,
        max_history: Optional[int] = None,
    ) -> None:
        self._record_history = history
        self._max_history = max_history
        self._ewma_alpha = ewma_alpha
        self._history: List[float] = []
        self._ewma: Optional[float] = None
        self._max: float = float("-inf")
        self._min: float = float("inf")
        self._sum: float = 0.0
        self._sum_sq: float = 0.0
        self._count: int = 0

    def _record(self, value: float) -> None:
        if self._record_history:
            self._history.append(value)
            if self._max_history is not None and len(self._history) > self._max_history:
                self._history.pop(0)
        if self._ewma_alpha > 0:
            self._ewma = (
                value
                if self._ewma is None
                else self._ewma_alpha * self._ewma + (1.0 - self._ewma_alpha) * value
            )
        if value > self._max:
            self._max = value
        if value < self._min:
            self._min = value
        self._sum += value
        self._sum_sq += value * value
        self._count += 1

    def snapshot(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {"count": self._count}
        if self._count > 0:
            mean = self._sum / self._count
            out["max"] = self._max
            out["min"] = self._min
            out["mean"] = mean
            out["var"] = max(0.0, self._sum_sq / self._count - mean * mean)
        if self._record_history:
            out["history"] = list(self._history)
        if self._ewma is not None:
            out["ewma"] = self._ewma
        return out

    def reset(self) -> None:
        self._history.clear()
        self._ewma = None
        self._max = float("-inf")
        self._min = float("inf")
        self._sum = 0.0
        self._sum_sq = 0.0
        self._count = 0


class LayerObserver(_ScalarStreamObserver):
    """Layer-attached observer: fires from a layer's forward / backward hooks.

    Subclasses override :meth:`on_forward` (to react to a freshly
    computed Jacobian) and/or :meth:`on_backward` (to react to the
    gradient produced by the layer's backward). Both default to no-op,
    so a "J-only" observer doesn't need to think about backward and
    vice-versa.

    The ``name`` attribute is used as the key under which a layer
    stores the observer (``layer.observers[name]``).
    """

    name: str = "layer_observer"

    def on_forward(self, *, J: _JLike, layer: "Layer", step: int) -> None:
        """React to a newly computed Jacobian. Default: no-op."""
        pass

    def on_backward(self, *, grad: _JLike, layer: "Layer", step: int) -> None:
        """React to the layer's input-gradient. Default: no-op."""
        pass


class SolutionObserver(_ScalarStreamObserver):
    """Solution-level observer: invoked manually with the data the metric needs.

    These observers track quality of the predicted solution against
    ground truth or the constraint set. Layer hooks can't supply
    ``s_star`` or the cost vector, so the user invokes them in the
    training loop:

    .. code-block:: python

        regret = RegretObserver()
        feas = FeasibilityObserver(F=F, b=b)
        for x, y, c in loader:
            s_hat = layer(x).detach().cpu().numpy()
            s_star = y.cpu().numpy()
            cost = c.cpu().numpy()
            regret.update(s_hat=s_hat, s_star=s_star, cost=cost)
            feas.update(s_hat=s_hat)
        regret.snapshot()  # {"count", "max", "min", "mean", "var", "history"}

    Subclasses define ``update(...)`` with the kwargs they actually
    need; signatures vary by metric.
    """

    name: str = "solution_observer"
