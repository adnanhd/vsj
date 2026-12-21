"""Observers — pluggable diagnostic accumulators.

Two flavours sharing the same scalar-stream accumulator base:

- :class:`LayerObserver` (and its concrete subclasses
  :class:`SpectralNormObserver`, :class:`RankObserver`,
  :class:`ConstraintViolationObserver`, :class:`DriftObserver`,
  :class:`GradNormObserver`, :class:`DeadRatioObserver`) attach to a
  :class:`~effect_by_residual.layers.base.Layer` via
  ``layer.attach(obs)`` and fire automatically from forward / backward
  hooks.
- :class:`SolutionObserver` (and its concrete subclasses
  :class:`RegretObserver`, :class:`FeasibilityObserver`,
  :class:`IntegralityGapObserver`) are invoked manually in the
  training loop with the data each metric needs (``s_hat``,
  ``s_star``, ``cost``, ...).

All observers support :meth:`snapshot` (returns a dict with ``count``
/ ``max`` / ``min`` / ``mean`` / ``var`` / optional ``history`` /
optional ``ewma``) and :meth:`reset` (clears accumulated state).
"""

from .base import LayerObserver, SolutionObserver
from .gradient import DeadRatioObserver, GradNormObserver
from .jacobian import (
    ConstraintViolationObserver,
    DriftObserver,
    RankObserver,
    SpectralNormObserver,
)
from .solution import (
    FeasibilityObserver,
    IntegralityGapObserver,
    RegretObserver,
)

__all__ = [
    # Bases
    "LayerObserver",
    "SolutionObserver",
    # Forward-side (J-derived)
    "SpectralNormObserver",
    "RankObserver",
    "ConstraintViolationObserver",
    "DriftObserver",
    # Backward-side (gradient-derived)
    "GradNormObserver",
    "DeadRatioObserver",
    # Solution-level (manual update)
    "RegretObserver",
    "FeasibilityObserver",
    "IntegralityGapObserver",
]
