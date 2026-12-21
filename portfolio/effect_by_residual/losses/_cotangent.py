"""The covector that carries an estimator's update through an EbR layer.

Each surrogate here forms its own update ``g`` and routes it through the layer
by handing ``(s * w).sum()`` to autograd, so the backward returns the operator
applied to ``w``. Which ``w`` that is depends on which of the paper's two
constructions the layer is:

* Section 4.1, the Jacobian track, applies ``J = Pi P`` with ``P = sign M^-1``,
  so the goal sign arrives from inside the layer and the cotangent is written
  without it;
* Section 4.2, the VJP track, assigns no prior and applies ``Pi`` alone, so the
  sign has to be carried here instead.

One helper rather than a sign written per module, because a loss is handed
whichever layer the caller built: ``EbRFY`` in particular is a Jacobian-track
loss that is routinely given the ``spo`` layer.
"""

from typing import Any

import torch

from ..programs.base import goal_sign


def cotangent(layer: Any, update: torch.Tensor) -> torch.Tensor:
    """The covector that propagates ``update`` through ``layer`` unchanged.

    ``Pi`` is linear, so requiring the same gradient out of both tracks fixes
    the VJP track's covector to be ``sign`` times the Jacobian track's, and
    ``sign`` is exactly ``+1`` or ``-1``: an exact negation, which is why the
    two tracks agree bit for bit and not merely to tolerance.

    What does move is the scalar the loss returns. ``(s * w).sum()`` flips sign
    on a VJP-track layer. It was never the SPO+ / DBB / IMLE loss value, only a
    linear carrier whose gradient is the update.
    """
    if layer.track == "vjp":
        return update
    return goal_sign(layer.solver.goal) * update


__all__ = ["cotangent"]
