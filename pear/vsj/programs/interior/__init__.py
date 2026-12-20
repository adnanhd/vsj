"""Interior-point forward programs, one module per regulariser.

    barrier    Omega = -mu sum log x          H = mu diag(1/x^2)
    entropy    Omega =  mu sum x(log x - 1)   H = mu diag(1/x)
    quadratic  Omega =  1/2 x^T Q x           H = Q
    norm       Omega =  mu ||x||_2            H = (mu/r)(I - x x^T/r^2), r = ||x||

    barrier -> IntOpt;  entropy -> Sinkhorn / FY;  quadratic -> QPTL / OptNet;
    norm -> DCOL, whose forward is the cone and not the QP.

The first three H are diagonal and the fourth is not: the norm's H is dense, and
it is SINGULAR along x -- ``||x||`` is positively homogeneous of degree one, so
Euler gives ``H x = 0`` and rank(H) = n-1. Anything that inverts H needs a ridge
there; see :mod:`.norm`.

``base`` holds what the separable three share: the solve ladder, the Bregman
decomposition, and the metric adaptor for VSJ's ``metric=`` port. ``quadratic``
and ``norm`` derive from ``Program`` directly instead, because that base is
written around a separable regulariser (it builds H from ``hessian_diagonal``)
and neither of those two has one.
"""

from .barrier import LogBarrierLP
from .base import InteriorPointLP
from .entropy import LogEntropyLP
from .norm import NormRegularizedLP
from .quadratic import BQP, IQP, MIQP, QP

__all__ = [
    "BQP",
    "IQP",
    "MIQP",
    "QP",
    "InteriorPointLP",
    "LogBarrierLP",
    "LogEntropyLP",
    "NormRegularizedLP",
]
