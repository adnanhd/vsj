"""Interior-point forward programs, one module per regulariser.

    barrier    Omega = -mu sum log x          H = mu diag(1/x^2)
    entropy    Omega =  mu sum x log x        H = mu diag(1/x)
    quadratic  Omega =  1/2 x^T Q x           H = Q
    norm       Omega =  mu ||x||_2            H = (mu/r)(I - x x^T/r^2), r = ||x||

    barrier -> IntOpt;  entropy -> Sinkhorn / FY;  quadratic -> QPTL / OptNet;
    norm -> DCOL, whose forward is the cone and not the QP.

The first three H are diagonal and the fourth is not: the norm's H is dense, and
it is SINGULAR along x -- ``||x||`` is positively homogeneous of degree one, so
Euler gives ``H x = 0`` and rank(H) = n-1. Anything that inverts H needs a ridge
there; see :mod:`.norm`.

Each Omega above is declared ONCE, as a :class:`~.regularizer.Regularizer` in
``regularizer``: its value, its gradient, its curvature and its cvxpy spelling
in one object, which the program holds in ``self.omega`` and reads through the
method names its callers already use. They used to be four or five independent
pieces of code per program, able to drift with nothing watching -- and a drift
here does not crash, it makes the forward solve one program while Eq. 14
projects under the curvature of another.

``base`` holds what the separable three share: the conic forward (compiled once
per program, the cost a ``cvxpy.Parameter``), the certificate row map, and the
metric adaptor for VSJ's ``metric=`` port. ``quadratic`` and ``norm`` derive
from ``Program`` directly instead, because that base is written around a
separable regulariser (it builds H from ``hessian_diagonal``) and neither of
those two has one; ``norm`` shares the ``Regularizer`` all the same, which is
the part that is safe to share -- see the note at the foot of that module.

``RegularizedLP`` is ``InteriorPointLP`` under the name that says what it is:
a linear objective plus a declared regulariser. The class keeps its original
name as its own, because that is what ``subsume/`` binds and predopt imports.
"""

from .barrier import LogBarrierLP
from .base import InteriorPointLP
from .base import InteriorPointLP as RegularizedLP
from .entropy import LogEntropyLP
from .intopt import IntOpt
from .norm import PNormLP
from .quadratic import BQP, IQP, MIQP, QP
from .regularizer import (
    EuclideanNorm,
    LogBarrier,
    NegativeEntropy,
    Regularizer,
    SinkhornEntropy,
)

__all__ = [
    "BQP",
    "IQP",
    "MIQP",
    "QP",
    "EuclideanNorm",
    "InteriorPointLP",
    "IntOpt",
    "LogBarrier",
    "LogBarrierLP",
    "LogEntropyLP",
    "NegativeEntropy",
    "SinkhornEntropy",
    "PNormLP",
    "Regularizer",
    "RegularizedLP",
]
