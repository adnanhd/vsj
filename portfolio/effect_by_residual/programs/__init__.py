"""Solver classes for combinatorial optimization.

Class hierarchy (graded by interface):

- :class:`CustomSolver` — just ``__call__(c) -> s``. No goal/sign.
- :class:`Program` — adds ``goal`` / ``sign``. Concrete; instantiable
  directly when only direction is needed.
- :class:`LP` — linear program with ``A_eq, b_eq, A_ub, b_ub, bounds``;
  scipy.optimize.linprog argument convention.
- :class:`BIP` — constraint-free binary integer program (argmax/argmin
  closed form). The fast path of an LP with no equality / inequality
  constraints and ``bounds=(0, 1)``.
- :class:`ILP` — wraps any user-supplied integer-output solver.
- :class:`QP` — quadratic program ``1/2 x^T Q x + c^T x`` over the same
  constraints; exposes ``.hessian`` / ``.metric`` (EbR's exact-KKT metric).
- :class:`InteriorPointLP` and its two regularisers,
  :class:`LogBarrierLP` / :class:`LogEntropyLP`
  — linear objective with a forward regulariser; solve to the interior point
  and expose ``.hessian(s*)`` / ``.metric(s*)`` for EbR's ``metric=`` port,
  plus ``.metric_inverse_diagonal(s*)``, the closed-form ``M^-1`` that Eq. 14
  reads instead of ever building ``M``.

"""

from .base import Goal, Program, goal_sign
from .bip import BIP
from .conic import SDP, SOCP, ConicProgram
from .custom import CustomSolver
from .ilp import ILP
from .interior import (
    BQP,
    IQP,
    MIQP,
    QP,
    EuclideanNorm,
    InteriorPointLP,
    IntOpt,
    LogBarrier,
    LogBarrierLP,
    LogEntropyLP,
    NegativeEntropy,
    PNormLP,
    RegularizedLP,
    Regularizer,
    SinkhornEntropy,
)
from .lp import LP
from .milp import MILP

__all__ = [
    # Hierarchy
    "Goal",
    "goal_sign",
    "CustomSolver",
    "Program",
    # LP family
    "LP",
    "BIP",
    "ILP",
    "MILP",
    # QP family — continuous QP via scipy; integer scaffolds require
    # a MIP-capable backend (Gurobi / SCIP) to be installed.
    "QP",
    "PNormLP",
    "InteriorPointLP",
    "IntOpt",
    "LogBarrierLP",
    "LogEntropyLP",
    "MIQP",
    "IQP",
    "BQP",
    # The regularisers themselves: one penalty per object, declaring its value,
    # its gradient, its curvature and its cvxpy spelling in one place. The
    # programs above hold one in ``.omega``. ``RegularizedLP`` is
    # ``InteriorPointLP`` under the name that says what it is.
    "RegularizedLP",
    "Regularizer",
    "LogBarrier",
    "NegativeEntropy",
    "SinkhornEntropy",
    "EuclideanNorm",
    # Conic family — scaffolds; backed by cvxpy / cvxpylayers in a
    # follow-up release.
    "ConicProgram",
    "SOCP",
    "SDP",
]
