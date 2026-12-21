"""``Program`` — adds optimization direction (``goal`` / ``sign``) on top
of :class:`~effect_by_residual.programs.custom.CustomSolver`.

This is the base for any "well-posed optimization problem" — a callable
``c -> s`` that knows whether it minimizes or maximizes its objective.
Subclasses (``LP``, ``QP``, ``ConicProgram``) add constraint structure
and backend dispatch.

Layers and losses that need the objective direction take ``Program`` as
their parameter type and read ``solver.goal``, deriving the scalar
orientation via :func:`goal_sign`:

- ``STE``, ``EffectAll``, ``DBB``  (orientation for the Jacobian factor)
- ``SPO+``, ``FenchelYoung``, ``CachingPO``, ``IdentityUpdate``  (orientation
  for the loss prefactor)

For layers that only need ``solver(c)`` see
:class:`~effect_by_residual.programs.custom.CustomSolver`. For layers
that also read ``solver.A_eq`` / ``A_ub`` see
:class:`~effect_by_residual.programs.lp.LP`.
"""

from __future__ import annotations

from typing import (
    Any,
    Callable,
    Dict,
    List,
    Literal,
    Optional,
    Sequence,
    Tuple,
    TypeVar,
    Union,
)

import numpy as np
from numpy.typing import NDArray

from .custom import CustomSolver

Goal = Literal["minimize", "maximize"]

#: The array family of a solution point. A separable program's ``M^-1`` is a
#: closed form in ``s*``, so it comes back in whatever family ``s*`` arrived in
#: (a torch central-path point on its own device, a numpy one in numpy) without
#: this module importing torch.
Point = TypeVar("Point", bound=Any)

#: Accepted input types for bounds before normalization.
BoundsInput = Union[
    Tuple[Optional[float], Optional[float]],  # scalar (lo, hi); None = unbounded
    Sequence[Tuple[Optional[float], Optional[float]]],  # per-variable [(lo, hi), ...]
    NDArray[np.float64],  # (nE, 2) array
]

#: A program's optimality at one point: ``(x, y_eq, y_ub, y_lo, y_hi)`` -- the
#: primal point, the equality multipliers, then the inequality and lower/upper
#: bound duals, which are nonnegative: a bound row is read for the size of its
#: dual alone (that is what weights it), never for a sign. ``None`` where the
#: program carries no such block.
Certificate = Tuple[
    NDArray[np.float64],
    Optional[NDArray[np.float64]],
    Optional[NDArray[np.float64]],
    NDArray[np.float64],
    NDArray[np.float64],
]


def _normalize_bounds(bounds: BoundsInput, nE: int) -> NDArray[np.float64]:
    """Normalize bounds to (nE, 2) float64 array.

    Accepts:
        - scalar tuple (lo, hi): broadcast to all variables
        - list of (lo, hi) tuples: one per variable, None -> +/-inf
        - (nE, 2) ndarray: used directly

    Returns NDArray[np.float64] of shape (nE, 2) with finite or +/-inf values.
    """
    if isinstance(bounds, np.ndarray) and bounds.shape == (nE, 2):
        return bounds.astype(np.float64)

    if (
        isinstance(bounds, (list, tuple))
        and len(bounds) == nE
        and isinstance(bounds[0], (list, tuple))
    ):
        # Per-variable: [(lo, hi), ...]
        arr = np.empty((nE, 2), dtype=np.float64)
        for i, (lo, hi) in enumerate(bounds):
            arr[i, 0] = lo if lo is not None else -np.inf
            arr[i, 1] = hi if hi is not None else np.inf
        return arr

    # Scalar (lo, hi)
    lo, hi = bounds
    lo = lo if lo is not None else -np.inf
    hi = hi if hi is not None else np.inf
    return np.broadcast_to(np.array([[lo, hi]], dtype=np.float64), (nE, 2)).copy()


def goal_sign(goal: Goal) -> float:
    """Jacobian diagonal sign of the argmin/argmax: ``-1`` for minimize,
    ``+1`` for maximize.

    The single source of the orientation scalar. ``goal`` is the source of
    truth (a program stores its direction, not a derived sign); callers that
    need the scalar orientation derive it here. In EbR this is exactly the
    cost-blind relation ``R = sign * I`` -- the ``argmin`` / ``argmax``
    corner read off the goal.
    """
    return -1.0 if goal == "minimize" else 1.0


class Program(CustomSolver):
    """Concrete optimization program with a direction.

    Parameters
    ----------
    fn : callable
        ``fn(c) -> s`` mapping cost vector to solution.
    goal : "minimize" or "maximize"
        Direction of the objective. The scalar orientation is derived from
        it via :func:`goal_sign` (there is no stored ``sign`` attribute).

    Attributes
    ----------
    goal : "minimize" or "maximize"
    """

    goal: Goal

    # Constraint matrices. Constraint-free programs (e.g. BIP) leave these at
    # the None class default; LP/QP/ILP set them per-instance and may use
    # scipy-shaped scalar/tuple/list/ndarray forms for ``bounds``. EBR reads
    # them directly, so every Program must expose them -- a None A_eq means
    # the null-space basis is the full ambient space (J = I, the STE corner).
    # Subclasses narrow these to their specific runtime type.
    A_eq: Any = None
    b_eq: Any = None
    A_ub: Any = None
    b_ub: Any = None
    bounds: Any = None
    # Execution family: "numpy" (default) or "torch". The type-driven torch
    # engines (QP / regularized programs) set this per-instance; EbR reads it to
    # pick the device-native forward/backward path.
    _family: str = "numpy"
    # Cost-to-RHS maps (M_eq, M_ub) for RHS-parametrized programs (b = M @ c,
    # fixed objective). EffectByResidual falls back to this when its rhs_map
    # kwarg is None, so such programs are declarable with no layer plumbing.
    # The rhs backward detects tightness against M_ub @ c numerically, so the
    # solver must return the program variables themselves.
    rhs_map: Any = None
    # Optional structured constraint-apply capability (matrix-free ``F @ v`` /
    # ``F^T @ u`` plus the row/col index structure of the equality block). A
    # program whose equality constraint has exploitable structure -- a
    # transport polytope's marginal incidence, say -- attaches one here so the
    # EbR omega VJP can take the O(m n) structured backward instead of
    # materialising a dense ``(k, n)`` kept-row matrix. ``None`` on a generic
    # program: the omega VJP falls back to the dense kept rows. The layer keys
    # its routing on the presence of this capability, never on a program or
    # corner name.
    equality_structure: Any = None
    # Optional self-certification capability: ``certify(z, s*) -> Certificate``,
    # the program's own optimality at the point its forward returned. A program
    # whose solution is not a vertex of its own LP relaxation -- a regularised
    # argmin, a QP -- attaches one here (``active_set_certificate`` below, or a
    # family-specific one) so the EbR backward reads the active set the forward
    # landed on rather than the one an LP solved at the linear cost reports.
    # ``None`` on a generic program: that relaxation is the certificate. The
    # layer keys on the presence of this capability, never on a program name.
    self_certificate: Any = None

    #: Whether this program's equality multiplier can carry the paper's own row
    #: weighting, ``d = (r + mu) / lambda`` (Sec 3.4). That needs a lambda which
    #: is a real dual and is nonnegative. A QP supplies neither: it returns its
    #: equality multiplier SIGNED, so ``d`` can come back negative and put the
    #: weight outside the ``[0, 1)`` the paper's own lemma proves for it.
    #: Measured over ten random costs on a simplex-constrained QP, that
    #: multiplier ran -3.0796 to 0.2489 and was negative on nine of them. It
    #: declares ``False`` and the layer refuses ``omega_eq=None`` rather than
    #: dividing by a dual it cannot use. The layer keys on this capability,
    #: never on a program name.
    #:
    #: The regularised argmin programs used to declare ``False`` as well, for a
    #: different reason: their certificate returned zero there, a placeholder,
    #: which would have sent ``d`` to infinity and silently deleted the equality
    #: block. That reason is gone. The cone solve reports a multiplier per
    #: constraint and the certificate reads it, so what comes back is a dual --
    #: 1.041318 (entropic) and 6.901261 (log barrier) on a simplex at mu = 1,
    #: closing stationarity at 4.4e-16 and 6.0e-12.
    equality_dual_is_weightable: bool = True

    def __init__(
        self,
        fn: Callable[[NDArray[np.float64]], NDArray[np.float64]],
        *,
        goal: Goal = "minimize",
    ) -> None:
        super().__init__(fn=fn)
        self.goal = goal

    @property
    def is_torch_family(self) -> bool:
        """Whether this program solves and differentiates on torch tensors.

        The one reading of ``_family``: a torch-family program keeps the EbR
        forward and backward on the cost's own device, a numpy-family one
        round-trips through numpy.
        """
        return self._family == "torch"

    def metric(
        self,
        s_star: Optional[NDArray[np.float64]] = None,
        z: Optional[NDArray[np.float64]] = None,
    ) -> Optional[NDArray[np.float64]]:
        """The forward regulariser's Hessian at ``s_star``, when the program
        has one (QP and the interior-point programs override this). The base
        program is unregularised -- no intrinsic metric -- so
        ``EffectByResidual(metric="auto")`` falls back to euclidean."""
        return None

    def prior_jacobian(
        self,
        s_star: Optional[NDArray[np.float64]],
        z: Optional[NDArray[np.float64]],
        metric_inverse: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """The VSJ prior ``P``: the unconstrained argmin sensitivity at
        ``s_star``, which is ``-M^-1`` for a minimize program and ``+M^-1`` for
        a maximize one. ``metric_inverse`` is the ``M^-1`` the layer resolved at
        ``(s_star, z)``, the same one that sits inside ``Pi``.

        This is where the goal enters Eq.14, and the only place it does: every
        constraint enters through ``Pi``, none through ``P``. A program whose
        surrogate sensitivity is not a multiple of ``M^-1`` -- a ranking
        relation, an orientation that varies per coordinate, a map with no
        minimize/maximize sense -- returns its own matrix here and the layer
        carries it unchanged. As with the other capabilities the layer keys on
        the override, never on a program name."""
        return goal_sign(self.goal) * metric_inverse

    def metric_inverse_diagonal(
        self, s_star: Optional[Point] = None
    ) -> Optional[Point]:
        """Diagonal of ``M^-1`` at ``s_star``, built without ever forming ``M``.

        Eq.14 reads the metric only through its inverse: ``Pi`` takes ``M^-1``
        and so does the prior ``P = sign M^-1``, and nothing takes ``M``. A
        program with a separable regulariser therefore hands the inverse over
        directly instead of letting the backward invert what it has just built.
        The difference is the difference between a quantity that diverges at a
        coordinate the forward drove to zero (entropic ``mu/s``, barrier
        ``mu/s^2``) and one that goes smoothly to zero there (``s/mu``,
        ``s^2/mu``).

        ``None`` on a generic program, and on a dense metric such as a QP's
        ``Q``: the backward falls back to inverting the resolved ``M``. As with
        the other capabilities the layer keys on the presence of the override,
        never on a program name."""
        return None

    def active_set_certificate(
        self, z: NDArray[np.float64], s_star: NDArray[np.float64], tol: float = 0.0
    ) -> Certificate:
        """The active set at ``s_star``, read off the solution itself.

        A coordinate sitting on one of its bounds and an ``A_ub`` row with no
        slack carry a unit dual, every other row a zero one, so ``F`` holds
        exactly the constraints the solution touches. The unit is an activity
        marker rather than a multiplier: no system is solved, and none has to
        be, since a dual is read only for whether its row is live. A program
        whose forward lands on its own optimal face -- a projection onto the
        simplex, a regularised argmin -- certifies itself this way.

        Parameters
        ----------
        z : ndarray
            The cost the forward solved at, which this reading does not consult.
        s_star : ndarray
            The solution the forward returned.
        tol : float
            Distance within which a coordinate counts as sitting on its bound.
            The default is exact equality, which is what a forward that lands on
            its own face gives: a simplex projection writes ``max(z - tau, 0)``
            and the coordinates it drops are bit-for-bit ``0.0``. A forward that
            only converges towards its face states its own accuracy here; a QP
            does not need to, since :meth:`QP.kkt_certificate` reads its solver's
            multipliers instead of any distance.
        """
        s = np.asarray(s_star, dtype=np.float64)
        bounds = _normalize_bounds(
            (None, None) if self.bounds is None else self.bounds, s.shape[0]
        )
        y_ub = None
        if self.A_ub is not None:
            slack = np.asarray(self.b_ub, dtype=np.float64) - np.asarray(self.A_ub) @ s
            y_ub = (np.abs(slack) <= tol).astype(np.float64)
        return (
            s,
            None if self.A_eq is None else np.ones(self.A_eq.shape[0]),
            y_ub,
            (np.abs(s - bounds[:, 0]) <= tol).astype(np.float64),
            (np.abs(s - bounds[:, 1]) <= tol).astype(np.float64),
        )


def default_prior_scale(program: Program) -> Optional[float]:
    """The scale of the default prior ``P = scale M^-1``, or ``None`` when
    ``program`` supplies a prior of its own, which no scalar describes.

    The matrix-free forms of Eq.14 hold the metric as a diagonal and never
    materialise the ``(n, n)`` operator a general ``P`` would have to multiply
    into, so they carry the prior as a scale on that diagonal. They ask here,
    and refuse the program that answers None.
    """
    if type(program).prior_jacobian is not Program.prior_jacobian:
        return None
    return goal_sign(program.goal)


#: One keyword a call hands the solver beside the cost: a scalar or array the
#: whole batch shares, or one right-hand side / constraint matrix per sample.
SolverKeyword = Union[
    None, int, float, NDArray[np.float64], List[Optional[NDArray[np.float64]]]
]
#: The keywords of one call, keyed by the solver parameter they name.
SolverKeywords = Dict[str, SolverKeyword]


def at_sample(value: SolverKeyword, i: int, batch: int) -> SolverKeyword:
    """Sample ``i``'s share of one keyword.

    A value carrying one entry per sample (per-sample shortest-path endpoints,
    one right-hand side per sample) is indexed; any other value is the same at
    every sample.
    """
    if isinstance(value, (np.ndarray, list)) and len(value) == batch:
        entry: SolverKeyword = value[i]
        return entry
    return value


def per_sample_solve(
    solver: Program, c: NDArray[np.float64], keywords: SolverKeywords
) -> NDArray[np.float64]:
    """``s*(c)`` per cost row, each row solved with its own share of ``keywords``."""
    if c.ndim == 1:
        return solver(c, **keywords)
    batch = c.shape[0]
    return np.stack(
        [
            solver(
                c[i], **{name: at_sample(v, i, batch) for name, v in keywords.items()}
            )
            for i in range(batch)
        ]
    )
