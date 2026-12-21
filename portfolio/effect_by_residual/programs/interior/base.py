"""The interior-point solve shared by every forward regulariser.

``min c^T x + Omega(x)`` over an LP feasible set, returning the interior point
``x > 0`` rather than a vertex. EbR differentiates whichever point the solver
returns and reads the solver's Hessian there as its metric, via
``metric=solver.metric``. As ``mu -> 0`` the point sharpens back to the vertex.

There is one forward and it is the conic solve, through cvxpy. There used to be
a ladder in front of it -- a Bregman-Dykstra cycle where the feasible set
decomposed, an equality Newton where it did not -- and each rung was a
hand-written solver being taught what a cone solver already knows. Both are
gone.

What decided it: over six training epochs on both regularised corners, held-out
regret was identical to the last digit between the two forwards. The
contribution here is the Eq. 14 backward, and the forward it differentiates
never showed up in the number the paper reports.
"""

import logging
import os
import sys
from importlib.util import find_spec
from typing import Any, Dict, List, NamedTuple, Optional, Set, Tuple

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import lsq_linear

from ..base import BoundsInput, Goal, Point, Program, _normalize_bounds

# ``_is_torch`` lives with the regularisers -- it is the family predicate the
# whole type-driven story rests on, not solver machinery -- and is re-exported
# here because this is where the interior modules have always imported it from.
from .regularizer import Regularizer
from .regularizer import _is_torch as _is_torch  # noqa: F401

# cvxpy is the conic forward's engine and an OPTIONAL extra (``[cvxpy]``,
# pulled in by ``[test]``). Availability is probed once, at import time, with
# ``find_spec`` -- a non-import probe, no try/except -- and the module is
# imported at top level behind the gate, exactly as ``backends/__init__``
# declares its optional solvers. ``_solve_conic`` answers ``None`` without it,
# which the caller raises on, as it does for any cost cvxpy cannot answer.
_HAS_CVXPY = find_spec("cvxpy") is not None
if _HAS_CVXPY:
    import cvxpy

logger = logging.getLogger(__name__)


def to_numpy_family(*arrays: Any) -> Tuple[bool, List[Any]]:
    """``(the inputs are torch, the inputs as float64 numpy)``.

    Every type-driven program opens by asking the same two questions of its
    matrices -- is this a torch-family program, and what are these blocks in
    numpy, for the structure validation and the numpy metadata -- and each wrote
    the same nine lines to answer them. Torch inputs are converted ONCE, here,
    at construction; no per-solve path round-trips.
    """
    family_torch = any(_is_torch(x) for x in arrays)

    def _np(x: Any) -> Any:
        if _is_torch(x):
            return x.detach().cpu().numpy().astype(np.float64)
        return x

    return family_torch, [_np(x) for x in arrays]


# The floor the regulariser gradient is read at when reconstructing duals, and
# the margin the torch barrier's first fraction-to-boundary step starts inside
# the box with. Nothing the conic solve returns is floored.
_INTERIOR_FLOOR = 1e-12

# Iteration cap for the torch barrier Newton, the one on-device forward left.
# There is no companion step tolerance and no residual threshold: the loop runs
# until the damped Newton map has no float64 move left and returns the iterate
# of least Newton decrement, so no chosen number decides when the central-path
# point is reached.
_NEWTON_MAXIT = 100
# Stopping tolerance handed to the cone solver, on the gap (absolute and
# relative) and on feasibility alike. Measured on the softmax anchor: the
# CLARABEL default stops 2.5e-05 from the closed form in 19.9 ms, this stops
# 5.7e-14 from it in 3.6 ms. It is a floor rather than a target -- the solver
# stops when it gets there, and asking for less does not make it faster.
_CONIC_TOL = 1e-14
# A reported multiplier this far below the stationarity residual it would have
# to account for is that row's rounding rather than its dual, and the row does
# not enter the active set.
#
# ``projector.certificate_D`` drops an inactive row by exact arithmetic: y == 0
# gives d = inf and Eq. 14 sends that to no contribution, "a tolerance, not a
# threshold". That held because the Dykstra cycle returned EXACTLY zero for a
# set the point never touched. A cone solver returns 1e-13 instead, which is not
# zero, so d = 1e13 is a finite double and the row stays -- every finite ceiling
# joins F, the projector spans the whole space, and the operator comes back as
# its prior alone (measured: relative gap of exactly 1.00 against the reference).
#
# The comparison is RELATIVE because the duals carry the cost's units. An
# absolute cut fails as soon as the problem is rescaled: at 1e-9, over cost
# scales {1e-6, 1e-3, 1, 1e3, 1e6}, it lands on the wrong side of the two
# populations at three of the five, and at 1e+06 the slack rows report 6.9 and
# every row would be called active. Measured against the residual instead, the
# two populations stay 7.2e+03 to 5.5e+11 apart at every scale.
#: How many recent solves keep their reported duals. The backward reads them
#: after a whole batch's forwards have run, so one slot loses every sample but
#: the last; see :meth:`InteriorPointLP._duals_from_conic`.
_DUAL_RING = 512

#: A dual below this is roundoff whatever the residual scale says. See the use
#: site for the measured window it sits in.
_ACTIVE_DUAL_FLOOR = 1e-5

_ACTIVE_DUAL_RTOL = 1e-9
# How close to a finite ceiling a coordinate sits before its bound row enters
# the multiplier solve. Measured over mu in {0.01, 0.1, 1, 10}: a coordinate the
# optimum is against sits 5.8e-10 to 3.1e-07 away, one it is not sits 1.5e-01 to
# 3.3e-01. Nothing observed is between.
_CEILING_TOL = 1e-5
# The mu ladder a cold Newton needed at a sharp mu. Nothing runs it now (see
# _mu_schedule); the constants stay because subsume/claims.py reads them.
_MU_CONT_THRESHOLD = 0.1
_MU_CONT_START = 0.5
_MU_CONT_RATIO = 0.5


class _ConicProgram(NamedTuple):
    """The compiled cvxpy problem for one ambient dimension, cost as a Parameter.

    Everything here is fixed at construction of the owning program -- the box,
    the equality block, the capacity block, the penalty -- so the only thing
    that changes between solves is the cost, and cvxpy has a name for exactly
    that: :class:`cvxpy.Parameter`. Holding the ``Problem`` object lets cvxpy
    reuse its compiled ``ParamConeProg`` and CLARABEL its solver handle.

    The constraint rows are kept by name for the same reason the rebuilding
    version kept them: the certificate reads the dual cvxpy attaches to each.
    """

    x: Any
    cost: Any
    problem: Any
    floor_row: Any
    ceiling_row: Any
    equality_row: Any
    capacity_row: Any
    finite: NDArray[np.float64]
    #: the penalty's weight in the objective: ``1/scale`` beside a cost handed
    #: in as ``c/scale`` (:meth:`InteriorPointLP._solve_conic`); a
    #: ``cvxpy.Parameter`` on the cached path, a float on the rebuilt one
    weight: Any = 1.0


class InteriorPointLP(Program):
    """Linear objective plus a strictly convex separable regulariser, solved to
    an interior point.

    The regulariser is a :class:`~.regularizer.Regularizer` in ``self.omega``,
    which declares the penalty, its gradient, its curvature and its cvxpy
    spelling in one place; the five methods below are one-line reads of it, kept
    as methods because that is the surface ``subsume/`` binds by name and
    predopt imports. The solve, the certificate row map and the ``metric``
    adaptor for EbR's ``metric=`` port are shared here.

    ``omega`` is None on a subclass that is not a regularised argmin at all --
    :class:`~.intopt.IntOpt`, whose forward is an HSD interior point stopped
    early and whose metric is read off the iterate rather than written as a
    closed form in ``x``. Such a program declares no penalty, so the conic
    forward has nothing to solve and says so, and the numpy-value and gradient
    reads raise, exactly as the abstract stubs they replace did.
    """

    #: The penalty this program is regularised by, or None (see above). Fixed at
    #: construction, as ``mu`` is: the conic forward compiles the penalty into a
    #: cvxpy problem once and reuses it.
    omega: Optional[Regularizer] = None

    #: The equality multiplier this certificate returns is a DUAL, so the
    #: paper's ``d = (r + mu) / lambda`` can be measured on it like any other
    #: row and ``omega_eq=None`` is allowed.
    #:
    #: It was False while the certificate returned zero there -- a placeholder,
    #: which would have sent ``d`` to infinity and dropped the equality block
    #: silently. The cone solve reports a multiplier per constraint and the
    #: certificate reads it, so the placeholder is gone: measured on a simplex
    #: at mu = 1, ``nu`` is 1.041318 (entropic) and 6.901261 (log barrier), and
    #: stationarity closes at 4.4e-16 and 6.0e-12 with it. The exemption was a
    #: fact about the old forward, not about equalities.
    #:
    #: The torch family still declines, for its own reason: it lifts its rows
    #: per device and solves no certificate at all
    #: (:func:`~...layers.ebr.layer._reads_no_equality_dual`).
    equality_dual_is_weightable = True

    def __init__(
        self,
        A_eq: Optional[NDArray[np.float64]] = None,
        b_eq: Optional[NDArray[np.float64]] = None,
        A_ub: Optional[NDArray[np.float64]] = None,
        b_ub: Optional[NDArray[np.float64]] = None,
        *,
        mu: float = 1e-2,
        goal: Goal = "minimize",
        bounds: BoundsInput = (0.0, None),
        equality_structure: Any = None,
    ) -> None:
        if A_eq is None and A_ub is None and equality_structure is None:
            raise ValueError(
                f"{type(self).__name__} requires at least one of A_eq / A_ub "
                + "(or a structured equality capability)."
            )
        if mu <= 0.0:
            raise ValueError(f"mu must be > 0, got {mu}")
        self.A_eq = A_eq
        self.b_eq = b_eq
        self.A_ub = A_ub
        self.b_ub = b_ub
        # Ambient dimension: from a dense block when present, else from the
        # structured equality capability (the no-dense transport path, where
        # A_eq is deliberately never materialised).
        if A_eq is not None:
            n_vars = int(A_eq.shape[1])
        elif A_ub is not None:
            n_vars = int(A_ub.shape[1])
        else:
            n_vars = int(equality_structure.n_vars)
        self.bounds = _normalize_bounds(bounds, n_vars)
        #: per-n compiled conic programs and the sizes seen once (compile on
        #: the second solve; see _conic_program)
        self._conic_cache: Dict[int, Optional[_ConicProgram]] = {}
        self._conic_seen: Set[int] = set()
        self.mu = float(mu)
        self.equality_structure = equality_structure
        #: The last :data:`_DUAL_RING` solves' reported duals, newest last.
        #: A ring and not one slot: the backward reads these after a whole
        #: batch's forwards have run.
        self._conic_duals: List[Tuple[Any, ...]] = []
        # The central-path optimum is strictly interior, so the program's own
        # optimality is the certificate: no relaxation vertex is involved.
        self.self_certificate = self.interior_certificate
        super().__init__(fn=self._solve, goal=goal)

    def _regularizer(self) -> Regularizer:
        """``self.omega``, or the refusal a program without one owes its caller."""
        if self.omega is None:
            raise NotImplementedError(
                f"{type(self).__name__} declares no regulariser: its forward is "
                + "not a regularised argmin, so there is no Omega to read."
            )
        return self.omega

    def _omega(self, x: NDArray[np.float64]) -> float:
        """``Omega(x)``: the penalty, read from the one place it is declared."""
        return self._regularizer()(x)

    def _omega_grad(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        """``grad Omega(x)``, which the certificate reads to recover the duals."""
        return self._regularizer().gradient(x)

    def hessian_diagonal(self, s_star: NDArray[np.float64]) -> NDArray[np.float64]:
        """Diagonal of the regulariser Hessian at ``s*`` as a length-n vector.

        The regularisers here are separable (``Omega = sum_i w(x_i)``), so the
        Hessian is diagonal by construction and the full matrix is never
        needed. EbR reads this to take the O(n) applied range-space backward
        without materialising the dense (n, n) Hessian.
        """
        diag: NDArray[np.float64] = self._regularizer().hessian_diagonal(s_star)
        return diag

    def hessian_inverse_diagonal(self, s_star: Point) -> Point:
        """Diagonal of the INVERSE regulariser Hessian at ``s*``.

        Written as its own closed form (barrier ``x^2/mu``, entropy ``x/mu``),
        never as ``1 / hessian_diagonal``: the Hessian diverges at a coordinate
        the forward drove to zero and its inverse does not, so the inverse is
        the quantity that survives float64 there. Eq.14 takes only this.
        """
        inv_diag: Point = self._regularizer().hessian_inverse_diagonal(s_star)
        return inv_diag

    def hessian(self, s_star: NDArray[np.float64]) -> NDArray[np.float64]:
        """The regulariser's Hessian at ``s*`` -- EbR's exact-KKT metric."""
        d = self.hessian_diagonal(s_star)
        if _is_torch(d):
            return sys.modules["torch"].diag(d)  # type: ignore[no-any-return]
        return np.diag(d)

    def metric(
        self,
        s_star: Optional[NDArray[np.float64]] = None,
        z: Optional[NDArray[np.float64]] = None,
    ) -> NDArray[np.float64]:
        if s_star is None:
            raise ValueError(f"{type(self).__name__}.metric needs the solver output s*")
        return self.hessian(s_star)

    def metric_inverse_diagonal(self, s_star: Optional[Point] = None) -> Point:
        """Diagonal of ``M^-1`` at ``s*``: the separable regulariser's inverse
        Hessian.

        Declaring it lets EbR take the applied range-space VJP without building
        the dense Hessian and without inverting anything; the property is
        structural (a separable regulariser), not tied to any layer corner.
        """
        if s_star is None:
            raise ValueError(
                f"{type(self).__name__}.metric_inverse_diagonal needs the "
                + "solver output s*"
            )
        return self.hessian_inverse_diagonal(s_star)

    def interior_certificate(
        self, z: Optional[NDArray[np.float64]], s_star: NDArray[np.float64]
    ) -> Tuple[
        NDArray[np.float64],
        Optional[NDArray[np.float64]],
        Optional[NDArray[np.float64]],
        NDArray[np.float64],
        NDArray[np.float64],
    ]:
        """The certificate at the regularised optimum.

        The FLOOR duals are zero and that is exact rather than approximate:
        both generators diverge as ``x -> 0`` (``-mu log x`` outright, ``mu x
        (log x - 1)`` through a gradient going to minus infinity), so no lower
        bound is ever reached whatever the cost.

        Nothing else is covered by that argument, and everything else used to
        be zeroed with it. A capacity row has no barrier holding it slack: on
        the knapsack shape at mu = 1 the entropic optimum sits at ``w.x =
        7.0000`` against a capacity of 7.0. And only the barrier diverges at
        the CEILING -- the entropic gradient there is ``mu log x``, finite --
        so an entropic optimum can sit against an upper bound too. With those
        duals zeroed the rows left the active set, ``F`` came back empty,
        Eq. 14's projector collapsed to the identity and the backward returned
        the prior alone: the straight-through corner, reached silently by a
        configuration that had asked for another one, on a forward that was
        correct to the last digit. Measured against cvxpy it was 100 percent
        out where the same corners with an equality block present agreed to
        1e-5.

        So they are read off the solve. The cone solver is handed one row per
        constraint block and reports a multiplier for each, which is what
        Eq. 14 wants: ``D = Gamma^-1`` is built from ``d = (slack + mu) / y``,
        so a wrong ``y`` is a wrong projector even at a perfect point.

        They used to be RECONSTRUCTED instead, by a bounded least squares on
        stationarity, and that is only determined when one block is present. On
        a simplex row and a capacity row together the load could sit on either
        and the solve picked wrongly: the operator came out 60 percent
        (entropic) and 48 percent (log barrier) from the reference, while the
        capacity row alone agreed. :meth:`_multipliers` is the fallback for a
        point the conic solve did not produce.
        """
        if self.A_eq is not None:
            n_eq: Optional[int] = int(self.A_eq.shape[0])
        elif self.equality_structure is not None:
            n_eq = int(self.equality_structure.n_rows)
        else:
            n_eq = None
        n_ub = None if self.A_ub is None else int(self.A_ub.shape[0])
        duals = None
        if z is not None:
            reference = (
                s_star.detach().cpu()  # type: ignore[attr-defined]
                if _is_torch(s_star)
                else s_star
            )
            cost = z.detach().cpu() if _is_torch(z) else z  # type: ignore[attr-defined]
            duals = self._duals_from_conic(np.asarray(reference, dtype=np.float64))
            if duals is None:
                duals = self._multipliers(
                    np.asarray(reference, dtype=np.float64),
                    np.asarray(cost, dtype=np.float64),
                    n_eq,
                    0 if n_ub is None else n_ub,
                )

        if _is_torch(s_star):
            s_t = s_star.detach()  # type: ignore[attr-defined]
            zeros = s_t.new_zeros
            y_eq_t = None if n_eq is None else zeros(n_eq)
            y_ub_t = None if n_ub is None else zeros(n_ub)
            y_hi_t = zeros(s_t.shape[0])
            if duals is not None:
                nu, lam, hi_duals = duals
                if y_eq_t is not None and nu is not None:
                    y_eq_t = s_t.new_tensor(nu)
                if y_ub_t is not None:
                    y_ub_t = s_t.new_tensor(lam)
                y_hi_t = s_t.new_tensor(hi_duals)
            return (s_t, y_eq_t, y_ub_t, zeros(s_t.shape[0]), y_hi_t)

        s = np.asarray(s_star, dtype=np.float64)
        n = s.shape[0]
        y_eq: Optional[NDArray[np.float64]] = None if n_eq is None else np.zeros(n_eq)
        y_ub: Optional[NDArray[np.float64]] = None if n_ub is None else np.zeros(n_ub)
        y_hi: NDArray[np.float64] = np.zeros(n)
        if duals is not None:
            nu, lam, hi_duals = duals
            if y_eq is not None and nu is not None:
                y_eq = nu
            if y_ub is not None:
                y_ub = lam
            y_hi = hi_duals
        return (s, y_eq, y_ub, np.zeros(n), y_hi)

    def _duals_from_conic(
        self, s: NDArray[np.float64]
    ) -> Optional[
        Tuple[Optional[NDArray[np.float64]], NDArray[np.float64], NDArray[np.float64]]
    ]:
        """The multipliers the cone solver reported at ``s``, or ``None``.

        ``None`` where the point did not come from that solve -- the torch
        Newton's point, or a cached certificate read after a different call --
        so the caller falls back to reconstructing them.

        The convention is verified rather than assumed. With cvxpy's duals
        taken as they come, stationarity

            sign*z + grad Omega(x) + A_eq^T nu + A_ub^T lam + y_hi - y_lo

        closes to between 4.2e-13 and 6.7e-12 over the capacity-only,
        simplex-only and simplex-with-capacity shapes on both corners, with
        ``nu`` free in sign and ``lam`` nonnegative.

        The cache is a RING, not one entry, and that is load-bearing. The
        certificate is built in the BACKWARD, by which time a batch's B forwards
        have already run; with a single slot only the last sample of the batch
        finds its own duals and every other one falls through to
        :meth:`_multipliers` without saying so. At batch 128 that is 127 of 128.
        Measured on predopt's Knapsack row 5, batch-8 against batch-1 over 139
        instances: the gradient differed on 121 at max|d| = 3.80e+02, entirely
        in the non-last positions (last-of-block 2.5e-12). With the ring, 9.3e-12.

        The two branches do not disagree about the duals -- they agree to 1e-12
        on every component. They disagree about ONE BIT: whether a SLACK
        capacity row is active. The cone solver reports its dual as exactly 0.0
        while the reconstruction returns ~1.8e-14, and :func:`relaxation_D`
        drops a row only at ``duals == 0.0`` exactly, so at ``omega_ub = 1``
        that 1e-14 projects out a direction nothing is pushing against.
        Refereed by central differences on the forward over the 302 samples the
        ring changes along a real training trajectory: the cone duals are right
        on 280, the reconstruction on 17, neither on 5. The 17 are not
        scattered -- each has capacity slack <= 1.4e-06 while every cone win has
        slack >= 4.8e-02, 4.5 orders apart with nothing in between.
        """
        for cached in reversed(self._conic_duals):
            point, nu, lam, _y_lo, y_hi = cached
            if point.shape == s.shape and np.allclose(point, s, rtol=0, atol=1e-9):
                return nu, lam, y_hi
        return None

    def _multipliers(
        self,
        s: NDArray[np.float64],
        z: NDArray[np.float64],
        n_eq: Optional[int],
        n_ub: int,
    ) -> Optional[
        Tuple[Optional[NDArray[np.float64]], NDArray[np.float64], NDArray[np.float64]]
    ]:
        """``(nu, lam, y_hi)`` from the KKT conditions at ``s``, or ``None``.

        Stationarity of ``min sign*z^T x + Omega(x)`` over the constraints is

            sign*z + grad Omega(x) + A_eq^T nu + A_ub^T lam + I_hi^T y_hi = 0,

        with the floor terms absent for the reason the caller's docstring
        gives.

        A ceiling is a candidate row where the point is against it, which needs
        a distance because an interior optimum approaches a bound it is held
        against without touching it. The two populations are six orders apart
        and nothing observed lies between them: measured on the knapsack shape
        over mu in {0.01, 0.1, 1, 10}, a coordinate the optimum is against sits
        5.8e-10 to 3.1e-07 from its ceiling and one it is not sits 1.5e-01 to
        3.3e-01 away. ``_CEILING_TOL`` is 30x above the closest of the first
        group and 15000x below the nearest of the second.

        Two tidier-looking alternatives were measured and are worse. Admitting
        EVERY finite ceiling makes the system underdetermined, a plain least
        squares spreads the load over all of them, ``F`` spans every
        coordinate and Eq. 14's projector annihilates the gradient (1e-16
        rather than a number). Closing that with a complementary-slackness
        PENALTY, each row weighted by its own slack in units of mu, drives the
        multipliers to zero instead and breaks even the equality-only corners
        that were agreeing to 1e-5. The distance test is the one that
        reproduces the reference, which is why it is the one here.

        The sign condition is part of the solve rather than a clip afterwards:
        an unconstrained least squares put the whole load on the capacity row
        and handed the ceiling a negative multiplier, which clipped to zero and
        dropped the row the optimum was sitting on.

        Returns ``None`` where the equality block is carried structurally
        rather than densely -- the transport path, whose marginals are a
        capability with no dense ``A_eq`` to stack.
        """
        if self.A_eq is None and self.equality_structure is not None:
            return None
        n = s.shape[0]
        hi = np.asarray(self.bounds, dtype=np.float64)[:, 1]
        at_hi = np.flatnonzero(np.isfinite(hi) & (hi - s <= _CEILING_TOL))
        blocks = []
        if self.A_eq is not None:
            blocks.append(np.asarray(self.A_eq, dtype=np.float64))
        if self.A_ub is not None:
            blocks.append(np.asarray(self.A_ub, dtype=np.float64))
        if at_hi.size:
            blocks.append(np.eye(n, dtype=np.float64)[at_hi])
        if not blocks:
            return None
        rows = np.concatenate(blocks, axis=0)
        n_eq_rows = 0 if n_eq is None else int(n_eq)
        lower = np.concatenate(
            [np.full(n_eq_rows, -np.inf), np.zeros(rows.shape[0] - n_eq_rows)]
        )
        sign = -1.0 if self.goal == "maximize" else 1.0
        try:
            residual = -(sign * z + self._omega_grad(np.maximum(s, _INTERIOR_FLOOR)))
            multipliers = lsq_linear(
                rows.T, residual, bounds=(lower, np.inf), method="bvls"
            ).x
        except (np.linalg.LinAlgError, ValueError, NotImplementedError):
            return None
        if not np.all(np.isfinite(multipliers)):
            return None
        nu = multipliers[:n_eq_rows] if n_eq_rows else None
        lam = np.maximum(multipliers[n_eq_rows : n_eq_rows + n_ub], 0.0)
        y_hi = np.zeros(n)
        if at_hi.size:
            y_hi[at_hi] = np.maximum(multipliers[n_eq_rows + n_ub :], 0.0)
        return nu, lam, y_hi

    def _cvxpy_penalty(self, x: Any) -> Any:
        """``Omega`` as a cvxpy expression, for the conic solve below.

        The same declaration as :meth:`_omega`, spelled for cvxpy, and read from
        the same object -- so the forward cannot solve one penalty while Eq. 14
        projects under the curvature of another. It used to be written per
        subclass "so an error in one is not an error in both", which bought
        independence at the price of the two being able to disagree, with
        nothing watching; the entropic ``x log x`` / ``x(log x - 1)`` drift
        lived exactly in that gap.

        ``None`` where the program declares no regulariser: it has no conic
        forward at all and the caller says so.
        """
        return None if self.omega is None else self.omega.cvxpy(x)

    def _build_conic(
        self, n: int, cost: Any, weight: Any = 1.0
    ) -> Optional[_ConicProgram]:
        """Assemble ``min cost^T x + weight * Omega(x)`` over the program's rows
        at dimension ``n``, against whatever ``cost`` expression is handed in.
        ``weight`` is the objective scaling's other half (see
        :meth:`_solve_conic`): a nonnegative ``cvxpy.Parameter`` on the cached
        path, which keeps the problem DPP (a nonnegative parameter times a
        parameter-free convex expression), and a float on the rebuilt one.

        ``None`` where the subclass declares no cvxpy penalty -- that program has
        no last resort at all and says so by raising, one level up.

        This is the one place the assembly is written. ``cost`` is a
        :class:`cvxpy.Parameter` on the cached path and the plain numpy cost
        array (which cvxpy wraps as a Constant, as it always did) on the
        rebuild-per-call path, so the two differ in that expression and in
        nothing else.
        """
        x = cvxpy.Variable(n)
        penalty = self._cvxpy_penalty(x)
        if penalty is None:
            return None
        lower = np.where(np.isfinite(self.bounds[:, 0]), self.bounds[:, 0], -np.inf)
        upper = np.where(np.isfinite(self.bounds[:, 1]), self.bounds[:, 1], np.inf)
        finite = np.isfinite(upper)
        # Each block is kept by name, because the certificate reads the dual
        # cvxpy attaches to it rather than reconstructing one afterwards.
        floor_row = x >= lower
        constraints = [floor_row]
        ceiling_row = None
        if bool(finite.any()):
            ceiling_row = x[finite] <= upper[finite]
            constraints.append(ceiling_row)
        equality_row = None
        if self.A_eq is not None and self.b_eq is not None:
            equality_row = self.A_eq @ x == self.b_eq
            constraints.append(equality_row)
        capacity_row = None
        if self.A_ub is not None and self.b_ub is not None:
            capacity_row = self.A_ub @ x <= self.b_ub
            constraints.append(capacity_row)
        problem = cvxpy.Problem(
            cvxpy.Minimize(cost @ x + weight * penalty), constraints
        )
        return _ConicProgram(
            x,
            cost,
            problem,
            floor_row,
            ceiling_row,
            equality_row,
            capacity_row,
            finite,
            weight,
        )

    def _conic_program(self, n: int) -> Optional[_ConicProgram]:
        """The compiled cvxpy problem for ambient dimension ``n``, built once.

        ``None`` means "no cached problem for this program": either there is
        nothing to compile (no cvxpy penalty declared) or the parametrized
        objective is not DPP, and the caller rebuilds per call as before.

        WHY A CACHE IS SOUND HERE. Everything the problem is built from belongs
        to the program and is fixed at its construction -- ``bounds`` (the box),
        ``A_eq``/``b_eq``, ``A_ub``/``b_ub``, ``goal``, and the penalty, which
        reads ``self.mu``. The forward's signature is ``_solve(self, c)``: the
        cost is the only thing a call carries. ``Program.parametrized_solve``
        offers per-call ``b_eq``/``A_ub`` as KEYWORDS, which this ``_solve`` does
        not accept, so there is no route by which a call changes a row. Keyed on
        ``n``, the cache cannot go stale.

        WHY THE COST IS A PARAMETER. Rebuilding meant a fresh ``cvxpy.Problem``
        per solve with the cost baked in as a Constant, so its ``_cache`` was
        empty every time and the whole reduction chain re-ran -- DCP check,
        ``Dcp2Cone``, ``CvxAttr2Constr``, ``ConeMatrixStuffing``, the CLARABEL
        interface build -- plus a fresh ``clarabel.DefaultSolver``. Measured
        ``compilation_time`` was 2.55 / 2.56 / 2.68 ms at n = 4 / 12 / 48:
        essentially independent of n, so it was Python reduction overhead rather
        than algebra. Against the same interleaved costs, cvxpy's share falls
        from 3.0-3.2 ms to 0.68-0.74 ms (4.3x, flat in n) and CLARABEL itself
        becomes the floor. End to end, 2.0x at n = 48 and 3.5x at n = 4. The
        one-off compile costs 5.3 ms at n = 48 and is amortised after about two
        solves; 5000 consecutive solves on one cached problem showed no drift in
        time and none in resident memory.

        The sign of the objective is folded into the parameter's VALUE rather
        than into the compiled expression, so ``goal`` never enters the compiled
        problem and one cache serves either sense.

        DPP RATHER THAN FORCED. cvxpy re-canonicalises a parametrized problem
        that is not DPP on every solve, which would make the cache a slower
        spelling of the rebuild it replaces. Both shipped penalties are
        parameter-free and so DPP by construction; a subclass whose penalty is
        not gets told so once and is rebuilt per call, rather than forced
        through.

        NOT BUILT ON THE FIRST SOLVE, because the compile is not free and grows
        much faster than the saving does. Measured on the knapsack shape,
        rebuild vs cached steady state, with the one-off compile beside it:

            n        rebuild    cached   speedup   compile   break-even
            48       5.53 ms   2.62 ms     2.11x    5.9 ms    ~2 solves
            200     10.44 ms   7.32 ms     1.43x   14.2 ms    ~5 solves
            1000    36.31 ms  32.11 ms     1.13x   70.5 ms   ~17 solves
            2500    95.68 ms  89.86 ms     1.06x    291 ms   ~50 solves
            10000  411.31 ms 389.21 ms     1.06x  14834 ms  ~674 solves

        cvxpy says so itself past a few thousand ("too many parameters for
        efficient DPP compilation"). A program solved ONCE at a large n would
        pay all of that for nothing -- 411 ms becoming 15.2 s at n = 10000 --
        so the first solve at a given ``n`` takes the rebuild path and the
        compile happens only when a second one arrives. That is a fact about
        this program's use rather than a threshold on its size: no number is
        chosen, and the shapes this library actually trains on (predopt's
        knapsack at n = 48 over 16 500 solves, its portfolio at n = 50 over
        30 000) pass the break-even on their second sample.

        Each ``n`` is kept, rather than the last one only, so a caller
        alternating between two sizes compiles each once instead of thrashing.
        """
        cache = self._conic_cache
        if n in cache:
            return cache[n]
        seen = self._conic_seen
        if n not in seen:
            seen.add(n)
            return None
        built = self._build_conic(
            n, cvxpy.Parameter(n), cvxpy.Parameter(nonneg=True, value=1.0)
        )
        if built is not None and not built.problem.is_dcp(dpp=True):
            logger.warning(
                "%s: the parametrized objective is not DPP, so cvxpy would "
                + "re-canonicalise it on every solve; rebuilding per call "
                + "instead.",
                type(self).__name__,
            )
            built = None
        cache[n] = built
        return built

    def _every_coordinate_is_boxed(self) -> bool:
        """True when the feasible set is compact from the bounds alone.

        Both sides must be finite: a floor alone leaves a ray for the cost to
        run down, and that is a program that really can be unbounded.
        """
        bounds = np.asarray(self.bounds, dtype=float)
        return bool(bounds.size) and bool(np.all(np.isfinite(bounds)))

    def _other_conic_solver(self) -> Dict[str, Any]:
        """Solve keywords for the conic solver the primary attempt did NOT use.

        Retrying the solver that just misreported would answer nothing; the
        stall branch reaches for a different implementation and so does this.
        """
        if os.environ.get("PREDOPT_CONIC_SOLVER", "").upper() == "SCS":
            return dict(
                solver=cvxpy.CLARABEL,
                warm_start=False,
                tol_gap_abs=_CONIC_TOL,
                tol_gap_rel=_CONIC_TOL,
                tol_feas=_CONIC_TOL,
            )
        return dict(solver=cvxpy.SCS, warm_start=False, eps=_CONIC_TOL)

    def _solve_conic(self, c: NDArray[np.float64]) -> Optional[NDArray[np.float64]]:
        """The forward, run through cvxpy; ``None`` where cvxpy cannot answer.

        It ANSWERS the infeasible case rather than returning a point. A program
        whose feasible set is empty (a box at 0.2 per coordinate under a sum of
        1 over four of them) used to come back as a point violating that box by
        0.04, silently. Here it comes back as a status, and the caller raises.

        The tolerances are set rather than defaulted because the default is not
        tight enough for what this point is used for. EbR reads the metric AT
        the returned point and the subsumption claims compare it to closed
        forms, so the solver's stopping tolerance is the accuracy of the whole
        result. On the six-variable softmax anchor, CLARABEL's default lands
        2.5e-05 from ``softmax(-c/mu)``; at ``_CONIC_TOL`` it lands 5.7e-14,
        and it does so FASTER (3.6 ms against 19.9 ms) because the default
        spends its iterations wandering near a loose stopping test rather than
        converging.

        ``warm_start=False`` is passed rather than defaulted, and it is what
        makes the cached problem return the SAME point as the rebuilt one. A
        reused ``Problem`` lets cvxpy hand CLARABEL the previous solution to
        start from, which lands a different sequence of iterates and so a
        different last digit; a rebuilt problem never had one. Measured over 200
        costs each at n = 4 / 12 / 48 on both regularisers, the cached forward
        with ``warm_start=False`` agrees with the rebuilt one at max|ds| = 0.0
        and max certificate gap = 0.0 -- bitwise, every cost, every n. Warm
        starting is a real option, but it changes the answer, so it is not taken
        silently here.
        """
        if not _HAS_CVXPY:
            return None
        c = np.asarray(c, dtype=np.float64)
        sign = -1.0 if self.goal == "maximize" else 1.0
        # THE OBJECTIVE IS SOLVED AT UNIT SCALE. ``min c^T x + Omega(x)`` and
        # ``min (c/s)^T x + (1/s) Omega(x)`` have the same argmin for any
        # ``s > 0`` and duals that differ by exactly ``s``, and the solver
        # tolerances are absolute: handed the cost as it comes, the exp-cone
        # solve of the barrier over the 4x4 assignment polytope (mu = 10)
        # returned points with negative coordinates or an equality residual
        # above 1e-8 on 20 of 20 draws at |c| in [1e5, 4e5] and above, with
        # no status to say so, and on a cost a matching run produced
        # (1.1e7 .. 4.4e7) CLARABEL's point violated the equalities by 2e-5
        # while SCS reported the compact program unbounded (MEASURED
        # 2026-08-28, combsolvers panelbc U4/I13/Q13/E13 and every H_Log cell
        # that died with "unbounded below"). Divided by ``max(1, |c|_inf)``
        # the same solves land at an equality residual of 1e-14 with every
        # coordinate inside the box. Costs of size one and below are handed
        # in unchanged, so nothing the suite certifies moves.
        scale = max(1.0, float(np.abs(c).max())) if c.size else 1.0
        compiled = self._conic_program(c.shape[0])
        if compiled is None:
            # No cached problem: either no penalty is declared (nothing to
            # solve, the historical ``None``) or it is not DPP, in which case
            # the cost goes in as a Constant exactly as it always did.
            compiled = self._build_conic(c.shape[0], sign * c / scale, 1.0 / scale)
            if compiled is None:
                return None
        else:
            compiled.cost.value = sign * c / scale
            compiled.weight.value = 1.0 / scale
        x, problem = compiled.x, compiled.problem
        floor_row, ceiling_row = compiled.floor_row, compiled.ceiling_row
        equality_row, capacity_row = compiled.equality_row, compiled.capacity_row
        finite = compiled.finite
        try:
            # PREDOPT_CONIC_SOLVER lets a pairing run BOTH arms on one solver.
            # The vendors reach cvxpy through CvxpyLayer, which solves with SCS;
            # this path defaults to CLARABEL, so a Table 2 pair compares two
            # solvers as well as two backwards. Measured on the shipped data:
            # the two forwards differ by 1e-8 to 1e-4, the same order as the
            # Jacobian residual the pairing then reports.
            if os.environ.get("PREDOPT_CONIC_SOLVER", "").upper() == "SCS":
                problem.solve(
                    solver=cvxpy.SCS,
                    warm_start=False,
                    eps=float(os.environ.get("PREDOPT_CONIC_TOL", _CONIC_TOL)),
                )
            else:
                problem.solve(
                    solver=cvxpy.CLARABEL,
                    warm_start=False,
                    tol_gap_abs=_CONIC_TOL,
                    tol_gap_rel=_CONIC_TOL,
                    tol_feas=_CONIC_TOL,
                )
        except cvxpy.error.SolverError:
            # CLARABEL STALLS on some exponential-cone instances, and a stall
            # here does not stay local: `_solve` turns the None into a
            # RuntimeError, that kills the training process, and every seed after
            # the current one is lost -- silently, because the sweep's done-marker
            # is file existence. Measured 2026-08-18 on predopt: one failure in
            # 17,475 conic solves, and it cost four Table 2 cells their seeds
            # (one of them all five).
            #
            # It is not the tolerance: the same instance fails at CLARABEL's own
            # default as well as at _CONIC_TOL. It is not the program: SCS
            # answers `optimal` on exactly the instance CLARABEL stalls on, and
            # so does the same program at a tenth of the cost magnitude. So the
            # fallback is a second solver, not a looser gate.
            try:
                problem.solve(solver=cvxpy.SCS, warm_start=False, eps=_CONIC_TOL)
            except cvxpy.error.SolverError:
                return None
        if problem.status in ("infeasible", "infeasible_inaccurate"):
            raise ValueError(
                f"{type(self).__name__} has an empty feasible set: the bounds, "
                + "the equality block and the inequality block cannot be "
                + "satisfied together. No point is a solution, so none is "
                + "returned."
            )
        if problem.status in ("unbounded", "unbounded_inaccurate"):
            # A program whose every coordinate is boxed CANNOT be unbounded
            # below: the linear term is bounded on a compact box and the
            # barrier only adds a term that grows at the boundary. So this
            # status is a misreport, the same numerical failure the stall
            # branch above already answers with a second solver -- it just
            # arrives as a status instead of a SolverError.
            #
            # Measured 2026-08-24: sixteen matching Panel B/C cells died here
            # at their first forward, every one of them a boxed log-barrier
            # program that solved cleanly when it was solved again.
            #
            # The guard is the box. Without a finite ceiling the status can be
            # the truth, and then it must still be raised.
            if self._every_coordinate_is_boxed():
                try:
                    problem.solve(**self._other_conic_solver())
                except cvxpy.error.SolverError:
                    return None
            if problem.status in ("unbounded", "unbounded_inaccurate"):
                raise ValueError(
                    f"{type(self).__name__} is unbounded below at this cost."
                )
        if problem.status not in ("optimal", "optimal_inaccurate") or x.value is None:
            return None
        solution: NDArray[np.float64] = np.asarray(x.value, dtype=np.float64)

        # The duals are part of the answer, not something to infer from it.
        # Eq. 14 needs y to build D = Gamma^-1 with d = (slack + mu) / y, and
        # the solver reports one multiplier per row it was given. Reconstructing
        # them instead put a bounded least squares on an underdetermined system:
        # with a simplex row and a capacity row present together the load could
        # sit on either, and the operator came out 60 percent (entropic) and 48
        # percent (log barrier) away from the reference.
        def _dual(row: Any, width: int) -> Optional[NDArray[np.float64]]:
            # the solve ran on the objective divided by ``scale``, so its
            # multipliers are the program's own divided by ``scale``
            if row is None or row.dual_value is None:
                return None
            return scale * np.asarray(row.dual_value, dtype=np.float64).reshape(width)

        # The scale the duals are measured against: stationarity reads
        # sign*z + grad Omega(x) + (rows)^T y = 0, so a dual is meaningful only
        # relative to the residual it has to account for.
        residual_scale = float(
            np.abs(
                sign * c + self._omega_grad(np.maximum(solution, _INTERIOR_FLOOR))
            ).max()
        )
        # A FLOOR under the relative cut. The relative form alone fails where
        # the stationarity residual is itself ~0 -- on an all-negative cost the
        # measured scale is 3.8e-13, so the cut collapses to ~1e-21, every
        # roundoff dual survives, rank(F) reaches n, Pi is exactly 0 and the arm
        # returns |g| = 3.5e-15 where the true Jacobian is diag(mu/c^2) with
        # |g| = 268. Measured over 485,100 candidate rows the two populations do
        # not overlap: a dual on a row AT its bound is >= 4.46e-05, one on a row
        # AWAY from its bound is <= 2.29e-06, a 19.5x gap. At this floor all 11
        # fired instances are trimmed, no genuinely active row is dropped, and
        # central differences prefer the floored answer on 26 of the 26
        # instances it changes. The floor only ever tightens; the relative cut
        # still governs upward, so the scale-invariance above is unchanged.
        cut = max(
            _ACTIVE_DUAL_RTOL * max(residual_scale, float(np.finfo(np.float64).tiny)),
            _ACTIVE_DUAL_FLOOR,
        )

        def _active(
            value: Optional[NDArray[np.float64]], width: int
        ) -> NDArray[np.float64]:
            """Nonnegative duals with the slack rows' rounding set to zero."""
            if value is None:
                return np.zeros(width)
            kept = np.maximum(value, 0.0)
            kept[kept < cut] = 0.0
            return kept

        n = solution.shape[0]
        y_hi = np.zeros(n)
        if ceiling_row is not None:
            y_hi[finite] = _active(
                _dual(ceiling_row, int(finite.sum())), int(finite.sum())
            )
        n_ub = 0 if self.A_ub is None else int(np.asarray(self.A_ub).shape[0])
        self._conic_duals.append(
            (
                np.array(solution),
                (
                    None
                    if equality_row is None
                    else _dual(equality_row, int(self.A_eq.shape[0]))
                ),
                _active(_dual(capacity_row, n_ub), n_ub),
                _active(_dual(floor_row, n), n),
                y_hi,
            )
        )
        # Bounded: an epoch runs thousands of solves and only the ones a
        # backward is about to ask for can still be wanted. The cap is well
        # over any batch size the layer is used at.
        del self._conic_duals[:-_DUAL_RING]
        return solution

    def _solve(self, c: NDArray[np.float64]) -> NDArray[np.float64]:
        """The forward, which is the conic solve and nothing else.

        Two solvers were tried in front of it and both are gone. A trust-constr
        solve stopped up to 2.78 in objective short of the optimum on the
        oracle shapes and, on an EMPTY feasible set, returned a point violating
        the box by 0.04 with no error at all. A Bregman-Dykstra cycle and an
        equality Newton were faster on some shapes and slower on others, and
        keeping both meant a routing rule, a torch/numpy divergence, and a
        certificate that had to reconstruct duals the cone solver reports
        directly.

        A fallback that answers wrongly is worse than one that is missing,
        because nothing downstream can tell. Now nothing is a fallback: there
        is one path, it reports its own status, and an infeasible program comes
        back as an error rather than as a point.
        """
        solution = self._solve_conic(np.asarray(c, dtype=np.float64))
        if solution is None:
            raise RuntimeError(
                f"{type(self).__name__}: the conic solve returned no point. Either "
                "it did not converge on this instance, or cvxpy is not installed: "
                "the interior programs solve through cvxpy (the [cvxpy] extra) and "
                "there is no other path."
            )
        return np.asarray(solution, dtype=np.asarray(c).dtype)

    def _mu_schedule(self) -> List[float]:
        """Geometric mu ladder ending at ``self.mu``.

        No forward calls this: the numpy equality-Newton it warm-started is
        gone and the conic solve reaches the target mu directly. It stays as
        the description of a schedule nothing runs, because
        ``subsume/claims.py`` reads the rungs back when it checks that the
        shipped keys are the single-rung case.
        """
        target = float(self.mu)
        if target >= _MU_CONT_THRESHOLD:
            return [target]
        mus, mu = [], _MU_CONT_START
        while mu > target:
            mus.append(mu)
            mu *= _MU_CONT_RATIO
        mus.append(target)
        return mus
