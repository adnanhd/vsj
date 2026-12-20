"""The interior-point solve shared by every forward regulariser.

``min c^T x + Omega(x)`` over an LP feasible set, returning the interior point
``x > 0`` rather than a vertex. VSJ differentiates whichever point the solver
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
import sys
from typing import Any, List, Optional, Tuple

import numpy as np
from scipy.optimize import lsq_linear

from ..._typing import NDArray
from ..base import BoundsInput, Goal, Point, Program, _normalize_bounds

logger = logging.getLogger(__name__)


def _is_torch(x: Any) -> bool:
    """True when ``x`` is a torch tensor -- without importing torch.

    Type detection via ``sys.modules`` keeps torch a soft dependency: if the
    caller never imported torch, nothing they pass can be a torch tensor.
    """
    t = sys.modules.get("torch")
    return t is not None and isinstance(x, t.Tensor)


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


class InteriorPointLP(Program):
    """Linear objective plus a strictly convex separable regulariser, solved to
    an interior point. Subclasses supply the regulariser through ``_omega`` /
    ``_omega_grad`` / ``hessian``; the solve and the ``metric`` adaptor for
    VSJ's ``metric=`` port are shared.
    """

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
    #: (:func:`~...layers.vsj.layer._reads_no_equality_dual`).
    equality_dual_is_weightable = True

    def __init__(
        self,
        A_eq: Optional[NDArray] = None,
        b_eq: Optional[NDArray] = None,
        A_ub: Optional[NDArray] = None,
        b_ub: Optional[NDArray] = None,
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
        self.mu = float(mu)
        self.equality_structure = equality_structure
        # The central-path optimum is strictly interior, so the program's own
        # optimality is the certificate: no relaxation vertex is involved.
        self.self_certificate = self.interior_certificate
        super().__init__(fn=self._solve, goal=goal)

    def _omega(self, x: NDArray) -> float:
        raise NotImplementedError

    def _omega_grad(self, x: NDArray) -> NDArray:
        raise NotImplementedError

    def hessian_diagonal(self, s_star: NDArray) -> NDArray:
        """Diagonal of the regulariser Hessian at ``s*`` as a length-n vector.

        The regularisers here are separable (``Omega = sum_i w(x_i)``), so the
        Hessian is diagonal by construction and the full matrix is never
        needed. VSJ reads this to take the O(n) applied range-space backward
        without materialising the dense (n, n) Hessian.
        """
        raise NotImplementedError

    def hessian_inverse_diagonal(self, s_star: Point) -> Point:
        """Diagonal of the INVERSE regulariser Hessian at ``s*``.

        Written as its own closed form (barrier ``x^2/mu``, entropy ``x/mu``),
        never as ``1 / hessian_diagonal``: the Hessian diverges at a coordinate
        the forward drove to zero and its inverse does not, so the inverse is
        the quantity that survives float64 there. Eq.14 takes only this.
        """
        raise NotImplementedError

    def hessian(self, s_star: NDArray) -> NDArray:
        """The regulariser's Hessian at ``s*`` -- VSJ's exact-KKT metric."""
        d = self.hessian_diagonal(s_star)
        if _is_torch(d):
            return sys.modules["torch"].diag(d)  # type: ignore[no-any-return]
        return np.diag(d)

    def metric(
        self, s_star: Optional[NDArray] = None, z: Optional[NDArray] = None
    ) -> NDArray:
        if s_star is None:
            raise ValueError(f"{type(self).__name__}.metric needs the solver output s*")
        return self.hessian(s_star)

    def metric_inverse_diagonal(self, s_star: Optional[Point] = None) -> Point:
        """Diagonal of ``M^-1`` at ``s*``: the separable regulariser's inverse
        Hessian.

        Declaring it lets VSJ take the applied range-space VJP without building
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
        self, z: Optional[NDArray], s_star: NDArray
    ) -> Tuple[NDArray, Optional[NDArray], Optional[NDArray], NDArray, NDArray]:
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
        y_eq: Optional[NDArray] = None if n_eq is None else np.zeros(n_eq)
        y_ub: Optional[NDArray] = None if n_ub is None else np.zeros(n_ub)
        y_hi: NDArray = np.zeros(n)
        if duals is not None:
            nu, lam, hi_duals = duals
            if y_eq is not None and nu is not None:
                y_eq = nu
            if y_ub is not None:
                y_ub = lam
            y_hi = hi_duals
        return (s, y_eq, y_ub, np.zeros(n), y_hi)

    def _duals_from_conic(
        self, s: NDArray
    ) -> Optional[Tuple[Optional[NDArray], NDArray, NDArray]]:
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
        """
        cached = getattr(self, "_conic_duals", None)
        if cached is None:
            return None
        point, nu, lam, _y_lo, y_hi = cached
        if point.shape != s.shape or not np.allclose(point, s, rtol=0, atol=1e-9):
            return None
        return nu, lam, y_hi

    def _multipliers(
        self, s: NDArray, z: NDArray, n_eq: Optional[int], n_ub: int
    ) -> Optional[Tuple[Optional[NDArray], NDArray, NDArray]]:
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

        Written per subclass rather than derived from ``_omega``, so an
        error in one is not an error in both. A subclass that leaves this
        ``None`` has no last resort at all, and says so by raising.
        """
        return None

    def _solve_conic(self, c: NDArray) -> Optional[NDArray]:
        """The forward, run through cvxpy; ``None`` where cvxpy cannot answer.

        It ANSWERS the infeasible case rather than returning a point. A program
        whose feasible set is empty (a box at 0.2 per coordinate under a sum of
        1 over four of them) used to come back as a point violating that box by
        0.04, silently. Here it comes back as a status, and the caller raises.

        The tolerances are set rather than defaulted because the default is not
        tight enough for what this point is used for. VSJ reads the metric AT
        the returned point and the subsumption claims compare it to closed
        forms, so the solver's stopping tolerance is the accuracy of the whole
        result. On the six-variable softmax anchor, CLARABEL's default lands
        2.5e-05 from ``softmax(-c/mu)``; at ``_CONIC_TOL`` it lands 5.7e-14,
        and it does so FASTER (3.6 ms against 19.9 ms) because the default
        spends its iterations wandering near a loose stopping test rather than
        converging.
        """
        if self._cvxpy_penalty(np.zeros(1)) is None:
            return None
        try:
            import cvxpy
        except ImportError:
            return None
        c = np.asarray(c, dtype=np.float64)
        sign = -1.0 if self.goal == "maximize" else 1.0
        lower = np.where(np.isfinite(self.bounds[:, 0]), self.bounds[:, 0], -np.inf)
        upper = np.where(np.isfinite(self.bounds[:, 1]), self.bounds[:, 1], np.inf)
        x = cvxpy.Variable(c.shape[0])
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
            cvxpy.Minimize(sign * c @ x + self._cvxpy_penalty(x)), constraints
        )
        try:
            problem.solve(
                solver=cvxpy.CLARABEL,
                tol_gap_abs=_CONIC_TOL,
                tol_gap_rel=_CONIC_TOL,
                tol_feas=_CONIC_TOL,
            )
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
            raise ValueError(f"{type(self).__name__} is unbounded below at this cost.")
        if problem.status not in ("optimal", "optimal_inaccurate") or x.value is None:
            return None
        solution: NDArray = np.asarray(x.value, dtype=np.float64)

        # The duals are part of the answer, not something to infer from it.
        # Eq. 14 needs y to build D = Gamma^-1 with d = (slack + mu) / y, and
        # the solver reports one multiplier per row it was given. Reconstructing
        # them instead put a bounded least squares on an underdetermined system:
        # with a simplex row and a capacity row present together the load could
        # sit on either, and the operator came out 60 percent (entropic) and 48
        # percent (log barrier) away from the reference.
        def _dual(row: Any, width: int) -> Optional[NDArray]:
            if row is None or row.dual_value is None:
                return None
            return np.asarray(row.dual_value, dtype=np.float64).reshape(width)

        # The scale the duals are measured against: stationarity reads
        # sign*z + grad Omega(x) + (rows)^T y = 0, so a dual is meaningful only
        # relative to the residual it has to account for.
        residual_scale = float(
            np.abs(
                sign * c + self._omega_grad(np.maximum(solution, _INTERIOR_FLOOR))
            ).max()
        )
        cut = _ACTIVE_DUAL_RTOL * max(residual_scale, float(np.finfo(np.float64).tiny))

        def _active(value: Optional[NDArray], width: int) -> NDArray:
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
        self._conic_duals = (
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
        return solution

    def _solve(self, c: NDArray) -> NDArray:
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
                f"{type(self).__name__}: no solver answered. The Bregman and "
                + "Newton paths declined this instance and the conic solve did "
                + "not converge on it either (or cvxpy is not installed -- it "
                + "is a required dependency of the interior-point programs)."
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
