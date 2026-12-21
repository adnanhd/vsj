"""Norm-regularized LP -- ``min/max c^T x -/+ mu ||x||_2`` over linear constraints.

The penalty is the NORM ITSELF, not its square. That is a second-order cone and
not a quadratic program, which is the whole reason this file exists beside
:mod:`.quadratic`: DCOL's cell in the predopt benchmark is written
``cvxpy.Maximize(c @ x - mu * cvxpy.pnorm(x, p=2))``, so the method whose
Jacobian Table 2's implicit-KKT row claims to reproduce differentiates a cone,
while ``QP`` differentiates ``Q = mu I``. Running the implicit-KKT row off ``QP``
makes it the quadratic-regularization row rather than its own row.

The curvature that distinction turns on:

    Omega(x) = mu ||x||,   grad Omega = mu x / ||x||,
    grad^2 Omega = (mu / ||x||) (I - x_hat x_hat^T),   x_hat = x / ||x||

which is DENSE -- so no ``hessian_diagonal`` and no
``metric_inverse_diagonal`` here; the operator has to take its dense path -- and
it is SINGULAR: ``grad^2 Omega @ x = 0``, because ``||x||`` is homogeneous of
degree one, so the Hessian annihilates the radial direction and has rank n-1 with
a zero eigenvalue. Eq.14 reads ``M^-1`` and is the projection under ``M`` only
where ``M > 0``, so ``-H^-1`` does not exist for this regulariser as written.

:meth:`hessian` returns the true (semidefinite) curvature; :meth:`metric` returns
``H + mu I``, which the backward can invert. The added term is the row's OWN
``mu`` -- the same weight the penalty carries and the same one the vendor cell
runs (``cvx_knapsack_solver(..., mu=1.)``) -- so nothing new is introduced. The
eigenvalues are then ``mu/||x|| + mu`` (n-1 of them) and ``mu``, giving a
condition number ``1 + 1/||x||`` that does not depend on ``mu`` at all.
"""

import logging
from importlib.util import find_spec
from typing import Any, Dict, NamedTuple, Optional, Tuple, cast

import numpy as np
from numpy.typing import NDArray

from ..base import BoundsInput, Certificate, Goal, Program, _normalize_bounds
from .regularizer import EuclideanNorm

# cvxpy is OPTIONAL (the ``[cvxpy]`` extra) and is the whole forward here.
# Probed once at import time with ``find_spec`` -- no try/except -- and
# imported at top level behind the gate, as ``backends/__init__`` declares its
# optional solvers; ``_solve`` refuses loudly without it.
_HAS_CVXPY = find_spec("cvxpy") is not None
if _HAS_CVXPY:
    import cvxpy

#: The cone forward is the VENDOR's forward: cvxpylayers reaches the solve
#: through diffcp, which runs SCS, and the paired arms hand it ``eps=1e-10,
#: max_iters=100_000`` (``subsume/tests/covector/test_polytope_arms.py::
#: _cvxpylayers_cone_jacobian``). Eq.14 reads the metric AT the returned point,
#: so the solver's stopping tolerance is the accuracy of the operator. MEASURED
#: 2026-08-22 on the eleven boxed shapes at mu = 1 against an independent
#: Newton solve of the cone's KKT system: SCS at these settings lands 1.6e-15
#: to 1.8e-10 from it, status optimal, about 3 ms; cvxpy's default (CLARABEL)
#: lands 5.4e-09 to 1.5e-05 and, pushed to ``_CONIC_TOL``, still 9.1e-12 to
#: 3.4e-06 at status optimal_inaccurate. At ``eps=1e-12`` SCS itself returns
#: no point on budget_qp (unbounded_inaccurate), so the vendor's 1e-10 it is.
_CONE_TOL = 1e-10
_CONE_ITERS = 100_000

logger = logging.getLogger(__name__)


class _ConeProgram(NamedTuple):
    """The compiled cvxpy problem for one PNormLP, cost as a ``Parameter``.

    Everything the problem is built from -- the box, ``A_ub``/``A_eq``, the
    ellipsoid, the penalty (``mu`` fixed), and the objective sense (``goal``
    fixed at construction) -- belongs to the program; the only thing a call
    carries is the cost, so it is the only ``Parameter``. Holding the ``Problem``
    lets cvxpy reuse its compiled cone program instead of re-canonicalising every
    solve. ``rows`` is kept by name because the certificate reads the dual cvxpy
    attaches to each (see :meth:`PNormLP._read_duals`).
    """

    x: Any
    cost: Any
    problem: Any
    rows: Dict[str, Any]


class PNormLP(Program):
    """``max c^T x - mu ||x||_2`` (or the minimize sense) over ``A x <= b``, box.

    Solved with cvxpy, which is also what the vendor cell uses, so the forward is
    the vendor's forward and not a re-derivation of it.

    Parameters mirror :class:`~..lp.LP` / :class:`~.quadratic.QP`: ``A_eq``,
    ``b_eq``, ``A_ub``, ``b_ub``, ``bounds``, ``goal``. ``mu`` is the penalty
    weight (the vendor's ``mu``), and it is also what :meth:`metric` adds to make
    the curvature invertible -- see the module docstring.

    ``mu = 0`` is accepted only together with the ellipsoid ``Q_soc`` /
    ``gamma_soc``: there is no norm term then, and the program is the LP with the
    risk cone, ``max c^T x`` over the linear rows and ``x^T Q x <= gamma`` -- the
    program predopt's Portfolio vendors solve (Gurobi, exact_solver). Its
    curvature is the cone's own ``2 lambda Q`` (:meth:`metric`) and its
    certificate the linear rows plus the cone's tangent ``2 Q s*``
    (:meth:`tangent_rows`). Without the cone ``mu = 0`` would be a plain LP with
    nothing to curve it, and :class:`~..lp.LP` is that program.
    """

    def __init__(
        self,
        n: int,
        mu: float = 1.0,
        A_eq: Optional[NDArray[np.float64]] = None,
        b_eq: Optional[NDArray[np.float64]] = None,
        A_ub: Optional[NDArray[np.float64]] = None,
        b_ub: Optional[NDArray[np.float64]] = None,
        bounds: BoundsInput = (0.0, 1.0),
        *,
        goal: Goal = "minimize",
        solver: Optional[str] = None,
        Q_soc: Optional[NDArray[np.float64]] = None,
        gamma_soc: Optional[float] = None,
    ) -> None:
        if mu < 0.0 or (mu == 0.0 and Q_soc is None):
            raise ValueError(
                "mu must be > 0, or 0 together with Q_soc/gamma_soc: the norm "
                + "Hessian is singular along x (||x|| is homogeneous of degree one), "
                + "and with no norm term only the cone's 2*lambda*Q curves the "
                + "program (without the cone, use LP)"
            )
        self.n = int(n)
        self.mu = float(mu)
        #: The penalty, declared once (:class:`~.regularizer.EuclideanNorm`):
        #: the forward's cvxpy spelling and the curvature :meth:`hessian`
        #: returns are two reads of it. Before, the penalty existed only as an
        #: expression inline in :meth:`_solve` and there was no ``_omega`` to
        #: anchor the curvature to at all -- the drift the other regularisers
        #: are watched for had nothing watching it here.
        self.omega = EuclideanNorm(self.mu, self.n)
        self.A_eq = A_eq
        self.b_eq = b_eq
        self.A_ub = A_ub
        self.b_ub = b_ub
        self.bounds = _normalize_bounds(bounds, self.n)
        self.solver = solver
        #: An optional ELLIPSOID ``x^T Q x <= gamma`` -- portfolio's risk cap.
        #: It is not an `A_ub` row because it is not linear, but Eq.14 never asked
        #: for linear rows: `F` spans the TANGENT SPACE of the active constraints,
        #: and for a smooth `g(x) <= gamma` that tangent is `grad g(s*)^T`, here
        #: `2 Q s*`. So the cone stays inside Eq.14 -- one more row in `F`, the
        #: same variables, the same metric family. (Contrast the HSD embedding,
        #: which needed a LARGER variable space and an indefinite metric; that one
        #: really is outside.)
        #:
        #: The second-order part is not optional either: a curved constraint puts
        #: `lambda grad^2 g = 2 lambda Q` into the KKT Hessian block, so `metric()`
        #: picks it up. Both terms are Eq.14's own.
        self.Q_soc = None if Q_soc is None else np.asarray(Q_soc, dtype=np.float64)
        self.gamma_soc = None if gamma_soc is None else float(gamma_soc)
        if (self.Q_soc is None) != (self.gamma_soc is None):
            raise ValueError("Q_soc and gamma_soc are given together or not at all")
        #: This solve's multipliers, keyed by the point they belong to.
        self._duals: Dict[
            bytes,
            Tuple[
                Optional[NDArray[np.float64]],
                Optional[NDArray[np.float64]],
                NDArray[np.float64],
                NDArray[np.float64],
                Optional[NDArray[np.float64]],
            ],
        ] = {}
        #: The compiled cone problem, built once on the SECOND solve (the first
        #: takes the rebuild path, so a program solved once never pays the
        #: compile). ``n`` is fixed and ``_solve`` takes no per-call row, so one
        #: problem serves every solve and the cache cannot grow with the number
        #: of solves. ``_cone_built`` distinguishes "tried, not DPP, keep
        #: rebuilding" (cache stays None) from "not tried yet".
        self._cone_cache: Optional[_ConeProgram] = None
        self._cone_seen = False
        self._cone_built = False
        super().__init__(fn=self._solve, goal=goal)
        # Per INSTANCE, the way InteriorPointLP assigns its own: the layer keys
        # on presence, never on a program name. Without it the backward falls
        # through to `configuration.certificate_solver(n)(z)` -- an LP relaxation
        # solved at the cost -- and on a knapsack that certificate is always a
        # VERTEX, so rank(F) = n, `Pi` is exactly 0 and the arm trains on nothing.
        # Measured before this line existed, n=48 over 20 cost draws: F rows 48/48,
        # rank 48/48 every time, |g| 1e-12..1e-14 against a vendor's 2.6e-01.
        #
        # The cone's own duals, with the inactive rows at EXACTLY zero: see
        # `_read_duals` for how a row's complementary pair decides which it is.
        # Read raw they are never zero (1e-9 on an inactive bound), every row
        # stayed in F, rank(F) = n and the operator was dead again; read
        # structurally at tol=0.0 no row is on its bound and nothing is in F.
        self.self_certificate = self.pnorm_certificate

    # ---------------------------------------------------------------- forward

    def _build_cone(self, cost_expr: Any) -> _ConeProgram:
        """Assemble ``max/min cost_expr^T x -/+ mu||x||_2`` over this program's
        rows. ``cost_expr`` is a :class:`cvxpy.Parameter` on the cached path and
        the plain numpy cost (a Constant) on the rebuild path, so the two differ
        only in that expression. The one place the assembly is written."""
        x = cvxpy.Variable(self.n)
        if self.mu == 0.0:  # the LP with the cone: no norm atom, so no extra cone either
            sense = cvxpy.Maximize if self.goal == "maximize" else cvxpy.Minimize
            objective = sense(cost_expr @ x)
        else:
            penalty = self.omega.cvxpy(x)
            if self.goal == "maximize":
                objective = cvxpy.Maximize(cost_expr @ x - penalty)
            else:
                objective = cvxpy.Minimize(cost_expr @ x + penalty)

        lo, hi = self.bounds[:, 0], self.bounds[:, 1]
        rows: Dict[str, Any] = {}
        if np.any(np.isfinite(lo)):
            rows["lo"] = x >= np.where(np.isfinite(lo), lo, -np.inf)
        if np.any(np.isfinite(hi)):
            rows["hi"] = x <= np.where(np.isfinite(hi), hi, np.inf)
        if self.A_ub is not None:
            rows["ub"] = (
                np.asarray(self.A_ub, dtype=np.float64) @ x
                <= np.asarray(self.b_ub, dtype=np.float64).ravel()
            )
        if self.A_eq is not None:
            rows["eq"] = (
                np.asarray(self.A_eq, dtype=np.float64) @ x
                == np.asarray(self.b_eq, dtype=np.float64).ravel()
            )
        if self.Q_soc is not None:
            rows["soc"] = cvxpy.quad_form(x, self.Q_soc) <= self.gamma_soc

        problem = cvxpy.Problem(objective, list(rows.values()))
        return _ConeProgram(x, cost_expr, problem, rows)

    def _cone_program(self) -> Optional["_ConeProgram"]:
        """The compiled cone problem, or ``None`` to rebuild per call.

        Built on the SECOND solve (never the first): the compile is not free and
        a program solved once would pay it for nothing. If the parametrized
        objective is somehow not DPP, cvxpy would re-canonicalise it every solve
        anyway, so we log once and keep rebuilding."""
        if self._cone_built:
            return self._cone_cache
        if not self._cone_seen:
            self._cone_seen = True
            return None
        self._cone_built = True
        built = self._build_cone(cvxpy.Parameter(self.n))
        if not built.problem.is_dcp(dpp=True):
            logger.warning(
                "PNormLP: the parametrized objective is not DPP, so cvxpy would "
                "re-canonicalise it every solve; rebuilding per call."
            )
            self._cone_cache = None
            return None
        self._cone_cache = built
        return built

    def _solve(self, c: NDArray[np.float64]) -> NDArray[np.float64]:
        if not _HAS_CVXPY:
            raise ModuleNotFoundError(
                "PNormLP solves the p=2 cone through cvxpy; install the "
                "[cvxpy] extra (pip install -e '.[cvxpy]')"
            )
        cost = np.asarray(c, dtype=np.float64).ravel()
        compiled = self._cone_program()
        if compiled is None:
            compiled = self._build_cone(cost)  # rebuild path: cost as a Constant
        else:
            compiled.cost.value = cost  # cached path: swap the Parameter value
        x, problem, rows = compiled.x, compiled.problem, compiled.rows

        if self.solver:
            problem.solve(solver=self.solver)
        else:
            problem.solve(
                solver=cvxpy.SCS,
                warm_start=False,
                eps=_CONE_TOL,
                max_iters=_CONE_ITERS,
            )
        if x.value is None:
            raise RuntimeError(f"PNormLP: cvxpy returned status {problem.status!r}")
        s_star = np.asarray(x.value, dtype=np.float64)
        self._duals[s_star.tobytes()] = self._read_duals(rows, s_star)
        return s_star

    # ------------------------------------------------------------ certificate

    def _read_duals(self, rows: Dict[str, Any], s_star: NDArray[np.float64]) -> Tuple[
        Optional[NDArray[np.float64]],
        Optional[NDArray[np.float64]],
        NDArray[np.float64],
        NDArray[np.float64],
        Optional[NDArray[np.float64]],
    ]:
        """This solve's multipliers, one entry per candidate row: the cone's own
        magnitude on a row it holds, exactly zero on a row it does not.

        ``certificate_D`` drops a row on an exactly-zero dual, and a cone solver
        never returns one: an inactive bound comes back at 1e-9 to 1e-11 beside
        the O(1) duals of the held rows (measured on budget_qp, capacity, simplex,
        degree and mixed at mu = 1). Read raw, every candidate row stayed in F,
        and under Omega = I the pinned rows spanned R^n: the backward was the
        zero map (budget_qp: 7 rows of rank 6 on 6 variables, max|J| 0 against
        6.348e-01 from the finite difference of this forward).

        Which of a row's complementary pair ``(slack, dual)`` is the zero is
        read off the pair itself. The solver drives their product to zero and
        exactly one of them vanishes at the optimum, so the smaller one is it;
        there is no constant in that. It is also the rule the cone's own
        differentiator applies: diffcp differentiates the projection onto the
        dual cone at ``y - s`` (cone_program.py l.673 and l.92), which on the
        nonnegative orthant is ``np.maximum(., 0)`` (cones.py l.86), so the
        dual is free exactly where it exceeds the slack.
        """
        s = np.asarray(s_star, dtype=np.float64).ravel()
        lo, hi = self.bounds[:, 0], self.bounds[:, 1]

        def mag(key: str, size: int) -> NDArray[np.float64]:
            con = rows.get(key)
            if con is None or con.dual_value is None:
                return np.zeros(size, dtype=np.float64)
            dual: NDArray[np.float64] = np.abs(
                np.asarray(con.dual_value, dtype=np.float64)
            )
            return dual.reshape(-1)

        def held(key: str, slack: NDArray[np.float64]) -> NDArray[np.float64]:
            dual = mag(key, slack.size)
            return np.where(dual > slack, dual, 0.0)

        y_ub = None
        if self.A_ub is not None:
            y_ub = held(
                "ub",
                np.asarray(self.b_ub, dtype=np.float64).ravel()
                - np.asarray(self.A_ub, dtype=np.float64) @ s,
            )
        y_soc = None
        if self.Q_soc is not None and self.gamma_soc is not None:
            y_soc = held("soc", np.array([self.gamma_soc - float(s @ self.Q_soc @ s)]))
        return (
            None if self.A_eq is None else mag("eq", np.atleast_1d(self.b_eq).size),
            y_ub,
            held("lo", s - lo),
            held("hi", hi - s),
            y_soc,
        )

    def pnorm_certificate(
        self,
        z: Optional[NDArray[np.float64]] = None,
        s_star: Optional[NDArray[np.float64]] = None,
    ) -> Certificate:
        """The CONE's own multipliers, handed over instead of thrown away.

        Without a certificate the backward falls through to
        ``configuration.certificate_solver(n)(z)`` -- an LP relaxation solved at
        the cost -- and on a knapsack that certificate is always a VERTEX, so
        ``rank(F) = n`` and ``Pi`` is exactly zero. Measured before this existed,
        n=48 over 20 cost draws: F rows 48/48, rank 48/48 every time.

        The duals come back as the solver left them on the rows the cone holds
        and as exact zeros on the rows it does not (:meth:`_read_duals`), so
        ``certificate_D`` reads the same active set whichever ``omega_ub`` it
        weights by: pinned under ``Omega = I``, the paper's row for this
        method, or ``d = (r + mu)/lambda`` off the magnitudes when the weight is
        adaptive. Raw, a cone solver's 1e-9 on an inactive bound is not zero and
        the row stays; at ``tol=0`` a cone solution sits near its bounds and
        never on them and no row stays. Both were measured dead
        (|g| = 2.30e-13 and the unprojected prior, respectively).
        """
        if s_star is None:
            raise ValueError("PNormLP certificate needs the solver output s*")
        s = np.asarray(s_star, dtype=np.float64).ravel()
        key = s.tobytes()
        if key not in self._duals:
            self._solve(np.asarray(z, dtype=np.float64).ravel())
        y_eq, y_ub, y_lo, y_hi, _y_soc = self._duals[key]
        return (s, y_eq, y_ub, y_lo, y_hi)

    def tangent_rows(
        self, s_star: NDArray[np.float64]
    ) -> Optional[Tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]]:
        """The ellipsoid's tangent row and its dual, or ``None``.

        `grad(x^T Q x) = 2 Q x`, so the row Eq.14 needs at `s*` is `2 Q s*`. It
        is per SAMPLE -- it moves with the solution -- which is why it cannot be
        an `A_ub` row fixed at construction, and why `certificate_D` takes it
        alongside the certificate rather than out of the program's blocks.

        The dual is cvxpy's own, so an inactive ellipsoid arrives as a magnitude
        near zero and `certificate_D`'s weighting drops the row smoothly, exactly
        as it does for the linear ones. Measured on portfolio at mu=0.01: the cap
        is tight on 1 of 3 instances (`x^T S x` = 5.7766e-06 against gamma
        5.7766e-06) and 15 orders below it on the others.
        """
        if self.Q_soc is None:
            return None
        s = np.asarray(s_star, dtype=np.float64).ravel()
        key = s.tobytes()
        if key not in self._duals:
            return None
        y_soc = self._duals[key][4]
        row = (2.0 * (self.Q_soc @ s)).reshape(1, -1)
        # cast: the ctor enforces gamma_soc is set iff Q_soc is, and Q_soc was checked above
        slack = np.array([cast(float, self.gamma_soc) - float(s @ self.Q_soc @ s)])
        return row, np.asarray(y_soc, dtype=np.float64).reshape(1), slack

    # ---------------------------------------------------------------- penalty

    def _omega(self, x: NDArray[np.float64]) -> float:
        """``mu ||x||_2`` -- the penalty the forward above actually solves.

        It had no numpy spelling at all before, so the curvature below was
        anchored to nothing and the consistency test had to re-type the penalty
        as a lambda of its own to have anything to differentiate. Now the test
        can differentiate what the program declares.
        """
        return self.omega(x)

    def _omega_grad(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        """``mu x / ||x||``; the zero vector at the origin, where ``||x||`` has
        no derivative and the curvature is reported as zero for the same
        reason."""
        return self.omega.gradient(x)

    # ---------------------------------------------------------------- curvature

    def hessian(
        self, s_star: Optional[NDArray[np.float64]] = None
    ) -> NDArray[np.float64]:
        """``(mu / ||s*||) (I - s_hat s_hat^T)`` -- the TRUE curvature.

        Positive semidefinite and singular: it sends ``s*`` to zero. Use
        :meth:`metric` for anything that inverts it.
        """
        if s_star is None:
            raise ValueError("PNormLP.hessian needs the solver output s*")
        return self.omega.hessian(s_star)  # type: ignore[no-any-return]

    def metric(
        self,
        s_star: Optional[NDArray[np.float64]] = None,
        z: Optional[NDArray[np.float64]] = None,
    ) -> NDArray[np.float64]:
        """The TRUE curvature, singular and unridged.

        Read by ``metric="auto"``: ``resolve_metric`` binds this method, so the
        curvature is re-evaluated at every backward from that step's ``s*``,
        which is what makes this metric solution-dependent where ``QP``'s is
        constant.

        This used to return ``H + mu I``. The ridge was never the geometry -- it
        was there so that Eq.14, written after the Woodbury step, would have an
        ``M^-1`` to read. It bought that at the cost of the operator: measured
        against the true cone sensitivity (the null-space form, which equals the
        full KKT block the cone solver differentiates), the ridged metric departs
        by 0.733 RELATIVE -- an order-one move inside the tangent space, not a
        tolerance. ``subsume/tests/reference`` pins that departure and
        ``subsume/tests/jacobian/test_primal_projector.py`` pins the alternative.

        The alternative is Sec 3.4 read one step earlier, where no inverse
        appears: ``J = -(M + F' Gamma F)^-1``, which is positive definite whenever
        ``M`` is on ``ker(F)`` even though it is singular on the ambient space.
        :meth:`~...layers.ebr.configuration.EbRConfiguration.singular_jacobian`
        takes that branch, and it only knows to take it because the rank of what
        this method returns is now honest.

        A CURVED constraint adds its own curvature here. The KKT Hessian block of
        `min f(x) s.t. g(x) <= v` is `grad^2 f + lambda grad^2 g`, not `grad^2 f`,
        so an active ellipsoid `x^T Q x <= gamma` contributes `2 lambda Q`. That
        is still Eq.14's `M`, not a departure from it -- the same way `F` taking
        `grad g(s*)` rather than a stored row is still Eq.14's `F`. An inactive
        ellipsoid has `lambda` at zero off the solve and adds nothing, so no
        threshold is introduced.
        """
        H = self.hessian(s_star)
        if self.Q_soc is None or s_star is None:
            return H
        s = np.asarray(s_star, dtype=np.float64).ravel()
        duals = self._duals.get(s.tobytes())
        if duals is None or duals[4] is None:
            return H
        lam = float(np.asarray(duals[4]).ravel()[0])
        return H + 2.0 * lam * self.Q_soc

    # NOTE deliberately no `hessian_diagonal` and no `metric_inverse_diagonal`:
    # this curvature is DENSE. Declaring an inverse diagonal would make the
    # operator read a diagonal approximation of a matrix that has none, and
    # `minv_diagonal` correctly returns None for it (its off-diagonal max is not
    # zero), keeping the dense-J path.
    #
    # And it is why this class derives from `Program` and NOT from
    # `InteriorPointLP` (`RegularizedLP`), even though it now shares the same
    # `Regularizer` abstraction. `resolve_metric` decides whether a program has
    # a diagonal metric with `type(solver).metric_inverse_diagonal is not
    # Program.metric_inverse_diagonal` -- a class-attribute identity test that
    # walks the MRO. Inheriting a base that defines it flips that test to True
    # and `minv_diagonal` starts returning a diagonal for a metric that is
    # dense, silently, with nothing in the suite watching. The same for
    # `self_certificate`, which `InteriorPointLP.__init__` assigns per instance:
    # PNormLP has none, so the backward falls through to an LP relaxation solved
    # at `z` for its active set, and inheriting one would change what `F` the
    # dcol operator projects against. Sharing the declaration of Omega is the
    # part that is safe to share; sharing the base class is not.
