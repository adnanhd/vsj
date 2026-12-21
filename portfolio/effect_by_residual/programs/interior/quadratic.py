"""Quadratic Program — ``min/max ½ x^T Q x + c^T x`` over linear constraints.

Same scipy.optimize-style argument shape as
:class:`~effect_by_residual.programs.lp.LP` (``A_eq, b_eq, A_ub, b_ub,
bounds``) plus a required PSD matrix ``Q`` for the quadratic term.
The continuous case is solved via :func:`scipy.optimize.minimize`
with ``method="SLSQP"``; the integer / mixed-integer subclasses
(:class:`IQP`, :class:`BQP`, :class:`MIQP`) require a MIP-capable QP
backend (Gurobi or SCIP) and raise ``NotImplementedError`` until one
is installed and registered.
"""

import sys
from collections import OrderedDict
from functools import partial
from typing import Any, Callable, Dict, Mapping, Optional, Tuple

import numpy as np
import osqp
from numpy.typing import NDArray
from scipy import sparse
from scipy.optimize import Bounds as ScipyBounds
from scipy.optimize import LinearConstraint as ScipyLinearConstraint
from scipy.optimize import (
    minimize,
)

from ..base import BoundsInput, Certificate, Goal, Program, _normalize_bounds


def _is_torch(x: Any) -> bool:
    """True when ``x`` is a torch tensor -- without importing torch."""
    t = sys.modules.get("torch")
    return t is not None and isinstance(x, t.Tensor)


def _solve_qp_scipy(
    c: NDArray[np.float64],
    *,
    Q: NDArray[np.float64],
    A_eq: Optional[NDArray[np.float64]],
    b_eq: Optional[NDArray[np.float64]],
    A_ub: Optional[NDArray[np.float64]],
    b_ub: Optional[NDArray[np.float64]],
    bounds: NDArray[np.float64],
    goal: Goal,
) -> NDArray[np.float64]:
    """``scipy.optimize.minimize`` SLSQP wrapper for a quadratic objective.

    Solves ``min/max ½ x^T Q x + c^T x`` subject to the linear
    constraints. Sign flip handles the maximize case.
    """
    sign = -1.0 if goal == "maximize" else 1.0
    nE = Q.shape[0]

    def objective(x: NDArray[np.float64]) -> float:
        return 0.5 * float(x @ Q @ x) + sign * float(c @ x)

    def gradient(x: NDArray[np.float64]) -> NDArray[np.float64]:
        return Q @ x + sign * c

    constraints = []
    if A_eq is not None and b_eq is not None:
        constraints.append(ScipyLinearConstraint(A_eq, lb=b_eq, ub=b_eq))
    if A_ub is not None and b_ub is not None:
        constraints.append(ScipyLinearConstraint(A_ub, lb=-np.inf, ub=b_ub))

    x0 = np.clip(
        np.zeros(nE),
        np.where(np.isfinite(bounds[:, 0]), bounds[:, 0], -1.0),
        np.where(np.isfinite(bounds[:, 1]), bounds[:, 1], 1.0),
    )

    res = minimize(
        objective,
        x0,
        jac=gradient,
        method="SLSQP",
        constraints=constraints,
        bounds=ScipyBounds(lb=bounds[:, 0], ub=bounds[:, 1]),
    )
    if not res.success:
        # SLSQP's linesearch stalls on some well-posed instances ("Positive
        # directional derivative for linesearch"). trust-constr is slower but
        # robust on the same convex QP; same constraints, same solution up to
        # solver tolerance.
        res = minimize(
            objective,
            x0,
            jac=gradient,
            method="trust-constr",
            constraints=constraints,
            bounds=ScipyBounds(lb=bounds[:, 0], ub=bounds[:, 1]),
        )
    if not res.success:
        raise RuntimeError(f"scipy QP solve failed: {res.message}")
    result: NDArray[np.float64] = res.x.astype(c.dtype)
    return result


#: OSQP settings the QP forward runs with. ``max_iter`` is five times OSQP's
#: own default (4000): on the partial matching polytope of Pascal VOC
#: unfiltered (n up to 23 x 23, Q = 0.1 I, costs within 1e-2 of each other
#: after training) the ADMM iterate hit the 4000 cap at iteration 80 of a run
#: (graph matching; the same failure on
#: warcraft 30x30) while every random instance of
#: the same size converged. A cap is a termination criterion, not a
#: tolerance: raising it changes no converged answer, only lets a slow one
#: finish. Override per program with ``QP(..., solver_settings={...})``.
#: Multipliers below this fraction of the stationarity residual are roundoff
#: (a raw ADMM iterate after a failed polish): read as zero, see the solve.
DUAL_ROUNDOFF: float = 64.0 * float(np.finfo(np.float64).eps)

OSQP_SETTINGS: Mapping[str, Any] = {
    "eps_abs": 1e-6,
    "eps_rel": 1e-6,
    "polishing": True,
    "max_iter": 20000,
}


def _solve_kkt_osqp(
    c: NDArray[np.float64],
    *,
    Q: NDArray[np.float64],
    A_eq: Optional[NDArray[np.float64]],
    b_eq: Optional[NDArray[np.float64]],
    A_ub: Optional[NDArray[np.float64]],
    b_ub: Optional[NDArray[np.float64]],
    bounds: NDArray[np.float64],
    goal: Goal,
    settings: Optional[Mapping[str, Any]] = None,
) -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
    """OSQP solve of ``min/max ½ x^T Q x + c^T x``: primal and multipliers.

    OSQP is the purpose-built ADMM solver for small convex QPs; scipy's generic
    SLSQP/trust-constr exhausts its function-eval budget on equality-constrained
    instances (e.g. the perfect-matching QP). OSQP form is ``min ½ x^T P x + q^T
    x`` s.t. ``l <= A x <= u``: the box bounds go in as identity rows, equality
    rows use ``l = u = b_eq``, inequality rows ``l = -inf, u = b_ub``. Same
    linear-term sign flip as the scipy path (only the linear term flips for the
    maximize case; the quadratic term is convex either way).

    The second return value is the multiplier of each of those rows, in that
    stacked order, under OSQP's own stationarity ``Q x + sign c + A^T y = 0``:
    negative where the solve holds a row at ``l``, positive at ``u``,
    free-signed on an equality, and zero on every row it prices out. Polishing
    re-solves that KKT system on the rows the ADMM iterate holds, so a priced-out
    row comes back as exactly ``0.0`` and the active set is the solver's own
    rather than a reading of how close ``x`` came to a bound.

    Polishing can also FAIL (``status_polish == -1``, osqp_api_types.h l.135:
    the polished residuals did not beat the ADMM ones), and then ``res.y`` is
    the raw ADMM iterate: a priced-out row carries roundoff rather than a zero.
    Measured on the shortest-path incidence block with ``Q = 2 I`` and a unit
    box (flow-qptl-cvxpy, epoch parity): polish fails at 4 of 12 steps, and at
    two of them rows with slack 0.98 / 0.017 / 0.98 come back at ``y`` of
    -2.7e-17, 3.2e-33 and -4.5e-17. Read as a support those three rows complete
    the rank of ``F`` and Eq.14 returns the zero map where the finite difference
    of this forward is 1.667e-01 at h = 1e-4, 1e-5 and 1e-6 and cvxpylayers is
    6.6e-09 from that. So the multipliers are read through OSQP's own rule for
    which rows it holds -- the one its polish step forms the reduced KKT from
    (polish.c ``form_Ared``): a row is lower-active where ``A x - l < -y`` or
    ``l == u``, upper-active where ``u - A x < y``, and inactive otherwise --
    and an inactive row's multiplier is exactly ``0.0`` whether the polish ran
    or not. Where the polish succeeded that is what it already returned. The
    paper's own definition is the slack (l.166: active iff ``h_i(s*) = 0``),
    and the footnote at l.655 sends a zero-dual row out of the projector; the
    rule is a comparison of the solver's two complementary residuals and no
    tolerance enters. With it the two steps read the tight rows (rank 11 of
    12) and match cvxpylayers to 8.1e-15 and the finite difference to 6.6e-09.
    """
    sign = -1.0 if goal == "maximize" else 1.0
    nE = Q.shape[0]
    rows = [np.eye(nE)]
    lo = [bounds[:, 0]]
    hi = [bounds[:, 1]]
    if A_eq is not None and b_eq is not None:
        rows.append(np.asarray(A_eq, dtype=np.float64))
        lo.append(np.asarray(b_eq, dtype=np.float64))
        hi.append(np.asarray(b_eq, dtype=np.float64))
    if A_ub is not None and b_ub is not None:
        rows.append(np.asarray(A_ub, dtype=np.float64))
        lo.append(np.full(np.asarray(A_ub).shape[0], -np.inf))
        hi.append(np.asarray(b_ub, dtype=np.float64))
    A = sparse.csc_matrix(np.vstack(rows))
    P = sparse.csc_matrix(np.asarray(Q, dtype=np.float64))
    q_vec = sign * np.asarray(c, dtype=np.float64)
    l_vec, u_vec = np.concatenate(lo), np.concatenate(hi)
    opts = {**OSQP_SETTINGS, **(settings or {})}

    def _run(**extra):
        solver = osqp.OSQP()
        solver.setup(
            P=P, q=q_vec, A=A, l=l_vec, u=u_vec, verbose=False, **{**opts, **extra}
        )
        return solver.solve()

    res = _run()
    if res.info.status_val not in (1, 2):
        # Ruiz equilibration picks a bad scaling once the learned curvature pins
        # directions at the delta floor (cond ~1e5): ADMM parks at a point that
        # is not a solution -- stationarity residual 4.75 on the captured
        # instance, active set different from the true one -- and neither a 100x
        # iteration budget (2e6) nor eps=1e-4 moves it off that point. Without
        # the preconditioner the same instance solves in 400 iterations; the
        # primal matches an independent SLSQP solve to 3.7e-12 and a second
        # recovery arm (adaptive_rho=0) to 6.7e-16 in x and 2.7e-15 in y, with
        # the same active set. Reached only where the solve would otherwise
        # raise, so a converging solve is untouched: over 250 real cost vectors
        # the two settings agree to 1e-19 in objective and 2e-16 in x.
        res = _run(scaling=0)
    # status_val 1 = solved, 2 = solved (inaccurate); anything else is a genuine
    # failure (infeasible / unbounded / max-iter) and must not pass silently.
    if res.info.status_val not in (1, 2):
        raise RuntimeError(f"osqp QP solve failed: {res.info.status}")
    primal: NDArray[np.float64] = np.asarray(res.x).astype(c.dtype)
    y = np.asarray(res.y, dtype=np.float64)
    lower = np.concatenate(lo)
    upper = np.concatenate(hi)
    x64 = np.asarray(res.x, dtype=np.float64)
    # A failed polish leaves the raw ADMM iterate, whose priced-out rows carry
    # roundoff multipliers. One such row with its primal a hair OVER the bound
    # passes the held test below and hands the certificate lambda ~ 1e-17,
    # i.e. d = (r + mu) / lambda ~ 1e17, which floors the Schur rank test and
    # returns -Q^-1 in place of Eq.14 (matching Q_theta adapt cells,
    # 2026-09-09: x = 1 + 1.5e-10, y = -8.8e-18, |J| 1e4x the exact one). A
    # multiplier at roundoff of the stationarity residual is zero: the row is
    # degenerate and, per the paper's footnote, out of the projector.
    stationarity = np.abs(P @ x64 + sign * np.asarray(c, dtype=np.float64)).max()
    roundoff = DUAL_ROUNDOFF * max(1.0, float(stationarity))
    y = np.where((lower != upper) & (np.abs(y) < roundoff), 0.0, y)
    held_row = A @ x64
    held = (held_row - lower < -y) | (lower == upper) | (upper - held_row < y)
    return primal, np.where(held, y, 0.0)


def _solve_qp_osqp(
    c: NDArray[np.float64],
    *,
    Q: NDArray[np.float64],
    A_eq: Optional[NDArray[np.float64]],
    b_eq: Optional[NDArray[np.float64]],
    A_ub: Optional[NDArray[np.float64]],
    b_ub: Optional[NDArray[np.float64]],
    bounds: NDArray[np.float64],
    goal: Goal,
    settings: Optional[Mapping[str, Any]] = None,
) -> NDArray[np.float64]:
    """The primal half of :func:`_solve_kkt_osqp`; the certificate reads the
    dual half of the same solve."""
    primal, _ = _solve_kkt_osqp(
        c,
        Q=Q,
        A_eq=A_eq,
        b_eq=b_eq,
        A_ub=A_ub,
        b_ub=b_ub,
        bounds=bounds,
        goal=goal,
        settings=settings,
    )
    return primal


class QP(Program):
    """Quadratic program — convex ``min/max ½ x^T Q x + c^T x``.

    Parameters
    ----------
    Q : NDArray[np.float64], shape (nE, nE)
        Symmetric positive semi-definite Hessian of the quadratic
        objective. Stored on ``self.Q``.
    A_eq, b_eq, A_ub, b_ub : optional
        Linear constraint matrices and RHS (scipy.optimize.minimize
        convention).
    goal : "minimize" or "maximize"
    bounds : scalar, list, or (nE, 2) array
        Variable bounds. Default ``(None, None)`` (unbounded).
    backend : "osqp" (default) or "scipy"
        ``osqp`` is the ADMM convex-QP solver, robust on equality-constrained
        instances; ``scipy`` (SLSQP -> trust-constr) is kept as a fallback but
        exhausts its function-eval budget on some well-posed QPs.

    Notes
    -----
    For mixed-integer quadratic programs see :class:`MIQP` (or
    :class:`IQP` / :class:`BQP` for the all-integer / all-binary
    special cases).
    """

    #: ``kkt_certificate`` returns the equality multiplier signed, so the paper's
    #: ``d = (r + mu) / lambda`` can come back negative. See :class:`~..base.Program`.
    equality_dual_is_weightable = False

    def __init__(
        self,
        Q: NDArray[np.float64],
        A_eq: Optional[NDArray[np.float64]] = None,
        b_eq: Optional[NDArray[np.float64]] = None,
        A_ub: Optional[NDArray[np.float64]] = None,
        b_ub: Optional[NDArray[np.float64]] = None,
        *,
        goal: Goal = "minimize",
        bounds: BoundsInput = (None, None),
        backend: str = "osqp",
        solver_settings: Optional[Mapping[str, Any]] = None,
    ):
        # Type-driven engine (same convention as the interior programs):
        # torch matrices make a torch-family program whose solve is the
        # equality-KKT system on the cost's device; numpy stays numpy.
        family_torch = any(_is_torch(x) for x in (Q, A_eq, b_eq, A_ub, b_ub))
        if family_torch:

            def _np(x: Any) -> Any:
                if _is_torch(x):
                    return x.detach().cpu().numpy().astype(np.float64)
                return x

            Q, A_eq, b_eq, A_ub, b_ub = (
                _np(Q),
                _np(A_eq),
                _np(b_eq),
                _np(A_ub),
                _np(b_ub),
            )
            if A_ub is not None:
                raise ValueError(
                    "the torch QP engine is the equality-KKT solve; A_ub "
                    + "needs the numpy family (scipy)."
                )
        Q = np.asarray(Q, dtype=np.float64)
        if Q.ndim != 2 or Q.shape[0] != Q.shape[1]:
            raise ValueError(f"Q must be square (nE, nE); got shape {Q.shape}")
        nE = Q.shape[0]

        self.Q = Q
        self.A_eq = A_eq
        self.b_eq = b_eq
        self.A_ub = A_ub
        self.b_ub = b_ub
        self.bounds = _normalize_bounds(bounds, nE)
        self.backend = backend
        #: OSQP overrides on top of :data:`OSQP_SETTINGS` (``max_iter``,
        #: ``eps_abs``, ...); read by the osqp forward and by the certificate's
        #: KKT solve alike, ignored by the scipy backend.
        self.solver_settings: Optional[Mapping[str, Any]] = (
            dict(solver_settings) if solver_settings else None
        )
        self._family = "torch" if family_torch else "numpy"
        if family_torch and not (
            np.all(np.isinf(self.bounds[:, 0]) | (self.bounds[:, 0] == -np.inf))
            and np.all(np.isinf(self.bounds[:, 1]))
        ):
            raise ValueError(
                "the torch QP engine handles unbounded variables only "
                + "(bounds (None, None)); finite bounds need the numpy family."
            )
        # Per-(device, dtype) lift: (chol(Q), A_eq, KKT pinv, b_eq) on demand.
        self._torch_cache: Dict[Any, Tuple[Any, Any, Any, Any]] = {}
        # A QP optimum is interior to the faces its LP relaxation would pick,
        # so the QP certifies itself off its own KKT system.
        self.self_certificate = self.kkt_certificate

        self._numpy_fn = self._build_solver_fn(goal, backend)
        self._backend = backend
        # cost bytes -> (primal, multipliers). The forward and the certificate
        # solve the SAME system at the SAME cost and osqp returns both halves,
        # so the certificate is the forward's solve read again. A batch runs
        # every forward before any certificate, so the map holds a batch rather
        # than one entry. Only on the osqp backend: another backend's primal is
        # its own.
        self._kkt_cache: "OrderedDict[bytes, Tuple[Any, Any]]" = OrderedDict()
        self._kkt_cache_cap = 256
        # The certificate's multipliers, whatever backend runs the forward.
        self._kkt_fn = partial(
            _solve_kkt_osqp,
            Q=self.Q,
            A_eq=self.A_eq,
            b_eq=self.b_eq,
            A_ub=self.A_ub,
            b_ub=self.b_ub,
            bounds=self.bounds,
            goal=goal,
            settings=self.solver_settings,
        )
        super().__init__(fn=self._solve_dispatch, goal=goal)

    def set_q(self, Q: NDArray[np.float64]) -> None:
        """Rewrite the Hessian in place -- the solver and ``metric`` close over
        the array -- and drop the solve memo, which is keyed on the cost alone
        and would otherwise answer a repeated cost at the previous Q."""
        self.Q[:, :] = Q
        self._kkt_cache.clear()
        self._torch_cache.clear()  # the torch family lifts chol(Q) once

    def _kkt_cached(
        self, z: NDArray[np.float64]
    ) -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
        """The primal and the multipliers at ``z``, solved once per cost."""
        key = z.tobytes()
        hit = self._kkt_cache.get(key)
        if hit is not None:
            return hit
        primal, y = self._kkt_fn(z)
        self._kkt_cache[key] = (primal, y)
        while len(self._kkt_cache) > self._kkt_cache_cap:
            self._kkt_cache.popitem(last=False)
        return primal, y

    def _solve_dispatch(self, c: NDArray[np.float64]) -> NDArray[np.float64]:
        """Type-dispatch: torch costs run the KKT engine on their device."""
        if _is_torch(c):
            if self._family != "torch":
                raise ValueError(
                    "mixed array families: program matrices are numpy, cost "
                    + "is torch; keep construction and calls within one family "
                    + "(no silent casting)."
                )
            return self._solve_kkt_torch(c)  # type: ignore[no-any-return]
        if self._family == "torch":
            raise ValueError(
                "mixed array families: program matrices are torch, cost is "
                + "numpy; keep construction and calls within one family "
                + "(no silent casting)."
            )
        if self._backend == "osqp":
            return self._kkt_cached(np.asarray(c, dtype=np.float64))[0].astype(c.dtype)
        return self._numpy_fn(c)

    def _torch_metric(self, device: Any, dtype: Any) -> Tuple[Any, Any]:
        """``(chol(Q), A_eq)`` on ``device`` -- the torch backward's metric."""
        chol, A_t, _, _ = self._torch_lift(device, dtype)
        return chol, A_t

    def _torch_lift(self, device: Any, dtype: Any) -> Tuple[Any, Any, Any, Any]:
        torch = sys.modules["torch"]
        key = (device, dtype)
        if key not in self._torch_cache:
            Q_t = torch.from_numpy(np.ascontiguousarray(self.Q)).to(
                device=device, dtype=dtype
            )
            chol = torch.linalg.cholesky(Q_t)
            if self.A_eq is None:
                A_t = None
                kkt_pinv = None
                b_t = None
            else:
                A_np = np.asarray(self.A_eq, dtype=np.float64)
                A_t = torch.from_numpy(np.ascontiguousarray(A_np)).to(
                    device=device, dtype=dtype
                )
                n, m = Q_t.shape[0], A_t.shape[0]
                kkt = Q_t.new_zeros((n + m, n + m))
                kkt[:n, :n] = Q_t
                kkt[:n, n:] = A_t.t()
                kkt[n:, :n] = A_t
                # Constant across solves (the KKT matrix has no c in it);
                # pseudo-inverse keeps a rank-deficient A_eq min-norm.
                kkt_pinv = torch.linalg.pinv(kkt)
                # b_eq is a construction-time constant too. Lifting it here
                # rather than in ``_solve_kkt_torch`` keeps the per-solve path
                # free of the host: rebuilding it from numpy every call was a
                # host->device copy (and a stall) on each forward.
                b_np = np.asarray(self.b_eq, dtype=np.float64)
                b_t = torch.from_numpy(np.ascontiguousarray(b_np)).to(
                    device=device, dtype=dtype
                )
            self._torch_cache[key] = (chol, A_t, kkt_pinv, b_t)
        return self._torch_cache[key]

    def _solve_kkt_torch(self, c: Any) -> Any:
        """Equality-QP closed form on ``c``'s device:
        ``[[Q, A^T], [A, 0]] [x; lam] = [-sign c; b]``."""
        torch = sys.modules["torch"]
        sign = -1.0 if self.goal == "maximize" else 1.0
        chol, A_t, kkt_pinv, b_t = self._torch_lift(c.device, c.dtype)
        with torch.no_grad():
            if A_t is None:
                return torch.cholesky_solve((-sign * c).unsqueeze(1), chol).squeeze(1)
            rhs = torch.cat([-sign * c, b_t])
            n = chol.shape[0]
            return (kkt_pinv @ rhs)[:n]

    def _build_solver_fn(
        self, goal: Goal, backend: str
    ) -> Callable[[NDArray[np.float64]], NDArray[np.float64]]:
        """Resolve ``backend`` to a ``c -> s`` callable.

        Subclasses (:class:`IQP`, :class:`BQP`, :class:`MIQP`) override
        this hook to dispatch through their own MIP-capable backends.
        """
        solvers = {"osqp": _solve_qp_osqp, "scipy": _solve_qp_scipy}
        if backend not in solvers:
            raise ValueError(
                f"Unknown QP backend: {backend!r}. Supported: 'osqp' (default, "
                + f"the ADMM convex-QP solver) and 'scipy' (SLSQP/trust-constr, "
                + f"fragile on equality-constrained instances)."
            )
        if backend == "osqp":
            return partial(
                _solve_qp_osqp,
                Q=self.Q,
                A_eq=self.A_eq,
                b_eq=self.b_eq,
                A_ub=self.A_ub,
                b_ub=self.b_ub,
                bounds=self.bounds,
                goal=goal,
                settings=self.solver_settings,
            )
        return partial(
            _solve_qp_scipy,
            Q=self.Q,
            A_eq=self.A_eq,
            b_eq=self.b_eq,
            A_ub=self.A_ub,
            b_ub=self.b_ub,
            bounds=self.bounds,
            goal=goal,
        )

    def hessian(
        self, s_star: Optional[NDArray[np.float64]] = None
    ) -> NDArray[np.float64]:
        """The quadratic objective's Hessian -- constant; EbR's exact-KKT metric."""
        return self.Q

    def metric(
        self,
        s_star: Optional[NDArray[np.float64]] = None,
        z: Optional[NDArray[np.float64]] = None,
    ) -> NDArray[np.float64]:
        return self.Q

    def kkt_certificate(
        self, z: NDArray[np.float64], s_star: NDArray[np.float64]
    ) -> Certificate:
        """The QP's own optimality at ``z``: the multipliers of its own KKT
        system, read off the solve rather than off the solution.

        Stationarity of ``min 1/2 x^T Q x + sign z^T x`` is
        ``Q s* + sign z + A^T y = 0`` over the rows the solver is handed -- the
        box, then the equalities, then ``A_ub`` -- and ``y`` is what it returns:
        negative where it holds a coordinate at its lower bound, positive at its
        upper, free-signed on an equality, zero on every row it prices out. So
        the active set is the support of ``y``, the reduced cost on a bound is
        its magnitude there, and no distance from ``s_star`` to a bound is
        measured against anything. A row the solve prices at exactly zero leaves
        ``F``; one it prices at roundoff leaves through Eq.14's own
        ``d = (slack + mu) / y``, which sends a vanishing multiplier to a
        vanishing weight.

        The multipliers come from the osqp solve whichever ``backend`` ran the
        forward: SLSQP returns none at all and trust-constr only barrier-smoothed
        ones, and the active set is a property of the program at ``z``, not of
        the solver that reached it.

        Parameters
        ----------
        z : ndarray
            The cost the forward solved at.
        s_star : ndarray
            The solution the forward returned.
        """
        s = np.asarray(s_star, dtype=np.float64)
        _, y = self._kkt_cached(np.asarray(z, dtype=np.float64))
        n = s.shape[0]
        n_eq = 0 if self.A_eq is None else np.asarray(self.A_eq).shape[0]
        y_bound = y[:n]
        y_eq = y[n : n + n_eq]
        y_ub = y[n + n_eq :]
        # A bound row is oriented ``-e_i`` at a lower bound and ``+e_i`` at an
        # upper one, so the two nonnegative halves of ``y_bound`` are its duals;
        # an ``A_ub`` row has no lower side, so its multiplier is nonnegative
        # already and the split only drops the roundoff of an inactive one.
        return (
            s,
            None if self.A_eq is None else y_eq,
            None if self.A_ub is None else np.maximum(y_ub, 0.0),
            np.maximum(-y_bound, 0.0),
            np.maximum(y_bound, 0.0),
        )


# ---------------------------------------------------------------------------
# Integer-quadratic scaffolds — require a MIP-capable QP backend.
# ---------------------------------------------------------------------------


_INTEGER_QP_MESSAGE = (
    "{cls} requires a MIP-capable QP backend (Gurobi or SCIP). "
    + "Install with `pip install -e .[gurobi]` or `pip install -e .[scip]`. "
    + "scipy.optimize.minimize and qpth do not solve integer quadratic "
    + "programs."
)


class MIQP(QP):
    """Mixed-integer quadratic program (scaffold).

    Inherits the ``Q + (A_eq, b_eq, A_ub, b_ub)`` argument shape from
    :class:`QP` and adds an explicit ``integrality`` mask. Currently
    raises :class:`NotImplementedError` on instantiation because no
    open-source scipy-equivalent MIQP solver ships with the package;
    the placeholder is kept so the public API surface
    (``LP / BIP / ILP / MILP / QP / IQP / BQP / MIQP``) is documentable
    and future Gurobi / SCIP backends can drop in.
    """

    def __init__(
        self,
        integrality: NDArray[np.float64],
        Q: NDArray[np.float64],
        A_eq: Optional[NDArray[np.float64]] = None,
        b_eq: Optional[NDArray[np.float64]] = None,
        A_ub: Optional[NDArray[np.float64]] = None,
        b_ub: Optional[NDArray[np.float64]] = None,
        *,
        goal: Goal = "minimize",
        bounds: BoundsInput = (None, None),
        backend: str = "gurobi",
    ):
        raise NotImplementedError(_INTEGER_QP_MESSAGE.format(cls=type(self).__name__))


class IQP(MIQP):
    """All-integer quadratic program (scaffold).

    Special case of :class:`MIQP` with ``integrality == 1`` everywhere.
    Currently raises :class:`NotImplementedError`; see :class:`MIQP`.
    """

    def __init__(
        self,
        Q: NDArray[np.float64],
        A_eq: Optional[NDArray[np.float64]] = None,
        b_eq: Optional[NDArray[np.float64]] = None,
        A_ub: Optional[NDArray[np.float64]] = None,
        b_ub: Optional[NDArray[np.float64]] = None,
        *,
        goal: Goal = "minimize",
        bounds: BoundsInput = (None, None),
        backend: str = "gurobi",
    ):
        raise NotImplementedError(_INTEGER_QP_MESSAGE.format(cls=type(self).__name__))


class BQP(MIQP):
    """All-binary quadratic program (scaffold).

    Special case of :class:`MIQP` with ``integrality == 1`` and
    ``bounds == (0, 1)`` — combinatorially hard in general, even
    without explicit linear constraints. Currently raises
    :class:`NotImplementedError`; see :class:`MIQP`.
    """

    def __init__(
        self,
        Q: NDArray[np.float64],
        A_eq: Optional[NDArray[np.float64]] = None,
        b_eq: Optional[NDArray[np.float64]] = None,
        A_ub: Optional[NDArray[np.float64]] = None,
        b_ub: Optional[NDArray[np.float64]] = None,
        *,
        goal: Goal = "minimize",
        backend: str = "gurobi",
    ):
        raise NotImplementedError(_INTEGER_QP_MESSAGE.format(cls=type(self).__name__))
