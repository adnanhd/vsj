"""Quadratic Program — ``min/max ½ x^T Q x + c^T x`` over linear constraints.

Same scipy.optimize-style argument shape as
:class:`~vsj.programs.lp.LP` (``A_eq, b_eq, A_ub, b_ub,
bounds``) plus a required PSD matrix ``Q`` for the quadratic term.
The continuous case is solved via :func:`scipy.optimize.minimize`
with ``method="SLSQP"``; the integer / mixed-integer subclasses
(:class:`IQP`, :class:`BQP`, :class:`MIQP`) require a MIP-capable QP
backend (Gurobi or SCIP) and raise ``NotImplementedError`` until one
is installed and registered.
"""

import sys
from functools import partial
from typing import Any, Callable, Dict, Optional, Tuple

import numpy as np
from scipy.optimize import Bounds as ScipyBounds
from scipy.optimize import LinearConstraint as ScipyLinearConstraint
from scipy.optimize import (
    minimize,
)

from ..._typing import NDArray
from ..base import BoundsInput, Certificate, Goal, Program, _normalize_bounds


def _is_torch(x: Any) -> bool:
    """True when ``x`` is a torch tensor -- without importing torch."""
    t = sys.modules.get("torch")
    return t is not None and isinstance(x, t.Tensor)


def _solve_qp_scipy(
    c: NDArray,
    *,
    Q: NDArray,
    A_eq: Optional[NDArray],
    b_eq: Optional[NDArray],
    A_ub: Optional[NDArray],
    b_ub: Optional[NDArray],
    bounds: NDArray,
    goal: Goal,
) -> NDArray:
    """``scipy.optimize.minimize`` SLSQP wrapper for a quadratic objective.

    Solves ``min/max ½ x^T Q x + c^T x`` subject to the linear
    constraints. Sign flip handles the maximize case.
    """
    sign = -1.0 if goal == "maximize" else 1.0
    nE = Q.shape[0]

    def objective(x: NDArray) -> float:
        return 0.5 * float(x @ Q @ x) + sign * float(c @ x)

    def gradient(x: NDArray) -> NDArray:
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
    result: NDArray = res.x.astype(c.dtype)
    return result


def _solve_kkt_osqp(
    c: NDArray,
    *,
    Q: NDArray,
    A_eq: Optional[NDArray],
    b_eq: Optional[NDArray],
    A_ub: Optional[NDArray],
    b_ub: Optional[NDArray],
    bounds: NDArray,
    goal: Goal,
) -> Tuple[NDArray, NDArray]:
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
    """
    import osqp
    from scipy import sparse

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
    solver = osqp.OSQP()
    solver.setup(
        P=P,
        q=(sign * np.asarray(c, dtype=np.float64)),
        A=A,
        l=np.concatenate(lo),
        u=np.concatenate(hi),
        verbose=False,
        eps_abs=1e-6,
        eps_rel=1e-6,
        polishing=True,
    )
    res = solver.solve()
    # status_val 1 = solved, 2 = solved (inaccurate); anything else is a genuine
    # failure (infeasible / unbounded / max-iter) and must not pass silently.
    if res.info.status_val not in (1, 2):
        raise RuntimeError(f"osqp QP solve failed: {res.info.status}")
    primal: NDArray = np.asarray(res.x).astype(c.dtype)
    return primal, np.asarray(res.y, dtype=np.float64)


def _solve_qp_osqp(
    c: NDArray,
    *,
    Q: NDArray,
    A_eq: Optional[NDArray],
    b_eq: Optional[NDArray],
    A_ub: Optional[NDArray],
    b_ub: Optional[NDArray],
    bounds: NDArray,
    goal: Goal,
) -> NDArray:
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
    )
    return primal


class QP(Program):
    """Quadratic program — convex ``min/max ½ x^T Q x + c^T x``.

    Parameters
    ----------
    Q : NDArray, shape (nE, nE)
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
        Q: NDArray,
        A_eq: Optional[NDArray] = None,
        b_eq: Optional[NDArray] = None,
        A_ub: Optional[NDArray] = None,
        b_ub: Optional[NDArray] = None,
        *,
        goal: Goal = "minimize",
        bounds: BoundsInput = (None, None),
        backend: str = "osqp",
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
        )
        super().__init__(fn=self._solve_dispatch, goal=goal)

    def _solve_dispatch(self, c: NDArray) -> NDArray:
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
    ) -> Callable[[NDArray], NDArray]:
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
        return partial(
            solvers[backend],
            Q=self.Q,
            A_eq=self.A_eq,
            b_eq=self.b_eq,
            A_ub=self.A_ub,
            b_ub=self.b_ub,
            bounds=self.bounds,
            goal=goal,
        )

    def hessian(self, s_star: Optional[NDArray] = None) -> NDArray:
        """The quadratic objective's Hessian -- constant; VSJ's exact-KKT metric."""
        return self.Q

    def metric(
        self, s_star: Optional[NDArray] = None, z: Optional[NDArray] = None
    ) -> NDArray:
        return self.Q

    def kkt_certificate(self, z: NDArray, s_star: NDArray) -> Certificate:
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
        _, y = self._kkt_fn(np.asarray(z, dtype=np.float64))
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
        integrality: NDArray,
        Q: NDArray,
        A_eq: Optional[NDArray] = None,
        b_eq: Optional[NDArray] = None,
        A_ub: Optional[NDArray] = None,
        b_ub: Optional[NDArray] = None,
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
        Q: NDArray,
        A_eq: Optional[NDArray] = None,
        b_eq: Optional[NDArray] = None,
        A_ub: Optional[NDArray] = None,
        b_ub: Optional[NDArray] = None,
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
        Q: NDArray,
        A_eq: Optional[NDArray] = None,
        b_eq: Optional[NDArray] = None,
        A_ub: Optional[NDArray] = None,
        b_ub: Optional[NDArray] = None,
        *,
        goal: Goal = "minimize",
        backend: str = "gurobi",
    ):
        raise NotImplementedError(_INTEGER_QP_MESSAGE.format(cls=type(self).__name__))
