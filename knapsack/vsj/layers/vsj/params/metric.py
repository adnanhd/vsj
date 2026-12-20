"""The metric axis (``M`` of the VSJ operator): spec, resolvers.

``M`` is the inner product of ``Pi = I - M^-1 F^T (F M^-1 F^T + D)^-1 F`` and,
through ``P = sign * M^-1 / partition``, also the prior ``Pi`` multiplies, so it
enters ``J = Pi P`` on both sides.  ``metric`` accepts ``"auto"`` (read the
solver's own forward-regulariser Hessian, else :class:`EuclideanFallback`), the
named ``"euclidean"`` (M = I), an explicit SPD matrix (the exact QP-KKT
Hessian), or a ``callable(s*, z) -> SPD H``.  A resolved metric is a
:data:`Metric`; :func:`minv_diagonal` gives the diagonal ``M^-1`` and
:func:`resolved_metric` materialises M for the dense fallback.  Mirrors
:mod:`.alpha`.

Nothing downstream takes M itself -- Eq.14 is written in ``M^-1`` throughout --
so a program declaring
:meth:`~....programs.base.Program.metric_inverse_diagonal` supplies the inverse
directly and M is never built.  That is what keeps a coordinate the forward
drove to zero out of trouble in float64: the entropic ``mu/s`` and barrier
``mu/s^2`` diverge there, ``s/mu`` and ``s^2/mu`` go smoothly to zero.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Literal, Optional, Protocol, Tuple, Union, cast

import numpy as np
import torch
from numpy.typing import NDArray

from ....programs.base import Point, Program

MetricName = Literal["euclidean"]
MetricFixed = NDArray[np.float64]
# (s*, z) -> SPD metric matrix: the metric port's callable form (barrier /
# tsallis / cost_curvature build one; a ForwardRegularized solver's .metric is one).
MetricCallable = Callable[
    [Optional[NDArray[np.float64]], Optional[NDArray[np.float64]]], NDArray[np.float64]
]
MetricBuilder = Callable[[int], torch.Tensor]  # named: n -> M
MetricSpec = Union[MetricName, MetricFixed, MetricCallable]


class InverseDiagonal(Protocol):
    """``s* -> diagonal of M^-1``, the program's own
    (:meth:`~....programs.base.Program.metric_inverse_diagonal`).

    Family-generic by contract, which is the whole reason the operator can read
    it without leaving the device: a numpy ``s*`` gives an ndarray back and a
    tensor ``s*`` a tensor on its own device.
    """

    def __call__(self, s_star: Optional[Point] = None) -> Optional[Point]: ...


def euclidean_metric(n: int) -> torch.Tensor:
    """M = I: the metric-free (euclidean) inner product."""
    return torch.eye(n, dtype=torch.float64)


#: Named metrics, addressable by name (metric="euclidean").
KNOWN_METRICS: Dict[str, MetricBuilder] = {"euclidean": euclidean_metric}


@dataclass(frozen=True)
class NamedMetric:
    """A named metric, its matrix built per forward from ``n``.

    Carries the ``name`` so the operator dispatches it (``.build(n)``) and
    :func:`serialize_metric` reprs it, without inspecting a bare callable.
    """

    name: str
    build: MetricBuilder


@dataclass(frozen=True)
class EuclideanFallback(NamedMetric):
    """``M = I`` because the program declares no curvature, not because
    euclidean was asked for.

    ``"auto"`` has two outcomes and they are different operators: a program
    overriding :meth:`~....programs.base.Program.metric` resolves to that
    curvature, and everything else lands here.  Both used to resolve to a value
    equal to an explicit ``metric="euclidean"``, so a resolved configuration
    could not report which of them it was running, and ``M = I`` on a plain LP
    read as a choice.  This is that same euclidean in every dispatch below --
    the same ``name``, the same ``build``, so ``isinstance(m, NamedMetric)`` and
    ``m.name == "euclidean"`` read it unchanged -- and a distinct type wherever
    it is read as a record of where M came from.
    """

    name: str = "euclidean"
    build: MetricBuilder = euclidean_metric


Metric = Union[NamedMetric, MetricFixed, MetricCallable]


def refuse_indefinite_metric(matrix: NDArray[np.float64]) -> None:
    """Refuse an explicit metric that is not positive definite.

    The closed form Eq.14 solves is only the projection under ``M`` when
    ``M > 0``, which is the hypothesis of the paper's own theorem. An indefinite
    ``M`` still inverts, still produces a Schur complement and still returns a
    dense operator, so nothing downstream notices; the layer would hand back a
    confident wrong Jacobian. Checked here, once, where an explicit matrix
    enters, rather than per sample in the backward.

    A callable metric is not checked: it is evaluated per sample and the cost of
    an eigenvalue decomposition on every backward is not worth paying. A named
    metric builds from a formula that is positive definite by construction, and
    ``"auto"`` reads a program's own Hessian, which the program owns.
    """
    H = np.asarray(matrix, dtype=float)
    if H.ndim != 2 or H.shape[0] != H.shape[1]:
        raise ValueError(f"an explicit metric must be a square matrix, got {H.shape}")
    if not np.allclose(H, H.T, rtol=0.0, atol=1e-12):
        raise ValueError(
            "an explicit metric must be symmetric: Eq.14 projects under M and "
            + "reads its inverse, and an asymmetric M has neither meaning"
        )
    smallest = float(np.linalg.eigvalsh(H).min())
    if smallest <= 0.0:
        raise ValueError(
            f"an explicit metric must be positive definite, smallest eigenvalue "
            + f"{smallest:.6g}. Eq.14's closed form is the projection under M "
            + "only where M > 0; an indefinite M inverts and returns an operator "
            + "that is not a projection of anything"
        )


def resolve_metric(
    metric: "Union[Literal['auto'], MetricSpec]", solver: object
) -> Tuple[Metric, Optional[InverseDiagonal]]:
    """Resolve the metric spec against the solver; return ``(metric, minv_fn)``.

    ``"auto"`` reads the solver's own metric (an override of ``Program.metric``);
    programs without one and duck-typed solvers resolve to
    :class:`EuclideanFallback`, which is the euclidean metric and says so, so
    the two outcomes of ``"auto"`` stay apart from each other and from an
    explicit ``"euclidean"``.  ``minv_fn`` is the solver's
    ``metric_inverse_diagonal`` when auto resolves to the program's own
    separable metric -- the operator reads that inverse diagonal instead of
    materialising H and inverting it.
    """
    resolved: Metric
    if not isinstance(metric, str) and not callable(metric):
        refuse_indefinite_metric(metric)
    if isinstance(metric, str) and metric == "auto":
        if isinstance(solver, Program) and type(solver).metric is not Program.metric:
            resolved = cast(MetricCallable, solver.metric)
        else:
            resolved = EuclideanFallback()
    elif isinstance(metric, str):
        if metric not in KNOWN_METRICS:
            raise ValueError(
                f"unknown metric {metric!r}; choose 'auto', {sorted(KNOWN_METRICS)}, "
                + "an SPD matrix, or a callable(s*, z)"
            )
        resolved = NamedMetric(metric, KNOWN_METRICS[metric])
    else:
        resolved = metric
    inverse_diagonal_fn: Optional[InverseDiagonal] = None
    if (
        isinstance(metric, str)
        and metric == "auto"
        and isinstance(solver, Program)
        and type(solver).metric_inverse_diagonal is not Program.metric_inverse_diagonal
    ):
        inverse_diagonal_fn = solver.metric_inverse_diagonal
    return resolved, inverse_diagonal_fn


def resolved_metric(
    metric: "Metric",
    s_star: Optional[NDArray[np.float64]],
    z: Optional[NDArray[np.float64]],
    n: int,
) -> torch.Tensor:
    """Materialize M (float64) for this build (operator time).

    A :class:`NamedMetric` builds from ``n``; a ``callable(s*, z)`` returns the
    per-sample SPD H; an explicit ndarray is that SPD H (exact QP KKT).
    """
    if isinstance(metric, NamedMetric):
        return metric.build(n)
    if callable(metric):
        H = metric(s_star, z)
        return torch.as_tensor(np.asarray(H, dtype=float), dtype=torch.float64)
    return torch.as_tensor(np.asarray(metric, dtype=float), dtype=torch.float64)


def minv_diagonal(
    metric: "Metric",
    metric_inverse_diagonal_fn: Optional[InverseDiagonal],
    s_star: Optional[NDArray[np.float64]],
    z: Optional[NDArray[np.float64]],
    n: int,
) -> Optional[NDArray[np.float64]]:
    """Diagonal of ``M^{-1}`` when M is structurally diagonal, else None.

    Purely structural (never keyed to a corner name): euclidean (M = I); a program
    that declares the inverse diagonal (``metric_inverse_diagonal``, no dense
    Hessian anywhere); or an explicit metric matrix whose off-diagonal max is
    exactly zero.  A dense SPD metric (a full QP Q) returns None, keeping the
    dense-J path.
    """
    if isinstance(metric, NamedMetric) and metric.name == "euclidean":
        return np.ones(n, dtype=np.float64)
    if metric_inverse_diagonal_fn is not None:
        assert s_star is not None, "diagonal metric needs the solver output s*"
        inv_diag: NDArray[np.float64] = np.asarray(
            metric_inverse_diagonal_fn(s_star), dtype=np.float64
        )
        return inv_diag
    H = resolved_metric(metric, s_star, z, n).cpu().numpy()
    if np.abs(H - np.diag(np.diagonal(H))).max() == 0.0:
        return 1.0 / np.diagonal(H)
    return None


def minv_rows(
    metric: "Metric",
    metric_inverse_diagonal_fn: Optional[InverseDiagonal],
    s: torch.Tensor,
    n: int,
) -> Optional[torch.Tensor]:
    """The ``(B, n)`` diagonal of ``M^-1`` read without leaving the device, or
    None when reading it needs the host.

    The two structural cases are the ones that can be: euclidean is ``n``
    alone, and a program declaring its own inverse diagonal is handed the
    solution tensor and answers in the same family, on the same device.
    Everything else -- an explicit metric matrix, and a ``callable(s*, z)``,
    which ``barrier``, ``barrier_floor``, ``tsallis`` and ``cost_curvature``
    all are -- is ndarray-in and ndarray-out by the metric port's contract, so
    it is None here and :func:`minv_diagonal` reads it at the sample, on the
    host, where the caller crosses once for the whole batch.

    Both come back in float64, which is the operator's own precision and not
    the cost's: a float32 cost still gets a float64 ``M^-1``, so the prior
    ``sign M^-1 / partition`` built from it is rounded once at the end with the
    gradient rather than before the arithmetic starts.
    """
    rows = s.detach().reshape(-1, s.shape[-1])
    if isinstance(metric, NamedMetric) and metric.name == "euclidean":
        return rows.new_ones((rows.shape[0], n), dtype=torch.float64)
    if metric_inverse_diagonal_fn is None:
        return None
    return torch.stack(
        [
            torch.as_tensor(metric_inverse_diagonal_fn(row), dtype=torch.float64)
            for row in rows
        ]
    )


def serialize_metric(metric: "Metric") -> str:
    """Repr string for a resolved metric.

    The fallback reads as what it is rather than as the name a caller would
    have had to type to get it: ``M = I`` there is the program declining to
    supply a metric, not a metric that was chosen.
    """
    if isinstance(metric, EuclideanFallback):
        return "euclidean (program declares none)"
    if isinstance(metric, NamedMetric):
        return metric.name
    return "callable" if callable(metric) else "matrix"


def barrier(eps: float = 1e-3) -> MetricCallable:
    """Barrier metric ``eps * diag(1 / max(|s*|, eps))``.

    The Sinkhorn-limit / entropic-Fenchel-Young metric evaluated at the solver
    output; the clamp keeps H finite at boundary coordinates. For a genuine
    interior point use a ForwardRegularized solver's ``.metric`` instead.
    """

    def _barrier(
        s_star: Optional[NDArray[np.float64]], z: Optional[NDArray[np.float64]]
    ) -> NDArray[np.float64]:
        if s_star is None:
            raise ValueError("barrier H needs a solver output s*")
        return eps * np.diag(1.0 / np.maximum(np.abs(s_star), eps))

    return _barrier


def barrier_floor(tau: float) -> MetricCallable:
    """Metric for the LP <-> active-set barrier homotopy.

    Returns ``diag(1 / max(s*, tau))``.  ``tau -> inf`` sends H to the uniform
    ``I / tau``, the cost- and solution-blind (LP-VSJ) weighting; ``tau -> 0``
    floors only the coordinates at the boundary, weighting them up and
    recovering active-set-VSJ.  Same diagonal as :func:`barrier` up to the
    global ``eps`` factor and the ``abs``; named for the homotopy.
    """

    def _metric(
        s_star: Optional[NDArray[np.float64]], z: Optional[NDArray[np.float64]]
    ) -> NDArray[np.float64]:
        if s_star is None:
            raise ValueError("barrier_floor metric needs the solver output s*")
        s = np.asarray(s_star, dtype=float)
        return np.diag(1.0 / np.maximum(s, tau))

    return _metric


def _central_path_point(
    A: NDArray[np.float64],
    c: NDArray[np.float64],
    mu: float,
    x0: NDArray[np.float64],
    lo: NDArray[np.float64],
    hi: NDArray[np.float64],
    decay: float = 4.0,
    newton_steps: int = 40,
    tol: float = 1e-9,
    max_backtrack: int = 25,
) -> NDArray[np.float64]:
    """Box-barrier central-path point of ``min c^T x`` over ``lo <= x <= hi``,
    restricted to the affine set ``x0 + ker(A)``.

    Damped Newton with mu-continuation (start at a large mu, walk down to the
    target re-centering each step) on the log-barrier objective
    ``c^T x - mu (sum log(x-lo) + sum log(hi-x))`` (the ``hi`` term is dropped
    for unbounded-above coordinates). No RHS is taken: the step ``dx`` solves the
    equality-constrained Newton system, so ``A dx = 0`` (up to the ``1e-12``
    ridge on the normal equations) and whatever equality feasibility ``x0``
    carries in is inherited, not enforced. The fraction-to-boundary rule plus an
    Armijo backtrack keep ``x`` strictly interior. Returns ``x_mu`` (raises on
    non-finite, caller falls back)."""
    m = A.shape[0]
    has_hi = np.isfinite(hi)
    x = x0.astype(np.float64).copy()

    def grad(xc: NDArray[np.float64], mk: float) -> NDArray[np.float64]:
        g = c - mk / (xc - lo)
        g[has_hi] += mk / (hi[has_hi] - xc[has_hi])
        return g

    def hess_diag(xc: NDArray[np.float64], mk: float) -> NDArray[np.float64]:
        h = mk / (xc - lo) ** 2
        h[has_hi] += mk / (hi[has_hi] - xc[has_hi]) ** 2
        return h

    def phi(xc: NDArray[np.float64], mk: float) -> float:
        val = float(c @ xc) - mk * float(np.sum(np.log(xc - lo)))
        if has_hi.any():
            val -= mk * float(np.sum(np.log(hi[has_hi] - xc[has_hi])))
        return val

    mu0 = max(mu, 1.0)
    schedule = []
    mk = mu0
    while mk > mu * (1.0 + 1e-9):
        schedule.append(mk)
        mk /= decay
    schedule.append(mu)
    # Divergence on an unbounded relaxation is anticipated and caught by the
    # caller (FloatingPointError -> floored-vertex fallback); silence the warnings.
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        for mk in schedule:
            for _ in range(newton_steps):
                Hb = hess_diag(x, mk)
                Hb_inv = 1.0 / Hb
                r1 = grad(x, mk)
                ADA = (A * Hb_inv) @ A.T
                rhs = -(A * Hb_inv) @ r1
                dlam = np.linalg.solve(ADA + 1e-12 * np.eye(m), rhs)
                dx = -Hb_inv * (r1 + A.T @ dlam)
                # fraction-to-boundary on both faces, then Armijo on barrier phi.
                t = 1.0
                dn = dx < 0
                if dn.any():
                    t = min(t, 0.99 * np.min((lo[dn] - x[dn]) / dx[dn]))
                up = has_hi & (dx > 0)
                if up.any():
                    t = min(t, 0.99 * np.min((hi[up] - x[up]) / dx[up]))
                phi0 = phi(x, mk)
                g_dot = float(r1 @ dx)
                for _bt in range(max_backtrack):
                    xn = x + t * dx
                    if (
                        np.all(xn > lo)
                        and np.all(xn[has_hi] < hi[has_hi])
                        and (phi(xn, mk) <= phi0 + 1e-4 * t * g_dot)
                    ):
                        break
                    t *= 0.5
                xn = x + t * dx
                step = np.max(np.abs(xn - x))
                x = xn
                if step < tol:
                    break
    if not np.all(np.isfinite(x)):
        raise FloatingPointError("central path diverged")
    return x


def intopt_central_path_H(
    A_eq: NDArray[np.float64],
    s_star: NDArray[np.float64],
    z: NDArray[np.float64],
    mu: float,
    goal: str = "minimize",
    lo: Optional[NDArray[np.float64]] = None,
    hi: Optional[NDArray[np.float64]] = None,
) -> NDArray[np.float64]:
    """IntOpt interior-point metric: the box log-barrier Hessian at the central
    path of the LP whose optimal vertex is ``s_star``.

    Returns ``diag( mu * ( 1/(x-lo)^2 [+ 1/(hi-x)^2] ) )`` evaluated at the
    central-path point ``x_mu``. For the standard single-sided cone (``lo=0``,
    ``hi=inf``) this is ``diag(mu / x^2) = diag(z/x)`` with ``z = mu/x`` -- the
    interior-point KKT metric, for which ``J = Pi P`` over the equality rows
    alone (``D = 0``) is IntOpt's solution Jacobian (the dual ``z`` is threaded
    as ``mu/x`` from the primal log-barrier stationarity). The RHS
    ``b = A_eq s_star`` is recovered from the vertex and used to project the
    Newton start back onto ``A x = b``, so the metric is self-contained. Falls
    back to the floored vertex if the central path fails to converge (keeps
    gradients finite on degenerate / ill-posed cells)."""
    A = np.asarray(A_eq, dtype=np.float64)
    s = np.asarray(s_star, dtype=np.float64).ravel()
    n = s.shape[0]
    lo_v = np.zeros(n) if lo is None else np.asarray(lo, dtype=np.float64).ravel()
    hi_v = (
        np.full(n, np.inf) if hi is None else np.asarray(hi, dtype=np.float64).ravel()
    )
    has_hi = np.isfinite(hi_v)
    # Minimise the objective whose argmin is s_star: flip sign for a maximise LP.
    c = np.asarray(z, dtype=np.float64).ravel()
    if goal == "maximize":
        c = -c
    # Floor s_star strictly inside the box, then project back onto A x = A s_star
    # so the Newton starts feasible (one solve, no per-call linprog).
    span = np.where(has_hi, hi_v - lo_v, 1.0)
    pad = np.minimum(1e-2 * np.maximum(span, 1e-8), 0.25 * np.maximum(span, 1e-8))
    x0 = np.clip(s, lo_v + pad, np.where(has_hi, hi_v - pad, np.inf))
    b = A @ s
    if A.shape[0] > 0:
        AAt = A @ A.T
        x0 = x0 + A.T @ np.linalg.solve(AAt + 1e-12 * np.eye(A.shape[0]), b - A @ x0)
        x0 = np.clip(x0, lo_v + pad, np.where(has_hi, hi_v - pad, np.inf))
    tau = 1e-6
    try:
        x = _central_path_point(A, c, float(mu), x0, lo_v, hi_v)
        xl = np.maximum(x - lo_v, tau)
        hdiag = mu / (xl * xl)
        if has_hi.any():
            xh = np.maximum(hi_v[has_hi] - x[has_hi], tau)
            hdiag[has_hi] += mu / (xh * xh)
    except (FloatingPointError, np.linalg.LinAlgError):
        # Degenerate fallback: barrier Hessian at the floored vertex itself.
        xl = np.maximum(s - lo_v, tau)
        hdiag = mu / (xl * xl)
        if has_hi.any():
            xh = np.maximum(hi_v[has_hi] - s[has_hi], tau)
            hdiag[has_hi] += mu / (xh * xh)
    return np.diag(hdiag)


def cost_curvature(gamma: float) -> MetricCallable:
    """Metric ``diag(1 + gamma * z^2)`` from the predicted costs z.

    Weights each coordinate by the predicted cost magnitude rather than by the
    solver output, the way barrier / barrier_floor / tsallis do. Both factors of
    ``J = Pi P`` read this ``M``, so the whole jacobian varies with the cost
    landscape -- the lever against the cost-blind euclidean metric.
    """

    def _metric(
        s_star: Optional[NDArray[np.float64]], z: Optional[NDArray[np.float64]]
    ) -> NDArray[np.float64]:
        if z is None:
            raise ValueError("cost_curvature metric needs the predicted costs z")
        zz = np.asarray(z, dtype=float)
        return np.diag(1.0 + gamma * zz * zz)

    return _metric


def tsallis(q: float, tau: float = 1e-3) -> MetricCallable:
    """Metric ``diag(s*^(q-2))``: the Tsallis-q (alpha-entmax) Hessian.

    On the simplex ``1^T x = 1`` -- one equality row, ``D = 0`` -- the operator
    ``K = Pi M^-1`` with this H is the alpha-entmax (Tsallis-q regularised
    Fenchel-Young) prediction Jacobian, verified bit-exact against the Peters et
    al. (2019) closed form ``diag(s) - s s^T / sum(s)``, ``s = p^(2-q)``.
    Limits: ``q=2`` -> ``diag(s*^0)=I`` (euclidean / sparsemax / QPTL); ``q=1``
    -> ``diag(1/s*)`` (barrier / softmax, the Shannon-entropy Fenchel-Young
    metric -- NOT IntOpt; IntOpt's interior-point KKT uses ``diag(z*/x*)`` at
    the central path, see :func:`intopt_central_path_H`); ``q in (1,2)``
    interpolates (e.g. 1.5-entmax). Omega_q's ``1/(q(q-1))`` prefactor is undone
    by the second derivative of ``p^q``, so H carries no leftover scalar; ``s*``
    is floored at ``tau`` so the combinatorial ``s*=0`` coordinates stay finite
    (as in barrier_floor).
    """

    def _metric(
        s_star: Optional[NDArray[np.float64]], z: Optional[NDArray[np.float64]]
    ) -> NDArray[np.float64]:
        if s_star is None:
            raise ValueError("tsallis metric needs the solver output s*")
        s = np.maximum(np.abs(np.asarray(s_star, dtype=float)), tau)
        return np.diag(np.power(s, q - 2.0))

    return _metric
