"""Cone (one-sided) backward for EbR.

The equality EbR Jacobian projects onto ``null(F_aug)``, treating every active
constraint as two-sided (``a . d = 0``).  At an LP vertex with many binding
rows that collapses to ``{0}`` -- a zero gradient (the cora-matching
degeneracy).  The cone backward treats active inequalities and active bounds
as *one-sided* (``a . d <= 0`` for tight inequality rows, ``d_j >= 0`` at a
lower bound, ``d_j <= 0`` at an upper bound), so the feasible set of directions
is the full-dimensional tangent cone ``T(s*)`` and the projection has room to
move.

The cone projection of an incoming gradient is NOT a fixed matrix (it is
nonlinear in the gradient: which one-sided walls bind depends on the
direction).  The training-viable form runs the iterative projection once to
discover the *face* the projection settled on -- the subset of active walls
that actually bind -- then caches the linear projector onto that face's
subspace.  Projecting any gradient that settles on the same face reduces to a
single matmul with that cached projector, reproducing the iterative result
(verified to ~1e-11 on the real cora vertex).  The cache is keyed on the
active set.
"""

from typing import Any, List, Optional, Tuple

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import cho_factor, cho_solve

from .nullspace import null_space_projection


def _proj_box_cone(
    d: NDArray[np.float64],
    lo_active: Optional[NDArray[np.float64]],
    hi_active: Optional[NDArray[np.float64]],
) -> NDArray[np.float64]:
    """Euclidean projection onto the box tangent cone: ``d_j >= 0`` where a
    lower bound is active, ``d_j <= 0`` where an upper bound is active.  The
    axis half-spaces are orthogonal, so the simultaneous projection equals the
    independent per-coordinate clamp."""
    d = d.copy()
    if lo_active is not None:
        d[lo_active] = np.maximum(d[lo_active], 0.0)
    if hi_active is not None:
        d[hi_active] = np.minimum(d[hi_active], 0.0)
    return d


def cone_project(
    g: NDArray[np.float64],
    A_tight: Optional[NDArray[np.float64]],
    lo_active: Optional[NDArray[np.float64]],
    hi_active: Optional[NDArray[np.float64]],
    P_eq: Optional[NDArray[np.float64]] = None,
    A_eq: Optional[NDArray[np.float64]] = None,
    solver: str = "dykstra",
    rho: float = 1.0,
    n_iter: int = 8000,
    tol: float = 1e-12,
) -> Tuple[NDArray[np.float64], int]:
    """Euclidean projection of ``g`` onto the tangent set

        ``T = {d : A_eq d = 0, A_tight d <= 0, d[lo_active] >= 0,
                   d[hi_active] <= 0}``.

    Both solvers return the same unique projection onto this closed convex
    cone; they differ only in the iteration.

    ``solver="dykstra"`` (default) runs Dykstra cyclic projection with per-set
    corrections.  The two-sided equality block ``A_eq d = 0`` enters as the
    linear subspace projector ``P_eq`` (the orthogonal projector onto
    ``null(A_eq)``, e.g. from
    :func:`effect_by_residual.jacobians.nullspace.null_space_projection`); the
    inequality rows and the box are one-sided.

    ``solver="admm"`` runs the monolithic (OSQP-style) operator splitting: it
    stacks every wall into ``A x in C``, factors ``I + rho A^T A`` once, and
    reuses that factor across iterations (refactoring only when the adaptive
    penalty ``rho`` changes).  The equality block uses the rows ``A_eq``
    directly, or ``I - P_eq`` when only the projector is supplied.

    Args:
        g: incoming gradient to project, shape (n,).
        A_tight: tight inequality rows (one-sided ``A_tight d <= 0``), shape
            (m, n), or ``None`` when no inequalities are active.
        lo_active: boolean mask (n,) of coordinates at an active lower bound,
            or ``None``.
        hi_active: boolean mask (n,) of coordinates at an active upper bound,
            or ``None``.
        P_eq: orthogonal projector (n, n) onto ``null(A_eq)`` for the two-sided
            equality block, or ``None`` when the program has no equalities.
        A_eq: equality rows (n columns) for the ADMM solver; falls back to
            ``I - P_eq`` when ``None``.
        solver: ``"dykstra"`` or ``"admm"``.
        rho: initial ADMM penalty (ignored by Dykstra).
        n_iter: iteration cap for either solver.
        tol: Dykstra per-sweep change tolerance (the ADMM solver uses its own
            primal/dual residual tolerances).

    Returns:
        (d, iters) -- the projected direction and the number of iterations used.
    """
    if solver == "dykstra":
        return _cone_dykstra(g, A_tight, lo_active, hi_active, P_eq, n_iter, tol)
    if solver == "admm":
        return _cone_admm(g, A_tight, lo_active, hi_active, A_eq, P_eq, rho, n_iter)
    raise ValueError(f"unknown cone solver {solver!r} (use 'dykstra' or 'admm')")


def _cone_dykstra(
    g: NDArray[np.float64],
    A_tight: Optional[NDArray[np.float64]],
    lo_active: Optional[NDArray[np.float64]],
    hi_active: Optional[NDArray[np.float64]],
    P_eq: Optional[NDArray[np.float64]],
    n_iter: int,
    tol: float,
) -> Tuple[NDArray[np.float64], int]:
    """Dykstra cyclic projection onto the tangent cone (see :func:`cone_project`).

    Each elementary projection is orthogonal, so the iteration converges to the
    true projection onto the intersection.
    """
    g = np.asarray(g, dtype=float)
    has_A = A_tight is not None and np.asarray(A_tight).size > 0
    has_eq = P_eq is not None and np.asarray(P_eq).size > 0
    if has_A:
        A = np.asarray(A_tight, dtype=float)
        a_sq = (A * A).sum(axis=1)
        pA = np.zeros((A.shape[0], g.size))
    if has_eq:
        Peq = np.asarray(P_eq, dtype=float)
        pE: NDArray[np.float64] = np.zeros(g.size)
    pB: NDArray[np.float64] = np.zeros(g.size)
    z: NDArray[np.float64] = g.copy()
    it = 0
    for it in range(n_iter):
        z0 = z.copy()
        if has_eq:
            y = z + pE
            ze = Peq @ y
            pE = y - ze
            z = ze
        if has_A:
            for k in range(A.shape[0]):
                y = z + pA[k]
                viol = A[k] @ y
                zk = y - (viol / a_sq[k]) * A[k] if viol > 0 else y
                pA[k] = y - zk
                z = zk
        y = z + pB
        zb = _proj_box_cone(y, lo_active, hi_active)
        pB = y - zb
        z = zb
        if np.linalg.norm(z - z0) <= tol:
            break
    return z, it + 1


def _cone_admm(
    g: NDArray[np.float64],
    A_tight: Optional[NDArray[np.float64]],
    lo_active: Optional[NDArray[np.float64]],
    hi_active: Optional[NDArray[np.float64]],
    A_eq: Optional[NDArray[np.float64]],
    P_eq: Optional[NDArray[np.float64]],
    rho: float,
    n_iter: int,
    eps_abs: float = 1e-9,
    eps_rel: float = 1e-9,
) -> Tuple[NDArray[np.float64], int]:
    """Monolithic (OSQP-style) ADMM projection onto the tangent cone.

    Solves ``min 1/2 ||x - g||^2  s.t.  A x in C`` where ``A`` stacks the
    equality rows (``C = {0}``), the tight inequality rows (``C = (-inf, 0]``),
    and selector rows for the one-sided active box coordinates (lower bound:
    ``C = [0, inf)``; upper bound: ``C = (-inf, 0]``).  The x-update is the
    linear solve ``(I + rho A^T A) x = g + rho A^T (z - u)`` whose Cholesky
    factor is computed once and reused; ``rho`` is balanced against the
    primal/dual residuals (Boyd 3.4.1) and the factor is rebuilt on change.
    """
    g = np.asarray(g, dtype=float)
    n = g.size
    blocks: List[NDArray[np.float64]] = []
    kinds: List[int] = []  # 0 = eq (z=0), 1 = le (z<=0), 2 = ge (z>=0)
    if A_eq is not None and np.asarray(A_eq).size > 0:
        Ae = np.asarray(A_eq, dtype=float)
        blocks.append(Ae)
        kinds += [0] * Ae.shape[0]
    elif P_eq is not None and np.asarray(P_eq).size > 0:
        Be = np.eye(n) - np.asarray(P_eq, dtype=float)
        blocks.append(Be)
        kinds += [0] * n
    if A_tight is not None and np.asarray(A_tight).size > 0:
        At = np.asarray(A_tight, dtype=float)
        blocks.append(At)
        kinds += [1] * At.shape[0]
    if lo_active is not None and np.asarray(lo_active).any():
        idx = np.where(lo_active)[0]
        sel = np.zeros((idx.size, n))
        sel[np.arange(idx.size), idx] = 1.0
        blocks.append(sel)
        kinds += [2] * idx.size
    if hi_active is not None and np.asarray(hi_active).any():
        idx = np.where(hi_active)[0]
        sel = np.zeros((idx.size, n))
        sel[np.arange(idx.size), idx] = 1.0
        blocks.append(sel)
        kinds += [1] * idx.size
    if not blocks:
        return g.copy(), 0

    A = np.vstack(blocks)
    kind = np.asarray(kinds)
    eq_m = kind == 0
    le_m = kind == 1
    ge_m = kind == 2
    m = A.shape[0]
    AtA = A.T @ A
    mu, tau = 10.0, 2.0

    def factor(r: float) -> Any:
        return cho_factor(np.eye(n) + r * AtA)

    cf = factor(rho)
    z: NDArray[np.float64] = np.zeros(m)
    u: NDArray[np.float64] = np.zeros(m)
    x: NDArray[np.float64] = g.copy()
    it = 0
    for it in range(n_iter):
        x = cho_solve(cf, g + rho * (A.T @ (z - u)))
        Ax = A @ x
        z_old = z
        z = Ax + u
        z[eq_m] = 0.0
        z[le_m] = np.minimum(z[le_m], 0.0)
        z[ge_m] = np.maximum(z[ge_m], 0.0)
        u = u + Ax - z
        r_pri = Ax - z
        r_dual = rho * (A.T @ (z - z_old))
        n_pri = float(np.linalg.norm(r_pri))
        n_dual = float(np.linalg.norm(r_dual))
        eps_pri = np.sqrt(m) * eps_abs + eps_rel * max(
            float(np.linalg.norm(Ax)), float(np.linalg.norm(z))
        )
        eps_dual = np.sqrt(n) * eps_abs + eps_rel * float(
            np.linalg.norm(rho * (A.T @ u))
        )
        if n_pri <= eps_pri and n_dual <= eps_dual:
            break
        if n_pri > mu * n_dual:
            rho *= tau
            u /= tau
            cf = factor(rho)
        elif n_dual > mu * n_pri:
            rho /= tau
            u *= tau
            cf = factor(rho)
    return x, it + 1


def cone_face(
    A_tight: Optional[NDArray[np.float64]],
    lo_active: Optional[NDArray[np.float64]],
    hi_active: Optional[NDArray[np.float64]],
    d_sol: NDArray[np.float64],
    n: int,
    eps: float = 1e-7,
) -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
    """The face the cone projection settled on.

    A tight inequality row binds iff ``A_k d_sol ~ 0`` (the projection still
    touches that wall); a box coordinate is pinned iff ``d_sol_j ~ 0`` at an
    active bound.  The face is the subspace ``{d : A_face d = 0, d_j = 0 for
    pinned j}``.

    Returns:
        (A_face, free_mask) -- the binding inequality rows and a boolean mask
        of the coordinates that are NOT box-pinned.
    """
    rows = []
    if A_tight is not None and np.asarray(A_tight).size > 0:
        A = np.asarray(A_tight, dtype=float)
        binding = np.abs(A @ d_sol) < eps
        if binding.any():
            rows.append(A[binding])
    pinned = np.zeros(n, dtype=bool)
    if lo_active is not None:
        pinned[lo_active] |= np.abs(d_sol[lo_active]) < eps
    if hi_active is not None:
        pinned[hi_active] |= np.abs(d_sol[hi_active]) < eps
    free = ~pinned
    A_face = np.vstack(rows) if rows else np.zeros((0, n))
    return A_face, free


def face_projector(
    A_face: NDArray[np.float64], free_mask: NDArray[np.float64], n: int
) -> NDArray[np.float64]:
    """Orthogonal projector ``P`` (n x n) onto ``{d : A_face d = 0, d_j = 0
    for pinned j}``.

    On a cache hit, ``grad @ P`` reproduces :func:`cone_project` for any grad
    that settles on this same face (the cone projection is linear within a
    face).  Built by projecting onto ``null(A_face)`` restricted to the free
    coordinates and embedding back into R^n with zeros on pinned coordinates.
    """
    P = np.zeros((n, n))
    idx = np.where(free_mask)[0]
    if idx.size == 0:
        return P
    if A_face is not None and np.asarray(A_face).size > 0:
        P_free = (
            null_space_projection(np.asarray(A_face, dtype=float)[:, idx]).cpu().numpy()
        )
    else:
        P_free = np.eye(idx.size)
    P[np.ix_(idx, idx)] = P_free
    return P


def cone_face_projector(
    g: NDArray[np.float64],
    A_tight: Optional[NDArray[np.float64]],
    lo_active: Optional[NDArray[np.float64]],
    hi_active: Optional[NDArray[np.float64]],
    n: int,
    eps: float = 1e-7,
) -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Run the loop once on ``g``, extract its face, return ``(d_sol, P)``.

    ``d_sol`` is the exact cone projection of ``g``; ``P`` is the cached linear
    projector that reproduces it (``g @ P == d_sol`` up to the loop tolerance)
    and reproduces the cone projection of any other gradient on the same face.
    """
    d_sol, _ = cone_project(g, A_tight, lo_active, hi_active)
    A_face, free = cone_face(A_tight, lo_active, hi_active, d_sol, n, eps=eps)
    P = face_projector(A_face, free, n)
    return d_sol, P
