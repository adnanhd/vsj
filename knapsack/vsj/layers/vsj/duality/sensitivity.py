"""RHS-sensitivity mode of the VSJ layer (bypasses the cone and fixed-J paths).

The per-sample Jacobian is the SELF-DUAL certificate lift: the layer's
canonical rows (equalities pinned, then inequality and bound rows by
descending self-dual weight ``w~ = (y + mu)/(y + slack + mu)``) lift the RHS
selectors through the kept Gram-Schmidt system.  ``w~`` is one minus the
OTHER side's plain omega, so the lift applied to a program and to its dual
is exactly Maxwell-reciprocal, ``J_b[P] = (J_rhs[D])^T``, and at any vertex
it equals the exact tight-system sensitivity (active bounds included) for
every ``mu`` (subsume/sympy/selfdual_rhs.py)."""

from typing import List, Optional, Tuple

import numpy as np
import torch
from numpy.typing import NDArray

from ..params.metric import Metric, NamedMetric, resolved_metric

RhsMap = Tuple[Optional[NDArray[np.float64]], Optional[NDArray[np.float64]]]


def validate_rhs_map(
    A_eq: Optional[NDArray[np.float64]],
    A_ub: Optional[NDArray[np.float64]],
    rhs_map: Optional[RhsMap],
) -> Optional[RhsMap]:
    """Normalize and validate the (M_eq, M_ub) cost-to-RHS maps against the
    program's constraints.  Returns the asarray'd pair or ``None``."""
    if rhs_map is None:
        return None
    M_eq_raw, M_ub_raw = rhs_map
    M_eq = None if M_eq_raw is None else np.asarray(M_eq_raw, dtype=float)
    M_ub = None if M_ub_raw is None else np.asarray(M_ub_raw, dtype=float)
    if A_eq is None and A_ub is None:
        raise ValueError("rhs_map requires the program to carry A_eq and/or A_ub.")
    if (A_eq is None) != (M_eq is None):
        raise ValueError("rhs_map[0] must be given iff the program has A_eq.")
    if (A_ub is None) != (M_ub is None):
        raise ValueError("rhs_map[1] must be given iff the program has A_ub.")
    if M_eq is not None and M_eq.shape[0] != np.asarray(A_eq).shape[0]:
        raise ValueError("rhs_map[0] rows must match A_eq rows.")
    if M_ub is not None and M_ub.shape[0] != np.asarray(A_ub).shape[0]:
        raise ValueError("rhs_map[1] rows must match A_ub rows.")
    return (M_eq, M_ub)


#: Gram-Schmidt residual-norm drop tolerance, relative to max(1, ||row||). The
#: certificate lift keeps its own orthogonalization, so this threshold is local
#: to it; the Eq.14 projector has no ordered drop rule (rank deficiency goes
#: through the Schur pseudo-inverse).
GS_DEP_TOL = 1e-8


def _selfdual_weights(
    slack: NDArray[np.float64], mu: float, tol: float
) -> NDArray[np.float64]:
    """Self-dual row weights ``w~ = (y + slack_dual + mu)/(y + slack + mu)``
    evaluated through complementarity: at an exact solve ``y * slack = 0``,
    so a tight row (``slack <= tol``) carries ``w~ = 1`` for any ``y`` and a
    slack row (``y = 0``) carries ``w~ = mu/(slack + mu)``.  The certificate
    dual never needs to be solved for (subsume/sympy/selfdual_rhs.py, part 1)."""
    sl = np.maximum(np.asarray(slack, dtype=float), 0.0)
    if mu > 0.0:
        soft = mu / (sl + mu)
    else:
        soft = np.zeros_like(sl)
    return np.asarray(np.where(sl <= tol, 1.0, soft))


def certificate_lift(
    F_rows: NDArray[np.float64],
    S_rows: NDArray[np.float64],
    weights: NDArray[np.float64],
    H: Optional[NDArray[np.float64]] = None,
) -> NDArray[np.float64]:
    """Weighted certificate lift ``J = H^-1 F_K^T L^-T diag(w~) L^-1 S_K``.

    The in-order Gram-Schmidt pass over the rows (in the ``H^-1`` inner
    product; residual drop rule ``||r|| <= GS_DEP_TOL * max(1, ||row||)``)
    already factors the kept rows as ``F_K = L Q``: its projection
    coefficients are the strict lower triangle of ``L`` and its residual
    norms the diagonal, ``Q`` orthonormal.  So ``L L^T = F_K H^-1 F_K^T`` is
    the Gram matrix's Cholesky factor without the Gram matrix ever being
    formed, and ``L^-1 F_K = Q`` collapses the lift to ``Q^T diag(w~) L^-1
    S_K``.  Forming the Gram matrix instead would square the row
    conditioning, which is what decides accuracy for a nearly dependent kept
    row.  Row order is load-bearing here, unlike in the Eq.14 projector --
    equality rows first at weight 1, then soft rows by descending weight --
    because the pass is sequential, so which member of a dependent group
    survives depends on its position.  With all kept weights equal to 1 this
    is the minimum-norm solve of ``F_K J = S_K``; per-row weights damp each
    kept direction's contribution independently
    (subsume/sympy/selfdual_rhs.py, parts 2-4)."""
    F = np.asarray(F_rows, dtype=float)
    S = np.asarray(S_rows, dtype=float)
    w = np.asarray(weights, dtype=float)
    n = F.shape[1]
    if H is None:
        T = None
        F_t = F
    else:
        evals, evecs = np.linalg.eigh(np.asarray(H, dtype=float))
        top = float(evals.max())
        # H is contractually SPD: a singular or indefinite metric has no
        # whitening transform, and floor-then-invert would fabricate one with
        # entries ~1e150 and return the resulting J as if it were valid.
        if top <= 0.0 or float(evals.min()) < -1e-10 * top:
            raise ValueError(
                "certificate lift requires an SPD metric H; its eigenvalues "
                + f"span [{float(evals.min()):.3e}, {top:.3e}]"
            )
        T = (evecs * (1.0 / np.sqrt(np.maximum(evals, top * 1e-12)))) @ evecs.T
        F_t = F @ T
    kept: List[int] = []
    basis: List[NDArray[np.float64]] = []
    tri: List[NDArray[np.float64]] = []
    for k in range(F_t.shape[0]):
        r = F_t[k].copy()
        coeff = np.zeros(len(basis))
        for j, q in enumerate(basis):
            coeff[j] = q @ F_t[k]
            r -= coeff[j] * q
        nrm = float(np.linalg.norm(r))
        if nrm <= GS_DEP_TOL * max(1.0, float(np.linalg.norm(F_t[k]))):
            continue
        basis.append(r / nrm)
        tri.append(np.concatenate([coeff, [nrm]]))
        kept.append(k)
        if len(kept) == n:
            break
    if not kept:
        return np.zeros((n, S.shape[1]))
    Q = np.asarray(basis)
    L = np.zeros((len(kept), len(kept)))
    for i, row in enumerate(tri):
        L[i, : i + 1] = row
    X = np.linalg.solve(L, S[kept])
    J_t: NDArray[np.float64] = Q.T @ (w[kept][:, None] * X)
    return J_t if T is None else np.asarray(T @ J_t)


def rhs_sensitivity(
    *,
    A_eq: Optional[NDArray[np.float64]],
    A_ub: Optional[NDArray[np.float64]],
    rhs_map: RhsMap,
    metric: Metric,
    tol: float,
    partition: float,
    s_star: NDArray[np.float64],
    z: NDArray[np.float64],
    bounds: Optional[NDArray[np.float64]] = None,
    mu: float = 0.0,
) -> torch.Tensor:
    """Per-sample RHS-sensitivity Jacobian: the self-dual certificate lift.

    Stacks the layer's canonical rows -- ``A_eq`` first (weight 1), then the
    ``A_ub`` rows and the finite bound rows by descending self-dual weight
    ``w~ = (y + mu)/(y + slack + mu)`` -- and lifts the RHS selectors through
    the kept system (:func:`certificate_lift`).  Tight rows carry ``w~ = 1``
    exactly, so at any vertex the lift equals the exact tight-system
    sensitivity INCLUDING the active bounds, for every ``mu``; slack rows
    are Gram-Schmidt-dependent there and drop.  The construction is
    Maxwell-reciprocal between a program and its dual
    (subsume/sympy/selfdual_rhs.py).  Bound rows map to zero RHS selectors
    (their right-hand sides are not part of ``(b_eq, b_ub)``).

    ``bounds`` is the program's ``(n, 2)`` lo/hi array (``None`` = no bound
    rows -- the pre-self-dual behavior).  Tightness/slack is evaluated at
    ``s_star`` against the cost-parametrized RHS ``b = M @ z``.

    The sensitivity carries its own orientation -- ``ds*/dz`` is the same
    for a minimizing and a maximizing program over the same tight system --
    so the goal sign is never applied here (only the partition divide)."""
    M_eq, M_ub = rhs_map
    s = np.asarray(s_star, dtype=float)
    z_np = np.asarray(z, dtype=float)
    n = s.shape[0]
    m_out = np.asarray(M_eq).shape[1] if M_eq is not None else np.asarray(M_ub).shape[1]
    eq_F: List[NDArray[np.float64]] = []
    eq_S: List[NDArray[np.float64]] = []
    if A_eq is not None:
        eq_F.append(np.asarray(A_eq, dtype=float))
        eq_S.append(np.asarray(M_eq, dtype=float))
    soft_F: List[NDArray[np.float64]] = []
    soft_S: List[NDArray[np.float64]] = []
    soft_w: List[NDArray[np.float64]] = []
    if A_ub is not None:
        A = np.asarray(A_ub, dtype=float)
        Mu = np.asarray(M_ub, dtype=float)
        slack_ub = Mu @ z_np - A @ s
        soft_F.append(A)
        soft_S.append(Mu)
        soft_w.append(_selfdual_weights(slack_ub, mu, tol))
    if bounds is not None:
        bnd = np.asarray(bounds, dtype=float)
        lo, hi = bnd[:, 0], bnd[:, 1]
        lo_fin = np.isfinite(lo)
        if lo_fin.any():
            idx = np.where(lo_fin)[0]
            rows = np.zeros((idx.size, n))
            rows[np.arange(idx.size), idx] = -1.0
            soft_F.append(rows)
            soft_S.append(np.zeros((idx.size, m_out)))
            soft_w.append(_selfdual_weights(s[idx] - lo[idx], mu, tol))
        hi_fin = np.isfinite(hi)
        if hi_fin.any():
            idx = np.where(hi_fin)[0]
            rows = np.zeros((idx.size, n))
            rows[np.arange(idx.size), idx] = 1.0
            soft_F.append(rows)
            soft_S.append(np.zeros((idx.size, m_out)))
            soft_w.append(_selfdual_weights(hi[idx] - s[idx], mu, tol))
    if soft_F:
        F_soft = np.vstack(soft_F)
        S_soft = np.vstack(soft_S)
        w_soft = np.concatenate(soft_w)
        order = np.argsort(-w_soft, kind="stable")
        F_soft, S_soft, w_soft = F_soft[order], S_soft[order], w_soft[order]
    else:
        F_soft = np.zeros((0, n))
        S_soft = np.zeros((0, m_out))
        w_soft = np.zeros(0)
    n_eq = sum(b.shape[0] for b in eq_F)
    F_all = np.vstack(eq_F + [F_soft]) if eq_F else F_soft
    S_all = np.vstack(eq_S + [S_soft]) if eq_S else S_soft
    w_all = np.concatenate([np.ones(n_eq), w_soft])
    is_euclidean = isinstance(metric, NamedMetric) and metric.name == "euclidean"
    H = None if is_euclidean else resolved_metric(metric, s, z_np, n).cpu().numpy()
    J = certificate_lift(F_all, S_all, w_all, H=H)
    return torch.as_tensor(J / partition, dtype=torch.float64)
