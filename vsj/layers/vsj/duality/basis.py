"""The basis at a solved vertex: the ``dL/dA`` operator and the KKT checks.

Both read the same slack-augmented equality system ``[A_eq 0; A_ub I]`` at the
solved point.  :func:`augmented_basis` returns the support, the basis matrix
``B`` and the augmented primal; :func:`basis_vjp` turns those into
``dL/dA = -lambda x_B^T`` on the basic columns and zero elsewhere, SUMMED over
the batch because one ``A`` is shared by every sample; :func:`check_optimality`
reads the multipliers off the same basis and raises unless the KKT and duality
identities hold there.

``dL/dA`` is deliberately not a Jacobian: it is never materialised as one, it
carries per-sample basis state, and it reduces over the batch, so it is its own
operator rather than a plan of the dense ``grad @ J`` form.
"""

from typing import List, Optional, Sequence, Tuple, cast

import numpy as np
from numpy.typing import NDArray


def augmented_basis(
    A_eq: Optional[NDArray[np.float64]],
    A_ub: Optional[NDArray[np.float64]],
    x: NDArray[np.float64],
    b_ub: Optional[NDArray[np.float64]],
    tol: float,
) -> Tuple[NDArray[np.bool_], NDArray[np.float64], NDArray[np.float64]]:
    """The basis of the slack-augmented equality system at a solved point.

    Parameters
    ----------
    A_eq : ndarray, optional
        The equality block, or None when the program carries none.
    A_ub : ndarray, optional
        The inequality block, whose slacks complete the augmented system.
    x : ndarray
        The solved primal point of one sample.
    b_ub : ndarray, optional
        That sample's inequality right-hand side, read for the slacks.
    tol : float
        Support threshold; a vertex whose support misses the row count is degenerate.

    Returns
    -------
    tuple
        ``(supp, B, x_aug)`` -- the boolean support over ``(x, slack)``, the
        basis columns of ``[A_eq 0; A_ub I]``, and the augmented primal.
    """
    m_eq = 0 if A_eq is None else A_eq.shape[0]
    m_ub = 0 if A_ub is None else A_ub.shape[0]
    blocks = []
    if A_eq is not None and m_eq:
        blocks.append(np.hstack([A_eq, np.zeros((m_eq, m_ub))]))
    if A_ub is not None and m_ub:
        blocks.append(np.hstack([A_ub, np.eye(m_ub)]))
    A_aug = np.vstack(blocks)
    slack: NDArray[np.float64] = (
        np.zeros(0)
        if A_ub is None or m_ub == 0
        else np.asarray(b_ub, dtype=float) - A_ub @ x
    )
    x_aug: NDArray[np.float64] = np.concatenate([x, slack])
    supp = x_aug > tol
    m = m_eq + m_ub
    if int(supp.sum()) != m:
        raise ValueError(
            f"degenerate vertex: |supp(x, slack)| = {int(supp.sum())}, "
            + f"m_eq + m_ub = {m} (the basis is read off the support)"
        )
    return supp, A_aug[:, supp], x_aug


def basis_vjp(
    A_eq: Optional[NDArray[np.float64]],
    A_ub: Optional[NDArray[np.float64]],
    s_2d: NDArray[np.float64],
    b_ub_rows: Sequence[Optional[NDArray[np.float64]]],
    g_2d: NDArray[np.float64],
    tol: float,
) -> NDArray[np.float64]:
    """``dL/dA = -lambda x_B^T`` over the batch, on the augmented column space.

    Parameters
    ----------
    A_eq : ndarray, optional
        The equality block the samples were solved against.
    A_ub : ndarray, optional
        The inequality block the samples were solved against.
    s_2d : ndarray
        The batch of solved primal points, shape ``(B, n)``.
    b_ub_rows : sequence
        One inequality right-hand side per sample.
    g_2d : ndarray
        The batch of upstream covectors, shape ``(B, n)``.
    tol : float
        Support threshold handed to :func:`augmented_basis`.

    Returns
    -------
    ndarray
        The accumulated ``(m_eq + m_ub, n + m_ub)`` gradient; the caller slices
        its ``A_eq`` and ``A_ub`` row bands out of the first ``n`` columns.
    """
    m_eq = 0 if A_eq is None else A_eq.shape[0]
    m_ub = 0 if A_ub is None else A_ub.shape[0]
    n = s_2d.shape[1]
    GA = np.zeros((m_eq + m_ub, n + m_ub))
    for i in range(s_2d.shape[0]):
        supp, B_i, x_aug = augmented_basis(A_eq, A_ub, s_2d[i], b_ub_rows[i], tol)
        g_aug = np.concatenate([g_2d[i], np.zeros(m_ub)])
        lam = np.linalg.solve(B_i.T, g_aug[supp])
        GA[:, supp] -= np.outer(lam, x_aug[supp])
    return GA


def check_optimality(
    A_eq: Optional[NDArray[np.float64]],
    A_ub: Optional[NDArray[np.float64]],
    b_eq: Optional[NDArray[np.float64]],
    b_ub: Optional[NDArray[np.float64]],
    c: NDArray[np.float64],
    x: NDArray[np.float64],
    goal: str,
    tol: float,
) -> None:
    """Raise unless one sample's solved point satisfies the KKT and duality identities.

    Parameters
    ----------
    A_eq : ndarray, optional
        The equality block the sample was solved against.
    A_ub : ndarray, optional
        The inequality block the sample was solved against.
    b_eq : ndarray, optional
        That sample's equality right-hand side.
    b_ub : ndarray, optional
        That sample's inequality right-hand side.
    c : ndarray
        That sample's cost vector.
    x : ndarray
        That sample's solved primal point.
    goal : str
        ``'minimize'`` or ``'maximize'``, which fixes the sign of the reduced costs.
    tol : float
        Tolerance every identity is measured against; the message reports the measurement.
    """
    m_eq = 0 if A_eq is None else A_eq.shape[0]
    m_ub = 0 if A_ub is None else A_ub.shape[0]
    n = x.shape[0]
    supp, B, x_aug = augmented_basis(A_eq, A_ub, x, b_ub, tol)
    y_all = np.linalg.solve(B.T, np.concatenate([c, np.zeros(m_ub)])[supp])
    y, w = y_all[:m_eq], y_all[m_eq:]
    reduced = c - (
        (A_eq.T @ y if A_eq is not None and m_eq else 0.0)
        + (A_ub.T @ w if A_ub is not None and m_ub else 0.0)
    )
    signed = reduced if goal == "maximize" else -reduced
    value = float(c @ x)
    dual_value = (float(b_eq @ y) if m_eq else 0.0) + (float(b_ub @ w) if m_ub else 0.0)
    checks: List[Tuple[str, float]] = []
    if m_eq:
        # cast: m_eq > 0 only when the equality block and its rhs were given
        A_eq_nn = cast("NDArray[np.float64]", A_eq)
        b_eq_nn = cast("NDArray[np.float64]", b_eq)
        checks.append(
            (
                "primal feasibility |A_eq x - b_eq|",
                float(np.abs(A_eq_nn @ x - b_eq_nn).max()),
            )
        )
    checks += [
        (
            f"dual feasibility max({'' if goal == 'maximize' else '-'}reduced)",
            float(max(signed.max(), 0.0)),
        ),
        (
            "strong duality |c x - b y| / (1+|c x|)",
            abs(value - dual_value) / (1.0 + abs(value)),
        ),
        ("complementary slackness max|x . reduced|", float(np.abs(x * reduced).max())),
    ]
    # Strict complementarity reads the other way round: a tight row whose
    # multiplier has collapsed to zero is the failure, so it is filtered
    # against the tolerance from below.
    too_small: List[Tuple[str, float]] = []
    tight = x_aug[n:] <= tol
    if m_ub and tight.any():
        too_small.append(
            ("strict complementarity min|w_tight|", float(np.abs(w[tight]).min()))
        )
    bad = [(name, val) for name, val in checks if val > tol]
    bad += [(name, val) for name, val in too_small if val < tol]
    if bad:
        lines = ", ".join(f"{name} = {val:.3e}" for name, val in bad)
        raise ValueError(f"duality check failed (tol {tol:.1e}): {lines}")


__all__ = ["augmented_basis", "basis_vjp", "check_optimality"]
