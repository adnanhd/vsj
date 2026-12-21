"""Exact least-squares EBR Jacobian."""

from typing import Optional

import numpy as np
from numpy.typing import NDArray


def effect_by_residual_linalg(
    F: NDArray[np.float64],
    alpha: Optional[NDArray[np.float64]] = None,
) -> NDArray[np.float64]:
    """
    Exact least-squares EBR Jacobian: F @ J = 0 with diagonal = alpha.

    For each column e, fixes J[e,e] = alpha[e] and solves
    F[:,others] @ j_others = -alpha[e] * F[:,e] via lstsq.

    Parameters
    ----------
    F : NDArray[np.float64], shape (nV, nE)
        Constraint (incidence) matrix where F s = b.
    alpha : NDArray[np.float64] of shape (nE,), optional
        Per-edge diagonal. If None, defaults to ones (current EBR).
        If alpha[e] ~ 0, column e is zeroed (must-use edge).

    Returns
    -------
    J : NDArray[np.float64], shape (nE, nE)
        Estimated Jacobian where J[:,e] = ds/dz_e.
    """
    nV, nE = F.shape

    alpha_vec: NDArray[np.float64]
    if alpha is None:
        alpha_vec = np.ones(nE)
    else:
        alpha_vec = np.asarray(alpha, dtype=float)

    J = np.zeros((nE, nE))
    for e in range(nE):
        a_e = alpha_vec[e]
        if abs(a_e) < 1e-10:
            continue
        others = [i for i in range(nE) if i != e]
        j_others, _, _, _ = np.linalg.lstsq(F[:, others], -a_e * F[:, e], rcond=None)
        J[e, e] = a_e
        for idx, ep in enumerate(others):
            J[ep, e] = j_others[idx]
    return J
