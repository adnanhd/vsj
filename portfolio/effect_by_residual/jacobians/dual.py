"""Dual LP EBR Jacobian on vertex potentials.

Primal LP:  min z^T s  s.t.  F s = b,  s >= 0
Dual LP:    max b^T y  s.t.  F^T y <= z

At optimality, complementary slackness gives:
    s_e > 0  =>  (F^T y)_e = z_e    (active/binding constraint)
    s_e = 0  =>  (F^T y)_e <= z_e   (slack constraint)

The active constraints form a submatrix F_active = F^T[active, :].
Applying EBR to F_active gives a (nV x nV) Jacobian on vertex potentials
instead of the primal's (nE x nE) Jacobian on edge selections.

One vertex must be anchored (y_anchor = 0) to break translational symmetry.
"""

from typing import List, Optional, Tuple

import numpy as np
from numpy.typing import NDArray


def effect_by_residual_dual(
    F: NDArray[np.float64],
    s_star: NDArray[np.float64],
    anchor: int,
    alpha: Optional[NDArray[np.float64]] = None,
) -> Tuple[NDArray[np.float64], List[int]]:
    """
    Dual LP EBR Jacobian on vertex potentials.

    Parameters
    ----------
    F : NDArray[np.float64], shape (nV, nE)
        Primal constraint matrix where F s = b.
    s_star : NDArray[np.float64], shape (nE,)
        Known primal solution with values in {0, 1}.
    anchor : int
        Vertex index to anchor (y_anchor = 0).
    alpha : NDArray[np.float64] of shape (nV-1,), optional
        Per-vertex diagonal for the reduced system.
        If None, defaults to ones (current EBR).

    Returns
    -------
    J_y : NDArray[np.float64], shape (nV, nV)
        Vertex-potential Jacobian. Anchor row/col is zero.
    active_edges : list of int
        Indices of active edges.
    """
    nV, nE = F.shape
    active_edges = list(np.where(s_star > 0.5)[0])
    F_active = F.T[active_edges, :]  # (n_active x nV)

    keep = [v for v in range(nV) if v != anchor]
    F_reduced = F_active[:, keep]  # (n_active x nV-1)

    nC = len(keep)
    alpha_vec: NDArray[np.float64]
    if alpha is None:
        alpha_vec = np.ones(nC)
    else:
        alpha_vec = np.asarray(alpha, dtype=float)

    # Solve F_reduced @ J_full = 0, diagonal = alpha
    J_full = np.zeros((nC, nC))
    for c in range(nC):
        a_c = alpha_vec[c]
        if abs(a_c) < 1e-10:
            continue
        others = [i for i in range(nC) if i != c]
        j_others, _, _, _ = np.linalg.lstsq(
            F_reduced[:, others], -a_c * F_reduced[:, c], rcond=None
        )
        J_full[c, c] = a_c
        for idx, cp in enumerate(others):
            J_full[cp, c] = j_others[idx]

    J_reduced = J_full

    # Expand to full nV x nV (anchor row/col stays zero)
    J_y = np.zeros((nV, nV))
    for i_new, i_old in enumerate(keep):
        for j_new, j_old in enumerate(keep):
            J_y[i_old, j_old] = J_reduced[i_new, j_new]

    return J_y, active_edges
