"""Additive backward smoothing kernels of the EbR layer."""

from typing import Optional, Tuple, cast

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import null_space


def _cycle_laplacian(A_eq: NDArray[np.float64]) -> NDArray[np.float64]:
    """Cycle-space Laplacian  Q = N L_cyc N^T  (n x n, PSD, range in ker(A_eq)).

    N is a basis of ker(A_eq); cycles i, j are adjacent in L_cyc iff their
    supports share a coordinate.  Q smooths the cycle space -- the orthogonal
    complement of the row-space edge Laplacian L_E = A_eq^T A_eq.
    """
    N = null_space(np.asarray(A_eq, dtype=float))
    n_e, b1 = N.shape
    if b1 == 0:
        return np.zeros((n_e, n_e))
    supports = [set(np.where(np.abs(N[:, i]) > 1e-8)[0]) for i in range(b1)]
    A_cyc = np.zeros((b1, b1))
    for i in range(b1):
        for j in range(i + 1, b1):
            if supports[i] & supports[j]:
                A_cyc[i, j] = A_cyc[j, i] = 1.0
    L_cyc = np.diag(A_cyc.sum(axis=1)) - A_cyc
    return cast(NDArray[np.float64], N @ L_cyc @ N.T)


def build_smoothing_kernels(
    A_eq: Optional[NDArray[np.float64]],
    row_weight: float,
    cycle_weight: float,
) -> Tuple[
    Optional[NDArray[np.float64]],
    Optional[NDArray[np.float64]],
    Optional[NDArray[np.float64]],
]:
    """Build (L_E, Q, R) for the given weights.

    ``L_E = A_eq^T A_eq`` (row space) and ``Q = N L_cyc N^T`` (cycle space)
    are the unscaled named kernels (kept as layer buffers), symmetric PSD on
    orthogonal subspaces; ``R = row_weight * L_E + cycle_weight * Q`` is the
    pre-combined kernel the backward applies as ``+ c @ R``
    (eq:ebr-backward) -- an additive term beside ``J = Pi P``, not a factor of
    it, and a different object from the projector ``Pi``. Entries are ``None``
    when the weight is zero or the program has no ``A_eq``.
    """
    A = None if A_eq is None else np.asarray(A_eq, dtype=float)
    L_E_np: Optional[NDArray[np.float64]] = None
    Q_np: Optional[NDArray[np.float64]] = None
    R_np: Optional[NDArray[np.float64]] = None
    if row_weight > 0 and A is not None:
        L_E_np = A.T @ A
        R_np = row_weight * L_E_np
    if cycle_weight > 0 and A is not None:
        Q_np = _cycle_laplacian(A)
        R_np = cycle_weight * Q_np if R_np is None else R_np + cycle_weight * Q_np
    return L_E_np, Q_np, R_np
