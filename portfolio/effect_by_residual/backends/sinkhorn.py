"""Sinkhorn matrix-scaling backend for entropic transport programs.

Solves the entropy-regularised linear program

    min_x  c^T x + mu * sum_k x_k (log x_k - 1)
    s.t.   A_eq x = b_eq,   x >= 0

by the Sinkhorn algorithm, when (and only when) ``A_eq`` is the marginal
incidence of a transport polytope: every variable appears in exactly two
equality rows with coefficient 1 -- one row-marginal and one
column-marginal. The optimum then has the scaling form
``x_ij = exp((f_i + g_j - C_ij) / mu)`` and the alternating marginal
updates converge geometrically; no generic NLP solve is needed.

The iteration runs in the log domain (dual potentials ``f``, ``g`` with
``logsumexp`` updates), so small ``mu`` does not underflow ``exp(-C/mu)``.

The structure check is purely combinatorial and permutation-invariant:
rows are 2-coloured so that each variable's two rows land on opposite
sides (the row-conflict graph must be bipartite), and the recovered
``(i, j)`` grid must be the complete ``m x n`` product. Callers get a
loud ``ValueError`` for anything that is not a transport polytope.
"""

from typing import Any, Dict, Literal, Tuple

import numpy as np
import torch
from numpy.typing import NDArray
from scipy.special import logsumexp

# Mirrors programs.base.Goal without importing it (backends must not
# depend on programs; see backends/scipy.py which does the same).
Goal = Literal["minimize", "maximize"]

__all__ = ["TransportIncidence", "solve_entropic_transport", "transport_structure"]


class TransportIncidence:
    """Matrix-free 0/1 marginal incidence of an ``m x n`` transport polytope.

    The equality-constraint matrix ``F`` of a transport program has one
    coefficient-1 entry per marginal for each variable: variable ``k`` sits
    in row-marginal ``row_of_var[k]`` (index ``0 .. m-1``) and column-marginal
    ``col_of_var[k]`` (index ``m .. m+n-1``). Storing the dense ``(m+n, m*n)``
    matrix is O(m^2 n^2); this object stores only the two index vectors
    (O(m n)) and exposes the two matvecs and the small Gram the omega VJP
    needs -- never materialising ``F``.

    Structural capability object: a :class:`~effect_by_residual.programs.base.Program`
    that carries one on its ``equality_structure`` slot lets the EbR omega
    VJP take the O(m n) structured backward. The routing is keyed to the
    presence of this capability, never to a program or corner name.
    """

    def __init__(
        self,
        row_of_var: NDArray[np.integer[Any]],
        col_of_var: NDArray[np.integer[Any]],
        m: int,
        n: int,
    ) -> None:
        self.row_of_var: NDArray[np.intp] = np.asarray(row_of_var, dtype=np.intp)
        self.col_of_var: NDArray[np.intp] = np.asarray(col_of_var, dtype=np.intp)
        self.m: int = int(m)
        self.n: int = int(n)
        #: number of equality (marginal) rows, ``m + n``.
        self.n_rows: int = int(m) + int(n)
        #: number of transport variables, ``m * n``.
        self.n_vars: int = int(m) * int(n)
        #: the two index vectors lifted per device, for the torch operator.
        self._marginal_index: Dict[torch.device, Tuple[torch.Tensor, torch.Tensor]] = {}

    @classmethod
    def canonical(cls, m: int, n: int) -> "TransportIncidence":
        """Row-major transport grid: variable ``k = i * n + j`` sits in
        row-marginal ``i`` and column-marginal ``j``. Allocates only the two
        O(m n) index vectors -- no dense incidence."""
        idx = np.arange(m * n, dtype=np.intp)
        return cls(idx // n, idx % n, m, n)

    def apply(self, v: NDArray[np.float64]) -> NDArray[np.float64]:
        """``F @ v``: the ``(m+n,)`` stack of row-marginal and column-marginal
        sums of the ``(m*n,)`` vector ``v`` over the transport grid. O(m n)."""
        row = np.bincount(self.row_of_var, weights=v, minlength=self.m)
        col = np.bincount(self.col_of_var, weights=v, minlength=self.n)
        return np.concatenate([row, col])

    def apply_transpose(self, u: NDArray[np.float64]) -> NDArray[np.float64]:
        """``F^T @ u``: the ``(m*n,)`` broadcast where variable ``k`` gets
        ``u[row_of_var[k]] + u[m + col_of_var[k]]``. O(m n)."""
        out: NDArray[np.float64] = (
            u[: self.m][self.row_of_var] + u[self.m :][self.col_of_var]
        )
        return out

    def dense(self) -> NDArray[np.float64]:
        """The ``(m+n, m*n)`` incidence written out, O(m^2 n^2).

        The matvecs above are what the backward takes, and they are why this
        object exists. This is for the callers whose answer is dense anyway:
        the layer's ``jacobian`` (an ``(n, n)`` matrix) and ``active_rows``
        (the kept rows themselves), and the sample whose certificate keeps a
        row beside the marginals, which the one Schur solve then reads as a
        single stacked block."""
        F = np.zeros((self.n_rows, self.n_vars), dtype=np.float64)
        var = np.arange(self.n_vars)
        F[self.row_of_var, var] = 1.0
        F[self.m + self.col_of_var, var] = 1.0
        return F

    def gram(self, minv_diag: NDArray[np.float64]) -> NDArray[np.float64]:
        """The ``(m+n, m+n)`` Gram ``F diag(minv_diag) F^T`` built from the
        structure, with no dense ``F``.

        Reshaping ``minv_diag`` onto the ``(m, n)`` grid ``D``, the Gram is
        ``[[diag(rowsum(D)), D], [D^T, diag(colsum(D))]]`` -- every variable
        touches exactly one row- and one column-marginal, so two marginals on
        the same side never share a variable (off-diagonal blocks are zero)
        and the cross block is ``D`` itself. O(m n) to build, O((m+n)^2)
        storage."""
        m, n = self.m, self.n
        grid = np.zeros((m, n), dtype=np.float64)
        grid[self.row_of_var, self.col_of_var] = minv_diag
        row_sum = grid.sum(axis=1)
        col_sum = grid.sum(axis=0)
        k = m + n
        G = np.zeros((k, k), dtype=np.float64)
        di = np.arange(m)
        dj = np.arange(n)
        G[di, di] = row_sum
        G[m + dj, m + dj] = col_sum
        G[:m, m:] = grid
        G[m:, :m] = grid.T
        return G

    def marginal_index(self, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        """The two marginal rows every variable sits in, as index tensors on
        ``device``, memoized per device.

        ``F`` is these two vectors and nothing else on the structured path:
        ``F v`` is a scatter-add onto them and ``F^T u`` a gather from them. The
        memo is per device for the same reason a program lifts its own matrices
        per device -- rebuilt every backward, two index vectors are two host to
        device copies on a path whose whole point is that it makes none.
        """
        cached = self._marginal_index.get(device)
        if cached is None:
            row = torch.as_tensor(self.row_of_var, dtype=torch.long, device=device)
            col = torch.as_tensor(self.col_of_var, dtype=torch.long, device=device)
            cached = (row, self.m + col)
            self._marginal_index[device] = cached
        return cached

    def gram_batch(self, minv_diag: torch.Tensor) -> torch.Tensor:
        """:meth:`gram` over a batch of diagonals, on their own device.

        The same reading of the structure, batched: scatter the diagonals onto
        the ``(..., m, n)`` grid, and the Gram is the row sums and column sums
        on its diagonal with the grid itself as the cross block.
        """
        marginal, side = self.marginal_index(minv_diag.device)
        cell = marginal * self.n + (side - self.m)
        grid = minv_diag.new_zeros(minv_diag.shape[:-1] + (self.n_vars,))
        grid = grid.index_copy(-1, cell, minv_diag)
        grid = grid.reshape(minv_diag.shape[:-1] + (self.m, self.n))
        G = minv_diag.new_zeros(minv_diag.shape[:-1] + (self.n_rows, self.n_rows))
        G[..., : self.m, self.m :] = grid
        G[..., self.m :, : self.m] = grid.mT
        G.diagonal(dim1=-2, dim2=-1)[...] = torch.cat(
            [grid.sum(-1), grid.sum(-2)], dim=-1
        )
        return G


def transport_structure(
    A_eq: NDArray[np.float64], b_eq: NDArray[np.float64]
) -> Tuple[
    NDArray[np.int64], NDArray[np.int64], NDArray[np.float64], NDArray[np.float64]
]:
    """Recover the ``(m, n)`` transport grid behind a marginal incidence.

    Returns ``(row_of_var, col_of_var, a, b)``: for variable ``k`` its
    row index ``row_of_var[k]`` in the ``m``-side, its column index
    ``col_of_var[k]`` in the ``n``-side, and the two marginal vectors.
    Raises ``ValueError`` when ``A_eq`` is not a transport incidence.
    """
    A = np.asarray(A_eq, dtype=np.float64)
    b = np.asarray(b_eq, dtype=np.float64).ravel()
    if A.ndim != 2 or A.shape[0] != b.shape[0]:
        raise ValueError(f"A_eq/b_eq shape mismatch: {A.shape} vs {b.shape}")
    R, N = A.shape
    is_one = A == 1.0
    if not np.array_equal(A != 0.0, is_one):
        raise ValueError("sinkhorn backend requires a 0/1 marginal incidence A_eq")
    if not np.all(is_one.sum(axis=0) == 2):
        raise ValueError(
            "sinkhorn backend requires every variable in exactly two "
            + "equality rows (one row-marginal, one column-marginal)"
        )
    # 2-colour the rows: each variable's two rows must land on opposite
    # sides. BFS over the row-conflict graph; non-bipartite -> not a
    # transport polytope.
    rows_of_var = np.argsort(is_one, axis=0, kind="stable")[-2:, :]
    colour = np.full(R, -1, dtype=np.int64)
    for start in range(R):
        if colour[start] != -1:
            continue
        colour[start] = 0
        queue = [start]
        while queue:
            r = queue.pop()
            # neighbours: the partner row of every variable in row r
            for k in np.flatnonzero(is_one[r]):
                r0, r1 = rows_of_var[:, k]
                partner = int(r1 if r0 == r else r0)
                if colour[partner] == -1:
                    colour[partner] = 1 - colour[r]
                    queue.append(partner)
                elif colour[partner] == colour[r]:
                    raise ValueError(
                        "A_eq row-conflict graph is not bipartite; not a "
                        + "transport polytope"
                    )
    side0 = np.flatnonzero(colour == 0)
    side1 = np.flatnonzero(colour == 1)
    m, n = side0.shape[0], side1.shape[0]
    if m * n != N:
        raise ValueError(
            f"marginal sides ({m} x {n}) do not span the {N} variables; "
            + "not a complete transport grid"
        )
    pos0 = np.full(R, -1, dtype=np.int64)
    pos1 = np.full(R, -1, dtype=np.int64)
    pos0[side0] = np.arange(m)
    pos1[side1] = np.arange(n)
    r0, r1 = rows_of_var[0], rows_of_var[1]
    on0 = colour[r0] == 0
    row_of_var = np.where(on0, pos0[r0], pos0[r1])
    col_of_var = np.where(on0, pos1[r1], pos1[r0])
    if np.unique(row_of_var * n + col_of_var).shape[0] != N:
        raise ValueError("duplicate (row, column) marginal pair; not a transport grid")
    a, bb = b[side0], b[side1]
    if np.any(a < 0.0) or np.any(bb < 0.0):
        raise ValueError("transport marginals must be nonnegative")
    if abs(a.sum() - bb.sum()) > 1e-9 * max(1.0, abs(a.sum())):
        raise ValueError(f"infeasible marginals: sum(a)={a.sum()} != sum(b)={bb.sum()}")
    return row_of_var, col_of_var, a, bb


def solve_entropic_transport(
    c: NDArray[np.float64],
    *,
    row_of_var: NDArray[np.integer[Any]],
    col_of_var: NDArray[np.integer[Any]],
    a: NDArray[np.float64],
    b: NDArray[np.float64],
    mu: float,
    goal: Goal = "minimize",
    n_iter: int = 10_000,
    tol: float = 1e-10,
) -> NDArray[np.float64]:
    """Log-domain Sinkhorn solve of the entropic transport program.

    ``x_ij = exp((f_i + g_j - C_ij) / mu)`` with alternating exact
    marginal updates on the dual potentials ``f`` and ``g``; stops when
    the row-marginal violation drops below ``tol`` (the column marginal
    is exact by construction after every ``g`` update).
    """
    c = np.asarray(c, dtype=np.float64)
    sign = -1.0 if goal == "maximize" else 1.0
    m, n = a.shape[0], b.shape[0]
    C = np.empty((m, n), dtype=np.float64)
    C[row_of_var, col_of_var] = sign * c
    log_a = np.log(np.maximum(a, 1e-300))
    log_b = np.log(np.maximum(b, 1e-300))
    f = np.zeros(m)
    g = np.zeros(n)
    for _ in range(n_iter):
        f = mu * (log_a - logsumexp((g[None, :] - C) / mu, axis=1))
        g = mu * (log_b - logsumexp((f[:, None] - C) / mu, axis=0))
        row_sum = np.exp(logsumexp((f[:, None] + g[None, :] - C) / mu, axis=1))
        if np.max(np.abs(row_sum - a)) <= tol:
            break
    X = np.exp((f[:, None] + g[None, :] - C) / mu)
    plan: NDArray[np.float64] = X[row_of_var, col_of_var]
    return plan
