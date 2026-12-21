"""Null-space projection Jacobian, alpha strategies, and cycle basis.

The orthogonal projector P = N @ N^T onto null(F) is the unique
Jacobian that satisfies F @ J = 0, is symmetric, and naturally
zeros out must-use edges.

The diagonal diag(P) gives the natural per-edge alpha: setting
alpha = diag(P) in the per-column lstsq recovers J = P exactly.

The fundamental cycle basis provides a sparse N for graph problems,
controlled by the rank parameter rho.

Numerical core operates on torch.Tensor (float64). The cycle-basis
graph code stays numpy (combinatorial, not numerical) and converts
at the return boundary.
"""

from collections import defaultdict, deque
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
from numpy.typing import NDArray

ArrayLike = Union[NDArray[np.float64], torch.Tensor]


def _to_tensor(x: ArrayLike, dtype: torch.dtype = torch.float64) -> torch.Tensor:
    """Promote numpy or torch input to a torch tensor of ``dtype``."""
    if isinstance(x, torch.Tensor):
        return x.to(dtype=dtype) if x.dtype != dtype else x
    return torch.as_tensor(np.asarray(x), dtype=dtype)


def _dense_null_basis(F: ArrayLike) -> torch.Tensor:
    """Always-dense torch SVD null-space basis (no cycle-basis heuristic).

    Used by ``null_space_projection`` and ``null_space_projector_diagonal``
    which want the canonical orthonormal Z so the projector ``Z Z^T`` is
    well defined even when F has columns with only one nonzero (e.g.
    ``argmax_F(K) = ones(1, K)``).
    """
    F_t = _to_tensor(F)
    if F_t.numel() == 0 or F_t.shape[0] == 0:
        n = F_t.shape[1] if F_t.ndim == 2 else 0
        return torch.eye(n, dtype=torch.float64)
    _, s, Vt = torch.linalg.svd(F_t)
    if s.numel() > 0:
        tol = max(F_t.shape) * torch.finfo(torch.float64).eps * float(s.max().item())
    else:
        tol = 0.0
    nullmask = torch.cat(
        [
            s <= tol,
            torch.ones(Vt.shape[0] - s.numel(), dtype=torch.bool),
        ]
    )
    Z: torch.Tensor = Vt[nullmask].T.contiguous()
    return Z


def null_space_projection(F: ArrayLike) -> torch.Tensor:
    """Compute J = N @ N^T where N spans null(F).

    Parameters
    ----------
    F : array-like, shape (nV, nE)
        Constraint matrix (numpy or torch).

    Returns
    -------
    J : torch.Tensor, shape (nE, nE), dtype float64
        Orthogonal projector onto null(F).
        Satisfies F @ J = 0, J = J^T, J @ J = J.
        Must-use edges (not in any cycle) have zero row and column.
    """
    N = _dense_null_basis(F)
    J: torch.Tensor = N @ N.T
    return J


def null_space_projector_diagonal(F: ArrayLike) -> torch.Tensor:
    """Return diag(N @ N^T), the natural per-edge alpha.

    Parameters
    ----------
    F : array-like, shape (nV, nE)
        Constraint matrix (numpy or torch).

    Returns
    -------
    alpha : torch.Tensor, shape (nE,), dtype float64
        Per-edge diagonal of the null-space projector.
        Zero for must-use edges, positive for edges in at least one
        fundamental cycle.
    """
    N = _dense_null_basis(F)
    alpha: torch.Tensor = (N**2).sum(dim=1)
    return alpha


def spectral_normalize(J: ArrayLike) -> torch.Tensor:
    """Normalize J by its spectral radius.

    Parameters
    ----------
    J : array-like, shape (nE, nE)
        Jacobian matrix (numpy or torch).

    Returns
    -------
    J_norm : torch.Tensor, shape (nE, nE), dtype float64
        J / rho(J) where rho is the spectral radius (max |eigenvalue|).
        Returns zero matrix if rho < 1e-10.
    """
    J_t = _to_tensor(J)
    rho = torch.linalg.eigvals(J_t).abs().max()
    if rho.item() < 1e-10:
        return torch.zeros_like(J_t)
    J_norm: torch.Tensor = J_t / rho
    return J_norm


# ═══════════════════════════════════════════════════════════════════════
# Fundamental cycle basis for sparse EBR
# ═══════════════════════════════════════════════════════════════════════


def _find_spanning_tree(
    F: NDArray[np.float64],
) -> Tuple[List[int], List[int]]:
    """Find a spanning tree via greedy union-find.

    Returns (tree_edges, non_tree_edges) as lists of edge indices.
    """
    nV, nE = F.shape
    parent = list(range(nV))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> bool:
        a, b = find(a), find(b)
        if a == b:
            return False
        parent[a] = b
        return True

    tree_edges: List[int] = []
    non_tree_edges: List[int] = []
    for e in range(nE):
        col = F[:, e]
        verts = np.where(col != 0)[0]
        if len(verts) == 2:
            if union(verts[0], verts[1]):
                tree_edges.append(e)
            else:
                non_tree_edges.append(e)
        else:
            non_tree_edges.append(e)

    return tree_edges, non_tree_edges


def _fundamental_cycle(
    F: NDArray[np.float64],
    tree_edges: List[int],
    non_tree_edge: int,
) -> NDArray[np.float64]:
    """Find the fundamental cycle created by adding non_tree_edge to the tree.

    Returns a vector c of shape (nE,) with F @ c = 0.
    """
    nV, nE = F.shape

    adj: Dict[Any, List[Any]] = defaultdict(list)
    for e in tree_edges:
        col = F[:, e]
        verts = np.where(col != 0)[0]
        if len(verts) == 2:
            u, v = verts
            adj[u].append((v, e))
            adj[v].append((u, e))

    col_nt = F[:, non_tree_edge]
    endpoints = np.where(col_nt != 0)[0]
    if len(endpoints) != 2:
        return np.zeros(nE)
    src, tgt = endpoints

    visited = {src: None}
    edge_used: Dict[Any, Any] = {src: None}
    queue = deque([src])
    while queue:
        node = queue.popleft()
        if node == tgt:
            break
        for neighbor, edge_idx in adj[node]:
            if neighbor not in visited:
                visited[neighbor] = node
                edge_used[neighbor] = edge_idx
                queue.append(neighbor)

    if tgt not in visited:
        return np.zeros(nE)

    cycle = np.zeros(nE)
    cycle[non_tree_edge] = 1.0

    node = tgt
    while node != src:
        prev = visited[node]
        e = edge_used[node]
        cycle[e] = -F[prev, e]
        node = prev

    if np.max(np.abs(F @ cycle)) > 1e-10:
        # Fix signs via lstsq fallback
        path_edges = np.where(cycle != 0)[0]
        tree_in_cycle = [e for e in path_edges if e != non_tree_edge]
        if tree_in_cycle:
            F_sub = F[:, tree_in_cycle]
            rhs = -F[:, non_tree_edge]
            signs, _, _, _ = np.linalg.lstsq(F_sub, rhs, rcond=None)
            for i, e in enumerate(tree_in_cycle):
                cycle[e] = signs[i]
        if np.max(np.abs(F @ cycle)) > 1e-10:
            # The least-squares coefficients did not close the cycle (e.g.
            # an unsigned odd cycle on a full-rank F): no null vector exists
            # on this support, so drop it rather than corrupt the basis.
            return np.zeros(nE)

    return cycle


def build_cycle_basis(
    F: NDArray[np.float64],
    rho: Optional[int] = None,
    orthonormalize: bool = True,
) -> NDArray[np.float64]:
    """Build a (possibly truncated) fundamental cycle basis.

    Parameters
    ----------
    F : NDArray[np.float64], shape (nV, nE)
        Constraint / incidence matrix.
    rho : int or None
        Number of cycles to include. None = all (full nullity).
        Cycles are sorted by length (shortest first).
    orthonormalize : bool
        If True, QR-orthonormalize so N @ N.T is an orthogonal projector.

    Returns
    -------
    N : NDArray[np.float64], shape (nE, rho)
        Basis matrix. Each column is in null(F).
        If rho=0 or no cycles found, returns shape (nE, 0).
    """
    nV, nE = F.shape
    tree_edges, non_tree_edges = _find_spanning_tree(F)

    cycles = []
    for nt_edge in non_tree_edges:
        c = _fundamental_cycle(F, tree_edges, nt_edge)
        if np.any(c != 0):
            cycles.append(c)

    if not cycles:
        return np.zeros((nE, 0))

    cycles.sort(key=lambda c: np.count_nonzero(c))

    if rho is not None:
        cycles = cycles[:rho]

    if not cycles:
        return np.zeros((nE, 0))

    N_raw = np.column_stack(cycles)

    if orthonormalize:
        Q, _ = np.linalg.qr(N_raw, mode="reduced")
        return Q
    return N_raw


def sparse_null_space_projection(
    F: NDArray[np.float64],
    rho: Optional[int] = None,
) -> torch.Tensor:
    """Compute rank-rho projector via cycle basis: J = N_rho @ N_rho^T.

    Parameters
    ----------
    F : NDArray[np.float64], shape (nV, nE)
        Constraint matrix.
    rho : int or None
        Number of cycles. None = full nullity (equivalent to dense P).

    Returns
    -------
    J : torch.Tensor, shape (nE, nE), dtype float64
        Rank-rho projector satisfying F @ J = 0.
    """
    N_np = build_cycle_basis(F, rho=rho, orthonormalize=True)
    if N_np.shape[1] == 0:
        return torch.zeros((F.shape[1], F.shape[1]), dtype=torch.float64)
    N = torch.as_tensor(N_np, dtype=torch.float64)
    return N @ N.T
