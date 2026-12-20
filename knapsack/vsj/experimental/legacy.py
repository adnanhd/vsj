"""Experimental builders and solvers for specific problem domains."""

from typing import List, Tuple

import numpy as np
from numpy.typing import NDArray

from ..backends.heuristics import make_dijkstra_solver  # noqa: F401


def make_incidence_bipartite(n: int) -> Tuple[NDArray[np.float64], List[str]]:
    """
    Doubly stochastic constraint matrix for n x n assignment.

    Row sums = 1, column sums = 1. The feasible set is the set of
    n x n permutation matrices (Birkhoff polytope vertices).

    Parameters
    ----------
    n : int
        Matrix dimension (n rows, n columns).

    Returns
    -------
    F : NDArray[np.float64], shape (2n, n*n)
        Constraint matrix (first n rows = row sums, last n = col sums).
    edge_labels : list of str
        Variable names like "s(0,0)", "s(0,1)", ...
    """
    nE = n * n
    nV = 2 * n
    F = np.zeros((nV, nE))
    for i in range(n):
        for j in range(n):
            F[i, i * n + j] = 1
            F[n + j, i * n + j] = 1

    edge_labels = [f"s({i},{j})" for i in range(n) for j in range(n)]
    return F, edge_labels


def make_incidence_grid(
    k: int,
    bidirectional: bool = True,
) -> Tuple[
    NDArray[np.float64], List[str], List[Tuple[Tuple[int, int], Tuple[int, int]]]
]:
    """
    k x k 4-connected grid graph (Warcraft shortest path).

    Each cell is a vertex, edges connect 4-neighbors (up/down/left/right).
    F encodes flow conservation at each vertex.

    Parameters
    ----------
    k : int
        Grid side length. Produces k*k vertices.
    bidirectional : bool, default True
        If True, each neighbor pair has two directed edges (u->v and v->u).
        If False, only right and down edges are included.

    Returns
    -------
    F : NDArray[np.float64], shape (k*k, nE)
        Flow conservation at each vertex.
    edge_labels : list of str
        Edge names like "(0,0)->(0,1)".
    edges : list of ((i1,j1), (i2,j2))
        Edge endpoint pairs.
    """
    vertices = [(i, j) for i in range(k) for j in range(k)]
    nV = len(vertices)
    v_idx = {v: i for i, v in enumerate(vertices)}

    if bidirectional:
        directions = [(0, 1), (0, -1), (1, 0), (-1, 0)]
    else:
        directions = [(0, 1), (1, 0)]

    edges = []
    for i in range(k):
        for j in range(k):
            for di, dj in directions:
                ni, nj = i + di, j + dj
                if 0 <= ni < k and 0 <= nj < k:
                    edges.append(((i, j), (ni, nj)))

    nE = len(edges)
    F = np.zeros((nV, nE))
    for e_idx, (u, v) in enumerate(edges):
        F[v_idx[u], e_idx] = +1
        F[v_idx[v], e_idx] = -1

    edge_labels = [f"({u[0]},{u[1]})->({v[0]},{v[1]})" for u, v in edges]
    return F, edge_labels, edges


def make_incidence_subset(
    N: int,
    with_ratio: bool = False,
) -> Tuple[NDArray[np.float64], List[str]]:
    """
    Subset selection constraint matrix (DynamicViT token pruning).

    Each token i has two binary decisions: keep (s_{i,0}) and prune (s_{i,1}).
    Per-token constraint: s_{i,0} + s_{i,1} = 1.
    Optional ratio constraint: sum(s_{i,0}) = k (keep exactly k tokens).

    Parameters
    ----------
    N : int
        Number of tokens.
    with_ratio : bool
        If True, add ratio constraint row.

    Returns
    -------
    F : NDArray[np.float64], shape (N, 2N) or (N+1, 2N)
        Constraint matrix.
    edge_labels : list of str
        Variable names like "t0_keep", "t0_prune", ...
    """
    nE = 2 * N
    nV = N + 1 if with_ratio else N
    F = np.zeros((nV, nE))
    for i in range(N):
        F[i, 2 * i] = 1
        F[i, 2 * i + 1] = 1
    if with_ratio:
        for i in range(N):
            F[N, 2 * i] = 1

    edge_labels = [
        f"t{i}_{'keep' if j == 0 else 'prune'}" for i in range(N) for j in range(2)
    ]
    return F, edge_labels
