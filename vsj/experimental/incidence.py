"""F-matrix for arbitrary directed graphs (flow conservation constraints)."""

from typing import Hashable, List, Optional, Sequence, Tuple

import numpy as np
from numpy.typing import NDArray


def make_incidence_from_graph(
    edges: Sequence[Tuple[Hashable, Hashable]],
    vertices: Optional[Sequence[Hashable]] = None,
) -> Tuple[NDArray[np.float64], List[str], List[Tuple[Hashable, Hashable]]]:
    """
    Flow conservation incidence matrix for an arbitrary directed graph.

    Each row of F corresponds to a vertex, each column to a directed edge.
    For edge (u, v):  F[u_idx, e_idx] = +1,  F[v_idx, e_idx] = -1.

    This encodes the standard flow conservation constraint F s = b where
    b[src] = +1, b[dst] = -1, b[else] = 0 for unit-flow shortest path,
    or any other RHS appropriate for the problem.

    Parameters
    ----------
    edges : sequence of (src, dst) tuples
        Directed edges. Vertices are inferred as the sorted union of all
        endpoints unless explicitly provided.
    vertices : sequence of hashable, optional
        Explicit vertex list. Controls row ordering of F.  If None,
        vertices are inferred as sorted(set(all endpoints)).  All edge
        endpoints must appear in this list.

    Returns
    -------
    F : NDArray[np.float64], shape (nV, nE)
        Flow conservation matrix.
    edge_labels : list of str
        Human-readable edge names like "0->1" or "vs->vt".
    edges : list of (src, dst) tuples
        The edge list (same as input, guaranteed to be a list).
    """
    edges = list(edges)
    nE = len(edges)

    if vertices is None:
        vertex_set = set()
        for u, v in edges:
            vertex_set.add(u)
            vertex_set.add(v)
        vertices = sorted(vertex_set)  # type: ignore[type-var]
    else:
        vertices = list(vertices)
        vertex_set = set(vertices)
        for u, v in edges:
            if u not in vertex_set:
                raise ValueError(f"Edge endpoint {u!r} not in vertex list")
            if v not in vertex_set:
                raise ValueError(f"Edge endpoint {v!r} not in vertex list")

    nV = len(vertices)
    v_idx = {v: i for i, v in enumerate(vertices)}

    F = np.zeros((nV, nE), dtype=float)
    for e_idx, (u, v) in enumerate(edges):
        F[v_idx[u], e_idx] += 1.0  # edge leaves source
        F[v_idx[v], e_idx] -= 1.0  # edge enters destination

    edge_labels = [f"{u}->{v}" for u, v in edges]
    return F, edge_labels, edges


__all__ = ["make_incidence_from_graph"]
