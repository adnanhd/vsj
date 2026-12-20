"""Heuristic solvers (Dijkstra, etc.)."""

import heapq
from collections import defaultdict
from typing import Hashable, Optional, Sequence, Tuple

import numpy as np
from numpy.typing import NDArray


class DijkstraSolver:
    """Dijkstra shortest-path solver for a directed graph.

    Parameters
    ----------
    edges : sequence of (src, dst) tuples
        Directed edges of the graph.
    source : hashable
        Source vertex.
    target : hashable
        Target vertex.
    vertices : sequence of hashable, optional
        Explicit vertex list. If None, inferred from edge endpoints.
    """

    def __init__(
        self,
        edges: Sequence[Tuple[Hashable, Hashable]],
        source: Hashable,
        target: Hashable,
        vertices: Optional[Sequence[Hashable]] = None,
    ):
        self.edges = list(edges)
        self.source = source
        self.target = target
        self.nE = len(self.edges)

        if vertices is None:
            vset = set()
            for u, v in self.edges:
                vset.add(u)
                vset.add(v)
            vertices = sorted(vset)  # type: ignore[type-var]
        self.vertices = vertices

        self._adj = defaultdict(list)
        for e_idx, (u, v) in enumerate(self.edges):
            self._adj[u].append((v, e_idx))

    def solve(self, c: NDArray[np.float64]) -> NDArray[np.float64]:
        """Find shortest path and return binary edge indicator.

        Parameters
        ----------
        c : NDArray[np.float64], shape (nE,)
            Edge costs.

        Returns
        -------
        s : NDArray[np.float64], shape (nE,)
            1 on edges in shortest path, 0 elsewhere.
        """
        dist = {v: float("inf") for v in self.vertices}
        dist[self.source] = 0.0
        prev_edge = {}
        queue = [(0.0, self.source)]

        while queue:
            d, u = heapq.heappop(queue)
            if d > dist[u]:
                continue
            if u == self.target:
                break
            for v, e_idx in self._adj[u]:
                nd = d + c[e_idx]
                if nd < dist[v]:
                    dist[v] = nd
                    prev_edge[v] = e_idx
                    heapq.heappush(queue, (nd, v))

        s = np.zeros(self.nE, dtype=c.dtype)
        cur = self.target
        while cur != self.source and cur in prev_edge:
            e_idx = prev_edge[cur]
            s[e_idx] = 1.0
            cur = self.edges[e_idx][0]
        return s

    def __call__(self, c: NDArray[np.float64]) -> NDArray[np.float64]:
        return self.solve(c)


def make_dijkstra_solver(
    edges: Sequence[Tuple[Hashable, Hashable]],
    source: Hashable,
    target: Hashable,
    vertices: Optional[Sequence[Hashable]] = None,
) -> DijkstraSolver:
    """Build a Dijkstra solver. Backward-compat wrapper around DijkstraSolver."""
    return DijkstraSolver(edges, source, target, vertices)
