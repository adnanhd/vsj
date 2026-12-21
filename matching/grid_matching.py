"""Minimum-cost perfect matching on the k x k grid graph, the MNIST matching task of Differentiation of Blackbox
Combinatorial Solvers (Vlastelica et al., 2020). The grid graph is bipartite under its checkerboard colouring, so the
matching is an assignment between the two colour classes."""
from functools import lru_cache

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment


@lru_cache(maxsize=None)
def grid_edges(k):
    """(u, v) of every edge, horizontal edges row by row, then vertical ones; vertex r * k + c is cell (r, c)."""
    v = np.arange(k * k).reshape(k, k)
    across = list(zip(v[:, :-1].ravel().tolist(), v[:, 1:].ravel().tolist()))
    down = list(zip(v[:-1, :].ravel().tolist(), v[1:, :].ravel().tolist()))
    return tuple(across + down)


@lru_cache(maxsize=None)
def degree_rows(k):
    """A, b of the degree equalities, one row per vertex: its incident edges sum to one."""
    edges = grid_edges(k)
    A = np.zeros((k * k, len(edges)))
    for e, (u, v) in enumerate(edges):
        A[u, e] = A[v, e] = 1.0
    return A, np.ones(k * k)


@lru_cache(maxsize=None)
def _assignment(k):
    """For each edge, its row among the even cells and its column among the odd cells of the checkerboard."""
    even = [v for v in range(k * k) if (v // k + v % k) % 2 == 0]
    odd = [v for v in range(k * k) if (v // k + v % k) % 2 == 1]
    row, col = {v: i for i, v in enumerate(even)}, {v: i for i, v in enumerate(odd)}
    pairs = [(u, v) if u in row else (v, u) for u, v in grid_edges(k)]
    return np.array([row[u] for u, _ in pairs]), np.array([col[v] for _, v in pairs]), len(even)


def perfect_matchings(costs, k):
    """The 0/1 edge vector of a minimum-cost perfect matching for each row of costs [B, E]."""
    rows, cols, half = _assignment(k)
    edge_of = np.full((half, half), -1)
    edge_of[rows, cols] = np.arange(len(rows))
    out = np.zeros(np.shape(costs), dtype=np.float32)
    for i, c in enumerate(np.asarray(costs, dtype=np.float64)):
        matrix = np.full((half, half), np.inf)
        matrix[rows, cols] = c
        r, s = linear_sum_assignment(matrix)
        out[i, edge_of[r, s]] = 1.0
    return out


def edge_costs(vertex):
    """Edge costs [B, E] of vertex costs [B, k, k]: 10 c_u + c_v, u the left or upper cell of the edge."""
    across = (10 * vertex + vertex.roll(-1, -1))[:, :, :-1].reshape(len(vertex), -1)
    down = (10 * vertex + vertex.roll(-1, -2))[:, :-1, :].reshape(len(vertex), -1)
    return torch.cat([across, down], dim=1)
