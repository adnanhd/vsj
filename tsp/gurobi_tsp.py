"""The exact tour of a distance matrix: Gurobi with lazy subtour cuts, after the solver of
github.com/martius-lab/blackbox-backprop (MIT, LICENSE.blackbox-backprop)."""
import gurobipy as gp
import numpy as np
from gurobipy import GRB

_ENV = None


def environment():
    """One silent Gurobi environment, so a run holds a single licence session."""
    global _ENV
    if _ENV is None:
        _ENV = gp.Env(params={"OutputFlag": 0})
    return _ENV


def shortest_cycle(adjacency):
    """The smallest cycle of a graph in which every node has degree two."""
    unseen, best = set(range(len(adjacency))), None
    while unseen:
        node, cycle = min(unseen), []
        while node is not None:
            unseen.discard(node)
            cycle.append(node)
            node = next((int(j) for j in np.flatnonzero(adjacency[node]) if j in unseen), None)
        if best is None or len(cycle) < len(best):
            best = cycle
    return best


def exact_tour(distances, time_limit=0.0):
    """The 0/1 adjacency matrix of the shortest tour; with a time limit, of the best tour found within it."""
    k = len(distances)
    rows, cols = np.triu_indices(k, 1)
    with gp.Model(env=environment()) as model:
        model.Params.Threads = 1
        model.Params.MIPGap = model.Params.MIPGapAbs = 0.0
        model.Params.LazyConstraints = 1
        if time_limit > 0:
            model.Params.TimeLimit = time_limit
        edges = model.addMVar(len(rows), obj=np.asarray(distances, dtype=float)[rows, cols], vtype=GRB.BINARY)
        for i in range(k):
            model.addConstr(edges[(rows == i) | (cols == i)].sum() == 2)

        def cut_subtours(m, where):
            if where != GRB.Callback.MIPSOL:
                return
            adjacency = np.zeros((k, k), dtype=bool)
            adjacency[rows, cols] = m.cbGetSolution(edges) > 0.5
            cycle = shortest_cycle(adjacency | adjacency.T)
            if len(cycle) < k:
                inside = np.isin(rows, cycle) & np.isin(cols, cycle)
                m.cbLazy(edges[inside].sum() <= len(cycle) - 1)

        model.optimize(cut_subtours)
        tour = np.zeros((k, k))
        tour[rows, cols] = edges.X > 0.5
    return tour + tour.T


def exact_tours(batch, time_limit=0.0):
    return np.stack([exact_tour(d, time_limit) for d in batch])
