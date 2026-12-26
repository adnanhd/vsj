"""The exact tour of a distance matrix: Gurobi with lazy subtour cuts, the model of
github.com/martius-lab/blackbox-backprop (MIT, LICENSE.blackbox-backprop) as the paper's runs built it."""
import itertools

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


def shortest_cycle(k, edges):
    """The shortest cycle of the selected (i, j) pairs, each edge listed from both ends."""
    seen, cycles, neighbours = [False] * k, [], [[] for _ in range(k)]
    for i, j in edges:
        neighbours[i].append(j)
    while sum(map(len, cycles)) < k:
        node = seen.index(False)
        cycle = [node]
        while True:
            seen[node] = True
            ahead = [j for j in neighbours[node] if not seen[j]]
            if not ahead:
                break
            node = ahead[0]
            cycle.append(node)
        cycles.append(cycle)
    return min(cycles, key=len)


WORK = 5.0  # Gurobi work units, about seconds; a tour that needs more is solved again with another branching seed


def exact_tour(distances, time_limit=0.0):
    """The 0/1 adjacency matrix of the shortest tour; with a time limit, of the best tour found within it.

    Without a time limit a solve that passes WORK units starts again with Gurobi's Seed 1, 2, ..., the units doubled
    after every four: with an unlucky seed one tour in about a thousand can take minutes to hours."""
    if time_limit > 0:
        return solve_tour(distances, time_limit)
    for seed in itertools.count():
        tour = solve_tour(distances, seed=seed, work=WORK * 2 ** (seed // 4))
        if tour is not None:
            return tour


def solve_tour(distances, time_limit=0.0, seed=0, work=0.0):
    """The tour of one Gurobi solve, or None when it needs more than the given work units.

    One binary per pair i >= j at cost distances[i][j], the diagonal held at 0; variables, rows and cuts are added
    in the order of the paper's solver, which decides the tour Gurobi returns when several tie."""
    k = len(distances)
    with gp.Model(env=environment()) as model:
        model.Params.OutputFlag = 0
        model.Params.Threads = 1
        if time_limit > 0:
            model.Params.TimeLimit = time_limit
        if work > 0:
            model.Params.Seed, model.Params.WorkLimit = seed, work
        model.Params.MIPGap = model.Params.MIPGapAbs = 0.0
        x = {}
        for i in range(k):
            for j in range(i + 1):
                x[i, j] = x[j, i] = model.addVar(obj=0.0 if i == j else distances[i][j], vtype=GRB.BINARY,
                                                 name=f"e{i}_{j}")
            model.update()
        for i in range(k):
            model.addConstr(gp.quicksum(x[i, j] for j in range(k)) == 2)
            x[i, i].ub = 0
        model.update()
        model.Params.LazyConstraints = 1

        def cut_subtours(m, where):
            if where != GRB.Callback.MIPSOL:
                return
            edges = []
            for i in range(k):
                value = m.cbGetSolution([x[i, j] for j in range(k)])
                edges += [(i, j) for j in range(k) if value[j] > 0.5]
            cycle = shortest_cycle(k, edges)
            if len(cycle) < k:
                inside = 0
                for a in range(len(cycle)):
                    for b in range(a + 1, len(cycle)):
                        inside += x[cycle[a], cycle[b]]
                m.cbLazy(inside <= len(cycle) - 1)

        model.optimize(cut_subtours)
        if model.Status == GRB.WORK_LIMIT:
            return None
        value = model.getAttr("x", x)
        tour = np.zeros((k, k))
        for (i, j), v in value.items():
            tour[i, j] = v > 0.5
    return tour


def exact_tours(batch, time_limit=0.0):
    return np.stack([exact_tour(d, time_limit) for d in batch])
