"""CPU-parallel binary scoring, with one isolated Gurobi environment per thread.

Same model, tolerances and ordered ratio-of-sums metric as released PEAR. The
warm-start streams differ from sequential scoring and are explicitly recorded
as an execution deviation. Prediction/true costs never influence scheduling.
"""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch


class BinaryScorer:
    def __init__(self, weights, capacities, workers):
        import gurobipy as gp

        self.weights, self.capacities = np.array(weights), np.array(capacities)
        self.local = threading.local()
        self.resources = []
        self.resource_lock = threading.Lock()
        # Opened before the workers' environments: without it gurobipy 13.0.3 under a WLS licence crashes in them.
        self.environment = gp.Env(params={"OutputFlag": 0})
        self.pool = ThreadPoolExecutor(max_workers=workers, initializer=self._initialize)

    def _initialize(self):
        import gurobipy as gp

        environment = gp.Env(params={"OutputFlag": 0, "Threads": 1})
        model = gp.Model("parallel_knapsack", env=environment)
        items = list(range(self.weights.shape[1]))
        variables = model.addVars(items, name="x", vtype=gp.GRB.BINARY)
        model.ModelSense = gp.GRB.MAXIMIZE
        for i in range(len(self.capacities)):
            model.addConstr(gp.quicksum(self.weights[i, j] * variables[j] for j in items) <= self.capacities[i])
        model.update()
        self.local.model, self.local.variables = model, list(variables.values())
        with self.resource_lock:
            self.resources.append((model, environment))

    def _gap(self, sample):
        import gurobipy as gp

        prediction, true_cost, true_objective = sample
        model = self.local.model
        model.setAttr("Obj", self.local.variables, prediction.tolist())
        model.optimize()
        if model.Status != gp.GRB.OPTIMAL:
            raise RuntimeError(f"Binary oracle returned status {model.Status}")
        decision = np.array(model.getAttr("X", self.local.variables))
        return float(true_objective - np.dot(decision, true_cost))

    def regret(self, predictor, loader):
        predictor.eval()
        device = next(predictor.parameters()).device
        samples, denominator = [], 0.0
        for features, costs, _, objectives in loader:
            with torch.no_grad():
                predictions = predictor(features.to(device)).cpu().numpy()
            denominator += objectives.to(device).abs().sum().item()
            samples.extend(zip(predictions, costs.numpy(), objectives.numpy().reshape(-1)))
        # map preserves input order; reduction order matches upstream.
        numerator = sum(self.pool.map(self._gap, samples))
        predictor.train()
        return numerator / (denominator + 1e-7)

    def close(self):
        self.pool.shutdown(wait=True)
        for model, environment in self.resources:
            model.dispose()
            environment.dispose()
        self.environment.dispose()
