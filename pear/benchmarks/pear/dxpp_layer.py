"""dXPP's released layer (github.com/mmmmmmlinghu/dXPP, commit 9300295, unchanged) as the decision layer of the PEAR
knapsack pipeline: its own Gurobi solve and its own backward. DXPP_ROOT names the clone.

QP data: Q = 0.1 I (PEAR's forward smoothing), q = -prediction, G = [A; I; -I], h = [b; upper; -lower]."""

from __future__ import annotations

import os
import sys

import numpy as np
import torch

from benchmarks.pear.clean_config import CURVATURE
from benchmarks.pear.vsj import VSJLoss


class DXPPLoss(VSJLoss):
    """The regularized decision loss with dXPP's layer in place of the solver and the VSJ backward."""

    def __init__(self, native, arm):
        super().__init__(native, arm)
        if os.environ["DXPP_ROOT"] not in sys.path:
            sys.path.insert(0, os.environ["DXPP_ROOT"])
        from src.penalty_smooth_qp import PenaltySmoothQP
        self.layer = PenaltySmoothQP
        program = self.program
        eye = np.eye(program.A_ub.shape[1])
        self.G = torch.as_tensor(np.vstack([program.A_ub, eye, -eye]))
        self.h = torch.as_tensor(np.concatenate([program.b_ub, program.bounds[:, 1], -program.bounds[:, 0]]))
        self.Q = CURVATURE * torch.eye(len(eye), dtype=torch.float64)

    def forward(self, prediction, target):
        decision = torch.stack([
            self.layer.apply(self.Q, -c.to(torch.float64), self.G, self.h, None, None, "gurobi", {"Threads": 1},
                             self.arm.dxpp_delta, self.arm.dxpp_zeta, False, None, None, False, True)[0]
            for c in prediction
        ]).to(prediction.dtype)
        return (0.5 * CURVATURE * decision.square().sum(-1) - (decision * target.detach()).sum(-1)).mean()
