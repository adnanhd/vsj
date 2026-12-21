"""Optimal Transport differentiable solver layers.

Based on Blondel, Seguy, Rolet (2018) "Smooth and Sparse Optimal Transport"
and the POT (Python Optimal Transport) library.

Solves: min <C, gamma> + reg * Omega(gamma)
        s.t. gamma @ 1 = a, gamma^T @ 1 = b, gamma >= 0

Regularizers:
    - Entropic: Omega = -sum(gamma * log(gamma))  (Sinkhorn, dense plans)
    - Quadratic (L2): Omega = sum(gamma^2)         (sparse plans)
    - Group Lasso: Omega = sum_g ||gamma_g||_2     (structured sparsity)

Requires: pip install POT
"""

from typing import Optional

import numpy as np
import ot
import ot.da
import ot.smooth
import torch
from numpy.typing import NDArray

from .base import DifferentiableSolverLayer


class EntropicOTLayer(DifferentiableSolverLayer):
    """Differentiable entropic OT layer (Sinkhorn algorithm).

    Solves: min <C, gamma> - reg * H(gamma)
    where H(gamma) = -sum(gamma_ij * log(gamma_ij)) is entropy.

    Produces DENSE transport plans (all entries > 0).

    Args:
        reg: Entropic regularization strength (smaller = closer to exact OT).
        n_iter: Maximum Sinkhorn iterations.
        method: Sinkhorn variant ("sinkhorn", "sinkhorn_log", "sinkhorn_stabilized").
    """

    def __init__(
        self,
        reg: float = 0.1,
        n_iter: int = 100,
        method: str = "sinkhorn",
    ):
        super().__init__(solver=None)  # type: ignore[arg-type]
        self.reg = reg
        self.n_iter = n_iter
        self.method = method

    def forward(
        self,
        C: torch.Tensor,
        a: Optional[torch.Tensor] = None,
        b: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Solve entropic OT and return transport plan.

        Args:
            C: Cost matrix, shape (n, m) or (B, n, m).
            a: Source marginal, shape (n,) or (B, n). None = uniform.
            b: Target marginal, shape (m,) or (B, m). None = uniform.

        Returns:
            Transport plan gamma, same shape as C.
        """
        squeeze = C.ndim == 2
        if squeeze:
            C = C.unsqueeze(0)

        B, n, m = C.shape
        if a is None:
            a = torch.ones(B, n, device=C.device, dtype=C.dtype) / n
        if b is None:
            b = torch.ones(B, m, device=C.device, dtype=C.dtype) / m

        plans = []
        for i in range(B):
            C_np = C[i].detach().cpu().numpy()
            a_np = (
                a[i].detach().cpu().numpy() if a.ndim > 1 else a.detach().cpu().numpy()
            )
            b_np = (
                b[i].detach().cpu().numpy() if b.ndim > 1 else b.detach().cpu().numpy()
            )

            plan = ot.sinkhorn(
                a_np,
                b_np,
                C_np,
                reg=self.reg,
                numItermax=self.n_iter,
                method=self.method,
            )
            plans.append(torch.from_numpy(plan))

        result = torch.stack(plans).to(C.device, C.dtype)
        return result.squeeze(0) if squeeze else result

    def extra_repr(self) -> str:
        return f"reg={self.reg}, n_iter={self.n_iter}, method={self.method!r}"


class QuadraticOTLayer(DifferentiableSolverLayer):
    """Differentiable OT layer via quadratic (L2) regularization.

    Solves: min <C, gamma> + reg * sum(gamma_ij^2)
            s.t. gamma @ 1 = a, gamma^T @ 1 = b

    Produces SPARSE transport plans (many entries exactly 0).
    Smaller approximation error than entropic regularization.

    Based on Blondel et al. (2018) "Smooth and Sparse Optimal Transport".

    Args:
        reg: L2 regularization strength.
    """

    def __init__(self, reg: float = 0.1):
        super().__init__(solver=None)  # type: ignore[arg-type]
        self.reg = reg

    def forward(
        self,
        C: torch.Tensor,
        a: Optional[torch.Tensor] = None,
        b: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Solve L2-regularized OT and return sparse transport plan.

        Args:
            C: Cost matrix, shape (n, m) or (B, n, m).
            a: Source marginal, shape (n,) or (B, n). None = uniform.
            b: Target marginal, shape (m,) or (B, m). None = uniform.

        Returns:
            Sparse transport plan gamma, same shape as C.
        """
        squeeze = C.ndim == 2
        if squeeze:
            C = C.unsqueeze(0)

        B, n, m = C.shape
        if a is None:
            a = torch.ones(B, n, device=C.device, dtype=C.dtype) / n
        if b is None:
            b = torch.ones(B, m, device=C.device, dtype=C.dtype) / m

        plans = []
        for i in range(B):
            C_np = C[i].detach().cpu().numpy()
            a_np = (
                a[i].detach().cpu().numpy() if a.ndim > 1 else a.detach().cpu().numpy()
            )
            b_np = (
                b[i].detach().cpu().numpy() if b.ndim > 1 else b.detach().cpu().numpy()
            )

            plan = ot.smooth.smooth_ot_dual(
                a_np,
                b_np,
                C_np,
                reg=self.reg,
                reg_type="l2",
            )
            plans.append(torch.from_numpy(plan))

        result = torch.stack(plans).to(C.device, C.dtype)
        return result.squeeze(0) if squeeze else result

    def extra_repr(self) -> str:
        return f"reg={self.reg}"


class GroupLassoOTLayer(DifferentiableSolverLayer):
    """Differentiable OT layer via group lasso regularization.

    Solves the entropic OT with an added group-lasso penalty that couples
    the source rows sharing a group label,

        min <C, gamma> + reg * H(gamma) + eta * sum_j sum_g ||gamma[g, j]||_2

    where ``g`` ranges over the groups of source rows and ``j`` over target
    columns.  This is POT's ``ot.da.sinkhorn_l1l2_gl``: the group term
    drives whole groups of flows to a target to zero together, giving
    STRUCTURED (group) sparsity rather than the entrywise sparsity of the
    quadratic layer.

    The grouping is the extra input the plain quadratic layer does not
    have: ``groups`` labels each source row (length ``n``), so rows with
    the same label form one group.  Without it there is nothing to group
    and the penalty degenerates to the quadratic layer -- so a grouping is
    required, at construction or per call.

    Based on Courty et al. (2016) "Optimal Transport for Domain Adaptation"
    (the l1l2 group-lasso regularizer) and Blondel et al. (2018).

    Args:
        reg: Entropic regularization strength (the Sinkhorn smoothing).
        eta: Group-lasso penalty strength.
        groups: Per-source-row group labels, shape (n,). Rows sharing a
            label form one group. May be overridden per call.
    """

    def __init__(
        self,
        reg: float = 0.1,
        eta: float = 0.1,
        groups: Optional[NDArray[np.float64]] = None,
    ):
        super().__init__(solver=None)  # type: ignore[arg-type]
        self.reg = reg
        self.eta = eta
        self.groups = None if groups is None else np.asarray(groups)

    def forward(
        self,
        C: torch.Tensor,
        a: Optional[torch.Tensor] = None,
        b: Optional[torch.Tensor] = None,
        groups: Optional[NDArray[np.float64]] = None,
    ) -> torch.Tensor:
        """Solve group-lasso-regularized OT.

        Args:
            C: Cost matrix, shape (n, m) or (B, n, m).
            a: Source marginal. None = uniform.
            b: Target marginal. None = uniform.
            groups: Per-source-row group labels, shape (n,). Overrides the
                constructor value for this call. Required if none was set.

        Returns:
            Group-sparse transport plan gamma, same shape as C.
        """
        squeeze = C.ndim == 2
        if squeeze:
            C = C.unsqueeze(0)

        B, n, m = C.shape
        labels = self.groups if groups is None else np.asarray(groups)
        if labels is None:
            raise ValueError(
                "GroupLassoOTLayer needs a group specification: pass "
                + "`groups` (per-source-row labels, shape (n,)) at "
                + "construction or to forward(). Without groups the penalty "
                + "reduces to the quadratic layer -- use QuadraticOTLayer."
            )
        if labels.shape != (n,):
            raise ValueError(
                f"groups must have shape ({n},) matching the source rows, "
                + f"got {labels.shape}"
            )

        if a is None:
            a = torch.ones(B, n, device=C.device, dtype=C.dtype) / n
        if b is None:
            b = torch.ones(B, m, device=C.device, dtype=C.dtype) / m

        plans = []
        for i in range(B):
            C_np = C[i].detach().cpu().numpy()
            a_np = (
                a[i].detach().cpu().numpy() if a.ndim > 1 else a.detach().cpu().numpy()
            )
            b_np = (
                b[i].detach().cpu().numpy() if b.ndim > 1 else b.detach().cpu().numpy()
            )

            plan = ot.da.sinkhorn_l1l2_gl(
                a_np,
                labels,
                b_np,
                C_np,
                reg=self.reg,
                eta=self.eta,
            )
            plans.append(torch.from_numpy(np.asarray(plan)))

        result = torch.stack(plans).to(C.device, C.dtype)
        return result.squeeze(0) if squeeze else result

    def extra_repr(self) -> str:
        return f"reg={self.reg}, eta={self.eta}, groups={self.groups}"


__all__ = ["EntropicOTLayer", "QuadraticOTLayer", "GroupLassoOTLayer"]
