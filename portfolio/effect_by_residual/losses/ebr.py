"""EbR-subsumed surrogate losses: baseline estimators built as an EbR layer.

Each estimator's update ``g`` is a **difference of feasible solutions**, so it
already lives in ``ker(F_eq)`` (``F_eq g = b_eq - b_eq = 0``), and Eq.14's
projector fixes it: ``Pi g = g`` whenever ``F g = 0``, at any metric. The loss
``(s * w).sum()`` -- with ``s = layer(pred)`` the ONLY grad-carrying term --
therefore pulls back to the update itself, and each forward feeds the ``w``
that makes it the hand-written estimator subgradient.

Which ``w`` that is, is
:func:`~effect_by_residual.losses._cotangent.cotangent`'s business, since it
depends on the layer's track rather than on the loss: a Jacobian-track layer
applies ``J = Pi P`` and its prior ``P = sign * M^-1`` supplies the sense, a
VJP-track one applies ``Pi`` alone and the sense is carried here. Per-configuration
statements live in ``subsume/README.md``:

    g = s_true - s(2z - z_true)      (SPO+)
    g = (1/lam)(s(z) - s(z + lam dL))(DBB, analytic pullback)
    g = s_true - E[s(z + sigma eps)] (FenchelYoung)
    g = E[s(z - xi)] - E[s(z + beta dy - xi)]  (IMLE)

The perturbed solve is forward-only (a solver output carries no autograd): that
is what keeps ``g`` a pure feasible-difference. Routing it back through the
differentiable ``layer`` instead adds a second, gauge-dependent projector pass
and breaks the identity -- so the target solve stays forward-only, not a
gradient trick.

Every module here needs a layer whose ``F`` is the equality block, since a ``Pi``
carrying the vertex's tight bound rows is the zero operator and hands back ``0``.
The ``spo``, ``dbb``, ``imle``, ``cachingpo`` and ``rank`` keys all ship that row
set (``omega_ub=0.0``).

FenchelYoung is the exception. Its euclidean key is ``fy``, one keyword set with
``sparsemax`` at ``omega_eq = omega_ub = 1.0``: the strict Euclidean
``(-I, I, I)``, which keeps those tight bound rows, so ``EbRFY`` on a bare
``subsume("fy", solver)`` gets ``0`` back at a vertex and wants an explicit
``omega_ub=0.0``. The entropic key is ``fyent``, ``metric="auto"`` on a
``LogEntropyLP``; it reproduces the *entropic* FY, so against the
Gaussian-perturbed baseline the parity is ~1e-3 (different smoothing).

The forward is written out in each ``forward`` (no shared helper): solve the
target, form ``g``, carry the cotangent through the layer -- so the three lines
that make the subsumption are visible at the call site.
"""

from __future__ import annotations

from typing import Any, Optional

import torch
import torch.nn as nn

from effect_by_residual.layers.base import _vectorize_pt
from effect_by_residual.losses._cotangent import cotangent
from effect_by_residual.losses._reduction import Reduction, reduce_loss
from effect_by_residual.programs.base import goal_sign


class EbRSPO(nn.Module):
    """SPO+ as an EbR corner. ``g = s_true - s(2 z_hat - z_true)``.

    Reproduces :class:`effect_by_residual.losses.SPO` (euclidean ``enforce=1``
    corner) at either goal: ``grad_z = mm * g`` with predopt's ``mm = -sign``,
    which is the subgradient the layer's track decides how to route. Default
    ``reduction="sum"`` matches the vanilla SPO subgradient, which is returned
    verbatim regardless of the outer reduction.

    The scalar this returns is a carrier, not a loss value. Its gradient is the
    method's own update; the number itself is ``(s * w).sum()`` and it takes the
    sign of the VJP track's covector, which is the negation of the Jacobian
    track's (:func:`~._cotangent.cotangent`). Log the decision regret if you want
    a curve that descends.
    """

    def __init__(self, layer: Any, reduction: Reduction = "sum"):
        super().__init__()
        self.layer = layer
        self.reduction = reduction

    def forward(
        self,
        z_hat: torch.Tensor,
        z_true: torch.Tensor,
        s_true: torch.Tensor,
    ) -> torch.Tensor:
        s_spo = _vectorize_pt(self.layer.solver, 2 * z_hat - z_true)  # forward-only
        g = s_true - s_spo  # feasible-difference update
        mm = -goal_sign(self.layer.solver.goal)  # predopt's mm
        s = self.layer(z_hat)  # the only grad-carrying term
        w = cotangent(self.layer, mm * g)  # routes to mm * g, the SPO+ subgradient
        per = (s * w).reshape(z_hat.shape[0], -1).sum(-1)
        return reduce_loss(per, self.reduction)


class EbRDBB(nn.Module):
    """Differentiable-blackbox (Vlastelica et al.) as the SPO+ corner.

    Analytic pullback with step ``lam``: for a downstream decision loss whose
    gradient at the solution is ``dL_ds`` (default the linear regret gradient
    ``z_true``), the cotangent is
    ``g = (1/lam)(s(z_hat) - s(z_hat - sign * lam * dL_ds))`` -- again a
    difference of two feasible solutions, so ``Pi g = g`` and the layer returns
    ``grad_z = sign * g``. The perturbation point carries the goal: descending
    the decision loss means stepping along ``-sign * dL_ds``, which recovers
    Vlastelica's ``(s(z + lam dL) - s(z))/lam`` at ``minimize`` and its
    reflection at ``maximize``.

    The scalar this returns is a carrier, not a loss value. Its gradient is the
    method's own update; the number itself is ``(s * w).sum()`` and it takes the
    sign of the VJP track's covector, which is the negation of the Jacobian
    track's (:func:`~._cotangent.cotangent`). Log the decision regret if you want
    a curve that descends.
    """

    def __init__(self, layer: Any, lam: float = 10.0, reduction: Reduction = "sum"):
        super().__init__()
        self.layer = layer
        self.lam = float(lam)
        self.reduction = reduction

    def forward(
        self,
        z_hat: torch.Tensor,
        z_true: torch.Tensor,
        s_true: torch.Tensor,
        dL_ds: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        d = z_true if dL_ds is None else dL_ds
        sign = goal_sign(self.layer.solver.goal)  # min -> -1, max -> +1
        s0 = _vectorize_pt(self.layer.solver, z_hat)
        s1 = _vectorize_pt(self.layer.solver, z_hat - sign * self.lam * d)
        g = (s0 - s1) / self.lam
        s = self.layer(z_hat)
        w = cotangent(self.layer, sign * g)  # routes to sign * g
        per = (s * w).reshape(z_hat.shape[0], -1).sum(-1)
        return reduce_loss(per, self.reduction)


class EbRFY(nn.Module):
    """Fenchel-Young as an EbR configuration.

    ``g = s_true - E_k[s(z_hat + sigma eps_k)]``.

    This loss carries the perturb-and-MAP ``g`` through whatever configuration
    ``layer`` is. On the entropic key ``fyent`` (``metric="auto"`` on a
    ``LogEntropyLP``) it reproduces entropic FY. On a euclidean
    projector over the equality block ``g`` is left unchanged
    (feasible-difference) -- which the euclidean key ``fy`` is not: ``fy`` ships
    ``omega_eq = omega_ub = 1.0``, the strict Euclidean ``(-I, I, I)`` it shares
    with ``sparsemax``, whose ``F`` carries the vertex's tight bound rows. Pass
    ``omega_ub=0.0`` for the pass-through reading.
    """

    def __init__(
        self,
        layer: Any,
        num_samples: int = 10,
        sigma: float = 0.1,
        reduction: Reduction = "sum",
    ):
        super().__init__()
        self.layer = layer
        self.num_samples = int(num_samples)
        self.sigma = float(sigma)
        self.reduction = reduction

    def forward(
        self,
        z_hat: torch.Tensor,
        s_true: torch.Tensor,
        eps: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        K, B, n = self.num_samples, z_hat.shape[0], z_hat.shape[1]
        if eps is None:
            eps = torch.randn(K, B, n, dtype=z_hat.dtype, device=z_hat.device)
        pert = (z_hat.detach().unsqueeze(0) + self.sigma * eps).reshape(-1, n)
        mean_sol = _vectorize_pt(self.layer.solver, pert).reshape(K, B, n).mean(0)
        g = s_true - mean_sol
        s = self.layer(z_hat)
        per = (s * cotangent(self.layer, g)).reshape(B, -1).sum(-1)  # routes to g
        return reduce_loss(per, self.reduction)


class EbRIMLE(nn.Module):
    """IMLE (Niepert et al., perturb-and-MAP) as the euclidean corner.

    ``g = E_k[s(z_hat - xi_k)] - E_k[s(z_hat + beta*dy - xi_k)]`` with the target
    direction ``dy = 1 - 2 s_true``; a difference of two perturbed-solution
    means, hence in ``ker(F_eq)``.

    The scalar this returns is a carrier, not a loss value. Its gradient is the
    method's own update; the number itself is ``(s * w).sum()`` and it takes the
    sign of the VJP track's covector, which is the negation of the Jacobian
    track's (:func:`~._cotangent.cotangent`). Log the decision regret if you want
    a curve that descends.
    """

    def __init__(
        self,
        layer: Any,
        num_samples: int = 10,
        beta: float = 10.0,
        reduction: Reduction = "sum",
    ):
        super().__init__()
        self.layer = layer
        self.num_samples = int(num_samples)
        self.beta = float(beta)
        self.reduction = reduction

    def forward(
        self,
        z_hat: torch.Tensor,
        s_true: torch.Tensor,
        noise: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        K, B, n = self.num_samples, z_hat.shape[0], z_hat.shape[1]
        if noise is None:
            noise = torch.randn(K, B, n, dtype=z_hat.dtype, device=z_hat.device)
        zb = z_hat.detach().unsqueeze(0)
        dy = (1 - 2 * s_true) / B  # target direction (batch-normalised)
        base = (
            _vectorize_pt(self.layer.solver, (zb - noise).reshape(-1, n))
            .reshape(K, B, n)
            .mean(0)
        )
        tgt = (
            _vectorize_pt(
                self.layer.solver, (zb + self.beta * dy - noise).reshape(-1, n)
            )
            .reshape(K, B, n)
            .mean(0)
        )
        g = tgt - base  # perturb-and-MAP update, in ker(F_eq)
        s = self.layer(z_hat)
        per = (s * cotangent(self.layer, g)).reshape(B, -1).sum(-1)  # routes to g
        return reduce_loss(per, self.reduction)
