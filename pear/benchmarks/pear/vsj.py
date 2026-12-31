"""VSJ backends over PEAR's *unchanged* OSQP forward, for the clean benchmark.

The matched arm applies the library's Eq.14 to prediction error and retains
PEAR's native mask, scalar-H ridge convention, and nonlinear NI wrapper. It is
not a claim that normal injection is a fixed linear Jacobian. Native three-tuple
arms use the actual VSJ regularized-decision-loss VJP and native VSJ certificate
rows. Neither of those paths calls PEAR's backward or its gradient helper.
The distinct VJP-composition arm explicitly projects PEAR's native update
(including NI), with no additional prior multiplication.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.autograd.function import once_differentiable

import benchmarks.pear.library  # noqa: F401  (the vsj library)
from vsj import Program
from vsj.layers.vsj.autograd import VSJLayerFnv1
from vsj.layers.vsj.configuration import VSJConfiguration
from vsj.layers.vsj.params.projector import (
    certificate_D, effect_covector, relaxation_D,
)

from benchmarks.pear.clean_config import CURVATURE, DELTA, EPSILON, INJECTION, RIDGE
from benchmarks.pear.weight_rows import WEIGHT_MODES, replaced_rows


@dataclass(frozen=True)
class State:
    cost: bytes
    point: np.ndarray
    dual: np.ndarray
    native_mask: np.ndarray


class ForwardProgram(Program):
    """Use an initialized native PEAR solver; keep certificates per occurrence."""

    equality_dual_is_weightable = False

    def __init__(self, native):
        self.native = native
        n = native.n_vars
        m = native.A_dense.shape[0] - n
        if (
            native.model_sense != -1
            or native.forward_smoothing != CURVATURE
            or np.any(native.eq_mask)
            or not np.isneginf(native.l[:m]).all()
            or not np.array_equal(native.A_dense[m:], np.eye(n))
        ):
            raise ValueError("This adapter requires the maximizing, box-bounded LP")
        self.A_ub = native.A_dense[:m].copy()
        self.b_ub = native.u[:m].copy()
        self.bounds = np.column_stack((native.l[m:], native.u[m:]))
        self.states = deque()
        self.self_certificate = self._certificate
        super().__init__(fn=self._solve, goal="maximize")

    def _solve(self, cost):
        cost = np.asarray(cost, dtype=np.float64)
        self.native.prob.update(q=-cost)
        result = self.native.prob.solve()
        if (
            result.info.status_val not in (1, 2, 7)
            or result.x is None
            or result.y is None
            or not np.isfinite(result.x).all()
            or not np.isfinite(result.y).all()
        ):
            raise RuntimeError(f"Invalid native OSQP forward: {result.info.status}")
        point, dual = result.x.copy(), result.y.copy()
        z = self.native.A_dense @ point
        mask = ((z - self.native.l) < -dual) | ((self.native.u - z) < dual)
        mask |= self.native.eq_mask
        self.states.append(State(cost.tobytes(), point, dual, mask))
        return point

    def pop_state(self, cost):
        state = self.states.popleft()
        if state.cost != np.asarray(cost, dtype=np.float64).tobytes():
            raise RuntimeError("Certificates must follow forward occurrence order")
        return state

    def _certificate(self, cost, point):
        state = self.pop_state(cost)
        m = len(self.b_ub)
        return (
            state.point,
            None,
            np.maximum(state.dual[:m], 0.0),
            np.maximum(-state.dual[m:], 0.0),
            np.maximum(state.dual[m:], 0.0),
        )


@dataclass(frozen=True)
class KnapsackConfiguration(VSJConfiguration):
    """Explicit independent diagonal P/M, with the library's unchanged Eq.14.

Holding P fixed must not silently use the generic default P=M^-1 when M is
changed. Supplying both diagonals also avoids a gratuitous dense 100x100 prior.
"""

    entropy_metric: bool = False
    metric_style: str = "curvature"
    prior_style: str = "curvature"
    prior_matrix: np.ndarray | None = None
    capacity_mu_scale: float = 1.0
    weight_mode: str = "adaptive"
    permutation_seed: int | None = None

    def metric_and_prior(self, c, s):
        point = s.detach().reshape(-1, s.shape[-1]).to(torch.float64)
        prior = torch.full_like(point, 1.0 / CURVATURE)
        inverse = point.clamp_min(0.01) / CURVATURE if self.entropy_metric else prior
        if self.metric_style == "entropy_normalized":
            shape = point.clamp_min(0.01)
            inverse = prior * shape / shape.mean(dim=-1, keepdim=True)
        elif self.metric_style == "box":
            # Symmetric treatment of both bounds, unlike one-sided entropy.
            bounded = point.clamp(0.0, 1.0)
            shape = (bounded * (1.0 - bounded)).clamp_min(0.01)
            inverse = prior * shape / shape.mean(dim=-1, keepdim=True)
        elif self.metric_style == "capacity":
            # Unit-row-normalized capacity pressure; no target/test quantities.
            rows = self.solver.A_ub
            normalized = rows / np.linalg.norm(rows, axis=1, keepdims=True)
            pressure = np.square(normalized).sum(axis=0)
            shape = 1.0 / np.maximum(pressure, 1e-12)
            shape /= shape.mean()
            inverse = prior * torch.as_tensor(shape, device=point.device, dtype=point.dtype)
        if self.prior_style == "box":
            bounded = point.clamp(0.0, 1.0)
            shape = (bounded * (1.0 - bounded)).clamp_min(0.01)
            prior = prior * shape / shape.mean(dim=-1, keepdim=True)
        elif self.prior_style == "capacity_coupled":
            # Both matrices must be dense for the library's exact w @ (Pi P).
            prior = torch.as_tensor(self.prior_matrix, device=point.device, dtype=point.dtype)
            prior = prior.unsqueeze(0).expand(len(point), -1, -1)
            inverse = torch.diag_embed(inverse)
        return inverse, prior


    def active_rows(self, c, s, minv, constraints=None):
        if self.weight_mode == "adaptive" and self.capacity_mu_scale == 1.0:
            return super().active_rows(c, s, minv, constraints)
        if constraints is not None or self.omega_ub is not None:
            raise ValueError("Group mu requires native adaptive knapsack certificates")
        n = c.shape[-1]
        own = self.constraints(n)
        certificates = self.certificates(c.detach().cpu().numpy().reshape(-1, n), s, n)
        rows = [group_weighted_rows(cert, own, self.mu, self.capacity_mu_scale)
                for cert in certificates]
        if self.weight_mode != "adaptive":
            rows = [replaced_rows(F, d, cert, own, self) for (F, d), cert in zip(rows, certificates)]
        widest = max(len(F) for F, _ in rows)
        packed = np.zeros((len(rows), widest, n + 1))
        packed[..., -1] = 1.0
        for index, (F, d) in enumerate(rows):
            packed[index, :len(F), :-1] = F
            packed[index, :len(F), -1] = d
        tensor = torch.as_tensor(packed, dtype=torch.float64, device=c.device)
        return None, tensor[..., :-1], tensor[..., -1]


def group_weighted_rows(certificate, constraints, mu, capacity_scale):
    """Change only the mu term of capacity rows, not their measured slack.

certificate_D still supplies the native selection, normalization and bounds.
Knapsack has no equality block, so kept capacity rows precede all bound rows.
"""
    F, d = certificate_D(certificate, constraints, mu)
    if capacity_scale == 1.0:
        return F, d
    A_eq, _, A, b, _, _ = constraints
    if A_eq is not None:
        raise ValueError("This group weighting is for inequality-only knapsack")
    point, _, dual, _, _ = certificate
    scales = np.linalg.norm(A, axis=1)
    safe = np.where(scales > 0, scales, 1.0)
    slack = np.maximum(b - A @ point, 0.0) / safe
    dual = dual * scales
    original = relaxation_D(dual, slack, mu)
    keep = np.isfinite(original) & (scales > 0)
    count = int(keep.sum())
    d[:count] = relaxation_D(dual, slack, mu * capacity_scale)[keep]
    finite = np.isfinite(d)
    return F[finite], d[finite]


def inject_removed_component(projected, prior_only, strength):
    """PEAR-style norm ratio on the native loss signal; an explicit hybrid.

With adaptive damping the removed component is not an orthogonal normal.
Operate per example before batch/outer-loss scaling. No clipping or epsilon
gradient is silently added; zero strength preserves the input exactly.
"""
    if strength == 0.0:
        return projected
    removed = prior_only - projected
    ratio = strength * torch.linalg.vector_norm(projected, dim=-1, keepdim=True) / (
        torch.linalg.vector_norm(removed, dim=-1, keepdim=True) + DELTA
    )
    return projected + ratio * removed


def pear_source_update(error, mask, A, strength=None):
    """Keep released PEAR unchanged, except a declared source NI ablation.

At strength zero with active rows, remove NI without enabling the upstream
NI-off epsilon branch. Empty-row, clipping and nonfinite fallback stay native.
"""
    from pyepo.func.utils import cholesky_solve_with_fallback, compute_projection_gradient

    if strength != 0.0 or not mask.any():
        return compute_projection_gradient(
            error, mask, A, 1.0 / CURVATURE, EPSILON, regularization=RIDGE,
            ni_eta=INJECTION if strength is None else strength, ni_delta=DELTA,
        )
    rows = A[mask]
    multipliers = cholesky_solve_with_fallback(rows @ rows.T, rows @ error, regularization=RIDGE)
    gradient = np.clip((error - rows.T @ multipliers) / CURVATURE, -1e6, 1e6)
    return gradient if np.isfinite(gradient).all() else EPSILON * error


def matched_rows(program, prediction):
    """Native row representation; D=rho/lambda I matches ridge on FF^T."""
    costs = prediction.detach().cpu().numpy().reshape(-1, prediction.shape[-1])
    rows = [
        program.native.A_dense[program.pop_state(cost).native_mask]
        for cost in costs
    ]
    widest = max(len(row) for row in rows)
    packed = np.zeros((len(rows), widest, prediction.shape[-1] + 1))
    packed[:, :, -1] = 1.0  # padded zero rows contribute nothing
    has_rows = []
    for i, row in enumerate(rows):
        packed[i, : len(row), :-1] = row
        packed[i, : len(row), -1] = RIDGE / CURVATURE
        has_rows.append(bool(len(row)))
    tensor = torch.as_tensor(packed, device=prediction.device, dtype=torch.float64)
    return tensor[:, :, :-1], tensor[:, :, -1], torch.tensor(
        has_rows, device=prediction.device, dtype=torch.bool
    )


def matched_update(error, F, d, has_rows):
    """Independent VSJ base action plus the explicitly retained native wrapper."""
    inverse = torch.full_like(error, 1.0 / CURVATURE)
    tangent = effect_covector(None, F, d, inverse, inverse, error)
    normal = inverse * error - tangent
    ratio = INJECTION * torch.linalg.vector_norm(tangent, dim=-1) / (
        torch.linalg.vector_norm(normal, dim=-1) + DELTA
    )
    gradient = torch.where(
        has_rows[:, None],
        tangent + ratio[:, None] * normal,
        tangent + EPSILON * error,
    ).clamp(-1e6, 1e6)
    finite = torch.isfinite(gradient).all(dim=-1, keepdim=True)
    return torch.where(finite, gradient, EPSILON * error)


class MatchedFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, prediction, target, configuration):
        configuration.solve(prediction, None, None, None, None, {})
        F, d, has_rows = matched_rows(configuration.solver, prediction)
        ctx.save_for_backward(prediction, target, F, d, has_rows)
        return 0.5 * (prediction - target).square().sum(-1).mean()

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        prediction, target, F, d, has_rows = ctx.saved_tensors
        # Native subtraction is float32 before the float64 projection.
        error = (prediction - target).to(torch.float64)
        gradient = matched_update(error, F, d, has_rows).to(prediction.dtype)
        return gradient * grad_output / len(prediction), None, None


class NativeVJPFunction(torch.autograd.Function):
    """Section4.2: Pi acts on an update, not Pi-transpose on a loss covector.

The supplied update is either the released PEAR backward (NI included) or
10*(prediction-target). This intentionally composes the native method rather
than pretending to independently recover it. Only one forward solve is made.
"""

    @staticmethod
    def forward(ctx, prediction, target, module):
        configuration = module.configuration
        decision, _ = configuration.solve(prediction, None, None, None, None, {})
        ctx.native_masks = [state.native_mask for state in module.program.states]
        inverse, prior = configuration.metric_and_prior(prediction, decision)
        _, F, d = configuration.active_rows(prediction, decision, inverse)
        ctx.module = module
        ctx.save_for_backward(prediction, target, inverse, prior, F, d)
        return 0.5 * (prediction - target).square().sum(-1).mean()

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        prediction, target, inverse, prior, F, d = ctx.saved_tensors
        error = prediction - target
        if ctx.module.arm.vjp_source == "pear":
            error_np = error.detach().cpu().numpy()
            updates = np.empty_like(error_np)
            for index, (row, mask) in enumerate(zip(error_np, ctx.native_masks)):
                updates[index] = pear_source_update(
                    row, mask, ctx.module.program.native.A_dense, ctx.module.arm.source_ni,
                )
            update = torch.as_tensor(updates, dtype=torch.float64, device=prediction.device)
        else:
            update = error.to(torch.float64) / CURVATURE
        gradient = effect_covector(None, F, d, inverse, prior, update, track="vjp")
        strength = ctx.module.arm.vjp_strength
        if strength != 1.0:
            # Explicit hybrid update, not claimed to be a single Eq.14 recovery.
            gradient = strength * gradient + (1.0 - strength) * update
        return gradient.to(prediction.dtype) * grad_output / len(prediction), None, None


class NativeSignalFunction(torch.autograd.Function):
    """Native decision-loss NI hybrid, or the separately labelled error bridge."""

    @staticmethod
    def forward(ctx, prediction, target, module):
        decision, _ = module.configuration.solve(prediction, None, None, None, None, {})
        ctx.module = module
        ctx.save_for_backward(prediction, target.detach(), decision)
        if module.arm.signal == "prediction_error":
            return 0.5 * (prediction - target).square().sum(-1).mean()
        return (0.5 * CURVATURE * decision.square().sum(-1) - (decision * target).sum(-1)).mean()

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        prediction, target, decision = ctx.saved_tensors
        module = ctx.module
        w = prediction - target if module.arm.signal == "prediction_error" else CURVATURE * decision - target
        w = w.to(torch.float64)
        inverse, prior = module.configuration.metric_and_prior(prediction, decision)
        incidence, F, d = module.configuration.active_rows(prediction, decision, inverse)
        projected = effect_covector(incidence, F, d, inverse, prior, w)
        prior_only = (w.unsqueeze(-2) @ prior).squeeze(-2) if prior.ndim == 3 else prior * w
        gradient = inject_removed_component(projected, prior_only, module.arm.ni_strength)
        module.diagnostics = {
            "mean_base_update_norm": float(projected.norm(dim=-1).mean()),
            "mean_removed_component_norm": float((prior_only - projected).norm(dim=-1).mean()),
            "mean_injection_norm": float((gradient - projected).norm(dim=-1).mean()),
        }
        return gradient.to(prediction.dtype) * grad_output / len(prediction), None, None


class VSJLoss(nn.Module):
    def __init__(self, native, arm):
        super().__init__()
        if arm.metric_style not in ("curvature", "box", "capacity", "entropy_normalized"):
            raise ValueError("Unknown backward metric style")
        if arm.entropy_metric and arm.metric_style != "curvature":
            raise ValueError("Choose one backward metric, not two")
        if not 0.0 <= arm.vjp_strength <= 1.0 or not 0.0 <= arm.prediction_anchor <= 1.0:
            raise ValueError("Update mixture weights must be in [0,1]")
        if arm.vjp_strength != 1.0 and arm.backward != "vjp":
            raise ValueError("Update interpolation is only supported for VJP compositions")
        if arm.prediction_anchor and arm.backward != "adaptive":
            raise ValueError("Prediction anchoring is only supported for adaptive regret VSJ")
        if arm.backward == "matched" and (arm.entropy_metric or arm.metric_style != "curvature"):
            raise ValueError("The matched control must retain its original geometry")
        if arm.prior_style not in ("curvature", "box", "capacity_coupled"):
            raise ValueError("Unknown independent prior style")
        if not np.isfinite(arm.ni_strength) or not 0 <= arm.ni_strength <= 1:
            raise ValueError("Native NI strength must be finite and in [0,1]")
        if arm.source_ni is not None and (not np.isfinite(arm.source_ni) or not 0 <= arm.source_ni <= 1):
            raise ValueError("Source NI strength must be finite and in [0,1]")
        if arm.source_ni is not None and (arm.backward != "vjp" or arm.vjp_source != "pear"):
            raise ValueError("Source NI only applies to the PEAR-input VJP")
        if arm.prior_style != "curvature" and arm.backward != "adaptive":
            raise ValueError("Independent prior search is native adaptive only; VJP ignores P")
        if arm.signal not in ("decision", "prediction_error"):
            raise ValueError("Unknown native signal")
        if (arm.ni_strength or arm.signal != "decision") and (arm.backward != "adaptive" or arm.prediction_anchor):
            raise ValueError("Native NI/signal variants require adaptive VSJ without an anchor")
        if not np.isfinite(arm.capacity_mu_scale) or arm.capacity_mu_scale <= 0:
            raise ValueError("Capacity mu scale must be positive and finite")
        if arm.capacity_mu_scale != 1.0 and arm.backward not in ("adaptive", "vjp"):
            raise ValueError("Capacity mu scale only applies to adaptive weights")
        weight_mode = getattr(arm, "weight_mode", "adaptive")
        if weight_mode not in WEIGHT_MODES:
            raise ValueError("Unknown weight mode")
        if weight_mode != "adaptive" and (arm.backward != "adaptive" or arm.ni_strength or arm.signal != "decision"
                                          or arm.prediction_anchor):
            raise ValueError("Weight modes replace only the weights of the adaptive backward")
        self.arm = arm
        self.diagnostics = {}
        self.program = ForwardProgram(native)
        prior_matrix = None
        if arm.prior_style == "capacity_coupled":
            rows = self.program.A_ub
            rows = rows / np.linalg.norm(rows, axis=1, keepdims=True)
            prior_matrix = np.linalg.inv(np.eye(native.n_vars) + rows.T @ rows)
            prior_matrix *= native.n_vars / (CURVATURE * np.trace(prior_matrix))
        self.configuration = KnapsackConfiguration(
            solver=self.program,
            metric=CURVATURE * np.eye(native.n_vars),
            omega_eq=1.0,
            omega_ub=1.0 if arm.backward in ("matched", "strict") else None,
            mu=arm.mu,
            entropy_metric=arm.entropy_metric,
            metric_style=arm.metric_style,
            prior_style=arm.prior_style,
            prior_matrix=prior_matrix,
            capacity_mu_scale=arm.capacity_mu_scale,
            weight_mode=weight_mode,
            permutation_seed=getattr(arm, "permutation_seed", None),
        )

    def forward(self, prediction, target):
        if self.program.states:
            raise RuntimeError("One forward/backward pair at a time is required")
        if self.arm.backward == "matched":
            return MatchedFunction.apply(prediction, target, self.configuration)
        if self.arm.backward == "vjp":
            return NativeVJPFunction.apply(prediction, target, self)
        if self.arm.ni_strength or self.arm.signal != "decision":
            return NativeSignalFunction.apply(prediction, target, self)
        decision = VSJLayerFnv1.apply(prediction, self.configuration)
        regularizer = 0.5 * CURVATURE * decision.square().sum(-1)
        value = (regularizer - (decision * target.detach()).sum(-1)).mean()
        if self.arm.prediction_anchor:
            anchor = 0.5 / CURVATURE * (prediction - target.detach()).square().sum(-1).mean()
            weight = self.arm.prediction_anchor
            return (1.0 - weight) * value + weight * anchor
        return value