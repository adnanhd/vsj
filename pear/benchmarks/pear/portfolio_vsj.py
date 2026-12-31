"""Mean-only portfolio VSJ over the released PEAR OSQP forward.

For the *already shifted* predicted covariance C = L L^T + 1e-6 I, let
H = risk_aversion C. Eq.14 is Pi = I - Minv F^T (F Minv F^T + D)^-1 F
and J = Pi P. The positive covariance prior is P = H^-1: the forward QP
minimizes .5 s^T H s - mu_pred^T s, not +mu_pred^T s.

``matched`` uses M = H, P = H^-1, F = [1^T; diag(native_active_mask)],
D = schur_reg I on ALL n+1 rows (including zero padded rows and equality),
and the covector mu_pred - mu_true. Its independent Schur implementation
deliberately preserves PEAR's operation order and input dtype. Evaluating the
same formula through a float64 dense Jacobian need not reproduce float32
near-vertex cancellation or an Adam trajectory. There is no NI or clipping
inside the native portfolio backward.

``native`` instead uses the decision-loss covector w = H s - mu_true and
P^T Pi^T w. H, s and all geometry are detached; this is NOT differentiation
through true covariance, predicted covariance, or the full risk estimator.
Its displayed loss is mean(.5 s^T H s - mu_true^T s). ``vjp`` applies Pi on
the LEFT of the original PEAR backward, whose update is already mean-scaled;
there is no further prior or batch division. Both use the library in float64,
pin the budget equality at D=0, and weight lower-bound rows -e_i by
D_i = (max(s_i, 0) + mu) / max(-y[i+1], 0), omitting zero duals. There are
no implicit upper bounds. At mu=0 this is a hard/near-hard certificate, not
PEAR's ridge convention. Only ``native`` may add the explicitly nonlinear NI
hybrid; it is not claimed as a PEAR feature or a fixed Jacobian.

The original autograd forward is called verbatim with native solver settings.
A scoped OSQP.solve observer wraps the *currently installed* solve (including
external guards), then copies its result per occurrence onto that autograd
context. Nothing is keyed by cost or shared between outstanding graphs.
osqp_workers must be 0. Calls through this adapter are serialized, but the
scoped class patch still requires no unrelated concurrent OSQP solves in the
same process. No upstream import, data load, training, or file write occurs
at module import. ``pear`` delegates unchanged to the supplied native module;
its solver auditing remains the caller's responsibility.
"""

from __future__ import annotations

import importlib
import math
from collections import Counter
from dataclasses import dataclass
from threading import RLock, get_ident
from unittest.mock import patch

import numpy as np
import osqp
import torch
from torch import nn
from torch.autograd.function import once_differentiable

import benchmarks.pear.library  # noqa: F401  (the vsj library)
from vsj.layers.vsj.params.projector import certificate_D, effect_covector

__all__ = ["PortfolioVSJLoss", "matched_update", "matched_rows", "build_rows",
           "build_metric_and_prior"]

ENTROPY_FLOOR = 1e-6
_FORWARD_LOCK = RLock()
_METRICS = {"covariance", "diagonal", "identity", "entropy", "risk_entropy", "log_barrier"}
_PRIORS = _METRICS


def _finite(label, *values):
    for value in values:
        valid = (bool(torch.isfinite(value).all()) if isinstance(value, torch.Tensor)
                 else bool(np.isfinite(value).all()))
        if not valid:
            raise ValueError(f"Nonfinite {label}; no fallback update is permitted")


def _nonnegative(label, value):
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{label} must be finite and nonnegative")


@dataclass(frozen=True)
class _Arm:
    family: str
    mu: float
    metric: str
    prior: str
    ni: float

    @classmethod
    def read(cls, arm):
        # lr/name and experiment policy belong to the caller, not this loss.
        result = cls(arm.family, float(arm.mu), arm.metric, arm.prior, float(arm.ni))
        if result.family not in {"pear", "matched", "native", "vjp"}:
            raise ValueError("Unknown portfolio family")
        if result.metric not in _METRICS or result.prior not in _PRIORS:
            raise ValueError("Unknown portfolio metric/prior")
        _nonnegative("mu", result.mu)
        _nonnegative("ni", result.ni)
        if result.family in {"pear", "matched"} and (
            result.mu != 0 or result.metric != "covariance"
            or result.prior != "covariance" or result.ni != 0
        ):
            raise ValueError("pear/matched require mu=ni=0 and covariance metric/prior")
        if result.family != "native" and result.ni != 0:
            raise ValueError("NI is only an explicit native VSJ nonlinear hybrid")
        if result.family == "vjp" and result.prior != "covariance":
            raise ValueError("VJP ignores the prior; only covariance may be specified")
        return result


@dataclass(frozen=True)
class _Solve:
    x: np.ndarray
    y: np.ndarray
    status: int


def _validate_batch(mu_pred, mu_true, cov_pred):
    if mu_pred.ndim != 2 or min(mu_pred.shape) == 0:
        raise ValueError("Expected a nonempty (batch, assets) prediction")
    b, n = mu_pred.shape
    if mu_true.shape != mu_pred.shape or cov_pred.shape != (b, n, n):
        raise ValueError("Prediction, target and covariance shapes disagree")
    if mu_pred.dtype not in (torch.float32, torch.float64):
        raise ValueError("The native Schur kernel requires float32 or float64")
    if any(t.dtype != mu_pred.dtype or t.device != mu_pred.device
           for t in (mu_true, cov_pred)):
        raise ValueError("Inputs must share dtype and device")
    _finite("portfolio inputs", mu_pred, mu_true, cov_pred)


@torch.no_grad()
def matched_rows(active_mask, schur_reg=1e-8, *, dtype=torch.float64):
    """Padded native F and diagonal D for an explicit Eq.14 reference.

    The +e_i orientation matches native arithmetic; flipping any bound row
    together with its multiplier gives the same mathematical operator.
    """
    _nonnegative("schur_reg", schur_reg)
    if active_mask.ndim != 2 or active_mask.dtype != torch.bool:
        raise ValueError("Expected a batched boolean native mask")
    b, n = active_mask.shape
    rows = torch.zeros(b, n + 1, n, dtype=dtype, device=active_mask.device)
    rows[:, 0] = 1
    rows[:, 1:] = torch.diag_embed(active_mask.to(dtype))
    return rows, torch.full((b, n + 1), schur_reg, dtype=dtype, device=rows.device)


@torch.no_grad()
def matched_update(mu_pred, mu_true, cov_pred, active_mask,
                   risk_aversion=2., schur_reg=1e-8):
    """Independent Eq.14 specialization, returning an ALREADY mean-scaled update.

    cov_pred is L L^T + 1e-6 I, not L and not an unshifted covariance. Do not
    replace these vector solves/reductions with inverse @ error or a dense
    projector: that changes native finite arithmetic on ill-conditioned faces.
    No native backward/helper is called here, even for an empty active mask.
    """
    _validate_batch(mu_pred, mu_true, cov_pred)
    if (active_mask.shape != mu_pred.shape or active_mask.dtype != torch.bool
            or active_mask.device != mu_pred.device):
        raise ValueError("Invalid native active mask")
    if not math.isfinite(risk_aversion) or risk_aversion <= 0:
        raise ValueError("risk_aversion must be positive and finite")
    _nonnegative("schur_reg", schur_reg)
    b, n = mu_pred.shape
    dtype, device = mu_pred.dtype, mu_pred.device

    error = mu_pred - mu_true
    hessian = risk_aversion * cov_pred
    factor = torch.linalg.cholesky(hessian)
    inverse_error = torch.cholesky_solve(error.unsqueeze(2), factor).squeeze(2)
    eye = torch.eye(n, device=device, dtype=dtype).unsqueeze(0).expand(b, -1, -1)
    inverse = torch.cholesky_solve(eye, factor)
    ones = torch.ones(n, device=device, dtype=dtype).unsqueeze(0).expand(b, -1)
    inverse_ones = torch.bmm(inverse, ones.unsqueeze(2)).squeeze(2)

    mask = active_mask.to(dtype)
    masked_inverse = mask.unsqueeze(2) * inverse
    masked_ones = mask * inverse_ones
    masked_error = mask * inverse_error
    equality_gram = (inverse_ones * ones).sum(dim=1)
    bound_gram = masked_inverse * mask.unsqueeze(1)

    schur = torch.zeros(b, n + 1, n + 1, device=device, dtype=dtype)
    schur[:, 0, 0] = equality_gram
    schur[:, 0, 1:] = masked_ones
    schur[:, 1:, 0] = masked_ones
    schur[:, 1:, 1:] = bound_gram
    schur = schur + schur_reg * torch.eye(n + 1, device=device, dtype=dtype).unsqueeze(0)
    rhs = torch.zeros(b, n + 1, device=device, dtype=dtype)
    rhs[:, 0] = (inverse_error * ones).sum(dim=1)
    rhs[:, 1:] = masked_error
    weights = torch.linalg.solve(schur, rhs.unsqueeze(2)).squeeze(2)
    equality_weight = weights[:, 0].unsqueeze(1)
    bound_weights = weights[:, 1:]
    normal = equality_weight * ones + mask * bound_weights
    projected = inverse_error - torch.bmm(inverse, normal.unsqueeze(2)).squeeze(2)
    update = projected / b
    _finite("matched update", update)
    return update


def build_rows(point, dual, mu=0.):
    """One OSQP occurrence -> library float64 (F, d), pinned budget/lower bounds.

    point and dual are the original unrounded OSQP x/y; y has n+1 entries.
    Zero-priced inequalities are omitted, including a zero-slack zero-dual
    row at mu=0. Equality is always present regardless of its signed dual.
    """
    _nonnegative("mu", mu)
    point, dual = np.asarray(point, dtype=np.float64), np.asarray(dual, dtype=np.float64)
    if point.ndim != 1 or point.size == 0 or dual.shape != (point.size + 1,):
        raise ValueError("Expected OSQP x=(n,), y=(n+1,)")
    _finite("OSQP certificate", point, dual)
    n = point.size
    lower_dual = np.maximum(-dual[1:], 0.)
    priced = lower_dual > 0
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        relaxation = (np.maximum(point[priced], 0.) + mu) / lower_dual[priced]
    # Do not silently lose a positively priced row to floating-point overflow.
    _finite("certificate relaxation", relaxation)
    constraints = (np.ones((1, n)), np.ones(1), None, None,
                   np.zeros(n), np.full(n, np.inf))
    certificate = (point, dual[:1], None, lower_dual, np.zeros(n))
    rows, d = certificate_D(certificate, constraints, mu, omega_eq=1.)
    _finite("certificate rows", rows, d)
    return rows, d


def _batch_rows(states, mu, device):
    values = [build_rows(state.x, state.y, mu) for state in states]
    width = max(len(rows) for rows, _ in values)
    rows = np.zeros((len(states), width, states[0].x.size))
    d = np.ones((len(states), width))  # Only *zero padding* has arbitrary D=1.
    for i, (own_rows, own_d) in enumerate(values):
        rows[i, :len(own_rows)] = own_rows
        d[i, :len(own_d)] = own_d
    return (torch.as_tensor(rows, dtype=torch.float64, device=device),
            torch.as_tensor(d, dtype=torch.float64, device=device))


@torch.no_grad()
def build_metric_and_prior(cov_pred, point, risk_aversion=2.,
                           metric="covariance", prior="covariance"):
    """Dense float64 (Minv, P), with independently trace-normalized alternatives.

    cov_pred is the already shifted native covariance. H is multiplied in its
    native dtype, THEN promoted to double. ``diagonal`` means diag(1/diag(H)),
    not diag(diag(H^-1)). Let E=diag(max(s, 1e-6)); ``entropy`` uses E and
    ``risk_entropy`` uses E^(1/2) H^-1 E^(1/2). ``log_barrier`` uses E^2,
    the inverse Hessian of the lower-bound barrier -sum(log(s)); there are no
    upper-bound terms. All six choices are available independently for Minv
    and the positive prior P. Each alternative is scaled to trace(H^-1), per
    sample. Changing Minv alone never changes P. The floor is numerical and
    fixed across candidates, not an additional searched temperature.
    """
    if metric not in _METRICS or prior not in _PRIORS:
        raise ValueError("Unknown portfolio metric/prior")
    if not math.isfinite(risk_aversion) or risk_aversion <= 0:
        raise ValueError("risk_aversion must be positive and finite")
    if point.ndim != 2 or min(point.shape) == 0:
        raise ValueError("Expected nonempty batched decisions")
    b, n = point.shape
    if cov_pred.shape != (b, n, n) or cov_pred.device != point.device:
        raise ValueError("Covariance/decision shapes or devices disagree")
    _finite("geometry", cov_pred, point)
    hessian = (risk_aversion * cov_pred.detach()).to(torch.float64)
    if not torch.allclose(hessian, hessian.mT):
        raise ValueError("Predicted covariance must be symmetric")
    eye = torch.eye(n, dtype=torch.float64, device=point.device).expand(b, -1, -1)
    factor = torch.linalg.cholesky(hessian)  # Failure is fatal, never a fallback.
    inverse = torch.cholesky_solve(eye, factor)
    trace = inverse.diagonal(dim1=-2, dim2=-1).sum(-1)
    diagonal = torch.diag_embed(hessian.diagonal(dim1=-2, dim2=-1).reciprocal())

    def normalized(matrix):
        own_trace = matrix.diagonal(dim1=-2, dim2=-1).sum(-1)
        return matrix * (trace / own_trace)[:, None, None]

    alternatives = {"covariance": inverse, "diagonal": diagonal, "identity": eye}
    if {metric, prior} & {"entropy", "risk_entropy", "log_barrier"}:
        entropy = point.detach().to(torch.float64).clamp_min(ENTROPY_FLOOR)
        root = entropy.sqrt()
        alternatives["entropy"] = torch.diag_embed(entropy)
        alternatives["risk_entropy"] = root.unsqueeze(2) * inverse * root.unsqueeze(1)
        alternatives["log_barrier"] = torch.diag_embed(entropy.square())
    minv = inverse if metric == "covariance" else normalized(alternatives[metric])
    p = inverse if prior == "covariance" else normalized(alternatives[prior])
    _finite("metric/prior", minv, p)
    return minv, p


class _PortfolioFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, mu_pred, mu_true, cov_pred, module, arm):
        native = module.native
        ctx.module, ctx.arm, ctx.native_function = module, arm, module._native_function
        states = []
        owner = get_ident()
        with _FORWARD_LOCK:
            current_solve = osqp.OSQP.solve

            def capture(solver, *args, **kwargs):
                if get_ident() != owner:
                    raise RuntimeError("Concurrent OSQP solve during portfolio capture")
                result = current_solve(solver, *args, **kwargs)
                status = getattr(getattr(result, "info", None), "status_val", None)
                if status not in (1, 2, 7) or result.x is None or result.y is None:
                    raise RuntimeError(f"Invalid OSQP result/status: {status}")
                x, y = np.array(result.x, copy=True), np.array(result.y, copy=True)
                n = mu_pred.shape[1]
                if x.shape != (n,) or y.shape != (n + 1,):
                    raise RuntimeError("Invalid OSQP result shape")
                _finite("OSQP result", x, y)
                states.append(_Solve(x, y, int(status)))
                return result

            with patch.object(osqp.OSQP, "solve", capture):
                mse = ctx.native_function.forward(
                    ctx, mu_pred, mu_true, cov_pred, native.risk_aversion,
                    native.max_iter, native.schur_reg, native.osqp_workers,
                )
        if len(states) != len(mu_pred):
            raise RuntimeError("Expected exactly one OSQP result per batch occurrence")
        ctx.osqp_results = tuple(states)
        _finite("native forward loss", mse)
        module.diagnostics = {"family": arm.family, "batch_size": len(states),
                              "osqp_status_counts": dict(Counter(str(s.status) for s in states))}
        if arm.family != "native":
            return mse
        point = torch.as_tensor(np.stack([s.x for s in states]),
                                dtype=torch.float64, device=mu_pred.device)
        hessian = (native.risk_aversion * cov_pred).to(torch.float64)
        risk = .5 * (point * torch.bmm(hessian, point.unsqueeze(2)).squeeze(2)).sum(-1)
        value = (risk - (point * mu_true.to(torch.float64)).sum(-1)).mean().to(mu_pred.dtype)
        _finite("decision loss", value)
        return value

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        prediction, target, covariance, active_mask = ctx.saved_tensors
        arm, module = ctx.arm, ctx.module
        _finite("upstream gradient", grad_output)
        prior_only = projected = injection = None
        if arm.family == "matched":
            gradient = matched_update(prediction, target, covariance, active_mask,
                                      ctx.risk_aversion, ctx.schur_reg)
        else:
            point = torch.as_tensor(np.stack([s.x for s in ctx.osqp_results]),
                                    dtype=torch.float64, device=prediction.device)
            rows, d = _batch_rows(ctx.osqp_results, arm.mu, prediction.device)
            minv, prior = build_metric_and_prior(covariance, point, ctx.risk_aversion,
                                                arm.metric, arm.prior)
            if arm.family == "vjp":
                # The ORIGINAL backward already divides by batch size once.
                native_update = ctx.native_function.backward(ctx, torch.ones_like(grad_output))[0]
                _finite("native PEAR update", native_update)
                gradient = effect_covector(None, rows, d, minv, prior,
                                           native_update.to(torch.float64), track="vjp")
            else:
                hessian = (ctx.risk_aversion * covariance).to(torch.float64)
                w = torch.bmm(hessian, point.unsqueeze(2)).squeeze(2) - target.to(torch.float64)
                projected = effect_covector(None, rows, d, minv, prior, w)
                prior_only = (w.unsqueeze(1) @ prior).squeeze(1)
                _finite("VSJ components", w, projected, prior_only)
                gradient = projected
                injection = torch.zeros_like(projected)
                if arm.ni:
                    removed = prior_only - projected
                    ratio = arm.ni * projected.norm(dim=-1, keepdim=True) / (
                        removed.norm(dim=-1, keepdim=True) + 1e-6)
                    injection = ratio * removed
                    gradient = projected + injection
                gradient = gradient / len(prediction)
        _finite("portfolio update", gradient)
        result = gradient.to(prediction.dtype) * grad_output
        _finite("scaled portfolio gradient", result)
        diagnostics = {"family": arm.family, "batch_size": len(prediction),
                       "osqp_status_counts": dict(Counter(str(s.status) for s in ctx.osqp_results)),
                       "mean_update_norm": float(gradient.double().norm(dim=-1).mean()),
                       "ni_hybrid": bool(arm.ni)}
        if projected is not None:
            diagnostics.update(
                mean_base_update_norm=float(projected.norm(dim=-1).mean()),
                mean_removed_component_norm=float((prior_only - projected).norm(dim=-1).mean()),
                mean_injection_norm=float(injection.norm(dim=-1).mean()),
            )
        _finite("backward diagnostics", *(value for value in diagnostics.values() if isinstance(value, float)))
        module.diagnostics = diagnostics
        # No covariance/Cholesky-factor, target, or configuration gradients.
        return result, None, None, None, None


class PortfolioVSJLoss(nn.Module):
    """Wrap a native ProjectionLossTorch; forward(mu_pred, mu_true, L_pred).

    ``arm`` is any object with family/mu/metric/prior/ni/lr/name fields, not a
    particular configuration type. lr/name are caller-owned metadata. The
    diagnostics dict describes the most recent forward/backward, not a dataset
    score. Only first derivatives are supported for the custom VSJ arms.
    """

    def __init__(self, native, arm):
        super().__init__()
        self.native, self.arm = native, arm
        self.diagnostics = {}
        _Arm.read(arm)
        self._validate_native()
        # Resolve from the supplied instance so normal upstream imports and
        # independently loaded test modules both use THEIR original function.
        solvers = importlib.import_module(type(native).__module__)
        self._native_function = solvers.ProjectionLossTorchFunction

    def _validate_native(self):
        if self.native.osqp_workers != 0:
            raise ValueError("Portfolio capture requires osqp_workers=0")
        if not math.isfinite(self.native.risk_aversion) or self.native.risk_aversion <= 0:
            raise ValueError("risk_aversion must be positive and finite")
        _nonnegative("schur_reg", self.native.schur_reg)

    def forward(self, mu_pred, mu_true, L_pred):
        self._validate_native()
        arm = _Arm.read(self.arm)
        _validate_batch(mu_pred, mu_true, L_pred)
        if mu_pred.shape[1] != self.native.n_assets:
            raise ValueError("Prediction asset count differs from native solver")
        if arm.family == "pear":
            value = self.native(mu_pred, mu_true, L_pred)
            _finite("PEAR loss", value)
            self.diagnostics = {"family": "pear", "batch_size": len(mu_pred)}
            return value
        with torch.no_grad():
            covariance = torch.bmm(L_pred, L_pred.transpose(1, 2))
            covariance = covariance + 1e-6 * torch.eye(
                self.native.n_assets, device=covariance.device,
                dtype=covariance.dtype).unsqueeze(0)
        _finite("shifted covariance", covariance)
        return _PortfolioFunction.apply(mu_pred, mu_true, covariance, self, arm)