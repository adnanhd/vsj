"""PEAR: projected prediction error as a regret-gradient.

Reference: https://arxiv.org/abs/2605.01361; official MIT-licensed code:
https://github.com/FinJun/PEAR at bb00e7b85bc450385d823a38478296244b91a551.
See LICENSE.PEAR for the upstream notice.

This is a prediction/target loss, NOT a generic solver-layer backward. Like
upstream, its forward value is half the squared prediction error; its custom
backward supplies the projected-error update. The forward value is therefore
not decision regret and must not be used as a reported regret metric.

LPs are solved as min 0.5 * forward_smoothing * ||s||^2 + sign * c^T s.
QPs retain their supplied positive-definite Hessian. Only the linear cost is
learned; constraint data, targets and curvature are fixed. OSQP and the reduced
linear solves run on CPU, even when predictions are on a GPU.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Optional, Union

import numpy as np
import torch
from scipy import linalg, sparse
from torch import nn
from torch.autograd.function import once_differentiable

from .._typing import NDArray
from ..functional import apply_fn
from ..programs import LP, QP
from ..programs.base import _normalize_bounds
from ._reduction import reduce_loss

PEAR_UPSTREAM_COMMIT = "bb00e7b85bc450385d823a38478296244b91a551"


def _nonnegative(name: str, value: float, *, positive: bool = False) -> None:
    if not np.isfinite(value) or value < 0 or (positive and value == 0):
        qualifier = "positive" if positive else "nonnegative"
        raise ValueError(f"{name} must be finite and {qualifier}; got {value!r}")


def _schur_solve(matrix: NDArray, rhs: NDArray, regularization: float) -> NDArray:
    if regularization == 0:
        # Redundant equality/active rows are common (e.g. flow conservation).
        # Equilibrate before deciding rank: otherwise independent rows expressed
        # in different units can disappear under lstsq's relative threshold.
        # The multiplier need not be unique, but the primal projection is.
        scale = np.sqrt(np.maximum(np.diag(matrix), 0.0))
        scale = np.where(scale > 0.0, scale, 1.0)
        equilibrated = matrix / scale[:, None] / scale[None, :]
        multipliers = np.linalg.lstsq(equilibrated, rhs / scale, rcond=None)[0]
        return np.asarray(multipliers / scale)
    matrix = matrix + regularization * np.eye(matrix.shape[0])
    try:
        return np.asarray(linalg.cho_solve(linalg.cho_factor(matrix, lower=True), rhs))
    except linalg.LinAlgError:
        return np.asarray(np.linalg.lstsq(matrix, rhs, rcond=None)[0])


def pear_gradient(
    error: NDArray,
    active_rows: NDArray,
    hessian: Union[float, NDArray],
    *,
    ni_eta: float = 0.0,
    ni_reg: float = 1e-8,
    ni_delta: float = 1e-6,
    epsilon: float = 0.0,
    gradient_clip: Optional[float] = 1e6,
) -> NDArray:
    """Compute one *unreduced* PEAR update without forming the cost Jacobian.

    ``error`` is predicted minus true cost (or value), shape ``(n,)``;
    ``active_rows`` has shape ``(k, n)``. A scalar Hessian denotes LP smoothing
    ``H = hessian * I`` and reproduces upstream's ridge on ``F F^T``. A matrix
    Hessian uses the QP ridge on ``F H^-1 F^T`` instead: these ridge conventions
    are intentionally NOT interchangeable.

    Normal injection is the published isotropic LP rule, with the stabilized
    denominator ``||normal|| + ni_delta``. As in upstream, ``epsilon * error``
    is added only if there are no active rows or injection is disabled.
    Matrix-curvature normal injection is not part of the published QP method.

    Set ``ni_eta=ni_reg=epsilon=0`` and ``gradient_clip=None`` for the exact
    base sensitivity action at a supplied geometry. This does not assert that
    the supplied active set is differentiable at an active-set transition.
    """
    for name, value in (("ni_eta", ni_eta), ("ni_reg", ni_reg), ("epsilon", epsilon)):
        _nonnegative(name, value)
    _nonnegative("ni_delta", ni_delta, positive=True)
    if gradient_clip is not None:
        _nonnegative("gradient_clip", gradient_clip, positive=True)
    error = np.asarray(error, dtype=np.float64)
    rows = np.asarray(active_rows, dtype=np.float64)
    if error.ndim != 1 or error.size == 0:
        raise ValueError("error must have nonempty shape (n,)")
    if rows.ndim != 2 or rows.shape[1] != error.size:
        raise ValueError("active_rows must have shape (k, n), including (0, n)")
    if not np.isfinite(error).all() or not np.isfinite(rows).all():
        raise ValueError("error and active_rows must be finite")

    if np.ndim(hessian) == 0:
        curvature = float(hessian)
        _nonnegative("hessian", curvature, positive=True)
        inverse_curvature = 1.0 / curvature
        projected_normal = np.zeros_like(error)
        if rows.shape[0]:
            multipliers = _schur_solve(rows @ rows.T, rows @ error, ni_reg)
            projected_normal = rows.T @ multipliers
        # Retain upstream's subtraction-before-scaling operation order.
        tangent = inverse_curvature * (error - projected_normal)
        normal = inverse_curvature * projected_normal
    else:
        if ni_eta != 0:
            raise ValueError(
                "normal injection is supported only for scalar LP curvature"
            )
        matrix = np.asarray(hessian, dtype=np.float64)
        if matrix.shape != (error.size, error.size) or not np.isfinite(matrix).all():
            raise ValueError("hessian must be a finite (n, n) matrix")
        if not np.allclose(matrix, matrix.T, rtol=1e-12, atol=1e-12):
            raise ValueError("hessian must be symmetric positive definite")
        try:
            factor = linalg.cho_factor(matrix, lower=True)
        except linalg.LinAlgError as exc:
            raise ValueError("hessian must be symmetric positive definite") from exc
        unconstrained = linalg.cho_solve(factor, error)
        normal = np.zeros_like(error)
        if rows.shape[0]:
            inverse_rows = linalg.cho_solve(factor, rows.T)
            multipliers = _schur_solve(
                rows @ inverse_rows, rows @ unconstrained, ni_reg
            )
            normal = inverse_rows @ multipliers
        tangent = unconstrained - normal

    if ni_eta > 0 and rows.shape[0]:
        scale = ni_eta * np.linalg.norm(tangent) / (np.linalg.norm(normal) + ni_delta)
        gradient = tangent + scale * normal
    else:
        gradient = tangent + epsilon * error
    if gradient_clip is not None:
        gradient = np.clip(gradient, -gradient_clip, gradient_clip)
    if not np.isfinite(gradient).all():
        # Unlike upstream's silent fallback, an invalid comparison must fail.
        raise FloatingPointError("PEAR produced a nonfinite projected-error gradient")
    return np.asarray(gradient)


@dataclass(frozen=True)
class PEARState:
    """One OSQP solution and its active geometry, independent of later solves."""

    solution: NDArray
    dual: NDArray
    active_mask: NDArray
    active_rows: NDArray
    status: str
    iterations: int


def _constraint_block(
    matrix: Any, rhs: Any, n: int, name: str
) -> tuple[NDArray, NDArray]:
    if matrix is None and rhs is None:
        return np.empty((0, n)), np.empty(0)
    if matrix is None or rhs is None:
        raise ValueError(f"{name} matrix and RHS must be supplied together")
    matrix = np.asarray(matrix, dtype=np.float64)
    rhs = np.asarray(rhs, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[1] != n or rhs.shape != (matrix.shape[0],):
        raise ValueError(f"{name} requires a (k, n) matrix and (k,) RHS")
    if not np.isfinite(matrix).all() or not np.isfinite(rhs).all():
        raise ValueError(f"{name} data must be finite")
    return matrix.copy(), rhs.copy()


class _PEARFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any, prediction: torch.Tensor, target: torch.Tensor, loss: PEAR
    ) -> torch.Tensor:
        ctx.save_for_backward(loss.gradient(prediction, target))
        return 0.5 * (prediction - target).square().sum(dim=-1)

    @staticmethod
    @once_differentiable
    def backward(
        ctx: Any, grad_output: torch.Tensor
    ) -> tuple[torch.Tensor, None, None]:
        (gradient,) = ctx.saved_tensors
        return gradient * grad_output.unsqueeze(-1), None, None


class PEAR(nn.Module):
    """Native PEAR loss for a fixed affine LP or positive-definite QP.

    ``PEAR(lp)(predicted_costs, true_costs)`` uses the published LP defaults:
    smoothing 0.1, normal injection 0.1, Schur ridge 1e-8, norm stabilizer 1e-6,
    no auxiliary MSE gradient, and componentwise gradient clipping at 1e6.
    ``PEAR(qp)`` retains ``qp.Q`` and defaults to no injection, as in the QP
    method. A QP must not also specify ``forward_smoothing``.

    ``solver`` supplies problem data and goal, not the training solver: PEAR
    solves the continuous (smoothed) problem with OSQP. Construct an explicit
    LP relaxation before passing an integer problem. Arbitrary/nonlinear or
    cost-dependent constraints and learned Hessians are not supported.

    ``solver_options`` overrides OSQP settings. Defaults match the upstream LP
    path: eps_abs=eps_rel=1e-4, max_iter=1000, warm_starting=True, polishing=False.
    Tighten these for recovery checks. Failed solves raise instead of returning
    a silent fallback. Strict rows use an equilibrated minimum-norm Schur solve.

    Inputs have shape ``(n,)`` or ``(B, n)`` and float32/float64 dtype. The
    prediction receives a first-order custom gradient; targets receive none.
    The MSE-valued forward is only a carrier for this custom gradient.
    """

    def __init__(
        self,
        solver: Union[LP, QP],
        *,
        forward_smoothing: Optional[float] = None,
        ni_eta: Optional[float] = None,
        ni_reg: float = 1e-8,
        ni_delta: float = 1e-6,
        epsilon: float = 0.0,
        gradient_clip: Optional[float] = 1e6,
        reduction: Literal["mean", "sum", "none"] = "mean",
        solver_options: Optional[dict[str, Any]] = None,
    ) -> None:
        super().__init__()
        # Do not quietly linearize an arbitrary Program or relax integrality.
        if type(solver) not in (LP, QP):
            raise TypeError(
                "PEAR requires a continuous LP or QP; construct an explicit relaxation"
            )
        if solver.rhs_map is not None or solver.is_torch_family:
            raise ValueError(
                "PEAR requires fixed numpy problem data and cost-independent constraints"
            )
        if solver.goal not in ("minimize", "maximize"):
            raise ValueError("solver.goal must be 'minimize' or 'maximize'")
        if reduction not in ("mean", "sum", "none"):
            raise ValueError("reduction must be 'mean', 'sum', or 'none'")
        self.solver = solver
        self.reduction = reduction
        self.ni_reg, self.ni_delta, self.epsilon = ni_reg, ni_delta, epsilon
        self.gradient_clip = gradient_clip
        self._sense = 1.0 if solver.goal == "minimize" else -1.0
        if isinstance(solver, QP):
            if forward_smoothing is not None:
                raise ValueError(
                    "QP already supplies its Hessian; omit forward_smoothing"
                )
            self.n_vars = solver.Q.shape[0]
            self.hessian: Union[float, NDArray] = solver.Q.copy()
            self.forward_smoothing = None
            self.ni_eta = 0.0 if ni_eta is None else ni_eta
            quadratic = solver.Q.copy()
        else:
            matrix = solver.A_eq if solver.A_eq is not None else solver.A_ub
            self.n_vars = matrix.shape[1]
            self.forward_smoothing = (
                0.1 if forward_smoothing is None else forward_smoothing
            )
            self.hessian = self.forward_smoothing
            self.ni_eta = 0.1 if ni_eta is None else ni_eta
            quadratic = self.forward_smoothing * np.eye(self.n_vars)
        # Validate curvature and gradient settings even before the first call.
        self._project(np.zeros(self.n_vars), np.empty((0, self.n_vars)))
        eq, b_eq = _constraint_block(solver.A_eq, solver.b_eq, self.n_vars, "equality")
        ub, b_ub = _constraint_block(
            solver.A_ub, solver.b_ub, self.n_vars, "inequality"
        )
        bounds = _normalize_bounds(
            (None, None) if solver.bounds is None else solver.bounds, self.n_vars
        )
        if (
            np.isnan(bounds).any()
            or np.any(bounds[:, 0] > bounds[:, 1])
            or np.isposinf(bounds[:, 0]).any()
            or np.isneginf(bounds[:, 1]).any()
        ):
            raise ValueError("invalid variable bounds")
        # Same row convention as upstream: affine constraints, then bounds.
        self._rows = np.vstack((eq, ub, np.eye(self.n_vars)))
        self._lower = np.concatenate((b_eq, np.full(len(b_ub), -np.inf), bounds[:, 0]))
        self._upper = np.concatenate((b_eq, b_ub, bounds[:, 1]))
        # Include zero-dual equalities and fixed variables unconditionally.
        self._equalities = np.isfinite(self._lower) & (self._lower == self._upper)
        self._quadratic = sparse.csc_matrix(quadratic)
        self._constraints = sparse.csc_matrix(self._rows)
        self._options: dict[str, Any] = dict(
            eps_abs=1e-4,
            eps_rel=1e-4,
            max_iter=1000,
            warm_starting=True,
            polishing=False,
            verbose=False,
        )
        if solver_options:
            if {"P", "q", "A", "l", "u"}.intersection(solver_options):
                raise ValueError("solver_options must not replace PEAR problem data")
            self._options.update(solver_options)
        self._osqp: Any = None

    def _project(self, error: NDArray, rows: NDArray) -> NDArray:
        return pear_gradient(
            error,
            rows,
            self.hessian,
            ni_eta=self.ni_eta,
            ni_reg=self.ni_reg,
            ni_delta=self.ni_delta,
            epsilon=self.epsilon,
            gradient_clip=self.gradient_clip,
        )

    def solve_state(self, cost: NDArray) -> PEARState:
        """Solve one predicted cost and expose the geometry used by PEAR.

        Rows/duals are ordered equality, upper inequality, variable bound.
        The source program and its deployed decision rule are not modified.
        """
        import osqp

        cost = np.asarray(cost, dtype=np.float64)
        if cost.shape != (self.n_vars,) or not np.isfinite(cost).all():
            raise ValueError(f"cost must be a finite ({self.n_vars},) vector")
        if self._osqp is None:
            problem = osqp.OSQP()
            problem.setup(
                P=self._quadratic,
                q=np.zeros(self.n_vars),
                A=self._constraints,
                l=self._lower,
                u=self._upper,
                **self._options,
            )
            self._osqp = problem
        self._osqp.update(q=self._sense * cost)
        result = self._osqp.solve(raise_error=False)
        if (
            result.info.status_val not in (1, 2)
            or result.x is None
            or result.y is None
            or not np.isfinite(result.x).all()
            or not np.isfinite(result.y).all()
        ):
            raise RuntimeError(f"PEAR OSQP solve failed: {result.info.status}")
        point, dual = np.asarray(result.x).copy(), np.asarray(result.y).copy()
        activity = self._rows @ point
        active = (
            ((activity - self._lower) < -dual)
            | ((self._upper - activity) < dual)
            | self._equalities
        )
        return PEARState(
            point,
            dual,
            active,
            self._rows[active].copy(),
            str(result.info.status),
            int(result.info.iter),
        )

    def _validate_cost(self, cost: torch.Tensor) -> None:
        if (
            cost.ndim not in (1, 2)
            or cost.shape[-1] != self.n_vars
            or cost.numel() == 0
        ):
            raise ValueError(
                f"costs must have nonempty shape ({self.n_vars},) or (B, {self.n_vars})"
            )
        if cost.dtype not in (torch.float32, torch.float64):
            raise TypeError("PEAR costs must have float32 or float64 dtype")
        if not torch.isfinite(cost).all():
            raise ValueError("PEAR costs must be finite")

    def solve(self, cost: torch.Tensor) -> torch.Tensor:
        """Return detached smoothed-QP decisions, not a differentiable layer."""
        self._validate_cost(cost)
        flat = cost.detach().cpu().numpy().reshape(-1, self.n_vars)
        points = np.stack([self.solve_state(row).solution for row in flat])
        return torch.as_tensor(points, dtype=cost.dtype, device=cost.device).reshape(
            cost.shape
        )

    def gradient(self, prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Return per-example updates before any outer reduction or scaling."""
        self._validate_cost(prediction)
        self._validate_cost(target)
        if prediction.shape != target.shape:
            raise ValueError("prediction and target must have identical shapes")
        if prediction.dtype != target.dtype or prediction.device != target.device:
            raise ValueError(
                "prediction and target must have the same dtype and device"
            )
        costs = prediction.detach().cpu().numpy().reshape(-1, self.n_vars)
        errors = (prediction - target).detach().cpu().numpy().reshape(-1, self.n_vars)
        gradients = np.stack(
            [
                self._project(error, self.solve_state(cost).active_rows)
                for cost, error in zip(costs, errors)
            ]
        )
        return torch.as_tensor(
            gradients, dtype=prediction.dtype, device=prediction.device
        ).reshape(prediction.shape)

    def forward(self, prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        value = apply_fn(_PEARFn, prediction, target, self)
        return reduce_loss(value, self.reduction)

    def extra_repr(self) -> str:
        return (
            f"n_vars={self.n_vars}, forward_smoothing={self.forward_smoothing}, "
            f"ni_eta={self.ni_eta}, ni_reg={self.ni_reg}, reduction={self.reduction!r}"
        )


__all__ = ["PEAR", "PEARState", "PEAR_UPSTREAM_COMMIT", "pear_gradient"]
