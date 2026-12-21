"""The VSJ-Jacobian form of each update-level (VJP-track) method.

Fenchel-Young has two readings -- a regularized map with an explicit VSJ
triple, and a loss whose gradient is the update ``y_Omega - y`` -- and the two
produce the same ``dL/dz``.  This module gives every other update-level method
the same second reading.  Each of those methods builds its update from a
difference of two solver evaluations,

    U = s*(a) - s*(b),

and by the fundamental theorem of calculus that difference is the path average
of the solution map's Jacobian over the method's OWN segment,

    s*(a) - s*(b) = (int_0^1 J(b + t (a - b)) dt) (a - b) = Jbar (a - b),

so the method's ``dL/dz`` is a Jacobian chain through ``Jbar``: not the
Jacobian at ``z``, but its mean along the two points the method itself chose.
Which segment that is belongs to the method -- DBB and LPGD perturb by the
incoming gradient, I-MLE steps backward to its target, Domke differences
centrally, SPO+ reflects through the true cost, IdentityUpdate and the fresh
CachingPO cache span the prediction segment -- and the direction information
each segment needs (the incoming ``grad_output``, or the true cost ``z_true``)
is therefore an input of the form, exactly as it is an input of the loss.

``Jbar`` is materialized by composite-midpoint quadrature of the layer's own
``jacobian`` accessor along the segment, and every :class:`PathJacobian`
carries the measured Lipschitz variation of ``J`` over its own nodes, so the
quadrature error bound ``L h / 4`` is measured on the segment it bounds rather
than assumed.  The layer supplies the program's own VSJ triple (the paper's
Section 4.1 reading); the method supplies only the segment.

The two-point update applies ``Jbar`` to the segment direction from the left.
That equals the adjoint chain ``Jbar^T (dL/ds)`` exactly when ``J`` is
self-adjoint, which the shipped triples on regularized programs are; the
formulas below keep the left application, which is the identity the
fundamental theorem states, and the transpose reading is exact whenever the
metric makes ``J`` symmetric.

Per key, with ``sign = goal_sign(goal)`` and the shipped backward it must
reproduce:

``dbb``
    ``losses``-facing :class:`~effect_by_residual.layers.directional_numdiff.
    DirectionalNumDiffFn`: ``z' = z - sign lam g`` (optionally clamped), grad
    ``sign (s(z) - s(z')) / (partition lam)`` = ``sign Jbar (z - z') /
    (partition lam)``.
``lpgd``
    the same envelope stencil read on a regularized program (LPGD runs DBB's
    difference on the smoothed solver), so the arithmetic is ``dbb``'s and the
    key exists to name that reading.
``imle``
    :class:`~effect_by_residual.layers.imle.ImplicitMLEFn` at zero noise
    temperature and unit alpha: target point ``z - sign beta g``, grad
    ``sign (s(z) - s(z - sign beta g))`` = ``beta Jbar g`` -- the backward
    stencil.  With noise the update is an expectation of common-noise
    two-point differences; the noiseless stencil is the segment this form
    integrates.
``domke``
    the central stencil ``(s(z + lam g) - s(z - lam g)) / (2 lam)`` =
    ``Jbar g`` over the symmetric segment (Domke's Algorithm 1 estimate of the
    pullback; no shipped loss carries it, the stencil itself is the method).
``spo``
    :class:`~effect_by_residual.losses.spo.SPOFn`: grad ``-sign (s(z_true) -
    s(2 z - z_true))`` = ``-2 sign Jbar (z_true - z)`` over the reflection
    segment ``[2 z - z_true, z_true]``, whose direction is the prediction
    residual and whose midpoint is ``z`` itself.
``identity``
    :class:`~effect_by_residual.losses.identity_update.IdentityUpdateFn`:
    grad ``sign (s(z) - s(z_true)) / partition`` = ``sign Jbar (z - z_true) /
    partition`` over the prediction segment.
``cachingpo``
    the NCE loss of :class:`~effect_by_residual.losses.caching_po.CachingPO`
    against the fresh singleton cache ``{s(z)}``: grad ``-sign (s(z_true) -
    s(z))`` = ``-sign Jbar (z_true - z)``.  Only that cache leaves a segment:
    the general cache stores de-duplicated SOLUTION vectors and discards the
    predictions that generated them, so its mean is a mixture of vertices
    whose cost-space pre-images are gone -- there is no segment to integrate
    ``J`` along, which is why the general cache (and every non-NCE variant,
    whose gradient is cache-weighted algebra rather than a solver difference)
    has no Jacobian form.
``fy``
    the perturbation (Berthet) Fenchel-Young backward of
    :class:`~effect_by_residual.losses.fenchel_young.FenchelYoungFn`: grad
    ``sign (E_k[s(z + sigma eps_k)] - s(z_true))``.  Each draw has its own
    segment, so the form is EXPECTATION-ONLY: an anchor ``s(z) - s(z_true)``
    plus the mean over draws of per-draw path averages,
    ``sign (s(z) - s(z_true) + (1/K) sum_k Jbar_k (sigma eps_k))``.  With the
    loss's own draws the identity is deterministic to quadrature accuracy;
    with fresh draws it holds in expectation, and no single ``Jbar`` exists
    (:meth:`JacobianForm.path_jacobian` refuses the key on that mechanism).
``rank``
    has NO two-point form: its update ``g = R^T r`` is assembled from a
    ranking relation applied to per-item errors, never from two solver
    evaluations, so no segment exists in cost space and the factory refuses
    the key with this mechanism.
"""

from __future__ import annotations

from typing import Any, NamedTuple, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from numpy.typing import NDArray

from effect_by_residual.layers.base import apply_fn
from effect_by_residual.layers.ebr.layer import EffectByResidual
from effect_by_residual.programs.base import Program, goal_sign

FORM_KEYS: Tuple[str, ...] = (
    "dbb",
    "lpgd",
    "imle",
    "domke",
    "spo",
    "identity",
    "cachingpo",
    "fy",
)

#: Why ``rank`` has no Jacobian form (the factory raises with this text).
RANK_MECHANISM = (
    "rank has no two-point form: its update g = R^T r is assembled from a "
    "ranking relation applied to per-item errors, never from two solver "
    "evaluations, so there is no segment in cost space for a path-averaged "
    "Jacobian to integrate J along."
)

#: Why only the fresh singleton cache of CachingPO admits the form.
CACHE_MECHANISM = (
    "the general CachingPO cache has no cost-space segment: _grow_cache "
    "de-duplicates SOLUTION vectors and discards the predictions that "
    "generated them, so the cache mean mixes vertices whose pre-images are "
    "gone; only the fresh singleton cache {s(z)} leaves a segment, "
    "[z, z_true], and that is the reading this form implements."
)

#: Why ``fy`` materializes no single path-averaged matrix.
FY_MECHANISM = (
    "the perturbation Fenchel-Young update is an expectation over draws, "
    "each with its own segment [z, z + sigma eps_k]; no single segment and "
    "hence no single path-averaged Jacobian exists -- use pullback, which "
    "averages the per-draw path integrals."
)


class PathJacobian(NamedTuple):
    """``Jbar`` over one segment, with its measured quadrature error budget.

    ``matrix`` is the composite-midpoint mean of the layer's ``jacobian``
    accessor over ``[start, end]``; ``lipschitz`` is the entrywise measured
    variation ``max |J(t + h) - J(t)| / h`` over the same nodes, so
    :meth:`budget` is the midpoint-rule bound built from the segment itself.
    """

    matrix: NDArray[np.float64]
    start: NDArray[np.float64]
    end: NDArray[np.float64]
    lipschitz: NDArray[np.float64]
    spacing: float

    def budget(self, direction: NDArray[np.float64]) -> float:
        """Midpoint-rule bound on ``max |(matrix - int_0^1 J dt) direction|``.

        Per entry the composite midpoint error is at most ``L_ij h / 4`` with
        ``L_ij`` the measured Lipschitz variation, so the applied error is at
        most ``(h / 4) (L |direction|)_i`` per component.
        """
        applied: NDArray[np.float64] = self.lipschitz @ np.abs(direction)
        return float(self.spacing / 4.0 * applied.max()) if applied.size else 0.0


class JacobianFormFn(torch.autograd.Function):
    """Forward the program's own solve; backward the path-averaged chain."""

    @staticmethod
    def forward(
        ctx: Any,
        z: torch.Tensor,
        form: "JacobianForm",
        z_true: Optional[torch.Tensor],
        eps: Optional[torch.Tensor],
    ) -> torch.Tensor:
        z_np = z.detach().cpu().numpy().astype(np.float64)
        if z_np.ndim == 1:
            s_np = np.asarray(form.solver(z_np))
        else:
            s_np = np.stack(
                [np.asarray(form.solver(z_np[i])) for i in range(z_np.shape[0])]
            )
        ctx.form = form
        ctx.z_np = z_np
        ctx.z_true = (
            None if z_true is None else z_true.detach().cpu().numpy().astype(np.float64)
        )
        ctx.eps = None if eps is None else eps.detach().cpu().numpy().astype(np.float64)
        return torch.from_numpy(s_np).to(z.device, z.dtype)

    @staticmethod
    def backward(
        ctx: Any, grad_output: torch.Tensor
    ) -> Tuple[torch.Tensor, None, None, None]:
        form: "JacobianForm" = ctx.form
        z_np = ctx.z_np
        g_np = grad_output.detach().cpu().numpy().astype(np.float64)
        if z_np.ndim == 1:
            grad, _ = form.pullback(
                z_np, grad_output=g_np, z_true=ctx.z_true, eps=ctx.eps
            )
        else:
            rows = []
            for i in range(z_np.shape[0]):
                z_true_i = None if ctx.z_true is None else ctx.z_true[i]
                # draws are (K, B, n), the draw shape FenchelYoungFn uses
                eps_i = None if ctx.eps is None else ctx.eps[:, i]
                rows.append(
                    form.pullback(
                        z_np[i], grad_output=g_np[i], z_true=z_true_i, eps=eps_i
                    )[0]
                )
            grad = np.stack(rows)
        return (
            torch.from_numpy(grad).to(grad_output.device, grad_output.dtype),
            None,
            None,
            None,
        )


class JacobianForm(nn.Module):
    """A VJP-track method's update as a path-averaged Jacobian chain.

    Forward is the program's own solution.  Backward reproduces the method's
    shipped ``dL/dz`` through ``Jbar`` over the method's own segment, built by
    :func:`jacobian_form`.  The constants mirror the shipped losses: ``lam``
    is DBB's / LPGD's / Domke's step, ``beta`` I-MLE's target weight,
    ``partition`` the DBB / IdentityUpdate divisor, ``sigma`` the FY
    perturbation scale, ``clamp`` DBB's optional clamp of the perturbed cost
    (mirrored by clamping the segment's endpoint).  ``nodes`` is the
    composite-midpoint node count of every quadrature.
    """

    def __init__(
        self,
        key: str,
        layer: EffectByResidual,
        *,
        lam: float = 20.0,
        beta: float = 10.0,
        partition: float = 1.0,
        sigma: float = 0.1,
        clamp: bool = False,
        nodes: int = 64,
    ) -> None:
        super().__init__()
        self.key = key
        self.layer = layer
        self.lam = float(lam)
        self.beta = float(beta)
        self.partition = float(partition)
        self.sigma = float(sigma)
        self.clamp = bool(clamp)
        self.nodes = int(nodes)

    @property
    def solver(self) -> Program:
        return self.layer.solver

    # -------------------------------------------------------------- #
    # the quadrature                                                  #
    # -------------------------------------------------------------- #

    def _path(
        self, start: NDArray[np.float64], end: NDArray[np.float64]
    ) -> PathJacobian:
        """Composite midpoint mean of ``J`` over ``[start, end]``, with the
        Lipschitz variation measured on the same nodes."""
        v = end - start
        h = 1.0 / self.nodes
        ts = h * (np.arange(self.nodes) + 0.5)
        js = np.stack(
            [self.layer.jacobian(start + t * v).numpy().astype(np.float64) for t in ts]
        )
        if self.nodes > 1:
            lipschitz = np.abs(np.diff(js, axis=0)).max(axis=0) / h
        else:
            lipschitz = np.zeros_like(js[0])
        return PathJacobian(js.mean(axis=0), start, end, lipschitz, h)

    # -------------------------------------------------------------- #
    # the method's own segment, and the chain over it                 #
    # -------------------------------------------------------------- #

    def segment(
        self,
        z: NDArray[np.float64],
        *,
        grad_output: Optional[NDArray[np.float64]] = None,
        z_true: Optional[NDArray[np.float64]] = None,
    ) -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
        """The two points ``(b, a)`` whose difference the method's update is."""
        sign = goal_sign(self.solver.goal)
        if self.key in ("dbb", "lpgd"):
            g = self._need(grad_output, "grad_output")
            z_pert = z - sign * self.lam * g
            if self.clamp:
                z_pert = np.maximum(z_pert, 0.0)
            return z_pert, z
        if self.key == "imle":
            g = self._need(grad_output, "grad_output")
            return z - sign * self.beta * g, z
        if self.key == "domke":
            g = self._need(grad_output, "grad_output")
            return z - self.lam * g, z + self.lam * g
        if self.key == "spo":
            c = self._need(z_true, "z_true")
            return 2.0 * z - c, c
        if self.key == "identity":
            return self._need(z_true, "z_true"), z
        if self.key == "cachingpo":
            return z, self._need(z_true, "z_true")
        raise ValueError(
            f"no single segment for key {self.key!r}"
            + (f": {FY_MECHANISM}" if self.key == "fy" else "")
        )

    def path_jacobian(
        self,
        z: NDArray[np.float64],
        *,
        grad_output: Optional[NDArray[np.float64]] = None,
        z_true: Optional[NDArray[np.float64]] = None,
    ) -> PathJacobian:
        """``Jbar`` over the method's own segment at ``z``."""
        start, end = self.segment(z, grad_output=grad_output, z_true=z_true)
        return self._path(start, end)

    def pullback(
        self,
        z: NDArray[np.float64],
        *,
        grad_output: Optional[NDArray[np.float64]] = None,
        z_true: Optional[NDArray[np.float64]] = None,
        eps: Optional[NDArray[np.float64]] = None,
    ) -> Tuple[NDArray[np.float64], float]:
        """``(dL/dz, quadrature budget)`` -- the Jacobian reading of the
        method's shipped backward, and the measured midpoint bound on its
        distance to the exact path integral."""
        sign = goal_sign(self.solver.goal)
        if self.key == "fy":
            c = self._need(z_true, "z_true")
            draws = self._need(eps, "eps")
            k = draws.shape[0]
            acc = np.asarray(self.solver(z)) - np.asarray(self.solver(c))
            budget = 0.0
            for draw in draws:
                step = self.sigma * draw
                pj = self._path(z, z + step)
                acc = acc + pj.matrix @ step / k
                budget += pj.budget(step) / k
            return sign * acc, budget
        start, end = self.segment(z, grad_output=grad_output, z_true=z_true)
        pj = self._path(start, end)
        v = end - start
        if self.key in ("dbb", "lpgd"):
            scale = sign / (self.partition * self.lam)
            return scale * (pj.matrix @ (z - start)), abs(scale) * pj.budget(z - start)
        if self.key == "imle":
            return sign * (pj.matrix @ (z - start)), pj.budget(z - start)
        if self.key == "domke":
            scale = 1.0 / (2.0 * self.lam)
            return scale * (pj.matrix @ v), scale * pj.budget(v)
        if self.key == "spo":
            return -sign * (pj.matrix @ v), pj.budget(v)
        if self.key == "identity":
            scale = sign / self.partition
            return scale * (pj.matrix @ v), pj.budget(v) / self.partition
        # cachingpo: the fresh singleton cache, segment [z, z_true]
        return -sign * (pj.matrix @ v), pj.budget(v)

    def forward(
        self,
        z: torch.Tensor,
        z_true: Optional[torch.Tensor] = None,
        eps: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return apply_fn(JacobianFormFn, z, self, z_true, eps)

    def extra_repr(self) -> str:
        return f"key={self.key!r}, nodes={self.nodes}"

    @staticmethod
    def _need(value: Optional[NDArray[np.float64]], name: str) -> NDArray[np.float64]:
        if value is None:
            raise ValueError(f"this form's segment needs {name}")
        return np.asarray(value, dtype=np.float64)


def jacobian_form(
    key: str,
    program: Program,
    *,
    layer: Optional[EffectByResidual] = None,
    lam: float = 20.0,
    beta: float = 10.0,
    partition: float = 1.0,
    sigma: float = 0.1,
    clamp: bool = False,
    nodes: int = 64,
) -> JacobianForm:
    """The VSJ-Jacobian form of the update-level method named by ``key``.

    ``layer`` carries the program's own VSJ triple and its ``jacobian``
    accessor; when omitted it is built as ``EffectByResidual(program,
    metric="auto", omega_eq=1.0, omega_ub=1.0)``, the same triple the
    ``fyent`` / ``qptl`` configurations resolve to on their programs.  The
    method itself contributes only the segment, so every key shares one layer
    construction.
    """
    if key == "rank":
        raise ValueError(RANK_MECHANISM)
    if key not in FORM_KEYS:
        raise ValueError(
            f"unknown jacobian form {key!r}; choose from {sorted(FORM_KEYS)}"
        )
    if layer is None:
        layer = EffectByResidual(program, metric="auto", omega_eq=1.0, omega_ub=1.0)
    return JacobianForm(
        key,
        layer,
        lam=lam,
        beta=beta,
        partition=partition,
        sigma=sigma,
        clamp=clamp,
        nodes=nodes,
    )


__all__ = [
    "FORM_KEYS",
    "RANK_MECHANISM",
    "CACHE_MECHANISM",
    "FY_MECHANISM",
    "PathJacobian",
    "JacobianForm",
    "JacobianFormFn",
    "jacobian_form",
]
