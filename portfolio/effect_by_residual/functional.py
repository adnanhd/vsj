"""Softtorch-style functional surface over the one gradient machine.

Named drop-in functions for standard non-differentiable ops -- the hard rank
(:func:`ebr_argsort`), an LP vertex (:func:`ebr_lp`), nearest-codebook vector
quantization (:func:`ebr_vq`) -- each with the op's own bit-exact forward and
a backward that runs through
:class:`~effect_by_residual.layers.ebr.autograd.EffectByResidualFn`, the
library's one gradient machine, via an
:class:`~effect_by_residual.layers.EffectByResidual` layer configured for the
op.  The parallel machine that used to live here (``SurrogateGradientFn``,
``_EbRRoute`` and their wrappers) was removed at d8d7bd3; these functions are
the same surface on the right engine.

The solver plumbing this module used to define moved to its right seats --
:mod:`effect_by_residual.programs.base` (``SolverKeyword``, ``SolverKeywords``,
``at_sample``, ``per_sample_solve``) and :mod:`effect_by_residual.layers.base`
(``apply_fn``, ``_vectorize``, ``_vectorize_pt``) -- which is what lets this
module import the layer tree at the top with no cycle (the old
``functional -> layers.implicit_sinkhorn -> functional`` cycle is dissolved).
The names stay re-exported here for existing importers.
"""

from typing import Any, Dict, Hashable, Optional, Tuple, cast

import numpy as np
import torch
from numpy.typing import NDArray

from .layers import EffectByResidual
from .layers.base import _vectorize, _vectorize_pt, apply_fn
from .layers.ebr.params.omega import OmegaSpec
from .layers.implicit_sinkhorn import implicit_sinkhorn
from .losses.ranking import argsort_relation as _argsort_relation_np
from .programs import LP
from .programs.base import (
    BoundsInput,
    Goal,
    Program,
    SolverKeyword,
    SolverKeywords,
    _normalize_bounds,
    at_sample,
    per_sample_solve,
)


class EdgeToVertexSpace(torch.autograd.Function):
    """Scatter an edge-space solution to vertices with a chosen reduction.

    reduction='sum':  s_vertex[..., v] = sum_{e: dst_idx[e]=v} s_edge[..., e]
                      backward grad_edge[..., e] = grad_vertex[..., dst_idx[e]]
    reduction='mean': s_vertex[..., v] = mean over the in-edges of v
                      backward grad_edge[..., e] = grad_vertex[..., dst_idx[e]] / count[dst_idx[e]]

    Composed with VertexToEdgeSpace: sum -> M^T J_edge M (the standard
    edge<->vertex bridge), mean -> the degree-normalized variant.  The gather
    index (dst_idx) and the reduction are both caller-supplied.  Baselines only;
    EbR uses the native vertex LP.
    """

    @staticmethod
    def forward(
        ctx: Any,
        s_edge: torch.Tensor,
        dst_idx: torch.Tensor,
        n_vertices: int,
        reduction: str = "sum",
    ) -> torch.Tensor:
        if reduction not in ("sum", "mean"):
            raise ValueError(f"reduction must be 'sum' or 'mean', got {reduction!r}")
        n_vertices = int(n_vertices)
        s_vertex = s_edge.new_zeros(*s_edge.shape[:-1], n_vertices)
        s_vertex.index_add_(-1, dst_idx, s_edge)
        ctx.reduction = reduction
        if reduction == "mean":
            counts = (
                torch.bincount(dst_idx, minlength=n_vertices)
                .clamp(min=1)
                .to(s_vertex.dtype)
            )
            s_vertex = s_vertex / counts
            ctx.counts = counts
        ctx.save_for_backward(dst_idx)
        return s_vertex

    @staticmethod
    def backward(ctx: Any, grad_vertex: torch.Tensor) -> Tuple[Any, ...]:
        (dst_idx,) = ctx.saved_tensors
        if ctx.reduction == "mean":
            grad_vertex = grad_vertex / ctx.counts
        return grad_vertex.index_select(-1, dst_idx), None, None, None


def activity_weighted_jacobian(
    N: NDArray[np.float64],
    s_pred: NDArray[np.float64],
    mode: str = "soft",
    floor: float = 1e-8,
) -> NDArray[np.float64]:
    """Per-instance activity-weighted cycle projector ``J = N diag(w) N^T``.

    Each cycle (column of ``N``, a basis of ``ker(F)``) is weighted by its
    overlap with the predicted solution ``s_pred``:
      hard: ``w_c = 1`` if ``|cycle_c . s_pred| > floor`` else ``0``
      soft: ``w_c = |cycle_c . s_pred| / max_c |cycle_c . s_pred|``  (in [0, 1])

    Unlike a metric ``metric``, this reweights the *basis directly*, so it
    must own its basis ``N``; it cannot pass through the
    ``-Z(Z^T H Z)^-1 Z^T`` path (which would recompute a different ``Z``).
    Returns the raw weighted projector; anchor/alpha/sign/partition are the
    caller's concern.
    """
    nE = N.shape[0]
    if N.shape[1] == 0:
        return np.zeros((nE, nE))
    overlap = np.abs(N.T @ np.asarray(s_pred, dtype=float))
    if mode == "hard":
        w = (overlap > floor).astype(float)
    elif mode == "soft":
        m = float(overlap.max())
        w = overlap / m if m > floor else np.zeros_like(overlap)
    else:
        raise ValueError(f"mode must be 'hard' or 'soft', got {mode!r}")
    return cast(NDArray[np.float64], (N * w) @ N.T)


# --------------------------------------------------------------------------
# Null-space projector P onto null(A_eq): P = I - A_eq^T (A_eq A_eq^T)^+ A_eq.
# Symmetric, idempotent, and A_eq @ P = 0. Cached by a caller-supplied key (the
# identity of the active equality set): for a fixed problem it is built once;
# when the active set moves (input-dependent inequalities) the key changes and
# it is rebuilt.
# --------------------------------------------------------------------------
_PROJ_CACHE: Dict[Hashable, torch.Tensor] = {}


def nullspace_projector(A_eq: torch.Tensor) -> torch.Tensor:
    """Orthogonal projector onto ``null(A_eq)``: ``I - A_eq^T (A_eq A_eq^T)^+ A_eq``."""
    n = A_eq.shape[1]
    eye = torch.eye(n, dtype=A_eq.dtype, device=A_eq.device)
    gram_pinv = torch.linalg.pinv(A_eq @ A_eq.T)
    return cast(torch.Tensor, eye - A_eq.T @ gram_pinv @ A_eq)


def cached_projector(A_eq: torch.Tensor, key: Hashable) -> torch.Tensor:
    """``nullspace_projector(A_eq)`` memoised under ``key`` (the active-set id)."""
    proj = _PROJ_CACHE.get(key)
    if proj is None:
        proj = nullspace_projector(A_eq)
        _PROJ_CACHE[key] = proj
    return proj


def clear_projector_cache() -> None:
    """Drop all memoised projectors (e.g. between problems or dtypes)."""
    _PROJ_CACHE.clear()


def argsort_relation(
    n: int, dtype: torch.dtype = torch.float64, device: Optional[torch.device] = None
) -> torch.Tensor:
    """Uniform-competition sort relation ``R_ij = d_ij - (1 - d_ij) / (n - 1)``.

    Rows sum to zero, so ``R`` lives in the score-space null of the all-ones
    direction.  Torch spelling of the one canonical implementation,
    :func:`effect_by_residual.losses.ranking.argsort_relation` (numpy), which
    it delegates to: the canonical seat is the losses module because this
    module imports the layer tree, so the loss-side spelling could not
    delegate here without a cycle.
    """
    return torch.as_tensor(_argsort_relation_np(n), dtype=dtype, device=device)


# --------------------------------------------------------------------------
# The softtorch surface: named drop-in ops, each an EffectByResidual layer.
# Layers are memoised because building one resolves the metric and the
# certificate solvers; doing that per call would pay the resolution every
# training step for the same program.
# --------------------------------------------------------------------------
_LAYER_CACHE: Dict[Hashable, EffectByResidual] = {}


def _hard_rank(z: NDArray[np.float64]) -> NDArray[np.float64]:
    """The exact rank vector: argsort of argsort, in the cost's own dtype."""
    ranks: NDArray[np.float64] = np.argsort(np.argsort(z)).astype(z.dtype)
    return ranks


class _RankProgram(Program):
    """The program behind :func:`ebr_argsort`: ranks as the permutahedron argmax.

    Forward: ``s*(z) = argsort(argsort(z))``, the hard rank vector, which is
    the argmax of ``z^T s`` over the permutahedron.  The program writes the
    rows the certificate reads: the budget row ``1^T s = n(n-1)/2`` and the
    box ``0 <= s <= n-1``, and it certifies itself off the returned vertex
    (no LP relaxation is solved at the backward).  Its prior is the
    uniform-competition relation -- the ``prior_jacobian`` contract's ranking
    relation case -- so Eq.14 gives ``J = Pi R``.
    """

    def __init__(self, n: int) -> None:
        super().__init__(fn=_hard_rank, goal="maximize")
        self._n = n
        self.A_eq = np.ones((1, n))
        self.b_eq = np.array([n * (n - 1) / 2.0])
        self.bounds = (0.0, float(n - 1))
        self.self_certificate = self.active_set_certificate

    def prior_jacobian(
        self,
        s_star: Optional[NDArray[np.float64]],
        z: Optional[NDArray[np.float64]],
        metric_inverse: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """The uniform-competition relation ``R``: the program's own surrogate
        sensitivity, replacing the default ``sign * M^-1``."""
        return _argsort_relation_np(self._n)


def ebr_argsort(z: torch.Tensor) -> torch.Tensor:
    """Differentiable rank of ``z`` along the last axis (drop-in hard argsort-of-argsort).

    Forward is the exact rank vector, bit for bit.  Backward is the ``rank``
    subsume configuration's operator: the mean-centring projector of the
    pinned budget row times the uniform-competition relation
    (:func:`effect_by_residual.losses.ranking.argsort_relation`), run as
    ``J = Pi R`` through the one gradient machine
    (:class:`~effect_by_residual.layers.ebr.autograd.EffectByResidualFn`).
    The projector settings are the ``rank`` key's (euclidean metric, equality
    pinned, bound rows dropped); the relation, which ``subsume("rank")``
    carries in the loss as the VJP-track update, is seated here as the
    program's own prior so the whole operator is the layer's Jacobian.  The
    layer is memoised on ``n``.
    """
    n = int(z.shape[-1])
    key: Hashable = ("argsort", n)
    layer = _LAYER_CACHE.get(key)
    if layer is None:
        layer = EffectByResidual(
            _RankProgram(n), metric="euclidean", omega_eq=1.0, omega_ub=0.0
        )
        _LAYER_CACHE[key] = layer
    out: torch.Tensor = layer(z)
    return out


def _block_key(block: Optional[NDArray[np.float64]]) -> Hashable:
    """A constraint block's identity: its shape and its bytes, or ``None``."""
    if block is None:
        return None
    arr = np.ascontiguousarray(np.asarray(block, dtype=np.float64))
    return (arr.shape, arr.tobytes())


def _omega_knob_key(spec: Optional[OmegaSpec]) -> Hashable:
    """An omega knob's identity: the scalar itself, or the row spec's bytes."""
    if spec is None:
        return None
    if isinstance(spec, (int, float)):
        return float(spec)
    return _block_key(np.asarray(spec, dtype=np.float64))


def ebr_lp(
    z: torch.Tensor,
    A_eq: Optional[NDArray[np.float64]] = None,
    b_eq: Optional[NDArray[np.float64]] = None,
    A_ub: Optional[NDArray[np.float64]] = None,
    b_ub: Optional[NDArray[np.float64]] = None,
    bounds: BoundsInput = (0, 1),
    goal: Goal = "minimize",
    *,
    omega_eq: Optional[OmegaSpec] = 1.0,
    omega_ub: Optional[OmegaSpec] = None,
    mu: float = 0.1,
    tikhonov: float = 0.0,
    partition: float = 1.0,
) -> torch.Tensor:
    """Differentiable LP: the exact vertex forward, Eq.14 backward.

    Forward is the program's own solve of ``min/max z^T x`` subject to
    ``A_eq x = b_eq, A_ub x <= b_ub, x in bounds`` (scipy-shaped arguments,
    as :class:`~effect_by_residual.programs.lp.LP` takes them), returned bit
    for bit.  Backward is Eq.14 through an
    :class:`~effect_by_residual.layers.EffectByResidual` layer built from
    these arguments; the omega knobs (``omega_eq``, ``omega_ub``, ``mu``,
    ``tikhonov``, ``partition``) are the layer's own and keep its defaults.

    The layer is MEMOISED on the constraint blocks' bytes (plus ``goal`` and
    the knobs): constructing a layer per call would resolve the metric and
    the certificate solvers every step, so one layer per program identity is
    built and reused for the life of the process.
    """
    n = int(z.shape[-1])
    key: Hashable = (
        "lp",
        _block_key(A_eq),
        _block_key(b_eq),
        _block_key(A_ub),
        _block_key(b_ub),
        _block_key(_normalize_bounds(bounds, n)),
        goal,
        _omega_knob_key(omega_eq),
        _omega_knob_key(omega_ub),
        float(mu),
        float(tikhonov),
        float(partition),
    )
    layer = _LAYER_CACHE.get(key)
    if layer is None:
        layer = EffectByResidual(
            LP(A_eq=A_eq, b_eq=b_eq, A_ub=A_ub, b_ub=b_ub, bounds=bounds, goal=goal),
            metric="euclidean",
            omega_eq=omega_eq,
            omega_ub=omega_ub,
            mu=mu,
            tikhonov=tikhonov,
            partition=partition,
        )
        _LAYER_CACHE[key] = layer
    out: torch.Tensor = layer(z)
    return out


def ebr_vq(
    z_e: torch.Tensor, codebook: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Differentiable vector quantization -- a drop-in for the VQ-VAE STE.

    Forward is the exact nearest-codebook assignment: per sample, the
    assignment program's own vertex -- the argmin of the codebook distances
    over the simplex ``{a >= 0, 1^T a = 1}``, an existing
    :class:`~effect_by_residual.programs.lp.LP` (no new solver) whose
    solution is the one-hot row of the nearest codebook entry.  Backward is
    the same machine over that program with the simplex row pinned and the
    box rows dropped, so the distances receive ``w @ (Pi P)`` with ``Pi``
    the mean-centring projector and ``P = -I`` the argmin prior -- the
    ``-(I - 11^T/K)`` route of the deleted implementation, now read off
    Eq.14 -- and the gradient reaches ``z_e`` through ``torch.cdist``'s own
    derivative.  The layer is memoised on the codebook size ``K``.

    Parameters
    ----------
    z_e : torch.Tensor
        Encoder outputs, shape ``(B, d)``.
    codebook : torch.Tensor
        Codebook, shape ``(K, d)``.

    Returns
    -------
    (z_q, assignment) : Tuple[torch.Tensor, torch.Tensor]
        ``z_q`` the quantized vectors ``(B, d)`` (the selected rows), and the
        assignment ``(B, K)`` carrying the EbR backward.
    """
    dists = torch.cdist(z_e, codebook)
    k = int(codebook.shape[0])
    key: Hashable = ("vq", k)
    layer = _LAYER_CACHE.get(key)
    if layer is None:
        program = LP(A_eq=np.ones((1, k)), b_eq=np.array([1.0]), bounds=(0, 1))
        # The forward lands on its own vertex (the solve snaps integral
        # vertices exactly), so it certifies itself: no second LP at the
        # backward, and with both omegas named no dual is ever divided by.
        program.self_certificate = program.active_set_certificate
        layer = EffectByResidual(
            program, metric="euclidean", omega_eq=1.0, omega_ub=0.0
        )
        _LAYER_CACHE[key] = layer
    assignment: torch.Tensor = layer(dists)
    z_q = assignment @ codebook
    return z_q, assignment


__all__ = [
    "EdgeToVertexSpace",
    "SolverKeyword",
    "SolverKeywords",
    "activity_weighted_jacobian",
    "_vectorize",
    "_vectorize_pt",
    "apply_fn",
    "at_sample",
    "per_sample_solve",
    "nullspace_projector",
    "cached_projector",
    "clear_projector_cache",
    "argsort_relation",
    "ebr_argsort",
    "ebr_lp",
    "ebr_vq",
    "implicit_sinkhorn",
]
