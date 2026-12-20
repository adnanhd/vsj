"""Shared autograd primitives for surrogate gradient estimation.

SurrogateGradientFn: generic solver + pre-computed Jacobian backward.
Used by STE, EffectAll, and VSJLayer modules to avoid
recomputing the Jacobian on every forward pass.
"""

from typing import (
    Any,
    Callable,
    Dict,
    Hashable,
    List,
    NamedTuple,
    Optional,
    Tuple,
    Type,
    Union,
    cast,
)

import numpy as np
import torch

from ._typing import NDArray
from .jacobians.cone import cone_project
from .jacobians.nullspace import null_space_projection
from .programs.base import Program

# Per-sample cone ingredients: (A_tight, lo_active, hi_active) for one sample.
ConeIngredients = Tuple[Optional[NDArray], Optional[NDArray], Optional[NDArray]]

#: One keyword a call hands the solver beside the cost: a scalar or array the
#: whole batch shares, or one right-hand side / constraint matrix per sample.
SolverKeyword = Union[None, int, float, NDArray, List[Optional[NDArray]]]
#: The keywords of one call, keyed by the solver parameter they name.
SolverKeywords = Dict[str, SolverKeyword]


class ConeData(NamedTuple):
    """Non-tensor payload carried into the cone backward.

    ``P_eq`` is the two-sided equality subspace projector (or ``None``);
    ``A_eq`` the equality rows used by the ADMM solver (or ``None``);
    ``per_sample`` one ``(A_tight, lo_active, hi_active)`` ingredient tuple per
    batch row (a single-element list in the 1-D case); ``scale = sign /
    partition``; ``solver`` is ``"dykstra"`` or ``"admm"`` and ``rho`` the
    initial ADMM penalty.
    """

    P_eq: Optional[NDArray]
    A_eq: Optional[NDArray]
    per_sample: List[ConeIngredients]
    scale: float
    solver: str
    rho: float
    # H-metric whitening (H^{1/2}, H^{-1/2}) for the metric port. Both None
    # => the Euclidean (metric-free) projection.
    W: Optional[NDArray] = None
    Winv: Optional[NDArray] = None


def apply_fn(fn: Type[torch.autograd.Function], *args: Any) -> torch.Tensor:
    """Typed wrapper around ``Function.apply``.

    ``torch.autograd.Function.apply`` is untyped in torch's stubs (it
    returns ``Any`` and is itself an untyped callable), so every direct
    ``SomeFn.apply(...)`` call trips ``--strict``'s ``no-untyped-call`` /
    ``no-any-return``. Routing through this one wrapper localises the
    single ``type: ignore`` and gives every call site a ``Tensor`` result.
    """
    return cast(torch.Tensor, fn.apply(*args))  # type: ignore[no-untyped-call]


def _vectorize(fn: Callable[[NDArray], NDArray], x: NDArray) -> NDArray:
    """Apply fn over batch dimension (numpy)."""
    if x.ndim == 1:
        return fn(x)
    return np.stack([fn(x[i]) for i in range(x.shape[0])])


def at_sample(value: SolverKeyword, i: int, batch: int) -> SolverKeyword:
    """Sample ``i``'s share of one keyword.

    A value carrying one entry per sample (per-sample shortest-path endpoints,
    one right-hand side per sample) is indexed; any other value is the same at
    every sample.
    """
    if isinstance(value, (np.ndarray, list)) and len(value) == batch:
        entry: SolverKeyword = value[i]
        return entry
    return value


def per_sample_solve(solver: Program, c: NDArray, keywords: SolverKeywords) -> NDArray:
    """``s*(c)`` per cost row, each row solved with its own share of ``keywords``."""
    if c.ndim == 1:
        return solver(c, **keywords)
    batch = c.shape[0]
    return np.stack(
        [
            solver(
                c[i], **{name: at_sample(v, i, batch) for name, v in keywords.items()}
            )
            for i in range(batch)
        ]
    )


def _vectorize_pt(fn: Callable[[NDArray], NDArray], x: torch.Tensor) -> torch.Tensor:
    """Apply a numpy-based solver over the batch dimension of a torch tensor."""
    c_np = x.detach().cpu().numpy()
    s_np = _vectorize(fn, c_np)
    return torch.from_numpy(s_np).to(x.device, x.dtype)


class SurrogateGradientFn(torch.autograd.Function):
    """Solver with a pre-computed surrogate Jacobian and optional regularizer.

    Forward:  y = solver(x)
    Backward: dL/dx = dL/dy @ J                  (R is None)
              dL/dx = dL/dy @ J + x @ R          (R given, symmetric PSD)

    ``R`` is the pre-combined additive backward regularizer.  The row-space
    edge Laplacian (``lambda_L * L_E``, ``L_E = A_eq^T A_eq``) and the
    cycle-space Laplacian (``lambda_C * Q``, ``Q = N L_cyc N^T``) both have the
    form ``lambda * x @ M`` with ``M`` symmetric PSD on orthogonal subspaces,
    so they sum into a single ``R = lambda_L L_E + lambda_C Q``.

    Accepts numpy-based solvers (Program, BIP, LP).  ``R`` is optional; the
    backward returns a gradient tuple matching the number of forward inputs.
    """

    @staticmethod
    def forward(
        ctx: Any,
        c: torch.Tensor,
        solver: Program,
        J: torch.Tensor,
        R: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        Jd = J.to(device=c.device, dtype=c.dtype)
        if R is None:
            ctx.save_for_backward(Jd)
            ctx.has_R = False
        else:
            ctx.save_for_backward(
                Jd, R.to(device=c.device, dtype=c.dtype), c.detach().clone()
            )
            ctx.has_R = True
        c_np = c.detach().cpu().numpy()
        s_np = _vectorize(solver, c_np)
        return torch.from_numpy(s_np).to(c.device, c.dtype)

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> Tuple[Any, ...]:
        grad_c = grad_output @ ctx.saved_tensors[0]
        if ctx.has_R:
            _, R, c = ctx.saved_tensors
            grad_c = grad_c + c @ R
        # Match the gradient tuple length to the number of forward inputs
        # (3 for the c/solver/J call, 4 when R is also passed).
        n_inputs = len(ctx.needs_input_grad)
        return (grad_c,) + (None,) * (n_inputs - 1)


def _whiten(H: NDArray, eps: float = 1e-12) -> Tuple[NDArray, NDArray]:
    """Return (W, Winv) = (H^{1/2}, H^{-1/2}) for an SPD metric H.

    Symmetrizes H, eigendecomposes, and clamps eigenvalues to ``eps`` before the
    square root / inverse-square-root so a numerically semidefinite H stays
    invertible.
    """
    Hs = 0.5 * (np.asarray(H, dtype=float) + np.asarray(H, dtype=float).T)
    evals, V = np.linalg.eigh(Hs)
    evals = np.clip(evals, eps, None)
    root = np.sqrt(evals)
    W = (V * root) @ V.T
    Winv = (V / root) @ V.T
    return W, Winv


def _whitened_eq(data: "ConeData") -> Tuple[Optional[NDArray], Optional[NDArray]]:
    """Whiten the (constant) equality block once per backward: A_eq Winv and the
    orthogonal projector onto its null space. ``(None, None)`` when no equalities.
    """
    if data.Winv is None or data.A_eq is None:
        return None, None
    A_eq_w = np.asarray(data.A_eq, dtype=float) @ data.Winv
    P_eq_w = null_space_projection(A_eq_w).cpu().numpy()
    return A_eq_w, P_eq_w


def _project_cone_sample(
    g: NDArray,
    ingredients: ConeIngredients,
    data: "ConeData",
    eqw: Tuple[Optional[NDArray], Optional[NDArray]],
) -> NDArray:
    """Project one sample's incoming gradient onto its tangent cone.

    Euclidean when ``data.Winv is None`` (unchanged behavior); otherwise the
    H-metric projection via the whitening change of variables d = Winv u, so the
    cone projection runs in the H inner product while still being one-sided
    (vertex-safe). The active box bounds, which are coordinate-wise in d, become
    general one-sided rows ``-Winv[i]`` (d_i>=0) / ``+Winv[i]`` (d_i<=0) in u.
    """
    A_tight, lo_active, hi_active = ingredients
    if data.Winv is None:
        d, _ = cone_project(
            g,
            A_tight,
            lo_active,
            hi_active,
            P_eq=data.P_eq,
            A_eq=data.A_eq,
            solver=data.solver,
            rho=data.rho,
        )
        return d
    Winv = data.Winv
    rows: List[NDArray] = []
    if A_tight is not None:
        rows.append(np.asarray(A_tight, dtype=float) @ Winv)
    if lo_active is not None and lo_active.any():
        rows.append(-Winv[lo_active])
    if hi_active is not None and hi_active.any():
        rows.append(Winv[hi_active])
    A_tight_w = np.vstack(rows) if rows else None
    A_eq_w, P_eq_w = eqw
    u, _ = cone_project(
        data.W @ g,
        A_tight_w,
        None,
        None,
        P_eq=P_eq_w,
        A_eq=A_eq_w,
        solver=data.solver,
        rho=data.rho,
    )
    return Winv @ u


class ConeSurrogateGradientFn(torch.autograd.Function):
    """Solver with a per-sample one-sided (tangent-cone) backward.

    Forward:  y = solutions (the solver output, passed through).
    Backward: dL/dc[i] = scale * Pi_T( dL/dy[i] )

    where ``Pi_T`` is the Euclidean projection onto the per-sample tangent set
    ``T = {A_eq d = 0, A_tight d <= 0, box one-sided}`` computed by
    :func:`vsj.jacobians.cone.cone_project`.  Unlike
    :class:`SurrogateGradientFn`, the backward is nonlinear in the incoming
    gradient (which one-sided walls bind depends on its direction), so there is
    no fixed Jacobian matrix -- the projection runs once per backward per sample.

    ``cone_data`` is a :class:`ConeData` carrying the equality block, the
    per-sample tangent walls, ``scale = sign / partition``, and the cone solver
    choice (``"dykstra"`` / ``"admm"`` with its penalty ``rho``).
    """

    @staticmethod
    def forward(
        ctx: Any,
        c: torch.Tensor,
        solutions: torch.Tensor,
        cone_data: ConeData,
    ) -> torch.Tensor:
        ctx.cone_data = cone_data
        return solutions

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> Tuple[Any, ...]:
        data: ConeData = ctx.cone_data
        g = grad_output.detach().cpu().numpy()
        eqw = _whitened_eq(data)
        if grad_output.dim() == 1:
            out = data.scale * _project_cone_sample(g, data.per_sample[0], data, eqw)
        else:
            out = np.stack(
                [
                    data.scale
                    * _project_cone_sample(g[i], data.per_sample[i], data, eqw)
                    for i in range(len(data.per_sample))
                ]
            )
        grad_c = torch.from_numpy(out).to(grad_output.device, grad_output.dtype)
        return grad_c, None, None


class VertexToEdgeSpace(torch.autograd.Function):
    """Gather vertex-space costs onto edges for an edge-only solver.

    Forward:  c_edge[..., e] = c_vertex[..., dst_idx[e]]    (gather by destination)
    Backward: grad_vertex[..., v] = sum_{e: dst_idx[e]=v} grad_edge[..., e]

    Lets an edge-space baseline (DCOL/QPTL/IntOpt) consume a vertex-cost problem.
    Composed with EdgeToVertexSpace its Jacobian is M^T J_edge M (the edge<->vertex
    bridge, sum reduction) -- for baselines only; VSJ uses the native vertex LP.
    """

    @staticmethod
    def forward(
        ctx: Any, c_vertex: torch.Tensor, dst_idx: torch.Tensor, n_vertices: int
    ) -> torch.Tensor:
        ctx.save_for_backward(dst_idx)
        ctx.n_vertices = int(n_vertices)
        return c_vertex.index_select(-1, dst_idx)

    @staticmethod
    def backward(ctx: Any, grad_edge: torch.Tensor) -> Tuple[Any, ...]:
        (dst_idx,) = ctx.saved_tensors
        grad_vertex = grad_edge.new_zeros(*grad_edge.shape[:-1], ctx.n_vertices)
        grad_vertex.index_add_(-1, dst_idx, grad_edge)
        return grad_vertex, None, None


class EdgeToVertexSpace(torch.autograd.Function):
    """Scatter an edge-space solution to vertices with a chosen reduction.

    reduction='sum':  s_vertex[..., v] = sum_{e: dst_idx[e]=v} s_edge[..., e]
                      backward grad_edge[..., e] = grad_vertex[..., dst_idx[e]]
    reduction='mean': s_vertex[..., v] = mean over the in-edges of v
                      backward grad_edge[..., e] = grad_vertex[..., dst_idx[e]] / count[dst_idx[e]]

    Composed with VertexToEdgeSpace: sum -> M^T J_edge M (the standard
    edge<->vertex bridge), mean -> the degree-normalized variant.  The gather
    index (dst_idx) and the reduction are both caller-supplied.  Baselines only;
    VSJ uses the native vertex LP.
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
    N: NDArray,
    s_pred: NDArray,
    mode: str = "soft",
    floor: float = 1e-8,
) -> NDArray:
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
    return cast(NDArray, (N * w) @ N.T)


# ---------------------------------------------------------------------------
# Forward-exact toolbox: bit-exact forward + backward = grad_out @ J (the
# softjax contrast). vsj_route + closed-form-J wrappers over the machinery.
# ---------------------------------------------------------------------------


class _VSJRoute(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any, z: torch.Tensor, solution: torch.Tensor, J: torch.Tensor
    ) -> torch.Tensor:
        ctx.save_for_backward(J)
        return solution

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> Tuple[torch.Tensor, None, None]:
        (J,) = ctx.saved_tensors
        if J.dim() == 2:
            grad_z = grad_out @ J
        else:  # per-sample Jacobian, shape (B, n, n)
            grad_z = torch.bmm(grad_out.unsqueeze(1), J).squeeze(1)
        return grad_z, None, None


def vsj_route(z: torch.Tensor, solution: torch.Tensor, J: torch.Tensor) -> torch.Tensor:
    """Attach the VSJ backward ``grad_out @ J`` to a bit-exact forward.

    Parameters
    ----------
    z : torch.Tensor
        The upstream tensor the gradient flows back to (e.g. predicted costs).
    solution : torch.Tensor
        The black-box forward output, returned unchanged (bit-exact).
    J : torch.Tensor
        The surrogate Jacobian, shape ``(n, n)`` or per-sample ``(B, n, n)``.

    Returns
    -------
    torch.Tensor
        ``solution`` in the forward; ``grad_out @ J`` in the backward.
    """
    return cast(torch.Tensor, _VSJRoute.apply(z, solution, J))  # type: ignore[no-untyped-call]


# --------------------------------------------------------------------------
# Null-space projector P onto null(A_eq): P = I - A_eq^T (A_eq A_eq^T)^+ A_eq.
# Symmetric, idempotent, and A_eq @ P = 0. Cached by a caller-supplied key (the
# identity of the active equality set): for a fixed problem it is built once;
# when the active set moves (input-dependent inequalities) the key changes and
# it is rebuilt. Closed-form-J ops (sort/rank/argmax/VQ) never touch this.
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
    direction. The sole implementation: ``losses/ranking.py::argsort_relation``
    is the numpy spelling and delegates here.
    """
    eye = torch.eye(n, dtype=dtype, device=device)
    return eye - (torch.ones(n, n, dtype=dtype, device=device) - eye) / (n - 1)


# --------------------------------------------------------------------------
# Primitive wrappers. Each: (1) bit-exact forward, (2) supply its J, (3) route.
# --------------------------------------------------------------------------
def vsj_argsort(z: torch.Tensor) -> torch.Tensor:
    """Differentiable rank of ``z`` along the last axis.

    Forward is the exact rank (double ``argsort``); backward uses the
    closed-form ``J = argsort_relation(n)`` -- no solve and no projector, and
    ``J`` depends only on ``n``.
    """
    n = z.shape[-1]
    ranks = torch.argsort(torch.argsort(z, dim=-1), dim=-1).to(z.dtype)  # bit-exact
    relation = argsort_relation(n, dtype=z.dtype, device=z.device)
    return vsj_route(z, ranks, relation)


def vsj_lp(
    z: torch.Tensor,
    solve: Callable[[torch.Tensor], torch.Tensor],
    A_eq: torch.Tensor,
    sign: float = -1.0,
    key: Optional[Hashable] = None,
) -> torch.Tensor:
    """Differentiable LP/ILP forward: exact ``solve(z)``, backward ``sign * P``.

    ``solve`` is the black-box optimiser (``argmin`` by default, ``sign=-1``);
    ``A_eq`` are the binding equality rows whose null space the gradient is
    projected onto. ``key`` memoises the projector across calls with a fixed
    active set (defaults to ``id(A_eq)``).
    """
    solution = solve(z).to(z.dtype)  # bit-exact solver output
    A_eq = A_eq.to(dtype=z.dtype, device=z.device)
    proj = cached_projector(A_eq, key if key is not None else id(A_eq))
    return vsj_route(z, solution, sign * proj)


def vsj_vq(
    z_e: torch.Tensor, codebook: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Differentiable vector quantization -- a drop-in for the VQ-VAE STE.

    Forward is the exact nearest-codebook assignment (bit-exact). The selection
    lives on the assignment simplex (``sum_k a_k = 1``), so the equality set is
    ``A_eq = ones(1, K)`` and the projector is the centering / zero-sum
    ``P = I - (1/K) 11^T``. The upstream gradient is routed through ``-P``, i.e.
    the null of the simplex constraint.

    Parameters
    ----------
    z_e : torch.Tensor
        Encoder outputs, shape ``(B, d)``.
    codebook : torch.Tensor
        Codebook, shape ``(K, d)``.

    Returns
    -------
    (z_q, assignment) : Tuple[torch.Tensor, torch.Tensor]
        ``z_q`` the quantized vectors ``(B, d)`` (bit-exact selected rows), and
        the routed soft assignment ``(B, K)`` carrying the VSJ backward.
    """
    dists = torch.cdist(z_e, codebook)  # (B, K)
    idx = dists.argmin(dim=-1)  # bit-exact selection
    onehot = torch.zeros_like(dists)
    onehot.scatter_(-1, idx.unsqueeze(-1), 1.0)
    k = codebook.shape[0]
    proj = (
        torch.eye(k, dtype=z_e.dtype, device=z_e.device)
        - torch.ones(k, k, dtype=z_e.dtype, device=z_e.device) / k
    )
    assignment = vsj_route(dists, onehot, -proj)  # grad wrt the K distances
    z_q = assignment @ codebook
    return z_q, assignment


def implicit_sinkhorn(
    C: torch.Tensor,
    a: Optional[torch.Tensor] = None,
    b: Optional[torch.Tensor] = None,
    mu: float = 0.1,
    T: int = 100,
    solver: str = "auto",
) -> torch.Tensor:
    """Entropic transport plan for cost ``C``; implicit ``O(1)``-in-``T`` backward.

    Plain functional entry for :class:`~vsj.layers.ImplicitSinkhorn`:
    forward runs ``T`` log-domain Sinkhorn iterations to the plan at temperature
    ``mu`` (marginals ``a`` / ``b`` default uniform); backward solves the marginal
    gram system at the converged plan instead of differentiating the unroll.
    ``solver`` in {"auto", "dense", "cg"} picks the backward's linear solver.
    """
    from .layers.implicit_sinkhorn import implicit_sinkhorn as _impl

    return _impl(C, a, b, mu=mu, T=T, solver=solver)


__all__ = [
    "SurrogateGradientFn",
    "ConeSurrogateGradientFn",
    "VertexToEdgeSpace",
    "EdgeToVertexSpace",
    "ConeIngredients",
    "ConeData",
    "SolverKeyword",
    "SolverKeywords",
    "activity_weighted_jacobian",
    "_vectorize",
    "_vectorize_pt",
    "at_sample",
    "per_sample_solve",
    "vsj_route",
    "nullspace_projector",
    "cached_projector",
    "clear_projector_cache",
    "argsort_relation",
    "vsj_argsort",
    "vsj_lp",
    "vsj_vq",
    "implicit_sinkhorn",
]
