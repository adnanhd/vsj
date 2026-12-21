"""Vectorized EBR Jacobian solver via Laplacian dual / Gram inverse.

Solves the same F @ J_full = 0 equation as linalg.py, but computes all
columns of J simultaneously from a single matrix factorization instead
of nE separate least-squares solves.

Complexity:
    linalg: O(nV * nE^2 * nE)  : nE per-column lstsq, each O(nV * nE)
    algo:   O(nV^3 + nV * nE^2) : one factorization + one matrix multiply

For sparse incidence matrices (nV << nE), this is dramatically faster.

Torch-native: every operation runs on torch.Tensor. Inputs may be
np.ndarray or torch.Tensor; outputs are always torch.Tensor at the
caller's device/dtype (float64 by default for linalg accuracy). Callers
that need numpy can do ``J.cpu().numpy()`` at the boundary.
"""

from functools import wraps
from typing import Any, Callable, Dict, Optional, Tuple, Union

import numpy as np
import torch
from numpy.typing import NDArray

ArrayLike = Union[NDArray[np.float64], torch.Tensor]


def _to_tensor(
    x: ArrayLike,
    dtype: torch.dtype = torch.float64,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Promote numpy arrays and torch tensors to a torch tensor of
    ``dtype`` on ``device`` (default: keep input's device for tensors,
    cpu for numpy arrays). Existing tensors are dtype-cast when needed
    but never re-allocated."""
    if isinstance(x, torch.Tensor):
        out = x.to(dtype=dtype) if x.dtype != dtype else x
        return out if device is None else out.to(device=device)
    return torch.as_tensor(np.asarray(x), dtype=dtype, device=device)


def _cache_on_F(fn: Callable[..., torch.Tensor]) -> Callable[..., torch.Tensor]:
    """Cache result keyed on F's byte-content + shape + dtype + device.

    A content hash is the only key that is collision-free across the
    lifetime of a process: identity-based keys (``id(F)``, ``data_ptr``)
    are unsafe because intermediate ``_to_tensor`` calls produce fresh
    tensors that may share an address with a garbage-collected tensor.
    The cost is one ``tobytes`` (CPU transfer for GPU tensors) per call;
    callers that need GPU caching should cache at a higher level.

    The cache is correct as long as F is not mutated in place; in our
    usage F is a Program's A_eq matrix, set once at Program construction
    and treated as immutable thereafter.
    """
    cache: Dict[Tuple[Any, ...], torch.Tensor] = {}

    @wraps(fn)
    def wrapper(F: torch.Tensor) -> torch.Tensor:
        key = (
            F.detach().cpu().numpy().tobytes(),
            tuple(F.shape),
            F.dtype,
            F.device,
        )
        if key not in cache:
            cache[key] = fn(F)
        return cache[key]

    wrapper.cache = cache  # type: ignore[attr-defined]
    return wrapper


def effect_by_residual_algo(
    F: ArrayLike,
    alpha: Optional[ArrayLike] = None,
) -> torch.Tensor:
    """Vectorized EBR Jacobian: F @ J_full = 0 with diagonal = alpha.

    Computes all columns simultaneously via the Laplacian dual (when
    nV <= nE) or Gram inverse (when nV > nE).

    Parameters
    ----------
    F : array-like, shape (nV, nE)
        Constraint (incidence) matrix where F s = b. Accepts np.ndarray
        or torch.Tensor; internally promoted to float64 tensor.
    alpha : array-like of shape (nE,), optional
        Per-edge diagonal. If None, defaults to ones.
        lstsq is linear in the RHS, so J_full(alpha) = J_full(1) @ diag(alpha).

    Returns
    -------
    J : torch.Tensor, shape (nE, nE), dtype float64
        Estimated Jacobian where J[:,e] = ds/dz_e. On the same device as
        the input tensor (or CPU for numpy inputs).
    """
    F_t = _to_tensor(F)
    nV, nE = F_t.shape

    if alpha is None:
        alpha_vec = torch.ones(nE, dtype=F_t.dtype, device=F_t.device)
    else:
        alpha_vec = _to_tensor(alpha, dtype=F_t.dtype, device=F_t.device)

    if nV <= nE:
        J_full_unit = _laplacian_dual(F_t)
    else:
        J_full_unit = _gram_inverse(F_t)

    # Scale columns by alpha: J_full(alpha) = J_full(1) @ diag(alpha)
    return J_full_unit * alpha_vec.unsqueeze(0)


@_cache_on_F
def _laplacian_dual(F: torch.Tensor) -> torch.Tensor:
    """Vectorized solver for the underdetermined case (nV <= nE).

    Derives from KKT conditions of min ||j||^2 s.t. Fj=0, j[e]=1:
        L = F @ F^T           (nV x nV graph Laplacian)
        X = pinv(L) @ F       (nV x nE)
        M = F^T @ X           (nE x nE)
        J_full[:, e] = (M[:, e] - e_e) / (M[e,e] - 1)

    O(nV^3 + nV * nE^2) total.
    """
    nV, nE = F.shape
    L = F @ F.T
    X = torch.linalg.pinv(L) @ F
    M = F.T @ X

    denom = M.diagonal() - 1.0
    feasible = denom.abs() >= 1e-10

    I_nE = torch.eye(nE, dtype=F.dtype, device=F.device)
    J_full = torch.zeros((nE, nE), dtype=F.dtype, device=F.device)

    # Solve feasible columns; infeasible (must-use) columns handled below
    if feasible.any():
        J_full[:, feasible] = (M[:, feasible] - I_nE[:, feasible]) / denom[
            feasible
        ].unsqueeze(0)
    J_full.fill_diagonal_(1.0)

    # Infeasible (must-use) columns: fall back to per-column min-norm lstsq.
    # NumPy's LAPACK driver is used here rather than torch.linalg.lstsq: the
    # latter is numerically unreliable on its first invocation in a process on
    # some torch CPU builds (returns a wrong solution for this rank-deficient
    # system when it follows a pinv in the same call), which silently corrupts
    # the must-use columns. np.linalg.lstsq is order-independent and matches the
    # effect_by_residual_linalg reference exactly.
    F_np = F.detach().cpu().numpy()
    infeasible_idx = (~feasible).nonzero(as_tuple=False).flatten().tolist()
    for e in infeasible_idx:
        others = [i for i in range(nE) if i != e]
        sol_np = np.linalg.lstsq(F_np[:, others], -F_np[:, e], rcond=None)[0]
        sol = torch.as_tensor(sol_np, dtype=F.dtype, device=F.device)
        J_full[e, e] = 1.0
        for idx, ep in enumerate(others):
            J_full[ep, e] = sol[idx]

    return J_full


@_cache_on_F
def _gram_inverse(F: torch.Tensor) -> torch.Tensor:
    """Vectorized solver for the overdetermined case (nV > nE).

    Derives from min ||Fj||^2 s.t. j[e]=1:
        G = F^T @ F            (nE x nE Gram matrix)
        J_full[:, e] = G_inv[:, e] / G_inv[e, e]

    O(nV * nE^2 + nE^3) total.
    """
    nV, nE = F.shape
    G = F.T @ F
    try:
        G_inv = torch.linalg.inv(G)
    except RuntimeError as e:
        # torch raises ``torch._C._LinAlgError`` (a RuntimeError subclass)
        # when G is singular; surface as ValueError to match the existing
        # API and pin-down with rank info.
        rank = int(torch.linalg.matrix_rank(F).item())
        raise ValueError(
            f"Gram inverse failed: G = F^T F is singular. "
            + f"F shape=({nV}, {nE}), rank(F)={rank}"
        ) from e

    diag = G_inv.diagonal()
    if (diag.abs() < 1e-10).any():
        rank = int(torch.linalg.matrix_rank(F).item())
        raise ValueError(
            f"Gram inverse has near-zero diagonal "
            + f"(min |diag|={diag.abs().min().item():.2e}). "
            + f"F shape=({nV}, {nE}), rank(F)={rank}"
        )

    result: torch.Tensor = G_inv / diag.unsqueeze(0)
    return result
