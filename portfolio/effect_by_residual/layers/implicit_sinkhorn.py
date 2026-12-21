"""ImplicitSinkhorn: O(1)-memory differentiable entropic optimal transport.

Standard differentiable Sinkhorn unrolls ``T`` matrix-scaling iterations and
lets autograd differentiate through all of them -- correct, but the tape stores
every iterate, so backward memory is ``O(T)``.

``ImplicitSinkhorn`` runs the same log-domain unroll under ``no_grad`` (so nothing
is taped), saves only the converged plan ``P`` (``m x n``), and computes the
backward from the *implicit* entropic-OT gradient at the optimum.  The gradient
equals the autograd-through-unroll gradient to machine precision once the unroll
has converged, at ``O(1)`` memory in ``T``.

Backward derivation.  At the entropic optimum ``P_ij = exp((f_i+g_j-C_ij)/mu)``
the marginal constraints ``P 1 = a`` and ``P^T 1 = b`` hold, and the response of
the potentials to a cost perturbation is the diagonally-weighted marginal
(KKT) system with ``H = P/mu`` (the entropy Hessian on the edges)::

    [ diag(r)   H   ] [ alpha ]   [ (H . G) 1   ]
    [   H^T   diag(c)] [ beta  ] = [ (H . G)^T 1 ],   r = H 1,  c = H^T 1

for upstream ``G = dL/dP``.  The system is the transport-incidence gram
weighted by ``H`` (see :class:`~effect_by_residual.backends.sinkhorn.
TransportIncidence`), rank ``m+n-1`` (one redundant marginal), solved here in
the min-norm sense.  The cost gradient is then::

    dC = H . (alpha (+) beta - G).

This module is torch (autograd); the ``backends.sinkhorn`` primitives are
numpy, so the marginal system is handled directly in torch here.  Two solvers,
dispatched by size (``solver="auto"``):

* dense  -- assemble the ``(m+n)`` gram, min-norm ``lstsq``.  Exact, but the
  matrix is ``O((m+n)^2)`` memory (258 GiB at ``m = batch*tokens`` in the VQ
  case) and the solve ``O((m+n)^3)``.
* cg     -- matrix-free conjugate gradient on the same system using only the
  mat-vecs ``diag(r) v``, ``H v``, ``H^T u`` (each ``O(m n)`` compute,
  ``O(m+n)`` memory); the rank-deficient direction ``(1_m, -1_n)`` (the
  redundant-marginal null space of the gram) is deflated, which reproduces the
  min-norm solution.  Verified against the dense solve to ~1e-14 on ``dC``.
"""

from __future__ import annotations

from typing import Any, Optional

import torch

from .base import apply_fn

__all__ = [
    "ImplicitSinkhorn",
    "entropic_implicit_vjp",
    "implicit_sinkhorn",
    "sinkhorn_plan",
]

# ``solver="auto"`` uses the dense solve up to this system size and CG above.
# Timed (float64, cpu): at m+n=512 dense 3.4 ms vs cg 0.5 ms and both trivial;
# beyond it cg is strictly faster (81.9 ms vs 2.5 ms at m+n=2048) and the dense
# matrix memory grows quadratically, so the threshold only keeps the simplest
# exact path for small problems.
_DENSE_MAX = 512

_SOLVERS = ("auto", "dense", "cg")


def sinkhorn_plan(
    C: torch.Tensor,
    log_a: torch.Tensor,
    log_b: torch.Tensor,
    mu: float,
    T: int,
    tol: Optional[float] = None,
) -> torch.Tensor:
    """Log-domain marginal-scaling iterations; returns the plan ``P``.

    Device-agnostic: runs wherever ``C`` lives (cpu or cuda).  The shared
    iteration for both :class:`ImplicitSinkhorn` (fixed ``T``, ``tol=None``)
    and the ``backend="torch"`` forward of ``LogEntropyLP``.
    With ``tol`` set, stops once the row-marginal violation drops below it
    (the column marginal is exact after every ``g`` update) -- the same
    criterion as the numpy ``backends.sinkhorn.solve_entropic_transport``.
    """
    f = C.new_zeros(C.shape[0])
    g = C.new_zeros(C.shape[1])
    a = torch.exp(log_a) if tol is not None else None
    for _ in range(T):
        f = mu * (log_a - torch.logsumexp((g[None, :] - C) / mu, dim=1))
        g = mu * (log_b - torch.logsumexp((f[:, None] - C) / mu, dim=0))
        if a is not None and tol is not None:
            row_sum = torch.exp(
                torch.logsumexp((f[:, None] + g[None, :] - C) / mu, dim=1)
            )
            if float((row_sum - a).abs().max()) <= tol:
                break
    return torch.exp((f[:, None] + g[None, :] - C) / mu)


def _marginal_solve_dense(
    H: torch.Tensor, r: torch.Tensor, c: torch.Tensor, rhs: torch.Tensor
) -> torch.Tensor:
    """Assemble the ``(m+n)`` marginal gram and solve min-norm by ``lstsq``."""
    m, n = H.shape
    M = H.new_zeros(m + n, m + n)
    M[:m, :m] = torch.diag(r)
    M[:m, m:] = H
    M[m:, :m] = H.t()
    M[m:, m:] = torch.diag(c)
    # rank m+n-1 (redundant marginal) -> min-norm least-squares solve.  On CPU
    # pin the SVD driver 'gelsd': bit-reproducible for the same input, unlike the
    # default rank-revealing 'gelsy' (QR with column pivoting) whose pivots can
    # vary.  'gelsd' is CPU-only, so CUDA keeps its own default driver.
    driver = "gelsd" if M.device.type == "cpu" else None
    sol: torch.Tensor = torch.linalg.lstsq(
        M, rhs.unsqueeze(1), driver=driver
    ).solution.squeeze(1)
    return sol


def _marginal_solve_cg(
    H: torch.Tensor,
    r: torch.Tensor,
    c: torch.Tensor,
    rhs: torch.Tensor,
    rtol: float = 1e-12,
) -> torch.Tensor:
    """Matrix-free CG on the marginal gram; never materializes the matrix.

    The gram ``[[diag(r), H], [H^T, diag(c)]]`` is PSD with the single null
    direction ``z = (1_m, -1_n)`` (the redundant marginal).  ``rhs`` is
    consistent (``rhs . z = 0``), so CG from ``0`` stays on ``range``; the
    ``z`` component is deflated each apply for numerical safety, which pins
    the min-norm solution (the same one ``lstsq`` returns, since min-norm
    means no component along the null direction).  Each mat-vec is
    ``diag`` scalings plus ``H v`` / ``H^T u`` -- ``O(m n)`` compute and
    ``O(m+n)`` memory.
    """
    m, n = H.shape
    z = torch.cat([torch.ones_like(r), -torch.ones_like(c)])
    z_nrm2 = float(m + n)

    def matvec(v: torch.Tensor) -> torch.Tensor:
        va, vb = v[:m], v[m:]
        return torch.cat([r * va + H @ vb, H.t() @ va + c * vb])

    def deflate(v: torch.Tensor) -> torch.Tensor:
        return v - (v @ z / z_nrm2) * z

    b_vec = deflate(rhs)
    x = torch.zeros_like(b_vec)
    res = b_vec.clone()
    p = res.clone()
    rs = res @ res
    tol2 = (rtol * max(float(b_vec.norm()), 1e-300)) ** 2
    for _ in range(10 * (m + n)):
        if float(rs) <= tol2:
            break
        Ap = deflate(matvec(p))
        step = rs / (p @ Ap)
        x = x + step * p
        res = res - step * Ap
        rs_new = res @ res
        p = res + (rs_new / rs) * p
        rs = rs_new
    return x


def entropic_implicit_vjp(
    P: torch.Tensor, mu: float, G: torch.Tensor, solver: str = "auto"
) -> torch.Tensor:
    """The implicit entropic-OT cost gradient at the plan ``P``.

    Given upstream ``G = dL/dP``, solves the marginal gram system at ``P``
    (dense min-norm ``lstsq`` below ``_DENSE_MAX``, matrix-free CG above)
    and returns ``dL/dC`` for the MINIMIZE-orientation entropic transport.
    This is the single implementation of the corner's backward -- shared by
    :class:`ImplicitSinkhorn` and by the EbR layer's torch path (the
    ``J_EbR(Sinkhorn)`` range-space form on the transport structure).
    """
    if solver not in _SOLVERS:
        raise ValueError(f"solver must be one of {_SOLVERS}, got {solver!r}")
    H = P / mu  # metric inverse on the edges (entropy Hessian is mu/P)
    m, n = H.shape
    r, c = H.sum(1), H.sum(0)
    HG = H * G
    rhs = torch.cat([HG.sum(1), HG.sum(0)])  # (m+n,)
    if solver == "cg" or (solver == "auto" and m + n > _DENSE_MAX):
        sol = _marginal_solve_cg(H, r, c, rhs)
    else:
        sol = _marginal_solve_dense(H, r, c, rhs)
    alpha, beta = sol[:m], sol[m:]
    return H * (alpha[:, None] + beta[None, :] - G)


class ImplicitSinkhorn(torch.autograd.Function):
    """Entropic OT plan with an implicit, ``O(1)``-in-``T`` backward.

    Forward and gradient are bit-identical (to machine precision) to
    ``sinkhorn_unroll`` differentiated by autograd, once the unroll has
    converged -- but backward memory does not grow with ``T``.

    This Function carries no independent math: it is sugar over the
    ``subsume("sinkhorn", ...)`` corner -- forward is the shared
    :func:`sinkhorn_plan` scaling loop (the same loop the
    ``LogEntropyLP`` torch engine runs), backward the shared
    :func:`entropic_implicit_vjp` (the same solve the EbR layer's torch path
    applies as ``J_EbR(Sinkhorn)``).
    """

    @staticmethod
    def forward(
        ctx: Any,
        C: torch.Tensor,
        log_a: torch.Tensor,
        log_b: torch.Tensor,
        mu: float,
        T: int,
        solver: str = "auto",
    ) -> torch.Tensor:
        if solver not in _SOLVERS:
            raise ValueError(f"solver must be one of {_SOLVERS}, got {solver!r}")
        with torch.no_grad():
            P = sinkhorn_plan(C, log_a, log_b, mu, T)
        ctx.save_for_backward(P)
        ctx.mu = mu
        ctx.solver = solver
        return P

    @staticmethod
    def backward(
        ctx: Any, G: torch.Tensor
    ) -> tuple[torch.Tensor, None, None, None, None, None]:
        (P,) = ctx.saved_tensors
        dC = entropic_implicit_vjp(P, ctx.mu, G, ctx.solver)
        return dC, None, None, None, None, None


def implicit_sinkhorn(
    C: torch.Tensor,
    a: Optional[torch.Tensor] = None,
    b: Optional[torch.Tensor] = None,
    mu: float = 0.1,
    T: int = 100,
    solver: str = "auto",
) -> torch.Tensor:
    """Entropic OT plan for cost ``C`` at temperature ``mu``, ``O(1)`` backward.

    ``a`` / ``b`` are the row / column marginals (default uniform ``1/m`` /
    ``1/n``).  Runs ``T`` Sinkhorn iterations; the gradient w.r.t. ``C`` is the
    implicit entropic-OT gradient (see :class:`ImplicitSinkhorn`), so backward
    memory is independent of ``T``.  ``solver`` picks the marginal-system
    solver of the backward: ``"dense"`` (min-norm ``lstsq``), ``"cg"``
    (matrix-free, ``O(m+n)`` memory), or ``"auto"`` (dense up to
    ``m+n <= 512``, cg above).  Returns the ``m x n`` transport plan.
    """
    m, n = C.shape
    if a is None:
        a = C.new_full((m,), 1.0 / m)
    if b is None:
        b = C.new_full((n,), 1.0 / n)
    return apply_fn(ImplicitSinkhorn, C, torch.log(a), torch.log(b), mu, T, solver)
