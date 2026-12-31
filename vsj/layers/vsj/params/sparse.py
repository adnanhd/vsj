"""The VSJ projection for programs too large for a dense Schur complement: sparse rows, a diagonal metric, and
conjugate gradients on ``(F M^-1 F^T + D) x = F g``."""

from typing import Callable

import torch

__all__ = ["SparseRows", "conjugate_gradients", "sparse_projected_covector"]


class SparseRows:
    """The kept rows F: sparse structural rows, then signed unit rows of box faces; d their relaxation 1 / gamma."""

    def __init__(
        self, rows: torch.Tensor, box_idx: torch.Tensor, box_sign: torch.Tensor, d: torch.Tensor
    ) -> None:
        self.rows, self.rows_t, self.box_idx, self.box_sign, self.d = rows, rows.t().coalesce(), box_idx, box_sign, d

    def mv(self, v: torch.Tensor) -> torch.Tensor:
        """F v."""
        return torch.cat([torch.sparse.mm(self.rows, v.unsqueeze(1)).squeeze(1), self.box_sign * v[self.box_idx]])

    def rmv(self, u: torch.Tensor) -> torch.Tensor:
        """F^T u."""
        k = self.rows.shape[0]
        out = torch.sparse.mm(self.rows_t, u[:k].unsqueeze(1)).squeeze(1)
        return out.index_add_(0, self.box_idx, self.box_sign * u[k:])

    def schur_diagonal(self, minv: torch.Tensor) -> torch.Tensor:
        """diag(F M^-1 F^T + D)."""
        idx, vals = self.rows.indices(), self.rows.values()
        head = torch.zeros(self.rows.shape[0], dtype=vals.dtype, device=vals.device)
        head.index_add_(0, idx[0], minv[idx[1]] * vals * vals)
        return torch.cat([head, minv[self.box_idx]]) + self.d


def conjugate_gradients(
    matvec: Callable[[torch.Tensor], torch.Tensor],
    b: torch.Tensor,
    precond: torch.Tensor,
    tol: float = 1e-4,
    max_iter: int = 500,
) -> torch.Tensor:
    """Jacobi-preconditioned conjugate gradients, stopped at ``|r|_inf <= tol`` or after ``min(max_iter, len(b))`` steps."""
    x, r = torch.zeros_like(b), b.clone()
    z = precond * r
    p, rz = z.clone(), r @ z
    for _ in range(min(max_iter, b.shape[0])):
        if float(r.abs().max()) <= tol:
            break
        sp = matvec(p)
        alpha = rz / (p @ sp).clamp_min(1e-300)
        x = x + alpha * p
        r = r - alpha * sp
        z = precond * r
        rz_next = r @ z
        p = z + (rz_next / rz.clamp_min(1e-300)) * p
        rz = rz_next
    return x


def sparse_projected_covector(
    g: torch.Tensor, minv: torch.Tensor, rows: SparseRows, tol: float = 1e-4, max_iter: int = 500
) -> torch.Tensor:
    """``g - M^-1 F^T (F M^-1 F^T + D)^-1 F g`` with ``minv`` the diagonal of ``M^-1``."""
    x = conjugate_gradients(
        lambda p: rows.mv(minv * rows.rmv(p)) + rows.d * p,
        rows.mv(g),
        1.0 / rows.schur_diagonal(minv).clamp_min(1e-30),
        tol,
        max_iter,
    )
    return g - minv * rows.rmv(x)
