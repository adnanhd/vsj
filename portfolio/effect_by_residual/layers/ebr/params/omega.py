"""LP-relaxation certificate solving and the program-block normaliser.

The VSJ operator itself lives in :mod:`.projector`. This module supplies its
inputs: the per-sample certificate (one ``scipy.optimize.linprog`` HiGHS solve,
or a caller-supplied one) and the program-block normaliser.

The certificate LPs of a batch optionally go through a fork-context worker pool
sized by ``EBR_OMEGA_LP_WORKERS`` (default 1 = in-process); workers touch
scipy/numpy only (no torch tensors, no CUDA) and never re-run ``__main__``.
"""

import multiprocessing
import os
from multiprocessing import pool
from typing import List, Optional, Sequence, Tuple, Union

import numpy as np
from numpy.typing import NDArray

from effect_by_residual.backends.highs_retry import linprog_highs

from ....programs.base import Certificate, _normalize_bounds

#: Program constraints: (A_eq, b_eq, A_ub, b_ub, lo, hi) -- scipy-shaped, bounds
#: split into per-variable lower/upper arrays (+-inf = absent).
Constraints = Tuple[
    Optional[NDArray[np.float64]],
    Optional[NDArray[np.float64]],
    Optional[NDArray[np.float64]],
    Optional[NDArray[np.float64]],
    NDArray[np.float64],
    NDArray[np.float64],
]
#: Per-constraint-type omega: a scalar (broadcast to every row of that type)
#: or one weight per source constraint -- the A_eq rows for omega_eq; for
#: omega_ub the A_ub rows then the finite lower/upper bounds in variable
#: order. The candidate rows are a function of the constraints alone, so that
#: length does not move with the cost.
OmegaSpec = Union[float, Sequence[float], NDArray[np.float64]]


def normalize_constraints(
    A_eq: Optional[NDArray[np.float64]],
    b_eq: Optional[NDArray[np.float64]],
    A_ub: Optional[NDArray[np.float64]],
    b_ub: Optional[NDArray[np.float64]],
    bounds: Optional[NDArray[np.float64]],
    n: int,
) -> Constraints:
    """Normalize program constraints for the certificate LP.

    ``bounds`` is the program's (n, 2) array (LP normalizes to that shape),
    or ``None`` for an unbounded program; values >= 1e29 in magnitude are
    treated as infinite (HiGHS convention).
    """
    Ae = None if A_eq is None else np.asarray(A_eq, dtype=np.float64)
    be = None if b_eq is None else np.asarray(b_eq, dtype=np.float64)
    Au = None if A_ub is None else np.asarray(A_ub, dtype=np.float64)
    bu = None if b_ub is None else np.asarray(b_ub, dtype=np.float64)
    lo: NDArray[np.float64]
    hi: NDArray[np.float64]
    if bounds is None:
        lo = np.full(n, -np.inf)
        hi = np.full(n, np.inf)
    else:
        # Accept every scipy-shaped bounds form a Program may carry (LP
        # normalizes to (n, 2); duck-typed programs may hold the raw
        # scalar-tuple / per-variable-list forms).
        bnd = _normalize_bounds(bounds, n)
        lo = np.where(bnd[:, 0] <= -1e29, -np.inf, bnd[:, 0])
        hi = np.where(bnd[:, 1] >= 1e29, np.inf, bnd[:, 1])
    return Ae, be, Au, bu, lo, hi


class CertificateError(RuntimeError):
    """The relaxation carrying a program's certificate did not solve, so the
    active set at that cost is unknown."""


def solve_certificate(
    z: NDArray[np.float64], constraints: Constraints, goal: str
) -> Certificate:
    """LP-relaxation certificate at costs ``z``: one HiGHS solve.

    Returns ``(x, y_eq, y_ub, y_lo, y_hi)`` with all duals taken in absolute
    value, and raises :class:`CertificateError` when the relaxation does not
    solve to optimality: an unbounded or infeasible relaxation leaves the
    active set unknown, which is not the empty active set of a program with no
    constraint rows.
    """
    A_eq, b_eq, A_ub, b_ub, lo, hi = constraints
    c = -np.asarray(z, dtype=np.float64) if goal == "maximize" else z
    # HiGHS can leave a feasible LP at "model_status is Unknown" (status 4)
    # on a numerically awkward cost; linprog_highs retries the other HiGHS
    # algorithms before the active set is declared unknown (2026-09-09).
    res = linprog_highs(
        c,
        A_ub=A_ub,
        b_ub=b_ub,
        A_eq=A_eq,
        b_eq=b_eq,
        bounds=list(zip(lo, hi)),
    )
    if res.status != 0:
        raise CertificateError(
            f"the certificate relaxation returned status {res.status} "
            + f"({res.message.strip()}); the program's active set at this cost "
            + "is unknown. A program whose own optimum the relaxation does not "
            + "reach declares a self_certificate instead."
        )
    y_eq = None if A_eq is None else np.abs(res.eqlin.marginals)
    y_ub = None if A_ub is None else np.abs(res.ineqlin.marginals)
    return (
        res.x,
        y_eq,
        y_ub,
        np.abs(res.lower.marginals),
        np.abs(res.upper.marginals),
    )


def _row_omegas(spec: "OmegaSpec", count: int, name: str) -> NDArray[np.float64]:
    """Broadcast a per-constraint-type omega spec to ``count`` rows.

    ``spec`` is a scalar (broadcast to every row) or a length-``count``
    sequence (one omega per row). Any other length is a caller error.
    """
    if isinstance(spec, (int, float)) and not isinstance(spec, bool):
        return np.full(count, float(spec), dtype=np.float64)
    arr = np.asarray(spec, dtype=np.float64)
    if arr.ndim != 1 or arr.shape[0] != count:
        raise ValueError(
            f"{name} must be a scalar or a length-{count} sequence "
            + f"(one per row); got shape {arr.shape}"
        )
    return arr


# --------------------------------------------------------------------- #
# Certificate solver with the optional LP worker pool                    #
# --------------------------------------------------------------------- #

# LP-pool worker state: the program constraints are baked in once per worker via
# the pool initializer; jobs then carry only the cost vector z. Workers touch
# scipy/numpy only (no torch tensors, no CUDA).
_LP_CONSTRAINTS: Optional[Constraints] = None
_LP_GOAL: Optional[str] = None


def _lp_worker_init(constraints: Constraints, goal: str) -> None:
    global _LP_CONSTRAINTS, _LP_GOAL
    _LP_CONSTRAINTS = constraints
    _LP_GOAL = goal


def _lp_worker_solve(z: NDArray[np.float64]) -> Certificate:
    assert _LP_CONSTRAINTS is not None and _LP_GOAL is not None
    return solve_certificate(z, _LP_CONSTRAINTS, _LP_GOAL)


class CertificateSolver:
    """Per-program certificate solver; pools the LPs of a batch when
    ``EBR_OMEGA_LP_WORKERS > 1`` (fork start: workers never inherit a CUDA
    context and never re-import ``__main__`` the way spawn/forkserver's
    ``spawn.prepare`` would, so a guardless training script is safe)."""

    def __init__(self, constraints: Constraints, goal: str) -> None:
        self.constraints = constraints
        self.goal = goal
        self._pool: Optional[pool.Pool] = None
        self._workers: Optional[int] = None

    def _get_pool(self) -> Optional["pool.Pool"]:
        if self._workers is None:
            self._workers = int(os.environ.get("EBR_OMEGA_LP_WORKERS", "1"))
            if self._workers > 1:
                ctx = multiprocessing.get_context("fork")
                self._pool = ctx.Pool(
                    self._workers,
                    initializer=_lp_worker_init,
                    initargs=(self.constraints, self.goal),
                )
        return self._pool

    def __call__(self, z: NDArray[np.float64]) -> Certificate:
        return solve_certificate(z, self.constraints, self.goal)

    def batch(self, zs: Sequence[NDArray[np.float64]]) -> List[Certificate]:
        worker_pool = self._get_pool()
        if worker_pool is None:
            return [self(z) for z in zs]
        return worker_pool.map(_lp_worker_solve, list(zs))


__all__ = [
    "Certificate",
    "CertificateError",
    "Constraints",
    "CertificateSolver",
    "normalize_constraints",
    "solve_certificate",
]
