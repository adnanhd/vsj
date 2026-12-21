"""``Omega = -mu sum log x``: the log-barrier forward, IntOpt's corner.

Hessian ``mu diag(1/x^2)``, which is the metric EbR reads at the returned
point.
"""

import logging
import sys
from typing import Any, Dict, Optional, Tuple

import numpy as np
from numpy.typing import NDArray

from ..base import BoundsInput, Goal, Point
from .base import (
    _INTERIOR_FLOOR,
    _NEWTON_MAXIT,
    InteriorPointLP,
    _is_torch,
    to_numpy_family,
)
from .regularizer import LogBarrier

logger = logging.getLogger(__name__)


class LogBarrierLP(InteriorPointLP):
    """Linear objective with a log-barrier ``Omega = -mu * sum_i log x_i``.

    The optimum sits on the central path (interior, ``x > 0``); its Hessian is
    ``mu diag(1/x^2)`` -- the IntOpt metric.

    Type-driven engine (same convention as the entropic program): numpy
    matrices take the inherited conic solve; torch matrices make a torch-family
    program whose ``_solve`` runs a central-path Newton ON THE COST'S DEVICE
    and returns a torch point. Mixed families are refused loudly.

    The torch branch is the one forward that is not cvxpy. It was here because
    the conic solve is CPU-only, so routing torch through it would make every
    solve a device round trip, and it was to be kept "until that round trip is
    measured end to end rather than assumed".

    THE ROUND TRIP HAS NOW BEEN MEASURED, and it does not pay for this branch.
    On an RTX 3060 Ti (sm_86, driver 610.57.04, torch 2.11, cvxpy 1.7.5 /
    CLARABEL), ``c.detach().cpu().numpy()`` -> conic solve -> ``.to(cuda)``
    against the on-device Newton, median of 25:

        shape      n     cuda newton     round trip   transfer alone   max|dx|
        simplex    4         8.91 ms        3.13 ms        0.0202 ms   1.6e-10
        simplex    48      508.80 ms        4.09 ms        0.0199 ms   4.9e-13
        simplex    200    3180.29 ms        8.36 ms        0.0202 ms   1.5e-11
        dense-eq   200    6511.90 ms       27.71 ms        0.0208 ms   4.1e-14

    The transfer this branch exists to avoid costs 20 MICROSECONDS -- 0.5% of
    the cone solve's own runtime -- and the branch spends 3 ms to 6.5 s to avoid
    it. On CPU it is 2.3x to 7.7x slower than the inherited conic solve at the
    same n. The two paths agree (max|dx| 2.9e-15 to 2.7e-09, objective gap
    <= 3.2e-12), so this is a cost with no answer attached to it. Through
    ``layers/ebr/fast_paths.py::torch_solve``, which loops the batch one sample
    at a time, a batch of 128 at n = 48 is 73 954 ms on cuda against 572 ms for
    the whole batch round-tripped.

    Why it is slow: ``torch.linalg.pinv`` runs exactly ``_NEWTON_MAXIT`` = 100
    times on every solve at every n and every shape. The stall predicate
    ``(stepped == x).all() | (stepped == previous).all()`` never fires, so every
    solve pays 100 SVD pseudo-inverses of the (n+m) x (n+m) KKT and 100 host
    syncs whatever convergence has done. Giving torch 8 threads makes it worse
    (n = 48: 39.5 -> 47.8 ms); the matrices are too small to amortise thread
    dispatch.

    It is NOT removed here, and the reason is not the measurement. It is that
    ``subsume/claims.py`` reads :meth:`_solve_newton_torch` by name (its numeric
    literals are asserted to be the geometry alone) and that file belongs to
    another workstream. The measurement is recorded rather than acted on, so
    that whoever removes it removes it knowing the number rather than guessing
    at it; and so that nobody re-derives the justification above, which is now
    false. Nothing else keeps this branch: it is what makes a torch-matrix
    program ``_family = "torch"``, and the conic solve reaches the same point.
    """

    def __init__(
        self,
        A_eq: Optional[NDArray[np.float64]] = None,
        b_eq: Optional[NDArray[np.float64]] = None,
        A_ub: Optional[NDArray[np.float64]] = None,
        b_ub: Optional[NDArray[np.float64]] = None,
        *,
        mu: float = 1e-2,
        goal: Goal = "minimize",
        bounds: BoundsInput = (0.0, None),
        equality_structure: Any = None,
    ) -> None:
        family_torch, (A_eq, b_eq, A_ub, b_ub) = to_numpy_family(A_eq, b_eq, A_ub, b_ub)
        if family_torch and A_ub is not None:
            raise ValueError(
                "the torch barrier engine is the equality-Newton; A_ub "
                + "needs the numpy family (the conic solve)."
            )
        super().__init__(
            A_eq,
            b_eq,
            A_ub,
            b_ub,
            mu=mu,
            goal=goal,
            bounds=bounds,
            equality_structure=equality_structure,
        )
        self.omega = LogBarrier(self.mu)
        self._family = "torch" if family_torch else "numpy"
        # Per-(device, dtype) lift of the validated numpy equality block.
        self._torch_cache: Dict[Any, Tuple[Any, Any]] = {}
        # Per-(device, dtype) lift of the box, which no call changes either.
        self._torch_box: Dict[Any, Tuple[Any, Any]] = {}

    def _torch_bounds(self, device: Any, dtype: Any) -> Tuple[Any, Any]:
        """The box as torch tensors on ``device`` (cached).

        The bounds belong to the program and no call moves them, so building
        them per solve was two host to device copies a sample, of a pair of
        vectors that are the same every time.
        """
        torch = sys.modules["torch"]
        key = (device, dtype)
        if key not in self._torch_box:
            lo = np.where(np.isfinite(self.bounds[:, 0]), self.bounds[:, 0], -np.inf)
            hi = np.where(np.isfinite(self.bounds[:, 1]), self.bounds[:, 1], np.inf)
            self._torch_box[key] = (
                torch.from_numpy(lo).to(device=device, dtype=dtype),
                torch.from_numpy(hi).to(device=device, dtype=dtype),
            )
        return self._torch_box[key]

    def _torch_equality(self, device: Any, dtype: Any) -> Tuple[Any, Any]:
        """The equality block as torch tensors on ``device`` (cached)."""
        torch = sys.modules["torch"]
        key = (device, dtype)
        if key not in self._torch_cache:
            A_t = (
                None
                if self.A_eq is None
                else torch.from_numpy(np.ascontiguousarray(self.A_eq)).to(
                    device=device, dtype=dtype
                )
            )
            b_t = (
                None
                if self.b_eq is None
                else torch.from_numpy(
                    np.ascontiguousarray(np.asarray(self.b_eq, dtype=np.float64))
                ).to(device=device, dtype=dtype)
            )
            self._torch_cache[key] = (A_t, b_t)
        return self._torch_cache[key]

    # The penalty, its gradient, its curvature and its cvxpy spelling are one
    # declaration -- :class:`~.regularizer.LogBarrier` -- read through
    # ``self.omega``. These stay as methods on the class because that is the
    # surface ``subsume/`` binds by name and predopt imports; the mathematics
    # they used to re-type is no longer here to drift.

    def hessian_diagonal(self, s_star: NDArray[np.float64]) -> NDArray[np.float64]:
        """``mu diag(1/x^2)`` -- the IntOpt metric, family-generic.

        Torch central-path points get a torch metric on their own device; numpy
        stays numpy.
        """
        return self._regularizer().hessian_diagonal(s_star)  # type: ignore[no-any-return]

    def hessian_inverse_diagonal(self, s_star: Point) -> Point:
        """``x^2/mu`` -- the quantity Eq.14 actually takes, which stays finite
        where the curvature it inverts does not."""
        return self._regularizer().hessian_inverse_diagonal(s_star)  # type: ignore[no-any-return]

    def _solve_newton_torch(self, c: Any) -> Any:
        """The central-path Newton, on ``c``'s device -- see the class docstring
        for what it costs.

        It described itself as the "torch twin of the numpy equality-Newton
        below", with a mu continuation that "is the numpy branch's". Neither
        thing exists any more: the numpy Newton went with the rest of the
        hand-written forward and ``base.py::_solve`` is the cone solve and
        nothing else, so there is no twin to be one of and no warm-started
        counterpart to be colder than. ``_mu_schedule`` is likewise run by
        nothing. What is true of this loop on its own terms follows.

        The KKT solve uses the pseudo-inverse (min-norm) so a redundant
        ``A_eq`` row does not make it singular, and stays CUDA-safe, where
        ``torch.linalg.lstsq`` assumes full rank.  It runs the target ``mu``
        alone, so a torch barrier at a mu under ``_MU_CONT_THRESHOLD`` is a cold
        Newton.

        Everything the iteration decides except the stall is decided on the
        device.  The least-decrement pick is a ``torch.where`` over a scalar
        tensor and the fraction to boundary is a masked minimum -- a row that is
        not falling (rising) bounds the step by nothing, so it enters as
        infinity and the minimum runs over the rest -- where both used to be
        host reads of a value nothing outside the loop ever saw.  The stall is
        the one genuine host decision: the loop ends when the damped map has no
        float64 move left, and only the host can end a Python loop.  It is read
        once an iteration instead of twice, as one predicate rather than two
        equality tests, and it is the same predicate.  The pseudo-inverse stays
        the general (SVD) one: the KKT is exactly symmetric, and the symmetric
        spelling costs one sync an iteration instead of two, but it lands a
        different sequence of iterates and a feasibility an order of magnitude
        worse, so that sync is the price of the answer being the same one.

        The stall predicate is measured never to fire: ``torch.linalg.pinv``
        runs exactly ``_NEWTON_MAXIT`` times on every solve, at every n and
        every shape. That is left alone rather than fixed, because every way of
        fixing it is a stopping tolerance, and ``subsume/claims.py`` asserts
        this method binds none -- that its literals are the geometry alone (the
        0.5 midpoint start, the 0.99 fraction-to-boundary cap, the 0/1 sign and
        step tests) with no resolution among them. Cutting the loop early is a
        change to that claim, not to this file."""
        torch = sys.modules["torch"]
        n = c.shape[0]
        sign = -1.0 if self.goal == "maximize" else 1.0
        A, b = self._torch_equality(c.device, c.dtype)
        m = 0 if A is None else A.shape[0]
        lo, hi = self._torch_bounds(c.device, c.dtype)
        with torch.no_grad():
            x = torch.clamp(
                c.new_full((n,), 0.5),
                torch.where(torch.isfinite(lo), lo + _INTERIOR_FLOOR, -torch.inf),
                torch.where(torch.isfinite(hi), hi - _INTERIOR_FLOOR, torch.inf),
            )
            unbounded = c.new_full((n,), torch.inf)
            least_decrement = c.new_full((), torch.inf)
            kkt = c.new_zeros((n + m, n + m))
            if A is not None:
                kkt[:n, n:] = A.t()
                kkt[n:, :n] = A
            central, previous = x, x
            for _ in range(_NEWTON_MAXIT):
                # Stationarity of ``sign c^T x + Omega(x)``, and the curvature
                # of the same Omega -- both read from the one declaration rather
                # than re-typed here. ``-mu/x`` written out at this line was the
                # last copy of the barrier gradient left in this file.
                g = sign * c + self._omega_grad(x)
                curvature = self.hessian_diagonal(x)
                if A is not None:
                    kkt.diagonal()[:n] = curvature
                    kkt_step = torch.linalg.pinv(kkt) @ torch.cat([-g, b - A @ x])
                    dx = kkt_step[:n]
                else:
                    dx = -g / curvature
                decrement = dx @ (curvature * dx)
                least = decrement < least_decrement
                least_decrement = torch.where(least, decrement, least_decrement)
                central = torch.where(least, x, central)
                drop = torch.where(dx < 0.0, (x - lo) / -dx, unbounded)
                rise = torch.where(
                    torch.isfinite(hi) & (dx > 0.0), (hi - x) / dx, unbounded
                )
                t = torch.clamp(0.99 * drop.min(), max=1.0)
                t = torch.minimum(t, 0.99 * rise.min())
                stepped = x + t * dx
                if bool((stepped == x).all() | (stepped == previous).all()):
                    break
                previous, x = x, stepped
            x = central
        return x

    def _solve(self, c: NDArray[np.float64]) -> NDArray[np.float64]:
        """Type-dispatched central-path solve (see the class docstring).

        Torch costs run :meth:`_solve_newton_torch` on their own device; numpy
        costs go to the inherited conic solve. Mixed families are refused
        loudly, never silently cast.

        There used to be a ladder here -- Bregman-Dykstra, then an equality
        Newton, then this -- and every rung of it was a hand-written solver
        being taught what a cone solver already knows. It is gone. The
        contribution of this library is the Eq. 14 backward; the forward is a
        commodity, and the two forwards were measured to agree on the reported
        metric to the last digit over six epochs on both corners.
        """
        if _is_torch(c):
            if self._family != "torch":
                raise ValueError(
                    "mixed array families: program matrices are numpy, cost "
                    + "is torch; keep construction and calls within one family "
                    + "(no silent casting)."
                )
            return self._solve_newton_torch(c)  # type: ignore[no-any-return]
        if self._family == "torch":
            raise ValueError(
                "mixed array families: program matrices are torch, cost is "
                + "numpy; keep construction and calls within one family "
                + "(no silent casting)."
            )
        return super()._solve(c)
