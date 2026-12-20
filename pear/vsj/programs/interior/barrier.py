"""``Omega = -mu sum log x``: the log-barrier forward, IntOpt's corner.

Hessian ``mu diag(1/x^2)``, which is the metric VSJ reads at the returned
point.
"""

import logging
import sys
from typing import Any, Dict, Optional, Tuple

import numpy as np

from ..._typing import NDArray
from ..base import BoundsInput, Goal, Point
from .base import _INTERIOR_FLOOR, _NEWTON_MAXIT, InteriorPointLP, _is_torch

logger = logging.getLogger(__name__)


class LogBarrierLP(InteriorPointLP):
    """Linear objective with a log-barrier ``Omega = -mu * sum_i log x_i``.

    The optimum sits on the central path (interior, ``x > 0``); its Hessian is
    ``mu diag(1/x^2)`` -- the IntOpt metric.

    Type-driven engine (same convention as the entropic program): numpy
    matrices take the inherited conic solve; torch matrices make a torch-family
    program whose ``_solve`` runs a central-path Newton ON THE COST'S DEVICE
    and returns a torch point. Mixed families are refused loudly.

    The torch branch is the one forward that is not cvxpy, and it is here
    because the conic solve is CPU-only, so routing torch through it would make
    every solve a device round trip. It is kept until that round trip is
    measured end to end rather than assumed.
    """

    def __init__(
        self,
        A_eq: Optional[NDArray] = None,
        b_eq: Optional[NDArray] = None,
        A_ub: Optional[NDArray] = None,
        b_ub: Optional[NDArray] = None,
        *,
        mu: float = 1e-2,
        goal: Goal = "minimize",
        bounds: BoundsInput = (0.0, None),
        equality_structure: Any = None,
    ) -> None:
        family_torch = any(_is_torch(x) for x in (A_eq, b_eq, A_ub, b_ub))
        if family_torch:

            def _np(x: Any) -> Any:
                if _is_torch(x):
                    return x.detach().cpu().numpy().astype(np.float64)
                return x

            A_eq, b_eq, A_ub, b_ub = _np(A_eq), _np(b_eq), _np(A_ub), _np(b_ub)
            if A_ub is not None:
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

    def _cvxpy_penalty(self, x: Any) -> Any:
        import cvxpy

        return -self.mu * cvxpy.sum(cvxpy.log(x))

    def _omega(self, x: NDArray) -> float:
        return -self.mu * float(np.sum(np.log(np.maximum(x, 1e-300))))

    def _omega_grad(self, x: NDArray) -> NDArray:
        return -self.mu / x

    def hessian_diagonal(self, s_star: NDArray) -> NDArray:
        # Family-generic: torch central-path points get a torch metric on
        # their device; numpy stays numpy (unchanged).
        if _is_torch(s_star):
            x_t = s_star.detach()  # type: ignore[attr-defined]
            return self.mu / x_t**2  # type: ignore[no-any-return]
        x = np.asarray(s_star, dtype=np.float64)
        return self.mu / x**2

    def hessian_inverse_diagonal(self, s_star: Point) -> Point:
        x: Any = (
            s_star.detach() if _is_torch(s_star) else np.asarray(s_star, np.float64)
        )
        minv: Point = x**2 / self.mu
        return minv

    def _solve_newton_torch(self, c: Any) -> Any:
        """Torch twin of the numpy equality-Newton below -- same iteration, same
        stall-and-least-decrement rule, on ``c``'s device.  The KKT solve uses
        the pseudo-inverse (min-norm), matching the numpy least-squares branch
        so a redundant ``A_eq`` row does not make it singular (and staying
        CUDA-safe, where ``torch.linalg.lstsq`` assumes full rank).  It runs the
        target ``mu`` alone: ``_mu_schedule``'s continuation is the numpy
        branch's, so a torch barrier at a mu under ``_MU_CONT_THRESHOLD`` is a
        cold Newton where the numpy one is warm-started.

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
        worse, so that sync is the price of the answer being the same one."""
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
                g = sign * c - self.mu / x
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

    def _solve(self, c: NDArray) -> NDArray:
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
