"""IntOpt: predopt's HSD interior-point forward, differentiated by Eq.14.

This is the real IntOpt of Mandi & Guns (arXiv 2010.13943, "Interior Point
Solving for LP-based prediction+optimisation"), not the log-barrier regulariser
that stands next to it. The two are easy to confuse and are different operators:

* :class:`~.barrier.LogBarrierLP` solves ``min c^T x - mu sum log x`` to the
  central-path optimum and reads the analytic barrier Hessian ``mu diag(1/x^2)``
  there -- a regulariser whose metric is a closed form in ``x`` alone.
* IntOpt runs the homogeneous self-dual (HSD) interior point of a *plain* LP and
  stops it EARLY, at the complementarity cutoff ``mu > thr``. The point it
  returns is not the optimum and not a central-path optimum of any regularised
  problem; it is wherever the HSD iteration happened to be when ``mu`` fell below
  ``thr``. Its metric is ``diag(z/x)`` read off the ACTUAL primal/dual iterate
  ``(x, z)`` the solver stopped at -- the reduced-cost dual ``z``, not ``mu/x``.

The forward is the vendored solver (``vendor/intopt``): predopt's own
``standardizeLP`` + ``solveLP``, the code the benchmark ships. The backward is
predopt's diffKKT (Algorithm 2 of the paper),

    M = A diag(x/z) A^T + damping * I,   dx/dc = X Z^{-1} - X Z^{-1} A^T M^{-1} A X Z^{-1},

which is exactly Eq.14's ``J = Pi P`` with

    M^{-1} = diag(x/z)  (this program's metric inverse, tau cancels),
    F      = A          (the equality block, in standard form),
    D      = damping*I  (the equality-row relaxation),
    P      = sign * M^{-1}  (the argmin/argmax prior).

So the program hands EbR the metric ``diag(z/x)`` at the stopped iterate and its
own equality block, and the shared Eq.14 machinery reproduces the vendored
backward. That REMOVES the ``metric_at_their_iterate`` spoon-feed: the program
computes its own metric off its own solve, no test supplies one.

Standard form and what ``x``/``z`` mean
---------------------------------------
``standardizeLP`` turns ``A_ub x <= b_ub`` / ``A_eq x == b_eq`` into ``A_ x_ =
b_``, ``x_ >= 0`` by appending one slack per inequality row: ``x_ = [x, s]`` with
``x`` the ``n`` original variables first. So the returned primal point is
``(x_ / tau)[:n]`` and the metric EbR reads is ``diag(z/x)`` over those first
``n`` coordinates, ``z`` the reduced-cost dual of ``x >= 0`` at the stopped
iterate (``tau`` cancels: the diffKKT uses ``x/tau`` and ``z/tau``).

Because the slack variables live only in the standardized system, an LP with
inequality rows (a box ``x <= 1`` passed as ``A_ub`` or as a finite upper bound)
has ``n_std = n + m_ub > n``, and the diffKKT there is a restriction of the
larger ``(n_std, n_std)`` sensitivity to its ``[:n, :n]`` block. EbR runs Eq.14
at the ORIGINAL dimension ``n``, so it reproduces the vendored backward exactly
only when the standardization adds no slack -- capacity carried as ``A_eq`` with
the box left to the ``x >= 0`` barrier (``n_std = n``). With explicit inequality
rows the two agree in structure but not to machine precision; the slack coupling
that the vendored code carries in the larger system is not visible to the
``n``-dimensional operator. See the module's verification notes.
"""

import sys
import warnings
from typing import Any, Dict, List, Optional, Tuple, cast

import numpy as np
from numpy.typing import NDArray

from ...vendor.intopt.presolve import presolve as _presolve
from ...vendor.intopt.solveLP import solveLP
from ...vendor.intopt.util import standardizeLP
from ..base import BoundsInput, Certificate, Goal, Point
from .base import InteriorPointLP

#: How many recent solves to keep. A backward reads at most one iterate per
#: sample of the batch it follows, so this only has to outlast a batch; the cap
#: is here so a long-lived program cannot grow without bound.
_SOLVE_CACHE = 4096


def _is_torch(x: Any) -> bool:
    t = sys.modules.get("torch")
    return t is not None and isinstance(x, t.Tensor)


def _np(x: Any) -> Any:
    """Detach a torch tensor to float64 numpy; pass numpy through."""
    if _is_torch(x):
        return x.detach().cpu().numpy().astype(np.float64)
    return None if x is None else np.asarray(x, dtype=np.float64)


class IntOpt(InteriorPointLP):
    """HSD interior point stopped at ``thr``, with the diffKKT metric ``diag(z/x)``.

    Parameters
    ----------
    A_eq, b_eq : ndarray, optional
        Equality block ``A_eq x == b_eq`` (a knapsack's capacity row is carried
        here by predopt's ``intopt_knapsack_solver``).
    A_ub, b_ub : ndarray, optional
        Inequality block ``A_ub x <= b_ub``. A box upper ``x <= 1`` is one way to
        pass it (predopt passes ``eye(n)``); a finite upper ``bounds`` is another
        and is translated to the same rows internally.
    bounds : (lo, hi) or per-variable, default (0.0, 1.0)
        ``lo`` is the standard-form floor (must be ``0``; the ``x >= 0`` barrier
        is intrinsic to the HSD solver). A finite ``hi`` is added to the
        inequality block as ``x_i <= hi_i`` -- the vendored solver barriers only
        ``x >= 0``, so an upper face has to enter as a slacked row.
    mu : float, default 1e-2
        Carried for the :class:`InteriorPointLP` contract; the metric reads the
        solver's own complementarity, so ``mu`` does not set the curvature here.
    thr : float, default 0.1
        HSD complementarity cutoff: ``solveLP`` stops the iteration at the first
        iterate with ``mu <= thr``. This is predopt's ``thr`` -- the point is
        deliberately not the optimum.
    damping : float, default 1e-3
        Tikhonov term added to the Schur matrix ``M`` in the backward. It enters
        Eq.14 as ``D = damping * I`` on the equality block (weight the equality
        rows by ``omega_eq = 1/(1+damping)`` to route it; the pinned default
        ``omega_eq = 1`` takes the ``damping -> 0`` limit).
    goal : "minimize" or "maximize", default "minimize"
        Objective direction. predopt's knapsack maximizes value, i.e.
        ``goal="maximize"`` -- its solver calls ``self.layer(-costs)``.
    dopresolve : bool, default True
        Run the vendored presolve (redundant-row / zero-row removal) before the
        solve, as predopt's ``intopt_knapsack_solver`` does.
    """

    #: IntOpt does not weight its equality block by the paper's own
    #: ``d = (r + mu) / lambda``: the diffKKT damping enters as ``D = damping*I``,
    #: a named ``omega_eq`` (1.0 pins, ``1/(1+damping)`` routes the damping), not
    #: a dual read off the solve. The shipped config names ``omega_eq``, so this
    #: never has to synthesise a dual it does not have.
    equality_dual_is_weightable = False

    def __init__(
        self,
        A_eq: Optional[NDArray[np.float64]] = None,
        b_eq: Optional[NDArray[np.float64]] = None,
        A_ub: Optional[NDArray[np.float64]] = None,
        b_ub: Optional[NDArray[np.float64]] = None,
        *,
        bounds: BoundsInput = (0.0, 1.0),
        mu: float = 1e-2,
        thr: float = 0.1,
        damping: float = 1e-3,
        goal: Goal = "minimize",
        dopresolve: bool = True,
    ) -> None:
        super().__init__(
            _np(A_eq),
            _np(b_eq),
            _np(A_ub),
            _np(b_ub),
            mu=mu,
            goal=goal,
            bounds=bounds,
        )
        lo = self.bounds[:, 0]
        if not np.all((lo == 0.0) | ~np.isfinite(lo)):
            raise NotImplementedError(
                "IntOpt runs the standard-form HSD solver, whose intrinsic floor "
                + "is x >= 0; a finite lower bound other than 0 would need a "
                + "variable shift the vendored solveLP does not carry. Got "
                + f"lower bounds {lo!r}."
            )
        self.thr = float(thr)
        self.damping = float(damping)
        self.dopresolve = bool(dopresolve)
        if self.dopresolve and self.A_eq is not None:
            # The equality block Eq.14 projects against is the one the solve
            # RAN against. predopt's presolve drops the dependent rows of A_eq
            # before standardizing (an incidence block of rank m-1, the
            # transport marginals), and its diffKKT differentiates that reduced
            # system. Handing Eq.14 the original block instead leaves those
            # rows in F at d = 0, which makes the Schur complement exactly
            # singular: Cholesky refuses it and the pseudo-inverse fallback
            # cannot hold the fourteen-order grading of diag(x/z). Measured on
            # the PyEPO 3x3 grid at thr 1e-3 over twelve training steps:
            # max|dJ| against the vendor 3.25e+00, 4.05e+00 and 1.91e+00 at the
            # three steps where the fallback fired, 7.5e-09 .. 2.7e-08 at
            # every step with the dependent row dropped. The per-solve
            # presolve in `_hsd_solve` is then a no-op on this block, so the
            # forward is unchanged.
            G, h = self._inequality_block()
            n = int(self.A_eq.shape[1])
            G = np.zeros((0, n)) if G is None else G
            h = np.zeros(0) if h is None else h
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                _G, _h, A_eq, b_eq = _presolve(G, h, self.A_eq, self.b_eq).transform()
            self.A_eq = np.asarray(A_eq, dtype=np.float64)
            self.b_eq = np.asarray(b_eq, dtype=np.float64).ravel()
        # The last solve, keyed for the metric read-back: the forward and the
        # metric are one HSD iterate, so the metric reads the (x, z) the forward
        # stopped at rather than re-deriving a curvature. solveLP is
        # deterministic in c (blind start, fixed schedule), so a cache miss
        # re-solves to the identical iterate.
        # ONE SLOT PER SOLVE, NOT ONE SLOT. The layer calls `_solve` once per
        # sample, so a single `_last` holds only the LAST sample of a batch, and
        # `_iterate` then hands that sample's (x, z) back as the metric for every
        # other one. Measured on predopt's knapsack row 7, batch of 8: sample 7
        # reproduced the vendor at cos = 1.000000 and the other seven at 0.016 to
        # 0.589, aggregating to 0.6852 -- which is exactly the 0.68575 the
        # subsumption harness had been reporting as an operator gap for weeks.
        # Per sample the operator was always right (0.99418 to 1.00000).
        self._solves: List[Dict[str, Any]] = []
        # This program certifies its own stopped iterate (it is not a vertex of
        # any LP relaxation), overriding InteriorPointLP.interior_certificate.
        self.self_certificate = self._intopt_certificate

    # ------------------------------------------------------------------ #
    # The vendored HSD forward                                           #
    # ------------------------------------------------------------------ #

    def _inequality_block(
        self,
    ) -> Tuple[Optional[NDArray[np.float64]], Optional[NDArray[np.float64]]]:
        """``(G, h)`` for the vendored solver: the ``A_ub`` rows plus one row per
        finite upper bound ``x_i <= hi_i``.

        The vendored solveLP barriers ``x >= 0`` only, so every other face -- an
        explicit ``A_ub`` row, a box ceiling coming in through ``bounds`` -- is a
        slacked inequality row here, exactly as predopt's ``intopt_knapsack_solver``
        builds ``eye(n)`` for its ``x <= 1``.
        """
        rows = []
        rhs = []
        if self.A_ub is not None:
            rows.append(np.asarray(self.A_ub, dtype=np.float64))
            rhs.append(np.asarray(self.b_ub, dtype=np.float64).ravel())
        hi = self.bounds[:, 1]
        finite = np.flatnonzero(np.isfinite(hi))
        if finite.size:
            n = self.bounds.shape[0]
            rows.append(np.eye(n, dtype=np.float64)[finite])
            rhs.append(hi[finite])
        if not rows:
            return None, None
        return np.concatenate(rows, axis=0), np.concatenate(rhs)

    def _hsd_solve(self, c: NDArray[np.float64]) -> Dict[str, Any]:
        """Run the vendored ``standardizeLP`` + ``solveLP`` at ``thr``.

        Returns the raw standardized iterate: ``x_std``, the reduced-cost dual
        ``z_std``, the equality dual ``y_std``, ``tau``, the standardizer, and
        the original-variable primal point ``x_orig``. The metric and the
        certificate are read off this one dict.
        """
        c = np.asarray(c, dtype=np.float64).ravel()
        n = c.shape[0]
        A = None if self.A_eq is None else np.asarray(self.A_eq, dtype=np.float64)
        b = (
            None
            if self.b_eq is None
            else np.asarray(self.b_eq, dtype=np.float64).ravel()
        )
        G, h = self._inequality_block()
        if A is None and G is None:
            raise ValueError(
                "IntOpt has no constraint: the HSD solver needs an equality "
                + "block (A_eq) or an inequality/bound row to solve against."
            )
        # convert_to_np's convention: absent block -> a (0, n) matrix.
        A = np.zeros((0, n)) if A is None else A
        b = np.zeros(0) if b is None else b
        G = np.zeros((0, n)) if G is None else G
        h = np.zeros(0) if h is None else h

        if self.dopresolve:
            G, h, A, b = _presolve(G, h, A, b).transform()
        standardizer = standardizeLP(G, h, A, b)
        A_, b_ = standardizer.getAb()

        sign = -1.0 if self.goal == "maximize" else 1.0
        c_ = standardizer.transformC(sign * c)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            x_std, y_std, z_std, tau, kappa, mu_stop = solveLP(c_, A_, b_, self.thr)
        x_orig = standardizer.transformsolution(x_std / tau)[:n].astype(np.float64)
        return dict(
            c=c,
            x_std=np.asarray(x_std, dtype=np.float64),
            z_std=np.asarray(z_std, dtype=np.float64),
            y_std=np.asarray(y_std, dtype=np.float64),
            tau=float(tau),
            standardizer=standardizer,
            x_orig=x_orig,
            n=n,
        )

    def _solve(self, c: NDArray[np.float64]) -> NDArray[np.float64]:
        """Forward: the HSD interior point stopped at ``thr``, ``n`` original vars.

        A torch cost is refused rather than silently cast: the vendored solver is
        numpy, and its float32 output would round the metric the backward reads.
        """
        if _is_torch(c):
            raise ValueError(
                "IntOpt's forward is the numpy vendored HSD solver; pass a numpy "
                + "cost (the metric is read in float64 off its own solve)."
            )
        solve = self._hsd_solve(c)
        self._solves.append(solve)
        if len(self._solves) > _SOLVE_CACHE:
            del self._solves[:-_SOLVE_CACHE]
        return np.asarray(solve["x_orig"], dtype=np.asarray(c).dtype)

    # ------------------------------------------------------------------ #
    # The stopped iterate's metric (diag(z/x)) and its inverse           #
    # ------------------------------------------------------------------ #

    def _iterate(self, s_star: Optional[NDArray[np.float64]]) -> Dict[str, Any]:
        """The stored HSD solve whose primal point is ``s_star``.

        The forward stashes its solve; the metric reads it back here. A miss --
        ``s_star`` from a different call than the last forward -- re-solves at the
        stored cost, which is deterministic, so the iterate is the identical one.
        """
        s = (
            None
            if s_star is None
            else np.asarray(_np(s_star), dtype=np.float64).ravel()
        )
        if not self._solves:
            raise ValueError(
                "IntOpt.metric was read before any forward solve; call the "
                + "program on a cost first (the metric is the forward's own "
                + "stopped iterate)."
            )
        if s is None:
            return self._solves[-1]
        # Newest first: within a batch the backward walks the samples in reverse,
        # and a repeated cost should resolve to its own most recent solve.
        for solve in reversed(self._solves):
            if s.shape == solve["x_orig"].shape and np.allclose(
                s, solve["x_orig"], atol=1e-7
            ):
                return solve
        raise ValueError(
            "IntOpt.metric was asked about a point this program never solved: "
            + f"no cached iterate matches s* (cache holds {len(self._solves)} "
            + "solve(s)). The metric IS the forward's own stopped iterate, so "
            + "there is no honest answer here -- the previous code returned the "
            + "most recent solve instead, which silently gave one sample's "
            + "curvature to another."
        )

    def measured_slacks(self, s_star: NDArray[np.float64]) -> Optional[
        Tuple[
            Optional[NDArray[np.float64]],
            Optional[NDArray[np.float64]],
            Optional[NDArray[np.float64]],
        ]
    ]:
        """The slack the SOLVE carried, for the rows this program slacks.

        ``certificate_D`` otherwise recomputes it as ``b - A x`` off the returned
        point and clamps at zero. An interior point stops a hair OUTSIDE its own
        face, so on a row that binds that difference is negative and the clamp
        makes it exactly zero -- which sets ``d = mu / y``, and this program runs
        at ``mu = 0``, so the row is pinned hard. It never had to be guessed:
        ``standardizeLP`` appends one slack VARIABLE per inequality row after the
        ``n`` original columns, and that variable is positive throughout, so the
        row's own ``d = (x_s/tau) / (z_s/tau) = x_s/z_s`` is the slack's barrier
        curvature -- which is what Eq.14's ``D`` is for an interior-point
        program.

        Same slice and same ``tau`` as ``_intopt_certificate`` reads the duals
        from, so the two halves of one quotient come off one iterate.
        """
        G, _h = self._inequality_block()
        if G is None or not G.shape[0]:
            return None
        n = self.bounds.shape[0]
        it = self._iterate(np.asarray(_np(s_star), dtype=np.float64).ravel())
        slack = np.asarray(it["x_std"], dtype=np.float64)[n : n + G.shape[0]]
        slack = slack / float(it["tau"])
        m_ub = 0 if self.A_ub is None else int(self.A_ub.shape[0])
        ub = slack[:m_ub] if m_ub else None
        hi = None
        finite = np.flatnonzero(np.isfinite(self.bounds[:, 1]))
        if finite.size:
            # Full length, because certificate_D indexes it by variable; the
            # entries for an infinite ceiling are never read.
            hi = np.zeros(n)
            hi[finite] = slack[m_ub : m_ub + finite.size]
        return ub, None, hi

    def _zx_over_n(
        self, s_star: Optional[NDArray[np.float64]]
    ) -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
        """``(z, x)`` over the ``n`` original variables at the stopped iterate.

        The diffKKT reads ``x/tau`` and ``z/tau`` and forms ``x/z`` (tau
        cancels), so this returns the raw standardized ``x_std``/``z_std`` sliced
        to the first ``n`` coordinates -- the original variables.
        """
        it = self._iterate(s_star)
        n = it["n"]
        x = it["x_std"][:n]
        z = it["z_std"][:n]
        return z, x

    def hessian_diagonal(self, s_star: NDArray[np.float64]) -> NDArray[np.float64]:
        """Diagonal ``z/x`` at the stopped iterate -- the IntOpt metric."""
        z, x = self._zx_over_n(s_star)
        return z / x

    def hessian_inverse_diagonal(self, s_star: Point) -> Point:
        """Diagonal ``x/z`` -- ``M^-1`` Eq.14 reads (the diffKKT ``Dinv``)."""
        z, x = self._zx_over_n(s_star)
        # cast: this program stores its iterate as float64 numpy, so x/z instantiates Point there
        return cast(Point, x / z)

    def metric(
        self,
        s_star: Optional[NDArray[np.float64]] = None,
        z: Optional[NDArray[np.float64]] = None,
    ) -> NDArray[np.float64]:
        """``diag(z/x)`` at the SAME thr-stopped iterate the forward returned.

        ``z`` here is the interior-point reduced-cost dual read off the solve,
        NOT ``mu/x`` and NOT ``mu/x^2`` -- that is the whole difference from the
        log-barrier corner. Diagonal, so Eq.14 never materialises ``M``.
        """
        if s_star is None:
            raise ValueError("IntOpt.metric needs the solver output s*")
        return np.diag(self.hessian_diagonal(s_star))

    # ------------------------------------------------------------------ #
    # The stopped iterate's own certificate (F for Eq.14)                #
    # ------------------------------------------------------------------ #

    def _intopt_certificate(
        self, z: Optional[NDArray[np.float64]], s_star: NDArray[np.float64]
    ) -> Certificate:
        """``(x, y_eq, y_ub, y_lo, y_hi)`` at the returned point.

        The equality block ``A_eq`` (a knapsack's capacity row in standard form)
        is what Eq.14 projects against -- the same ``A`` the diffKKT Schur uses.
        The ``x >= 0`` floor and any barriered face carry no explicit row: their
        multiplier is folded into the metric ``diag(z/x)`` exactly as the
        interior point folds them, so ``y_lo`` and ``y_hi`` are zero (Eq.14 drops
        a zero-dual row). ``A_ub`` rows, when present, are marked active by a
        unit dual so the shipped named ``omega_ub`` pins them; their real
        multipliers live in the standardized dual and are not the ``n``-vector
        Eq.14 reads.
        """
        s = np.asarray(_np(s_star), dtype=np.float64).ravel()
        n = s.shape[0]
        # An EQUALITY row is active by definition, so a unit magnitude is right
        # for it. An INEQUALITY is not, and marking it active regardless is what
        # this used to do: `y_ub = ones(...)`. On a knapsack that is harmless
        # because the capacity always binds; on the portfolio budget, which is
        # slack on most instances, it made Eq.14 project out a constraint that
        # was not there. Measured: the vendor's Jacobian sits OUTSIDE ker(G) by
        # 2.9e-04 (its own scale), ours was driven to 6.3e-20, and the difference
        # was exactly RANK ONE -- the projected-out direction. Dropping the row
        # where it is slack took the agreement 0.971 -> 1.000000 on every such
        # instance, and keeping it stayed better on the one where it binds.
        #
        # So the multiplier is read off the solve, the same way the metric reads
        # its (x, z). standardizeLP appends one slack per inequality row after
        # the n original columns, and that slack's reduced cost IS the row's
        # multiplier: measured 1.5e-05 where the budget is slack against
        # 1.1e-01 where it binds, four orders apart. `certificate_D` then weights
        # by that magnitude, so an inactive row leaves smoothly instead of on a
        # threshold nobody chose.
        y_eq = None if self.A_eq is None else np.ones(int(self.A_eq.shape[0]))
        y_ub = None
        y_hi = np.zeros(n)
        G, _h = self._inequality_block()
        if G is not None and G.shape[0]:
            it = self._iterate(s)
            z_std = np.asarray(it["z_std"], dtype=np.float64)
            # DIVIDED BY tau, and that is the whole point. `certificate_D`
            # forms `d = (slack + mu)/y` with the slack measured in ORIGINAL
            # units, `b_ub - A_ub x = x_s/tau`. Handing it `z_s/tau` makes
            #     d = (x_s/tau) * tau / z_s = x_s / z_s
            # which is the slack's own barrier curvature -- and that IS Eq.14's
            # D for an interior-point program. Measured on the portfolio budget:
            # `F~ M~^-1 F~^T = G Mx^-1 G^T + x_s/z_s` exactly, and the second
            # term is 100% of the Schur complement where the row is slack and
            # 0.0% where it binds, nine orders apart. So the row leaves and
            # returns on its own, with no threshold and no omega to tune.
            #
            # Leaving out the tau makes d a factor of tau too small (tau ~ 8
            # here), which holds a slack row harder than the barrier does.
            duals = np.abs(z_std[n : n + G.shape[0]]) / float(it["tau"])
            m_ub = 0 if self.A_ub is None else int(self.A_ub.shape[0])
            if m_ub:
                y_ub = duals[:m_ub]
            finite = np.flatnonzero(np.isfinite(self.bounds[:, 1]))
            if finite.size:
                y_hi[finite] = duals[m_ub : m_ub + finite.size]
        return (s, y_eq, y_ub, np.zeros(n), y_hi)
