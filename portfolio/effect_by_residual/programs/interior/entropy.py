"""``Omega = mu sum x(log x - 1)``: the entropic forward, Sinkhorn's corner.

Hessian ``mu diag(1/x)``, which is the metric EbR reads at the returned point.
Transport keeps its own scaling backend, where the two marginals make the dual
decouple; every other shape takes the shared conic solve.
"""

import logging
from functools import partial
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
from numpy.typing import NDArray

from ...backends.sinkhorn import (
    TransportIncidence,
    solve_entropic_transport,
    transport_structure,
)
from ..base import BoundsInput, Goal, Point
from .base import _INTERIOR_FLOOR, InteriorPointLP, _is_torch, to_numpy_family
from .regularizer import NegativeEntropy

logger = logging.getLogger(__name__)


class LogEntropyLP(InteriorPointLP):
    """Linear objective with a negative-entropy ``Omega = mu * sum_i x_i(log x_i - 1)``.

    The optimum is the entropy-smoothed interior point; its Hessian is
    ``mu diag(1/x)`` -- the Sinkhorn / Fenchel-Young metric.

    backend : "scipy" or "sinkhorn"
        ``"scipy"`` is the shared trust-constr interior solve (numpy only).
        ``"sinkhorn"`` solves by log-domain matrix scaling and requires
        the program to be a transport polytope: ``A_eq`` a 0/1 marginal
        incidence (every variable in exactly two rows), no ``A_ub``,
        bounds ``(0, None)``. The structure is validated once at
        construction (loud ``ValueError`` otherwise); the per-call solve
        is then the plain Sinkhorn iteration -- no NLP machinery.
    engine : "auto", "numpy" or "torch"  (sinkhorn backend only)
        The sinkhorn backend is TYPE-DRIVEN: the array family of the
        program's matrices and of the incoming cost selects the execution
        engine.  numpy inputs run the numpy loop
        (``backends.sinkhorn.solve_entropic_transport``, byte-identical to
        before); torch inputs run the torch loop
        (``layers.implicit_sinkhorn.sinkhorn_plan``) ON THE TENSORS' OWN
        DEVICE (cuda tensors solve on the GPU) and return a torch plan on
        that device -- no numpy round-trips.  ``"auto"`` infers the engine
        from the types and refuses mixed families (numpy program with a
        torch cost, or vice versa) with a loud ``ValueError`` -- never a
        silent cast; an explicit ``"numpy"`` / ``"torch"`` additionally
        asserts both sides match it.  torch is only imported when torch
        tensors are used, so numpy-only users never need it.  The forward
        solve runs under ``no_grad`` in both engines -- differentiation is
        the EbR layer's (or :class:`~effect_by_residual.layers.
        ImplicitSinkhorn`'s) job, not the program's.

    Under the numpy EbR layer nothing changes: the layer hands the program
    numpy costs (its torch boundary is ``layers/ebr/layer.py`` --
    ``z.detach().cpu().numpy()``), so construct the program with numpy
    matrices there; torch-family programs serve torch-native pipelines.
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
        backend: str = "scipy",
        engine: str = "auto",
        sinkhorn_iter: int = 10_000,
        sinkhorn_tol: float = 1e-10,
        equality_structure: Any = None,
        transport_marginals: Optional[
            Tuple[NDArray[np.float64], NDArray[np.float64]]
        ] = None,
    ) -> None:
        # Array family of the program's own matrices: any torch input makes
        # the program torch-family (the type-driven engine selector).  Torch
        # inputs are converted ONCE, here, for structure validation and
        # numpy metadata -- the per-solve path never round-trips.
        marginals = tuple(transport_marginals) if transport_marginals else ()
        family_torch, converted = to_numpy_family(A_eq, b_eq, A_ub, b_ub, *marginals)
        if family_torch:
            A_eq, b_eq, A_ub, b_ub = converted[:4]
            if transport_marginals is not None:
                transport_marginals = (converted[4], converted[5])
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
        if backend not in ("scipy", "sinkhorn"):
            raise ValueError(
                f"Unknown LogEntropyLP backend {backend!r}; "
                + "choose 'scipy' or 'sinkhorn'."
            )
        if engine not in ("auto", "numpy", "torch"):
            raise ValueError(
                f"Unknown engine {engine!r}; choose 'auto', 'numpy' or 'torch'."
            )
        self.omega = NegativeEntropy(self.mu)
        self.backend = backend
        self.engine = engine
        self._family = "torch" if family_torch else "numpy"
        # Per-device cache for the torch engine: (row_idx, col_idx, log_a,
        # log_b) lifted from the validated numpy metadata on first use.
        self._torch_cache: Dict[Any, Tuple[Any, Any, Any, Any]] = {}
        if backend == "scipy" and (family_torch or engine == "torch"):
            raise ValueError(
                "backend='scipy' is numpy-only; torch-family matrices "
                + "(or engine='torch') need backend='sinkhorn'."
            )
        if backend == "sinkhorn":
            if A_ub is not None:
                raise ValueError(
                    "sinkhorn backend supports equality marginals only; "
                    + "A_ub must be None"
                )
            if not (
                np.all(self.bounds[:, 0] == 0.0) and np.all(np.isinf(self.bounds[:, 1]))
            ):
                raise ValueError(
                    "sinkhorn backend requires bounds (0, None); box upper "
                    + "bounds are not representable by matrix scaling"
                )
            incidence: TransportIncidence
            if equality_structure is not None:
                # No-dense path: the transport grid and marginals are handed
                # in directly (see ``transport``), so no dense A_eq is ever
                # built -- constructing at large m, n stays O(m n).
                if transport_marginals is None:
                    raise ValueError(
                        "a structured equality capability needs "
                        + "transport_marginals=(a, b)"
                    )
                incidence = equality_structure
                a, b = (
                    np.asarray(transport_marginals[0], dtype=np.float64),
                    np.asarray(transport_marginals[1], dtype=np.float64),
                )
                row_of_var, col_of_var = incidence.row_of_var, incidence.col_of_var
            else:
                # Dense path: validate + recover the transport grid from A_eq
                # once; fail loudly here rather than on the first solve.
                if A_eq is None or b_eq is None:
                    raise ValueError("sinkhorn backend requires A_eq and b_eq")
                row_of_var, col_of_var, a, b = transport_structure(A_eq, b_eq)
                incidence = TransportIncidence(
                    row_of_var, col_of_var, a.shape[0], b.shape[0]
                )
                self.equality_structure = incidence
            self._sinkhorn_solve = partial(
                solve_entropic_transport,
                row_of_var=row_of_var,
                col_of_var=col_of_var,
                a=a,
                b=b,
                mu=self.mu,
                goal=goal,
                n_iter=sinkhorn_iter,
                tol=sinkhorn_tol,
            )
            # Shared engine metadata (validated numpy): the torch engine lifts
            # these to tensors per device on first use (see _solve_scaling_torch).
            self._transport_meta = (row_of_var, col_of_var, a, b)
            self._sinkhorn_iter = int(sinkhorn_iter)
            self._sinkhorn_tol = float(sinkhorn_tol)

    @classmethod
    def transport(
        cls,
        row_marginal: NDArray[np.float64],
        col_marginal: NDArray[np.float64],
        *,
        mu: float = 1e-2,
        goal: Goal = "minimize",
        engine: str = "auto",
        sinkhorn_iter: int = 10_000,
        sinkhorn_tol: float = 1e-10,
    ) -> "LogEntropyLP":
        """Build the entropic transport program from its marginals alone --
        never allocating the dense ``(m+n, m*n)`` incidence.

        ``row_marginal`` (length ``m``) and ``col_marginal`` (length ``n``)
        are the row- and column-marginal targets; the variables lie on the
        canonical row-major ``m x n`` grid. The program carries a
        :class:`~effect_by_residual.backends.sinkhorn.TransportIncidence`
        capability, so the EbR omega VJP takes the O(m n) structured backward.
        Use this instead of the dense ``A_eq=`` constructor whenever ``m * n``
        is large enough that a dense incidence would not fit.  Torch
        marginals make the program torch-family (type-driven engine): torch
        costs solve on their own device and return torch plans.
        """

        def _np(x: Any) -> NDArray[np.float64]:
            if _is_torch(x):
                return x.detach().cpu().numpy().astype(np.float64)  # type: ignore[no-any-return]
            return np.asarray(x, dtype=np.float64)

        a = _np(row_marginal)
        b = _np(col_marginal)
        incidence = TransportIncidence.canonical(a.shape[0], b.shape[0])
        return cls(
            b_eq=np.concatenate([a, b]),
            mu=mu,
            goal=goal,
            backend="sinkhorn",
            engine=engine,
            sinkhorn_iter=sinkhorn_iter,
            sinkhorn_tol=sinkhorn_tol,
            equality_structure=incidence,
            # Pass the ORIGINAL marginals: their family (torch vs numpy) is
            # what selects the program's engine; the ctor np-ifies once for
            # the validated metadata.
            transport_marginals=(row_marginal, col_marginal),
        )

    def _resolve_engine(self, c: Any) -> str:
        """The type-dispatch: pick the engine from the array families.

        ``engine="auto"`` requires the cost's family to match the program's;
        mixed families are refused loudly, never silently cast.  An explicit
        ``"numpy"`` / ``"torch"`` additionally asserts both sides equal it.
        """
        c_fam = "torch" if _is_torch(c) else "numpy"
        if self.engine == "auto":
            if c_fam != self._family:
                raise ValueError(
                    f"mixed array families: program matrices are "
                    + f"{self._family}, cost is {c_fam}; keep construction and "
                    + "calls within one family (no silent casting)."
                )
            return c_fam
        if self.engine != c_fam or self.engine != self._family:
            raise ValueError(
                f"engine={self.engine!r} but program family is "
                + f"{self._family!r} and cost family is {c_fam!r}; both must "
                + "match the requested engine (no silent casting)."
            )
        return self.engine

    def _solve_scaling_torch(self, c: Any) -> Any:
        """Torch engine: the same scaling solve on the cost's own device.

        Reuses ``layers.implicit_sinkhorn.sinkhorn_plan`` (the one torch
        scaling loop) with the numpy backend's convergence criterion; grid
        indices and log-marginals are lifted from the validated numpy
        metadata once per (device, dtype) and cached.  Returns the plan in
        variable order as a torch tensor on ``c``'s device.

        MEASURED against the cone solve (median, 1 thread; RTX 3060 Ti for the
        cuda column), because a bespoke forward is only worth keeping if it
        earns its keep:

            m x n     vars   np sink   torch cpu  torch cuda    cone   |np-cone|
            4x4         16   37.4 ms     11.7 ms     41.3 ms   2.6 ms   8.7e-11
            8x8         64   41.1 ms     13.0 ms     45.3 ms   4.0 ms   5.2e-10
            20x20      400   34.9 ms     10.7 ms     34.8 ms  32.7 ms   3.5e-10
            50x50     2500   28.6 ms      8.5 ms     21.0 ms 125.6 ms   6.2e-10
            100x100  10000  121.4 ms     33.2 ms     55.6 ms 481.8 ms   9.0e-10

        The scaling backend is the right forward from about 20x20 up and pulls
        away from there -- 4x at 50x50, 4x at 100x100 on the numpy loop and 15x
        on the torch one -- because the two marginals make the dual decouple and
        the cone solver cannot use that. It agrees with the numpy loop to 1e-16
        on both devices. Below 20x20 the cone solve is the faster one, which is
        worth knowing but not worth a routing rule: a 4x4 transport is 2.6 ms
        either way.
        """
        # circular: programs.interior.entropy -> layers.implicit_sinkhorn ->
        # functional (layers/__init__ pulls layers.directional_numdiff, which
        # imports functional while the programs cascade inside functional's
        # own import block is still executing)
        from ...layers.implicit_sinkhorn import sinkhorn_plan

        row_np, col_np, a_np, b_np = self._transport_meta
        key = (c.device, c.dtype)
        if key not in self._torch_cache:
            self._torch_cache[key] = (
                torch.from_numpy(np.ascontiguousarray(row_np)).to(c.device),
                torch.from_numpy(np.ascontiguousarray(col_np)).to(c.device),
                torch.log(
                    torch.from_numpy(np.maximum(a_np, 1e-300)).to(
                        device=c.device, dtype=c.dtype
                    )
                ),
                torch.log(
                    torch.from_numpy(np.maximum(b_np, 1e-300)).to(
                        device=c.device, dtype=c.dtype
                    )
                ),
            )
        row_t, col_t, log_a, log_b = self._torch_cache[key]
        sign = -1.0 if self.goal == "maximize" else 1.0
        with torch.no_grad():
            C = c.new_empty((a_np.shape[0], b_np.shape[0]))
            C[row_t, col_t] = sign * c
            plan = sinkhorn_plan(
                C,
                log_a,
                log_b,
                self.mu,
                self._sinkhorn_iter,
                tol=self._sinkhorn_tol,
            )
            return plan[row_t, col_t]

    def _solve(self, c: NDArray[np.float64]) -> NDArray[np.float64]:
        if self.backend == "sinkhorn":
            if self._resolve_engine(c) == "torch":
                return self._solve_scaling_torch(c)  # type: ignore[no-any-return]
            result: NDArray[np.float64] = self._sinkhorn_solve(
                np.asarray(c, dtype=np.float64)
            )
            return result
        if _is_torch(c):
            raise ValueError(
                "backend='scipy' is numpy-only; got a torch cost -- use "
                + "backend='sinkhorn' for the type-driven torch engine."
            )
        gibbs = self._simplex_closed_form(np.asarray(c, dtype=np.float64))
        if gibbs is not None:
            return gibbs
        # One forward for every other shape that is not transport. The Bregman
        # cycle and the equality Newton that used to come first are gone; see
        # LogBarrierLP._solve for why.
        return super()._solve(c)

    def _simplex_closed_form(
        self, c: NDArray[np.float64]
    ) -> Optional[NDArray[np.float64]]:
        """``softmax(-c/mu)`` where the feasible set IS the probability simplex.

        Stationarity of ``min c^T x + mu sum x(log x - 1)`` under ``sum x = 1``
        gives ``c_i + mu log x_i + nu = 0``, so ``x_i`` is proportional to
        ``exp(-c_i/mu)`` and the equality normalises it. There is nothing to
        solve.

        This is not the Bregman cycle coming back. That was an iterative solver
        with a routing rule in front of it; this is one exponential and a
        division, exact to float64, on the single shape where the answer is
        written down. It is here because a cone solve is NOT exact here and the
        gap is not academic: the entropic program needs the exponential cone,
        whose accuracy floor is orders coarser than the second-order cone's, and
        the subsumption claims for this corner compare against the closed form
        itself (``torch.softmax``). Measured on the six-variable anchor, the cone
        solve lands 2.5e-05 from it at CLARABEL's default and 1.2e-08 at its best
        reachable setting; this lands at float64 rounding.

        Measured against the cone solve on this exact shape, over mu in {0.01,
        0.1, 1} and n in {4, 6, 12, 48, 200}: the closed form takes 11.1 to 13.3
        MICROSECONDS where the cone solve takes 0.94 to 12.4 ms (80x to 940x),
        and it is the more accurate of the two -- 1e-42 to 2e-15 from the exact
        softmax against the cone solve's 5e-16 to 6e-08, which is the
        exponential cone's accuracy floor showing. Faster and closer, on the one
        shape where the answer is written down.

        Returns ``None`` off that shape -- any inequality block, any finite
        ceiling, more than one equality row, a row that is not all ones, or a
        level that is not one -- and the caller takes the cone solve.
        """
        if (
            self.A_eq is None
            or self.b_eq is None
            or self.equality_structure is not None
        ):
            return None
        if self.A_ub is not None:
            return None
        bounds = np.asarray(self.bounds, dtype=np.float64)
        if not np.all(bounds[:, 0] == 0.0):
            return None
        rows = np.asarray(self.A_eq, dtype=np.float64)
        level = np.asarray(self.b_eq, dtype=np.float64)
        if rows.shape[0] != 1 or level.shape[0] != 1:
            return None
        if not (np.all(rows[0] == 1.0) and float(level[0]) == 1.0):
            return None
        # A ceiling at or above the level cannot bind and is not a constraint:
        # under ``sum x = 1`` with ``x >= 0`` every coordinate is already at most
        # 1. Refusing those would send the commonest spelling of the probability
        # simplex, ``bounds=(0, 1)``, to the cone solve for no reason -- and the
        # cone solve is 1.5e-11 from the closed form there where this is exact.
        ceiling = bounds[:, 1]
        if not np.all(np.isinf(ceiling) | (ceiling >= float(level[0]))):
            return None
        sign = -1.0 if self.goal == "maximize" else 1.0
        scores = -(sign * c) / self.mu
        # Shifted before exponentiating: the shift cancels in the ratio and
        # keeps a sharp mu from overflowing.
        weights = np.exp(scores - scores.max())
        plan: NDArray[np.float64] = weights / weights.sum()
        return plan

    # The penalty, its gradient, its curvature and its cvxpy spelling are one
    # declaration -- :class:`~.regularizer.NegativeEntropy` -- read through
    # ``self.omega``. The ``x log x`` / ``x(log x - 1)`` drift lived in the gap
    # between two of those spellings; there is no gap now. These stay as methods
    # on the class because that is the surface ``subsume/`` binds by name and
    # predopt imports.

    def hessian_diagonal(self, s_star: NDArray[np.float64]) -> NDArray[np.float64]:
        """``mu diag(1/x)`` -- the Sinkhorn / Fenchel-Young metric.

        Family-generic: torch plans keep a torch metric on their own device,
        numpy stays numpy.
        """
        return self._regularizer().hessian_diagonal(s_star)  # type: ignore[no-any-return]

    def hessian_inverse_diagonal(self, s_star: Point) -> Point:
        """``x/mu`` -- the quantity Eq.14 actually takes, which goes smoothly to
        zero where the curvature it inverts diverges."""
        return self._regularizer().hessian_inverse_diagonal(s_star)  # type: ignore[no-any-return]
