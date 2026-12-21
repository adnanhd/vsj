"""The unified :class:`EffectByResidual` layer: validation, buffers, and the
Jacobian accessor over one :class:`~.configuration.EbRConfiguration`, plus
``ebr(...)``, the function form that builds a euclidean configuration."""

from typing import (
    Any,
    Dict,
    Literal,
    NamedTuple,
    Optional,
    Sequence,
    Tuple,
    Type,
    Union,
)

import numpy as np
import torch
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field
from typing_extensions import Annotated

from ...programs import ILP, LP, QP
from ...programs.base import Program, SolverKeyword, default_prior_scale
from ...programs.interior import (
    IntOpt,
    LogBarrierLP,
    LogEntropyLP,
    PNormLP,
)
from ..base import EstimatedJacobianLayer
from .autograd import EffectByResidualFn
from .backward import certificate_rows, omega_jacobian
from .configuration import EbRConfiguration, InteriorRows
from .duality import (
    call_constraints,
    check_batch,
    require_standard_form,
    validate_rhs_map,
)
from .params.metric import InverseDiagonal, MetricSpec, resolve_metric, serialize_metric
from .params.omega import CertificateSolver, OmegaSpec
from .params.prior import Track
from .params.smoothing import build_smoothing_kernels

#: A scalar omega weight is a certificate weight and lives in [0, 1]; a per-row
#: spec is length-checked later, against the constraint count, in
#: :func:`.params.omega._row_omegas`.
_ScalarOmega = Annotated[float, Field(ge=0.0, le=1.0)]


class _EbRConfig(BaseModel):
    """Range gate for the constructor config. Not the numerical KKT check at a
    solved point: that one is :meth:`EffectByResidual.validate`, whose bodies
    live in :func:`.duality.basis.check_optimality`."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    mu: Annotated[float, Field(ge=0.0)]
    partition: Annotated[float, Field(gt=0.0)]
    tol: Annotated[float, Field(gt=0.0)]
    omega_eq: Union[_ScalarOmega, NDArray[np.float64], Sequence[float], None] = None
    omega_ub: Union[_ScalarOmega, NDArray[np.float64], Sequence[float], None] = None
    tikhonov: Annotated[float, Field(ge=0.0)] = 0.0
    track: Track = "jacobian"


class Configuration(NamedTuple):
    metric: Union[Literal["auto"], MetricSpec]
    program: Type[Program]
    omega_eq: float = 1.0
    omega_ub: Optional[float] = 1.0
    mu: float = 0.1
    track: Track = "jacobian"


EbR_CONFIGURATIONS: Dict[str, Configuration] = {
    "ste": Configuration("euclidean", Program, omega_eq=0.0, omega_ub=0.0),
    # The native-VJP rows of the paper's table, SPO+ at l.503-504 and Blackbox
    # Differentiation at l.506-507, both "Native VJP update projected by VSJ",
    # plus IMLE at l.1024 and CachingPO at l.1038, two more baselines that
    # l.1076-1077 calls configurations of the one VSJ layer: the method supplies
    # the update g and VSJ only corrects it, so the invariance the paper states
    # for them at l.887-889, "F g = 0 => g* = g", is what these keys have to
    # deliver.  That g is a difference of feasible solutions, so it lies in
    # ker(A_eq) but NOT in the tangent space of the active bound rows; keeping
    # those rows in F enforces them against an update that was never in them,
    # and at an LP vertex they complete the rank, so Pi = 0 and the update is
    # annihilated.  omega_ub = 0 drops them and leaves the equality block, which
    # g already satisfies.  "rank" belongs here for the same reason by a
    # different route: its update g = R^T r comes from a relation whose rows sum
    # to zero, so A_eq g = 0 holds directly rather than through a difference of
    # vertices.  The NAME has no paper behind it -- "RS", "AP", "aLRP", "RSAP"
    # appear nowhere and the one "ranking loss" (l.1052) is a CachingPO variant.
    # What is ranking-specific lives in losses.EbRRank's relation R.
    #
    # These five are also the five that carry track="vjp".  l.931-933 says
    # outright that they "are not assigned an explicit prior P", so the operator
    # is Pi alone and it acts on the update from the left, g* = Pi g (l.861-866),
    # rather than pulling a covector back through Pi P.  At M = I the two
    # readings differ by the goal sign, which the losses carry instead
    # (losses._cotangent); at any other M they are different operators, and only
    # the left one keeps the l.906-913 invariance.
    "spo": Configuration("euclidean", Program, omega_ub=0.0, track="vjp"),
    "imle": Configuration("euclidean", Program, omega_ub=0.0, track="vjp"),
    "dbb": Configuration("euclidean", Program, omega_ub=0.0, track="vjp"),
    "cachingpo": Configuration("euclidean", Program, omega_ub=0.0, track="vjp"),
    "rank": Configuration("euclidean", Program, omega_ub=0.0, track="vjp"),
    # Sparsemax, by contrast, IS given a prior: l.656-661 recovers it as the
    # strict Euclidean configuration (-I, I, I), the table row at l.474-477,
    # whose F carries the tight bound rows that cut the active face out of the
    # simplex.  omega_ub stays at the certificate weighting, which is 1 on
    # exactly those rows.  The quadratic Fenchel-Young loss of l.1021-1023 is
    # that same triple, as the table's own second name for it, "Euclidean Cost
    # Prior" at l.481-484, already is.
    "sparsemax": Configuration("euclidean", Program),
    "fy": Configuration("euclidean", Program),
    # The paper gives implicit KKT differentiation ONE row at l.469-472,
    # (-H_f^-1, H_f, I).  QPTL (l.1031-1033) and OptNet (l.1029-1030) both realise
    # it on a QP, where H_f is Q, so those two keys are one configuration and
    # return the raw KKT block -(K^-1)[:n, :n]: the sensitivity cvxpylayers/qpth
    # compute.  QPTL fixes Q = mu*I; OptNet learns Q = L L^T + eps*I -- a property
    # of the QP instance, not of the operator, so metric="auto" re-reads M = Q at
    # each backward and both share Configuration("auto", QP).
    "qptl": Configuration("auto", QP),
    "optnet": Configuration("auto", QP),
    # DCOL is NOT that QP row.  predopt's DCOL differentiates the p=2 CONE
    # max c.x - mu*||x||_2 (comb_solver.py cvx_knapsack_solver), whose regulariser
    # curvature H_pn = (mu/||x||)(I - xhat xhat^T) is dense and singular along x,
    # so -H_pn^-1 does not exist.  PNormLP is that cone; its metric()
    # returns the invertible H_pn + mu*I read at s*, which metric="auto" binds.
    # DCOL = cvxpylayers (the paper's title acronym, arXiv 1910.12430), not QPTL.
    "dcol": Configuration("auto", PNormLP),
    # Log-Barrier Regularization: the fixed-mu central-path barrier
    # Omega = -mu sum log x, metric diag(mu/x^2).  This is the correct VSJ config
    # for the log-barrier REGULARIZER -- it is NOT IntOpt, which stops an HSD
    # interior point early at a thr cutoff and reads diag(z/x) at the actual dual.
    # The "intopt" key below carries the real IntOpt; this one is the barrier row.
    "logbarrier": Configuration("auto", LogBarrierLP),
    # The real IntOpt (Mandi & Guns, arXiv 2010.13943): the HSD interior point
    # stopped early at the thr complementarity cutoff, metric diag(z/x) at the
    # ACTUAL reduced-cost dual read off that stopped iterate (not mu/x, not
    # mu/x^2), and D = damping*I on the equality block.  IntOpt's forward is
    # predopt's own vendored standardizeLP + solveLP, and its metric() computes
    # itself off that solve, so no test spoon-feeds a metric.  metric="auto"
    # binds diag(z/x); the diffKKT Schur M = A diag(x/z) A^T + damping I is then
    # Eq.14's F M^-1 F^T + D, so the shared backward reproduces predopt's diffKKT
    # to float64 precision on the no-slack capacity-only shape (~1e-13; the
    # vendored backward's own float32 cast in delx.float() is the only larger
    # residual).  omega_eq = 1/(1+damping) routes the damping; the pinned default
    # omega_eq = 1 takes the damping -> 0 limit (a ~mu*damping shift off diffKKT).
    # A box passed as a slacked A_ub / finite upper bound makes n_std > n and the
    # diffKKT a restriction of the larger system; the n-dim operator agrees in
    # structure but not to precision there (see programs/interior/intopt.py).
    # omega_ub=None and mu=0: the adaptive quotient `d = slack/y` with the
    # dual read off the solve IS `x_s/z_s`, the slack's barrier curvature,
    # which is exactly the D an interior point already computes. A named
    # omega_ub would overwrite it with a constant, and a mu floor would add
    # a term the barrier does not have.
    "intopt": Configuration("auto", IntOpt, omega_ub=None, mu=0.0),
    "fyent": Configuration("auto", LogEntropyLP),
    "sinkhorn": Configuration("auto", LogEntropyLP),
}


def _reads_no_equality_dual(solver: Program) -> bool:
    """Whether this program's equality rows reach Eq.14 without a certificate.

    Three ways that happens.  The torch family lifts its rows once per device
    and solves no certificate at all
    (:meth:`~.configuration.EbRConfiguration.interior_rows`); a program that
    describes its equality block structurally carries no ``A_eq`` for
    :func:`~.params.projector.certificate_D` to read a dual off; and a program
    may return an equality multiplier that exists but cannot be divided by,
    which it declares through
    :attr:`~...programs.base.Program.equality_dual_is_weightable`.  In every
    case there is no usable lambda for ``omega_eq=None`` to weight the block
    by, so the pairing is refused at construction instead of producing a wrong
    operator at the backward.
    """
    if isinstance(solver, Program) and solver.is_torch_family:
        return True
    if isinstance(solver, Program) and not solver.equality_dual_is_weightable:
        return True
    return solver.A_eq is None and solver.equality_structure is not None


class EffectByResidual(EstimatedJacobianLayer):
    """Forward is the program's own solution; backward is ``J = Pi P``.

    Parameters
    ----------
    solver : LP | ILP
        The program to solve, carrying A_eq, b_eq, A_ub, b_ub, bounds and goal.
    metric : 'auto' | 'euclidean' | ndarray | callable(s*, z)
        M of both factors; ``'auto'`` takes it from the program's own Hessian,
        and resolves to :class:`~.params.metric.EuclideanFallback` (M = I,
        carrying the record that the program declared none) when there is no
        Hessian to take it from.
    mu : float
        Damps the certificate rows through ``d = (slack + mu) / y``.
    smoothing : (float, float)
        Row-space and cycle-space Laplacian weights added to the backward.
    partition : float
        Scalar the backward divides ``J`` by.
    tol : float
        Tightness tolerance of the dual paths.
    rhs_map : (M_eq, M_ub), optional
        Cost-to-RHS maps that make the backward the RHS sensitivity instead.
    omega_eq, omega_ub : float | sequence, optional
        Row weights per constraint type, replacing the certificate formula.
        ``None`` names no weight and takes that formula instead,
        ``d = (r + mu) / lambda`` off each row's own dual, which is what the
        paper writes for every row of ``F``.  An equality block that reaches
        Eq.14 without a certificate has no dual to read and is refused.
    track : 'jacobian' | 'vjp'
        Which of the paper's two constructions this is
        (:data:`~.params.prior.Track`).  ``'vjp'`` is Section 4.2: the method
        propagates its own update, no prior is assigned, and the backward is
        ``Pi g`` rather than ``w (Pi P)``.

    Notes
    -----
    ``Pi = I - M^-1 F^T (F M^-1 F^T + D)^-1 F`` over the certificate's active
    rows ``F``, with ``D = Gamma^-1`` and ``d = (slack + mu) / y`` per row. The
    prior ``P`` is the program's
    (:meth:`~...programs.base.Program.prior_jacobian`), ``-M^-1`` for an argmin
    program and ``+M^-1`` for an argmax one unless the program supplies its own.
    On the VJP track there is no ``P`` at all and ``Pi`` is the whole operator.
    """

    solver: Program
    L_E: Optional[torch.Tensor]
    Q: Optional[torch.Tensor]
    _R: Optional[torch.Tensor]

    @classmethod
    def subsume(
        cls, method: str, solver: Program, **overrides: Any
    ) -> "EffectByResidual":
        if method.lower() not in EbR_CONFIGURATIONS:
            raise ValueError(
                f"unknown subsumption method {method!r}; choose from "
                + f"{sorted(EbR_CONFIGURATIONS)}"
            )
        config = EbR_CONFIGURATIONS[method.lower()]
        if "metric" not in overrides and not isinstance(solver, config.program):
            raise TypeError(
                f"subsume({method!r}) needs a {config.program.__name__} solver: it "
                + f"takes M from that program's Hessian, got {type(solver).__name__}"
            )
        settings = dict(
            metric=config.metric,
            omega_eq=config.omega_eq,
            omega_ub=config.omega_ub,
            mu=config.mu,
            track=config.track,
        )
        return cls(solver, **{**settings, **overrides})

    def __init__(
        self,
        solver: Program,
        *,
        metric: Union[Literal["auto"], MetricSpec] = "auto",
        mu: float = 0.1,
        smoothing: Tuple[float, float] = (0.0, 0.0),
        partition: float = 1.0,
        tol: float = 1e-6,
        rhs_map: Optional[
            Tuple[Optional[NDArray[np.float64]], Optional[NDArray[np.float64]]]
        ] = None,
        omega_eq: Optional[OmegaSpec] = 1.0,
        omega_ub: Optional[OmegaSpec] = None,
        tikhonov: float = 0.0,
        track: Track = "jacobian",
        metric_inverse_diagonal: Optional[InverseDiagonal] = None,
    ) -> None:
        _EbRConfig(
            mu=mu,
            partition=partition,
            tol=tol,
            omega_eq=omega_eq,
            tikhonov=tikhonov,
            omega_ub=omega_ub,
            track=track,
        )
        if omega_eq is None and _reads_no_equality_dual(solver):
            raise ValueError(
                "omega_eq=None asks for the paper's own row weighting, "
                + "d = (r + mu) / lambda off each equality row's dual, and this "
                + "program's equality rows reach Eq.14 without a certificate to "
                + "read one from; name a weight for them (1.0 pins the block)."
            )
        if track == "vjp" and default_prior_scale(solver) is None:
            raise ValueError(
                "track='vjp' assigns no prior (paper Sec 4.2), and this program "
                + "supplies one of its own through prior_jacobian, which the VJP "
                + "operator would drop rather than apply; a program carrying its "
                + "own prior is a Jacobian-track method."
            )
        # Metric axis (params.metric): record the inverse-diagonal fast-path fn
        # now; the resolved metric is set after super().__init__.
        metric_resolved, self._metric_inverse_diagonal_fn = resolve_metric(
            metric, solver
        )
        if metric_inverse_diagonal is not None:
            # An explicit metric's own closed-form diag(M^-1), s* -> diagonal:
            # a separable metric that is not the program's Hessian is then read
            # the way the program's own is -- exact zeros where the metric pins
            # a coordinate -- rather than as 1/diag(M) with whatever floor kept
            # M finite there.
            if isinstance(metric, str):
                raise ValueError(
                    "metric_inverse_diagonal goes with an explicit metric "
                    + f"(a matrix or a callable); {metric!r} carries its own"
                )
            self._metric_inverse_diagonal_fn = metric_inverse_diagonal
        row_laplacian_weight, cycle_laplacian_weight = smoothing
        A_ub = solver.A_ub
        if rhs_map is None and isinstance(solver, Program):
            rhs_map = solver.rhs_map
        self._rhs_map: Optional[
            Tuple[Optional[NDArray[np.float64]], Optional[NDArray[np.float64]]]
        ] = validate_rhs_map(solver.A_eq, A_ub, rhs_map)
        super().__init__(
            solver,
            partition,
            refresh_interval=1,
            n_cost_samples=1,
            observe_every=1,
        )
        self.A_eq = solver.A_eq
        self.A_ub = A_ub
        self.mu = float(mu)
        self.metric = metric_resolved
        self.row_laplacian_weight = float(row_laplacian_weight)
        self.cycle_laplacian_weight = float(cycle_laplacian_weight)
        self.tol = float(tol)
        # Per-constraint-type omega axis: ``omega_eq`` weights the F_eq rows
        # (default 1.0 = pinned stabilizer); ``omega_ub`` weights the kept
        # F_ub/bound rows (default None = the y/(y+slack+mu) certificate
        # formula). None means that same formula on either block.
        self.omega_eq: Optional[OmegaSpec] = omega_eq
        self.omega_ub: Optional[OmegaSpec] = omega_ub
        self.tikhonov = float(tikhonov)
        # Which of the paper's two constructions this layer is: Sec 4.1's
        # corrected prior Jacobian, or Sec 4.2's projected native update.
        self.track: Track = track

        # Backward smoothing kernels (see .smoothing), applied as + c @ R. Names
        # are state_dict keys and must stay stable; float64 is preserved so the
        # forward's single .to(c.device, c.dtype) is the only cast.
        L_E, Q, R = build_smoothing_kernels(
            self.A_eq, self.row_laplacian_weight, self.cycle_laplacian_weight
        )
        self.register_buffer("L_E", None if L_E is None else torch.from_numpy(L_E))
        self.register_buffer("Q", None if Q is None else torch.from_numpy(Q))
        self.register_buffer("_R", None if R is None else torch.from_numpy(R))

        # Certificate solver (constraints + optional LP worker pool), lazily
        # built per ambient dim n: constraint-free programs only learn n at call
        # time, everything else resolves it from the constraints.
        self._cert_solvers: Dict[int, CertificateSolver] = {}
        # Eq.14's rows for a program whose certificate reads no dual, lifted
        # per device: the same rows at every cost, so rebuilding them per
        # backward would be moving constants onto the GPU once a step.
        self._interior_rows: InteriorRows = {}

    # ------------------------------------------------------------------ #
    # Configuration                                                      #
    # ------------------------------------------------------------------ #

    @property
    def configuration(self) -> EbRConfiguration:
        """The resolved axes, as the one value the forward takes.  The two
        memos -- the certificate solvers and the lifted interior rows -- are the
        layer's own, so they survive the call this value does not."""
        return EbRConfiguration(
            solver=self.solver,
            metric=self.metric,
            mu=self.mu,
            omega_eq=self.omega_eq,
            omega_ub=self.omega_ub,
            tikhonov=self.tikhonov,
            tol=self.tol,
            partition=self.partition,
            track=self.track,
            metric_inverse_diagonal_fn=self._metric_inverse_diagonal_fn,
            rhs_map=self._rhs_map,
            R=self._R,
            certificate_solvers=self._cert_solvers,
            interior_row_cache=self._interior_rows,
        )

    # ------------------------------------------------------------------ #
    # EstimatedJacobianLayer contract                                    #
    # ------------------------------------------------------------------ #

    def _compute_jacobian(self, z: NDArray[np.float64]) -> torch.Tensor:
        """Build J at cost vector z (rhs mode solves forward for tightness;
        the omega backward reads s* off the certificate itself)."""
        configuration = self.configuration
        if configuration.rhs_map is not None:
            return configuration.rhs_jacobian(np.asarray(self.solver(z)), z)
        return omega_jacobian(configuration, z, z.shape[-1])

    def jacobian(
        self, z: Optional[Union[int, NDArray[np.float64], torch.Tensor]] = None
    ) -> torch.Tensor:
        """Layer-protocol J accessor. See the module-level "Jacobian
        accessor contract" in :mod:`effect_by_residual.layers.base`.

        The omega backward is z-dependent (the certificate is read at z),
        so ``z`` must be the cost vector whenever the program carries any
        constraint or finite bound.  ``z=None`` / ``z=int`` (nE) are
        accepted only for a certificate-free program (no A_eq, no A_ub, no
        finite bounds), where J is the ambient prior ``P / partition``.
        """
        nE_z: Optional[int] = int(z) if isinstance(z, (int, np.integer)) else None
        if self._rhs_map is not None and (z is None or nE_z is not None):
            raise ValueError(
                "rhs_map mode is z-dependent (tightness against b = M @ z); "
                + "pass the cost vector."
            )
        if nE_z is not None and self.A_eq is not None and nE_z != self.A_eq.shape[1]:
            raise ValueError(
                (
                    "jacobian(nE) ambient-dim mismatch: passed nE=%d but "
                    + "solver.A_eq has %d columns"
                )
                % (nE_z, self.A_eq.shape[1])
            )
        if z is None or nE_z is not None:
            n = self._resolve_nE(nE_z)
            if self.configuration.has_certificate_rows(n):
                raise ValueError(
                    "jacobian(z=None) is invalid for the omega backward: "
                    + "the certificate is read at z, so J is z-dependent; "
                    + "pass the cost vector."
                )
            return omega_jacobian(self.configuration, None, n)
        if isinstance(z, torch.Tensor):
            z_np = z.detach().cpu().numpy()
        else:
            z_np = np.asarray(z)
        if z_np.ndim > 1:
            z_np = z_np[0]
        return self._compute_jacobian(z_np)

    # ------------------------------------------------------------------ #
    # The operator's own quantities                                      #
    # ------------------------------------------------------------------ #

    def _certificate_rows(
        self, z: Union[NDArray[np.float64], torch.Tensor]
    ) -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
        """``(F, d)`` at cost ``z``, from the one resolution the backward uses.

        ``z`` is read as :meth:`jacobian` reads it: a batch answers for its
        first sample, since the certificate is per sample.
        """
        if self._rhs_map is not None:
            raise ValueError(
                "rhs_map mode differentiates the RHS sensitivity, which carries "
                + "no Eq.14 row set; these accessors read the omega backward."
            )
        if isinstance(z, torch.Tensor):
            z_np = z.detach().cpu().numpy()
        else:
            z_np = np.asarray(z)
        if z_np.ndim > 1:
            z_np = z_np[0]
        F, d, _ = certificate_rows(self.configuration, z_np, z_np.shape[-1])
        return F, d

    def active_rows(
        self, z: Union[NDArray[np.float64], torch.Tensor]
    ) -> NDArray[np.float64]:
        """``F``: the certificate's active rows at ``z``, equality block first."""
        F, _ = self._certificate_rows(z)
        return F

    def relaxation(
        self, z: Union[NDArray[np.float64], torch.Tensor]
    ) -> NDArray[np.float64]:
        """``d``, whose diagonal is the paper's ``D = Gamma^-1``: per active row
        ``d_i = (r_i + mu) / lambda_i``, the slack-to-dual ratio Eq.14 damps by."""
        _, d = self._certificate_rows(z)
        return d

    def stiffness(
        self, z: Union[NDArray[np.float64], torch.Tensor]
    ) -> NDArray[np.float64]:
        """``gamma = 1 / d``, the diagonal of the paper's ``Gamma``.

        ``D = Gamma^-1`` is the definition, so this inverts the ``d`` the
        operator ran on rather than rebuilding it. A row at ``d = 0`` is pinned
        and its ``gamma`` is infinite.
        """
        _, d = self._certificate_rows(z)
        with np.errstate(divide="ignore"):
            gamma: NDArray[np.float64] = 1.0 / d
        return gamma

    def weights(
        self, z: Union[NDArray[np.float64], torch.Tensor]
    ) -> NDArray[np.float64]:
        """``w = 1 / (1 + d)``, the diagonal of the paper's ``Omega``.

        ``gamma = w / (1 - w)`` and ``d = 1 / gamma`` invert to this, so the
        weights are read off the same ``d`` and not from a second certificate.
        """
        _, d = self._certificate_rows(z)
        weight: NDArray[np.float64] = 1.0 / (1.0 + d)
        return weight

    # ------------------------------------------------------------------ #
    # Forward                                                            #
    # ------------------------------------------------------------------ #

    def forward(
        self,
        c: torch.Tensor,
        b_eq: Optional[torch.Tensor] = None,
        b_ub: Optional[torch.Tensor] = None,
        A_eq: Optional[torch.Tensor] = None,
        A_ub: Optional[torch.Tensor] = None,
        **solver_kwargs: SolverKeyword,
    ) -> torch.Tensor:
        """s*(c), with the constructor's constraints or with per-call b/A ones.

        The constraints are inputs of the one autograd Function, so a per-call
        ``b_eq``/``b_ub``/``A_eq``/``A_ub`` that requires a gradient gets one.
        """
        return EffectByResidualFn.apply(
            c, b_eq, b_ub, A_eq, A_ub, self.configuration, solver_kwargs
        )

    # ------------------------------------------------------------------ #
    # Optimality check                                                   #
    # ------------------------------------------------------------------ #

    def validate(
        self,
        c: torch.Tensor,
        b_eq: Optional[torch.Tensor] = None,
        b_ub: Optional[torch.Tensor] = None,
        A_eq: Optional[torch.Tensor] = None,
        A_ub: Optional[torch.Tensor] = None,
        **solver_kwargs: SolverKeyword,
    ) -> torch.Tensor:
        """Solve, then raise unless the KKT and duality identities hold there.

        Per sample: primal feasibility, dual feasibility, strong duality,
        complementary slackness and strict complementarity, each measured
        against ``tol`` and reported with its measurement.  The multipliers are
        read off the vertex basis, so the program must carry standard-form
        bounds; nothing else about the backward is involved, so the metric and
        the weighting axes are free.

        Parameters
        ----------
        c : tensor
            The cost vector, or the batch of them.
        b_eq : tensor, optional
            Per-call equality right-hand side, as in :meth:`forward`.
        b_ub : tensor, optional
            Per-call inequality right-hand side, as in :meth:`forward`.
        A_eq : tensor, optional
            Per-call equality matrix, as in :meth:`forward`.
        A_ub : tensor, optional
            Per-call inequality matrix, as in :meth:`forward`.
        **solver_kwargs
            Extra per-call solver keywords, as in :meth:`forward`.

        Returns
        -------
        torch.Tensor
            The checked solution, detached from the graph.
        """
        configuration = self.configuration
        require_standard_form(configuration, c.shape[-1])
        s: torch.Tensor
        with torch.no_grad():
            s = self(c, b_eq=b_eq, b_ub=b_ub, A_eq=A_eq, A_ub=A_ub, **solver_kwargs)
        batch = 1 if c.dim() == 1 else int(c.shape[0])
        constraints = call_constraints(configuration, batch, b_eq, b_ub, A_eq, A_ub)
        check_batch(configuration, constraints, c, s)
        return s

    # ------------------------------------------------------------------ #
    # Repr                                                               #
    # ------------------------------------------------------------------ #

    def extra_repr(self) -> str:
        lap = (
            ""
            if self.row_laplacian_weight == 0
            else f", row_laplacian_weight={self.row_laplacian_weight}"
        )
        cyc = (
            ""
            if self.cycle_laplacian_weight == 0
            else f", cycle_laplacian_weight={self.cycle_laplacian_weight}"
        )
        track = "" if self.track == "jacobian" else f", track={self.track!r}"
        return (
            f"mu={self.mu}, "
            + f"metric={serialize_metric(self.metric)!r}, tol={self.tol}, "
            + f"partition={self.partition}{lap}{cyc}{track}, "
            + f"goal={self.solver.goal!r}"
        )


def ebr(
    c: torch.Tensor,
    solver: Program,
    partition: float = 1.0,
    *,
    b_eq: Optional[torch.Tensor] = None,
    b_ub: Optional[torch.Tensor] = None,
    A_eq: Optional[torch.Tensor] = None,
    A_ub: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Function form of EbR (the euclidean configuration of the omega backward).

    Builds that configuration and hands it to
    :meth:`EffectByResidualFn.apply`, the forward the module runs too: one
    pipeline, no module in between.  The keyword ports mirror
    :meth:`EffectByResidual.forward`: per-call right-hand sides and constraint
    matrices are inputs of that same Function, so each gets a gradient.
    """
    metric, metric_inverse_diagonal_fn = resolve_metric("euclidean", solver)
    configuration = EbRConfiguration(
        solver=solver,
        metric=metric,
        partition=partition,
        metric_inverse_diagonal_fn=metric_inverse_diagonal_fn,
        rhs_map=validate_rhs_map(
            solver.A_eq,
            solver.A_ub,
            solver.rhs_map if isinstance(solver, Program) else None,
        ),
    )
    return EffectByResidualFn.apply(c, b_eq, b_ub, A_eq, A_ub, configuration, {})


__all__ = ["EffectByResidual", "ebr"]
