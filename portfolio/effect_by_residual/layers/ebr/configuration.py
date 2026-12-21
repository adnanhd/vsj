"""One program with the VSJ axes fixed: the value the EbR forward reads.

A subsumption is a configuration of the Eq.14 operator -- a fixing of
``(P, M, Omega)`` (``subsume/main.tex``).  :class:`EbRConfiguration` is that
fixing resolved against one solver, plus the numerics the forward needs, and it
is what :class:`~.autograd.EffectByResidualFn` takes: the module hands over its
own configuration and :func:`~.layer.ebr` builds one, so neither forward goes
through the other.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union, cast

import numpy as np
import torch
from numpy.typing import NDArray

from ...backends.sinkhorn import TransportIncidence
from ...programs import ILP, LP
from ...programs.base import (
    Program,
    SolverKeywords,
    default_prior_scale,
    per_sample_solve,
)
from .duality import ParametrizedConstraints, parametrized_solve, rhs_sensitivity
from .fast_paths import torch_solve
from .params.metric import (
    InverseDiagonal,
    Metric,
    minv_diagonal,
    minv_rows,
    resolved_metric,
)
from .params.omega import (
    Certificate,
    CertificateSolver,
    Constraints,
    OmegaSpec,
    normalize_constraints,
)
from .params.prior import Track
from .params.projector import (
    certificate_D,
    equality_D,
    projector_K_primal,
    spanning_D,
)

#: Eq.14's rows for a program whose certificate reads no dual
#: (:meth:`EbRConfiguration.interior_rows`), memoized per device and per metric
#: shape: ``(incidence, F, d)``.
InteriorRows = Dict[
    Tuple[torch.device, bool],
    Tuple[Optional[TransportIncidence], torch.Tensor, torch.Tensor],
]


def _safe_inverse(M: NDArray[np.float64]) -> NDArray[np.float64]:
    """``M^-1`` where it exists, the pseudo-inverse where it does not.

    A singular metric used to raise ``LinAlgError`` here and take the whole
    backward down. It no longer has to: :meth:`EbRConfiguration.singular_jacobian`
    evaluates Eq.14 before the Woodbury step for exactly that case and never reads
    this value. The pseudo-inverse is what the OTHER readers of ``minv`` get --
    the row-selection in ``active_rows``, which only needs a metric-shaped
    matrix -- so they keep working instead of crashing on a matrix the operator
    itself no longer needs inverted.
    """
    if np.linalg.matrix_rank(M) == M.shape[0]:
        # cast: inv of a float64 matrix is float64; the stubs widen to floating[Any]
        return cast("NDArray[np.float64]", np.linalg.inv(M))
    # cast: pinv of a float64 matrix is float64; the stubs widen to floating[Any]
    return cast("NDArray[np.float64]", np.linalg.pinv(M))


@dataclass(frozen=True)
class EbRConfiguration:
    """The resolved axes of ``J = Pi_{M,Omega} P`` for one program.

    Every field is the resolved form of the like-named
    :class:`~.layer.EffectByResidual` constructor argument, whose docstring
    carries the semantics, except three:

    Parameters
    ----------
    metric_inverse_diagonal_fn : callable(s*) -> ndarray, optional
        The program's own diagonal ``M^-1``, when it declares one; the operator
        reads the metric only inverted, so this is what it reads.
    R : tensor, optional
        The built smoothing kernel, applied by the backward as ``+ c @ R``.
    certificate_solvers : dict
        Certificate solvers memoized per ambient dim ``n``.
    interior_row_cache : dict
        Eq.14's rows for the torch family (:meth:`interior_rows`), memoized per
        device and per metric shape.
    """

    solver: Program
    metric: Metric
    mu: float = 0.1
    omega_eq: Optional[OmegaSpec] = 1.0
    omega_ub: Optional[OmegaSpec] = None
    #: additive Tikhonov offset on every row's d -- the seat of a vendor
    #: backward that stabilises its Schur solve with ``+ tikhonov * I``
    tikhonov: float = 0.0
    tol: float = 1e-6
    partition: float = 1.0
    track: Track = "jacobian"
    metric_inverse_diagonal_fn: Optional[InverseDiagonal] = None
    rhs_map: Optional[
        Tuple[Optional[NDArray[np.float64]], Optional[NDArray[np.float64]]]
    ] = None
    R: Optional[torch.Tensor] = None
    certificate_solvers: Dict[int, CertificateSolver] = field(default_factory=dict)
    interior_row_cache: InteriorRows = field(default_factory=dict)

    @property
    def is_torch_family(self) -> bool:
        """Whether this program's forward and backward stay on the cost's own
        device.  The one place the layer asks: a duck-typed solver declares no
        family at all and is numpy, a :class:`~...programs.base.Program` answers
        off its own ``_family``."""
        return isinstance(self.solver, Program) and self.solver.is_torch_family

    def solve(
        self,
        c: torch.Tensor,
        b_eq: Optional[torch.Tensor],
        b_ub: Optional[torch.Tensor],
        A_eq: Optional[torch.Tensor],
        A_ub: Optional[torch.Tensor],
        solver_kwargs: SolverKeywords,
    ) -> Tuple[torch.Tensor, Optional[ParametrizedConstraints]]:
        """``s*(c)``, and the per-call constraints it solved against if there were any.

        The three ways this program can be solved, in the one place that knows
        which it is: a call that parametrizes any constraint resolves it against the
        program's own (:func:`~.duality.parametrized.parametrized_solve`); a
        torch-family program stays on the cost's own device
        (:func:`~.fast_paths.torch_solve`); everything else round-trips through
        numpy.

        Parameters
        ----------
        c : tensor
            The cost vector, or the batch of them.
        b_eq, b_ub, A_eq, A_ub : tensor, optional
            The per-call constraints, each None when the call omits it.
        solver_kwargs : dict
            Extra per-call solver keywords, empty when the call names none.
        """
        if any(constraint is not None for constraint in (b_eq, b_ub, A_eq, A_ub)):
            return parametrized_solve(self, c, b_eq, b_ub, A_eq, A_ub, solver_kwargs)
        if self.is_torch_family:
            return torch_solve(self, c, solver_kwargs), None
        s_np = per_sample_solve(self.solver, c.detach().cpu().numpy(), solver_kwargs)
        return torch.from_numpy(s_np).to(c.device, c.dtype), None

    def constraints(self, n: int) -> Constraints:
        """The program's (A_eq, b_eq, A_ub, b_ub, bounds) in scipy-shaped form."""
        s = self.solver
        return normalize_constraints(s.A_eq, s.b_eq, s.A_ub, s.b_ub, s.bounds, n)

    def certificate_solver(self, n: int) -> CertificateSolver:
        """The certificate solver for ambient dim ``n``, memoized per ``n``."""
        cs = self.certificate_solvers.get(n)
        if cs is None:
            cs = CertificateSolver(self.constraints(n), self.solver.goal)
            self.certificate_solvers[n] = cs
        return cs

    def has_certificate_rows(self, n: int) -> bool:
        """Whether the program contributes any certificate row at all."""
        A_eq, _, A_ub, _, lo, hi = self.constraints(n)
        return (
            A_eq is not None
            or A_ub is not None
            or bool(np.isfinite(lo).any())
            or bool(np.isfinite(hi).any())
        )

    def certificates(
        self, c2d: NDArray[np.float64], s: torch.Tensor, n: int
    ) -> Sequence[Optional[Certificate]]:
        """Per-sample certificate: the program's own, when it declares a
        ``self_certificate``, else one HiGHS solve each of the LP relaxation at
        the cost (pooled when ``EBR_OMEGA_LP_WORKERS > 1``); ``None`` for a
        program that carries no constraint row at all.

        The solution crosses to the host here and only here, and only for the
        program that certifies itself off it: an LP relaxation is solved at the
        cost alone, so a program without that capability never pays for a copy
        of ``s*`` it does not read.

        Parameters
        ----------
        c2d : ndarray
            The batch of cost vectors the forward solved at.
        s : tensor
            The batch of solutions the forward returned.
        n : int
            The ambient dimension.
        """
        B = c2d.shape[0]
        certify = self.solver.self_certificate
        if certify is not None:
            s2d = np.atleast_2d(s.detach().cpu().numpy())
            return [certify(c2d[i], s2d[i]) for i in range(B)]
        # For an LP that relaxation is the program itself; for an ILP it is a
        # deliberate surrogate, chosen because an integer program satisfies
        # none of the paper's regularity conditions (locally smooth, strongly
        # convex, locally fixed active constraint set) and so has no optimality
        # of its own to read.
        if self.has_certificate_rows(n):
            return self.certificate_solver(n).batch([c2d[i] for i in range(B)])
        return [None] * B

    def active_rows(
        self,
        c: torch.Tensor,
        s: torch.Tensor,
        minv: torch.Tensor,
        constraints: Optional[ParametrizedConstraints] = None,
    ) -> Tuple[Optional[TransportIncidence], torch.Tensor, torch.Tensor]:
        """Eq.14's rows and its relaxation diagonal ``d``, batched and aligned.

        Returns ``(incidence, F, d)``.  A program writes its equality block out
        in ``A_eq``, in which case it is already among the rows
        :func:`~.params.projector.certificate_D` reads and ``incidence`` is
        None; or it describes the block structurally (a transport polytope's
        marginal incidence), in which case ``incidence`` carries it and the
        rows stay out of ``F``.  The structural form needs the whole block kept
        (a per-row ``omega_eq`` deleting part of it writes the survivors out
        instead), the diagonal metric its Gram is built from, and no sample
        keeping a row beside the marginals; failing any of those, it is written
        out too and ``incidence`` is None again.

        The row count varies per sample -- an active face is a property of the
        data -- so ``F`` is padded with zero rows and ``d`` with ones out to the
        widest sample.  A zero row contributes nothing to Eq.14 whatever its
        ``d``, and the one keeps its own diagonal entry of the Schur complement
        nonsingular.  ``d`` is as long as ``F`` has rows except on the
        structural path, where ``F`` has no rows at all and ``d`` is the
        described block's own diagonal over the rows the Schur solve runs on --
        one short of the block when nothing damps it, which is the redundant
        marginal row left out (:func:`~.params.projector.spanning_D`).

        Parameters
        ----------
        c : tensor
            The cost the forward solved at, ``(n,)`` or ``(B, n)``.
        s : tensor
            The solution it returned, the same shape.
        minv : tensor
            The metric inverse from :meth:`metric_and_prior`, whose ``(B, n)``
            diagonal form is what the structural Gram can be built from.
        constraints : ParametrizedConstraints, optional
            The constraints one call solved against.  Per-call ``A`` matrices
            describe a different program from the one the certificate solver
            was built for, and the program's own structural capabilities are
            not theirs, so that call reads no certificate at all: Eq.14 keeps
            every row there and the constraint gradients carry the sensitivity
            instead.
        """
        n = c.shape[-1]
        batch = c.reshape(-1, n).shape[0]
        if self.is_torch_family:
            lifted, kept_rows, relaxation = self.interior_rows(
                n, c.device, minv.dim() == 2
            )
            return (
                lifted,
                kept_rows.expand(batch, *kept_rows.shape),
                relaxation.expand(batch, *relaxation.shape),
            )
        z = np.atleast_2d(c.detach().cpu().numpy())
        own_rows = self.constraints(n)
        per_call = constraints is not None and constraints.dynamic
        certificates: Sequence[Optional[Certificate]] = (
            [None] * z.shape[0] if per_call else self.certificates(z, s, n)
        )
        # A program with a CURVED constraint supplies its tangent per sample --
        # `grad g(s*)^T` moves with the solution, so it cannot live in the blocks
        # `constraints(n)` returns. Programs without one do not define the hook
        # and nothing changes for them.
        tangent_of = None if per_call else getattr(self.solver, "tangent_rows", None)
        # A program that carries its own SLACK VARIABLES knows them better than
        # `b - A x` recomputed from the returned point: an interior-point solve
        # stops at a point a hair outside its own face, where that difference
        # clamps to zero and pins the row, while the slack variable it was
        # tracking is a positive number. Programs without one do not define the
        # hook and the slack is recomputed exactly as before.
        slacks_of = None if per_call else getattr(self.solver, "measured_slacks", None)
        x_np = np.atleast_2d(s.detach().cpu().numpy())
        per_sample: List[Tuple[NDArray[np.float64], NDArray[np.float64]]] = [
            (
                (np.zeros((0, n)), np.zeros(0))
                if certificate is None
                else certificate_D(
                    certificate,
                    own_rows,
                    self.mu,
                    self.omega_eq,
                    self.omega_ub,
                    None if tangent_of is None else tangent_of(x_np[i]),
                    None if slacks_of is None else slacks_of(x_np[i]),
                    tikhonov=self.tikhonov,
                )
            )
            for i, certificate in enumerate(certificates)
        ]
        structural = None if per_call else self.solver.equality_structure
        incidence = structural if own_rows[0] is None else None
        d_eq = (
            np.zeros(0)
            if incidence is None
            else equality_D(self.omega_eq, incidence.n_rows)
        )
        kept = np.isfinite(d_eq)
        by_index = (
            incidence is not None
            and bool(kept.all())
            and minv.dim() == 2
            and all(rows.shape[0] == 0 for rows, _ in per_sample)
        )
        if by_index:
            per_sample = [(rows, spanning_D(d_eq)) for rows, _ in per_sample]
        else:
            incidence = None
            block = np.zeros((0, n)) if d_eq.size == 0 else self.dense_block(kept)
            per_sample = [
                (np.concatenate([block, rows]), np.concatenate([d_eq[kept], relaxed]))
                for rows, relaxed in per_sample
            ]
        # F and d are padded into one buffer, F's part first, and cross to the
        # device in one copy: they are one answer read off one certificate, and
        # two copies of a few kilobytes are two host stalls where one buffer is
        # one. The buffer is the only allocation -- both are views of it, so
        # the single crossing costs no memory over the two it replaces.
        widest = max(r.shape[0] for r, _ in per_sample)
        longest = max(v.shape[0] for _, v in per_sample)
        flat = np.empty(batch * (widest * n + longest))
        F = flat[: batch * widest * n].reshape(batch, widest, n)
        d = flat[batch * widest * n :].reshape(batch, longest)
        F[...], d[...] = 0.0, 1.0
        for i, (rows, relaxed) in enumerate(per_sample):
            F[i, : rows.shape[0]] = rows
            d[i, : relaxed.shape[0]] = relaxed
        packed = torch.as_tensor(flat, dtype=torch.float64).to(c.device)
        return (
            incidence,
            packed[: F.size].reshape(F.shape),
            packed[F.size :].reshape(d.shape),
        )

    def interior_rows(
        self, n: int, device: torch.device, diagonal_metric: bool
    ) -> Tuple[Optional[TransportIncidence], torch.Tensor, torch.Tensor]:
        """Eq.14's rows and relaxation for the torch family, memoized per
        device and per metric shape.

        A certificate is read for the inequality and bound duals alone, and
        this family has none to read.  Both interior engines put every one of
        them at exactly zero -- a regularised optimum sits off every bound
        whatever the cost, which is what
        :meth:`~....programs.interior.InteriorPointLP.interior_certificate`
        returns -- and the torch QP engine carries no ``A_ub`` row and no finite
        bound at all, refusing both at construction.  Eq.14 drops a row whose
        dual is zero, exactly, so what survives is the equality block under
        ``omega_eq``: the same rows at every cost and for every sample.  Lifting
        them once per device is what keeps this backward off the host entirely,
        and it is why the cost and the solution never cross for it.

        Parameters
        ----------
        n : int
            The ambient dimension.
        device : torch.device
            The cost's own device, which the rows come back on.
        diagonal_metric : bool
            Whether ``M^-1`` came back as a diagonal.  A structurally described
            block stays out of ``F`` only when it did; a dense metric has the
            block written out, the same rule the numpy family reads.
        """
        cached = self.interior_row_cache.get((device, diagonal_metric))
        if cached is None:
            written = self.constraints(n)[0]
            structure = None if written is not None else self.solver.equality_structure
            if written is not None:
                n_eq = int(written.shape[0])
            elif structure is not None:
                n_eq = int(structure.n_rows)
            else:
                n_eq = 0
            d_eq = equality_D(self.omega_eq, n_eq)
            kept = np.isfinite(d_eq)
            by_index = structure is not None and bool(kept.all()) and diagonal_metric
            rows: NDArray[np.float64] = np.zeros((0, n))
            if written is not None:
                rows = np.asarray(written, dtype=np.float64)[kept]
            elif structure is not None and not by_index:
                rows = self.dense_block(kept)
            cached = (
                structure if by_index else None,
                torch.as_tensor(rows, dtype=torch.float64).to(device),
                torch.as_tensor(
                    spanning_D(d_eq) if by_index else d_eq[kept], dtype=torch.float64
                ).to(device),
            )
            self.interior_row_cache[(device, diagonal_metric)] = cached
        return cached

    def dense_block(self, kept: NDArray[np.float64]) -> NDArray[np.float64]:
        """The structurally described equality rows, written out, ``omega_eq``
        having deleted the rows ``kept`` is False on."""
        assert self.solver.equality_structure is not None
        written: NDArray[np.float64] = self.solver.equality_structure.dense()[kept]
        return written

    def metric_and_prior(
        self, c: torch.Tensor, s: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """``M^-1`` and the prior ``P = sign M^-1 / partition``, per sample.

        Both come back as the ``(B, n)`` diagonal they usually are: Eq.14 reads
        the metric only inverted, and euclidean gives ones while a separable
        regulariser gives its own closed form.  A genuinely dense metric (a
        QP's ``Q``) or a program supplying a prior matrix of its own has an
        ``(n, n)`` operator for real, and both come back as the ``(B, n, n)``
        matrices they are; the shape is what the backward reads to tell the two
        apart.

        One shape comes back for the whole batch, so the choice is the batch's
        and not each sample's: a metric callable answering a diagonal at one
        sample and a dense matrix at another sends every sample down the dense
        form.  The two agree in exact arithmetic and differ in the last bit, and
        taking it per sample would mean one batch running two operators.

        Parameters
        ----------
        c : tensor
            The cost the forward solved at, ``(n,)`` or ``(B, n)``.
        s : tensor
            The solution it returned, the same shape.
        """
        n = c.shape[-1]
        scale = default_prior_scale(self.solver)
        diagonal = minv_rows(self.metric, self.metric_inverse_diagonal_fn, s, n)
        if diagonal is not None and scale is not None:
            return diagonal, scale * diagonal / self.partition
        # What is left reads the metric or the prior at the sample, in numpy: a
        # ``callable(s*, z)`` is ndarray-in by the metric port's contract, and a
        # program supplying a prior matrix of its own reads P at the sample the
        # same way. The cost and the solution cross here, once each for the
        # whole batch. On the torch family that is the only crossing in the
        # whole backward, since its rows are read without a certificate; on the
        # numpy family the certificate's own copy of the cost is the other.
        z = np.atleast_2d(c.detach().cpu().numpy())
        x = np.atleast_2d(s.detach().cpu().numpy())
        diagonals = [
            minv_diagonal(self.metric, self.metric_inverse_diagonal_fn, x[i], z[i], n)
            for i in range(z.shape[0])
        ]
        separable = [diag for diag in diagonals if diag is not None]
        if scale is not None and len(separable) == len(diagonals):
            rows = torch.as_tensor(np.stack(separable), dtype=torch.float64).to(
                c.device
            )
            return rows, scale * rows / self.partition
        # A Q_theta (OptNet) metric is a function of the learned parameter only,
        # so resolved_metric returns the SAME matrix for every sample and the
        # loop used to invert it B times. Evaluate each dense sample's matrix and,
        # when they are all equal, invert ONCE and reuse -- the reused inverse is
        # bit-for-bit the one the per-sample path would have produced.
        dense_mats = {
            i: resolved_metric(self.metric, x[i], z[i], n).cpu().numpy()
            for i, diag in enumerate(diagonals)
            if diag is None
        }
        keys = list(dense_mats)
        shared_inv = None
        if len(keys) > 1 and all(
            np.array_equal(dense_mats[k], dense_mats[keys[0]]) for k in keys[1:]
        ):
            shared_inv = _safe_inverse(dense_mats[keys[0]])
        memo: dict[int, NDArray[np.float64]] = {}

        def _dense_inv(i: int) -> NDArray[np.float64]:
            if shared_inv is not None:
                return shared_inv
            if i not in memo:
                memo[i] = _safe_inverse(dense_mats[i])
            return memo[i]

        inverses = np.stack(
            [
                np.diag(diag) if diag is not None else _dense_inv(i)
                for i, diag in enumerate(diagonals)
            ]
        )
        minv = torch.as_tensor(inverses, dtype=torch.float64).to(c.device)
        if scale is not None:
            return minv, scale * minv / self.partition
        priors = np.stack(
            [
                self.solver.prior_jacobian(x[i], z[i], inverses[i]) / self.partition
                for i in range(z.shape[0])
            ]
        )
        return minv, torch.as_tensor(priors, dtype=torch.float64).to(c.device)

    def singular_jacobian(
        self, c: torch.Tensor, s: torch.Tensor, F: Any, d: Any
    ) -> Optional[torch.Tensor]:
        """Eq.14's ``J`` for a metric that has no ambient inverse, else ``None``.

        Eq.14 as :func:`~.params.projector.effect_covector` evaluates it reads
        ``M^-1``, because the paper prints the operator after "applying the
        Woodbury identity". A pnorm cone has no ``M^-1``: its curvature is
        singular along the solution. Sec 3.4's own variational statement has no
        such assumption -- see :func:`~.params.projector.projector_K_primal` for
        the derivation and the measured equivalence -- and this returns the ``J``
        it gives, already carrying the goal sign and the partition so the caller
        only has to apply it.

        ``None`` for every metric that IS invertible, which is every shipped
        configuration but the cone: the existing path then runs untouched, bit for
        bit. The rank test is the whole switch, and it is per BATCH rather than
        per sample for the reason :meth:`metric_and_prior` gives -- one batch must
        not run two operators.
        """
        scale = default_prior_scale(self.solver)
        if scale is None:  # a program carrying its own dense prior: not this path
            return None
        n = c.shape[-1]
        # The metric port's contract is ndarray-in, so the cost and the solution
        # cross once -- the same crossing `metric_and_prior` makes, and the only
        # one here. Everything downstream stays on the device the solve ran on:
        # `resolved_metric` hands back a tensor, F and d arrive as tensors, and
        # `projector_K_primal` is family-generic, so no result is round-tripped.
        z = np.atleast_2d(c.detach().cpu().numpy())
        x = np.atleast_2d(s.detach().cpu().numpy())
        metrics = []
        for i in range(z.shape[0]):
            if (
                minv_diagonal(
                    self.metric, self.metric_inverse_diagonal_fn, x[i], z[i], n
                )
                is not None
            ):
                return None  # separable: the diagonal path owns it
            M = resolved_metric(self.metric, x[i], z[i], n)
            if int(torch.linalg.matrix_rank(M)) == n:
                return None  # invertible: leave the shipped path alone
            metrics.append(M)
        F_t = F if F.dim() == 3 else F.unsqueeze(0).expand(len(metrics), *F.shape)
        d_t = d if d.dim() == 2 else d.unsqueeze(0).expand(len(metrics), *d.shape)
        return (
            scale
            * torch.stack(
                [
                    projector_K_primal(F_t[i], d_t[i], metrics[i])
                    for i in range(len(metrics))
                ]
            )
            / self.partition
        )

    def rhs_covector(
        self, c: torch.Tensor, s: torch.Tensor, w: torch.Tensor
    ) -> torch.Tensor:
        """``w ds*/db M``, one row per sample: the ``b = M c`` sensitivity.

        A different operator from Eq.14, and the reason it is a branch of its
        own: the cost reaches the program only through the right-hand side, so
        the certificate at ``c`` says nothing and none is read.  The Jacobian
        is per sample (:meth:`rhs_jacobian`), so the covector is applied there.

        Parameters
        ----------
        c : tensor
            The cost the forward solved at, ``(n,)`` or ``(B, n)``.
        s : tensor
            The solution it returned, the same shape.
        w : tensor
            The upstream covector, ``(B, n)``.
        """
        z = np.atleast_2d(c.detach().cpu().numpy())
        x = np.atleast_2d(s.detach().cpu().numpy())
        return torch.stack(
            [
                w[i]
                @ self.rhs_jacobian(x[i], z[i]).to(device=w.device, dtype=torch.float64)
                for i in range(z.shape[0])
            ]
        )

    def rhs_jacobian(
        self, s_star: NDArray[np.float64], z: NDArray[np.float64]
    ) -> torch.Tensor:
        """Per-sample RHS-sensitivity Jacobian (see :func:`.duality.rhs_sensitivity`)."""
        assert self.rhs_map is not None
        return rhs_sensitivity(
            A_eq=self.solver.A_eq,
            A_ub=self.solver.A_ub,
            rhs_map=self.rhs_map,
            metric=self.metric,
            tol=self.tol,
            partition=self.partition,
            s_star=s_star,
            z=z,
        )


__all__ = ["EbRConfiguration"]
