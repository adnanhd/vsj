"""The two torch autograd Functions of EbR: they solve, then differentiate.

Each forward hands its cost to :meth:`~.configuration.EbRConfiguration.solve`
and saves the cost and the solution; each backward reads the certificate at
that cost and returns ``w J`` for the upstream covector ``w``, never ``J``.
:class:`EffectByResidualFnv1` is VSJ Eq.14 and nothing else, the operator of
the paper.  :class:`EffectByResidualFn` is what the repo ships: the same
equation, plus the right-hand-side sensitivity of ``b = M c``, the two
constraint gradients of a call that parametrized its own constraints, and the
smoothing kernel ``R``.

Both read Eq.14 through the same three calls and nothing else -- the metric
and the prior, the active rows and their relaxation diagonal, then the operator
applied to the covector -- so a difference between them can only be a
difference in what they are for.  Eq.14 itself is written out in applied form
in :mod:`~.params.projector`: the projector as
``Pi^T w = w - F^T S^-1 F M^-1 w`` and the prior as the length-n diagonal it
is.  That costs ``O(k n + k^2)`` in the kept-row count ``k``
:func:`~.params.projector.certificate_D` returns, which is linear in ``n`` when
the active set is small -- an interior transport plan keeps its ``m + n``
marginal rows and no bound row at all -- and quadratic when the active set is
itself ``Theta(n)``, which a box-constrained program at a vertex genuinely is.

A genuinely dense metric (a QP's Q) or a program with a prior matrix of its own
has an ``(n, n)`` ``J`` for real, and :func:`~.params.projector.effect_covector`
builds it there.  The dense ``J`` the layer protocol hands out is a separate
accessor (:meth:`~.layer.EffectByResidual.jacobian` through
:func:`~.backward.omega_jacobian`) and does not come through here.
"""

import os
from typing import TYPE_CHECKING, Any, Optional, Tuple

import torch

from ...programs.base import SolverKeywords
from .configuration import EbRConfiguration
from .duality.parametrized import basis_gradient, rhs_gradient
from .params.projector import effect_covector

#: What :class:`EffectByResidualFnv1` refuses.  ``rhs_map`` and ``R`` are fields
#: of the configuration rather than arguments of the call, so unlike the
#: per-call constraints nothing about the two-input forward keeps them away.
ONLY_EQUATION_14 = (
    "EffectByResidualFnv1 is VSJ Eq.14 alone, and this configuration carries "
    + "rhs_map or R: rhs_map makes the operator ds*/db M instead of Eq.14, and R "
    + "adds a term Eq.14 has not got. EffectByResidualFn is the one that has them."
)


class EffectByResidualFnv1(torch.autograd.Function):
    """VSJ Eq.14 and nothing else: ``s*(c)`` forward, ``w J`` backward.

    The operator of the paper.  It takes the cost and the configuration, and
    returns a gradient for the cost alone: no derivative with respect to
    ``b_eq``, ``b_ub``, ``A_eq`` or ``A_ub``, no right-hand-side sensitivity
    ``ds*/db M``, no smoothing kernel, no per-call constraints.  Those are the
    repo's extensions and live in :class:`EffectByResidualFn`, which reads
    Eq.14 through these same three calls.

    Two of the extensions are properties of the configuration rather than of
    the call, so the forward refuses a configuration carrying either: an
    ``rhs_map`` makes the operator ``ds*/db M`` and not Eq.14 at all, and an
    ``R`` adds a term Eq.14 does not have.  Both are silent otherwise -- the
    shapes agree and a gradient comes back -- and a wrong gradient that returns
    is worse than one that refuses.
    """

    if TYPE_CHECKING:
        # torch ships ``Function.apply`` untyped; this checker-only signature
        # (the block never runs) lets typed callers invoke it.
        @staticmethod
        def apply(c: torch.Tensor, configuration: EbRConfiguration) -> torch.Tensor: ...

    @staticmethod
    def forward(
        ctx: Any, c: torch.Tensor, configuration: EbRConfiguration
    ) -> torch.Tensor:
        if configuration.rhs_map is not None or configuration.R is not None:
            raise ValueError(ONLY_EQUATION_14)
        s, _ = configuration.solve(c, None, None, None, None, {})
        ctx.save_for_backward(c, s)
        ctx.configuration = configuration
        return s

    @staticmethod
    def backward(ctx: Any, *grad_outputs: torch.Tensor) -> Tuple[Any, ...]:
        (w,) = grad_outputs
        c, s = ctx.saved_tensors
        configuration = ctx.configuration
        # w is the upstream covector, one row per sample.  It stays a torch
        # tensor with its graph attached -- J does not depend on w -- so a
        # create_graph caller differentiates w J a second time straight through
        # the arithmetic below, whose other factors are constants of that graph.
        # It stays on the cost's own device too: every factor below is built
        # there, so the trailing move back is a no-op and nothing crosses.
        w = w.to(dtype=torch.float64).reshape(-1, s.shape[-1])

        # M^-1 and the prior P = sign M^-1 / partition, from the metric; then
        # Eq.14's rows and its relaxation diagonal, from the certificate; then
        # J = Pi_{M,Omega} P applied to the covector, which is all of Eq.14.
        # The VJP track (Sec 4.2) has no prior and the last call is Pi w.
        minv, prior = configuration.metric_and_prior(c, s)
        incidence, F, d = configuration.active_rows(c, s, minv)
        # A metric with no ambient inverse -- the pnorm cone's, singular along
        # the solution -- cannot be read through the Woodbury form above. Sec 3.4
        # before that step can; `singular_jacobian` returns None for every metric
        # that IS invertible, so the line below changes nothing anywhere else.
        singular = configuration.singular_jacobian(c, s, F, d)
        if singular is not None:
            grad_c = torch.einsum("bi,bij->bj", w.reshape(-1, c.shape[-1]), singular)
        else:
            dev = None if incidence is not None else _algebra_device(c)
            F, d, minv, prior, w = _lift(dev, F, d, minv, prior, w)
            grad_c = effect_covector(
                incidence, F, d, minv, prior, w, configuration.track
            )
        return (grad_c.reshape(c.shape)).to(c.device, c.dtype), None


def _algebra_device(c: torch.Tensor) -> Optional[torch.device]:
    """Where Eq.14's algebra runs. The certificate's duals come from CPU
    solvers, so the rows are BORN on the CPU; by default the algebra stays
    there, bit-for-bit the behaviour every budget was measured on. Setting
    ``EBR_BACKWARD_DEVICE=cost`` lifts the rows to the cost's own device
    before the Schur chain -- on a GPU that turns the k x k factorizations
    from CPU seconds into device milliseconds while the network's GPU would
    otherwise idle -- at the price of that device's BLAS rounding (the
    measured-budget class, like every cross-stack difference in this
    library). Opt-in, never a silent default."""
    if os.environ.get("EBR_BACKWARD_DEVICE", "") != "cost":
        return None
    return c.device if c.is_cuda else None


def _lift(
    device: Optional[torch.device], *tensors: torch.Tensor
) -> Tuple[torch.Tensor, ...]:
    if device is None:
        return tensors
    return tuple(t.to(device) for t in tensors)


class EffectByResidualFn(torch.autograd.Function):
    """s*(c) forward, ``grad_output @ J`` backward, from one configuration."""

    if TYPE_CHECKING:
        # torch ships ``Function.apply`` untyped; this checker-only signature
        # (the block never runs) lets typed callers invoke it.
        @staticmethod
        def apply(
            c: torch.Tensor,
            b_eq: Optional[torch.Tensor],
            b_ub: Optional[torch.Tensor],
            A_eq: Optional[torch.Tensor],
            A_ub: Optional[torch.Tensor],
            configuration: EbRConfiguration,
            solver_kwargs: SolverKeywords,
        ) -> torch.Tensor: ...

    @staticmethod
    def forward(
        ctx: Any,
        c: torch.Tensor,
        b_eq: Optional[torch.Tensor],
        b_ub: Optional[torch.Tensor],
        A_eq: Optional[torch.Tensor],
        A_ub: Optional[torch.Tensor],
        configuration: EbRConfiguration,
        solver_kwargs: SolverKeywords,
    ) -> torch.Tensor:
        s, constraints = configuration.solve(c, b_eq, b_ub, A_eq, A_ub, solver_kwargs)
        ctx.save_for_backward(c, s)
        ctx.configuration = configuration
        ctx.constraints = constraints
        return s

    @staticmethod
    def backward(ctx: Any, *grad_outputs: torch.Tensor) -> Tuple[Any, ...]:
        (grad_s,) = grad_outputs
        c, s = ctx.saved_tensors
        configuration, constraints = ctx.configuration, ctx.constraints
        # w is the upstream covector, one row per sample: it is indexed by the
        # solution, which a b = M c program need not have as wide as the cost.
        # It stays a torch tensor with its graph attached -- J does not depend
        # on w -- so a create_graph caller differentiates w J a second time
        # straight through the arithmetic below, whose other factors are
        # constants of that graph.  It stays on the cost's own device too:
        # every factor below is built there, so the trailing move back is a
        # no-op and nothing crosses.
        w = grad_s.to(dtype=torch.float64).reshape(-1, s.shape[-1])

        if configuration.rhs_map is not None:
            # b = M c: the cost reaches the program only through the right-hand
            # side, so the operator is ds*/db M and no certificate is read at c.
            grad_c = configuration.rhs_covector(c, s, w)
        else:
            # M^-1 and the prior P = sign M^-1 / partition, from the metric;
            # then Eq.14's rows and its relaxation diagonal, from the
            # certificate; then J = Pi_{M,Omega} P applied to the covector.
            # The VJP track (Sec 4.2) has no prior and the last call is Pi w.
            minv, prior = configuration.metric_and_prior(c, s)
            incidence, F, d = configuration.active_rows(c, s, minv, constraints)
            # See the v1 branch: None for every invertible metric.
            singular = configuration.singular_jacobian(c, s, F, d)
            if singular is not None:
                grad_c = torch.einsum(
                    "bi,bij->bj", w.reshape(-1, c.shape[-1]), singular
                )
            else:
                dev = None if incidence is not None else _algebra_device(c)
                F, d, minv, prior, w = _lift(dev, F, d, minv, prior, w)
                grad_c = effect_covector(
                    incidence, F, d, minv, prior, w, configuration.track
                )
        grad_c = grad_c.reshape(c.shape).to(c.device, c.dtype)
        if configuration.R is not None:
            # The smoothing kernel acts on the row space the projection
            # annihilates, so it is added to w J and not folded into it.
            grad_c = grad_c + c @ configuration.R.to(c.device, c.dtype)

        # One slot per forward input; the configuration and the solver keywords
        # are not differentiable.  Each pair of constraint gradients is two
        # slices of one quantity, so the guard is here and the work runs once.
        grad_b_eq: Optional[torch.Tensor] = None
        grad_b_ub: Optional[torch.Tensor] = None
        grad_A_eq: Optional[torch.Tensor] = None
        grad_A_ub: Optional[torch.Tensor] = None
        _, wants_b_eq, wants_b_ub, wants_A_eq, wants_A_ub, _, _ = ctx.needs_input_grad
        m_eq = 0 if constraints is None else constraints.m_eq
        if constraints is not None and (wants_b_eq or wants_b_ub):
            grad_b = rhs_gradient(configuration, constraints, s, grad_s)
            grad_b_eq = grad_b[..., :m_eq] if wants_b_eq else None
            grad_b_ub = grad_b[..., m_eq:] if wants_b_ub else None
        if constraints is not None and (wants_A_eq or wants_A_ub):
            grad_A = basis_gradient(configuration, constraints, s, grad_s)
            grad_A_eq = grad_A[..., :m_eq, :] if wants_A_eq else None
            grad_A_ub = grad_A[..., m_eq:, :] if wants_A_ub else None
        return grad_c, grad_b_eq, grad_b_ub, grad_A_eq, grad_A_ub, None, None
