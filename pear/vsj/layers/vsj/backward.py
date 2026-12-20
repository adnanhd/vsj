"""The omega backward: the certificate's rows, and the dense Jacobian on them.

Free functions taking an :class:`~.configuration.VSJConfiguration`
(``configuration``), kept out of the layer body so it stays the estimator and
not the algebra:
  * :func:`certificate_rows` -- the Eq.14 rows ``F`` and their relaxation ``d``
    at a cost, the one resolution both the accessors and the backward read;
  * :func:`omega_jacobian` -- the dense per-sample Jacobian K, and
    :func:`dense_vjp`, the ``g @ J`` that multiplies it.

Eq.14 applied to the covector, rather than formed, is :mod:`.autograd`, which
applies it on the cost's own device for both families.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional, Tuple

import numpy as np
import torch

from ..._typing import NDArray
from .params.metric import minv_diagonal, resolved_metric
from .params.omega import Certificate, Constraints, solve_certificate
from .params.projector import certificate_D, equality_D, projector_Pi

if TYPE_CHECKING:
    from .configuration import VSJConfiguration


def dense_vjp(g: torch.Tensor, J: torch.Tensor) -> torch.Tensor:
    """``g @ J`` per sample, for a materialised Jacobian.

    Parameters
    ----------
    g : tensor
        The upstream covector, ``(n,)`` for one sample or ``(B, n)`` batched.
    J : tensor
        That sample's Jacobian ``(n, k)``, or the batch of them ``(B, n, k)``.
    """
    if J.dim() == 2:
        return g @ J
    return torch.bmm(g.unsqueeze(1), J).squeeze(1)


def certificate_rows(
    configuration: "VSJConfiguration",
    z: Optional[NDArray],
    n: int,
    s_star: Optional[NDArray] = None,
    certificate: Optional[Certificate] = None,
    constraints: Optional[Constraints] = None,
) -> Tuple[NDArray, NDArray, Optional[NDArray]]:
    """The Eq.14 active rows ``F`` and their relaxation ``d`` at cost ``z``,
    with the ``s*`` read on the way.

    The one place the certificate at ``z`` is resolved and handed to
    :func:`certificate_D`: the program's own ``self_certificate`` when it
    declares one, else an LP relaxation solved at ``z``, and no row at all for
    a program carrying no constraint. :func:`omega_jacobian` reads its ``F``
    and ``d`` from here, and so do the layer's ``active_rows`` / ``relaxation``
    / ``stiffness`` / ``weights`` accessors, so what those report is what the
    operator ran on.

    A program that describes its equality block structurally instead of
    writing it out carries no ``A_eq`` for :func:`certificate_D` to read, so
    those rows are written out here: everything reading this function is dense
    by contract. The backward keeps the identical rows matrix-free
    (:mod:`.autograd`).
    """
    solver = configuration.solver
    own_constraints = (
        constraints if constraints is not None else configuration.constraints(n)
    )
    certify = solver.self_certificate
    if certificate is None and certify is not None:
        if constraints is not None:
            raise ValueError(
                "per-call constraints describe a different program than "
                + "the one certifying itself, whose certificate reads its own "
                + "constraints; build the program with these constraints instead."
            )
        # The program certifies its own solution. The forward optimum is
        # re-solved only when s* was not passed in, and in the program's own
        # array family: a torch-family program refuses a numpy cost outright
        # (no silent casting), so it is handed a tensor, exactly as
        # :meth:`~.configuration.VSJConfiguration.solve` hands the forward one.
        # Eq.14 reads the point it returns either way.
        if s_star is None:
            if z is None:
                raise ValueError("self-certification needs s* or the cost vector z.")
            if configuration.is_torch_family:
                solved, _ = configuration.solve(
                    torch.as_tensor(np.asarray(z), dtype=torch.float64),
                    None,
                    None,
                    None,
                    None,
                    {},
                )
                s_star = solved.detach().cpu().numpy()
            else:
                s_star = np.asarray(solver(np.asarray(z)))
        certificate = certify(z, s_star)
    if certificate is None:
        has_rows = (
            own_constraints[0] is not None
            or own_constraints[2] is not None
            or bool(np.isfinite(own_constraints[4]).any())
            or bool(np.isfinite(own_constraints[5]).any())
        )
        if has_rows:
            if z is None:
                raise ValueError(
                    "the omega backward is z-dependent (certificate at z); "
                    + "pass the cost vector."
                )
            if constraints is None:
                certificate = configuration.certificate_solver(n)(z)
            else:
                certificate = solve_certificate(z, own_constraints, solver.goal)
    F: NDArray
    d: NDArray
    if certificate is None:
        F = np.zeros((0, n))
        d = np.zeros(0)
    else:
        F, d = certificate_D(
            certificate,
            own_constraints,
            configuration.mu,
            configuration.omega_eq,
            configuration.omega_ub,
        )
        if s_star is None:
            s_star = certificate[0]
    # The structural equality rows, written out, on top of the rows
    # certificate_D read off the constraints. A program describes them one way
    # or the other, never both: a dense A_eq is already in F above, and
    # per-call constraints describe a different program than the one the capability
    # belongs to.
    incidence = (
        solver.equality_structure
        if constraints is None and own_constraints[0] is None
        else None
    )
    if incidence is not None:
        d_eq = equality_D(configuration.omega_eq, incidence.n_rows)
        kept = np.isfinite(d_eq)
        F = np.concatenate([incidence.dense()[kept], F])
        d = np.concatenate([d_eq[kept], d])
    return F, d, s_star


def omega_jacobian(
    configuration: "VSJConfiguration",
    z: Optional[NDArray],
    n: int,
    s_star: Optional[NDArray] = None,
    certificate: Optional[Certificate] = None,
    constraints: Optional[Constraints] = None,
) -> torch.Tensor:
    """The dense VSJ Jacobian ``J = Pi P`` at cost ``z`` (Eq.14).

    Takes the active rows and their diagonal ``d`` from
    :func:`certificate_rows` and returns ``Pi P``, with ``Pi`` the Eq.14
    projector and ``P`` the program's own prior
    (:meth:`~...programs.base.Program.prior_jacobian`) over the resolved
    ``M^{-1}``. A program with no constraint row gives the empty-row STE
    configuration ``J = P``.

    A VJP-track configuration (paper Sec 4.2) is assigned no prior and corrects
    its update from the left, ``g* = Pi g``. What a covector multiplies is then
    ``Pi^T``, and that is what comes back here: the accessor and the backward
    are one operator, so ``w @ J`` has to be the ``Pi w`` the backward returns.
    ``Pi`` is symmetric at ``M = I``, which every shipped VJP key is, so the
    transpose is visible only at another metric.
    """
    solver = configuration.solver
    F, d, s_star = certificate_rows(
        configuration, z, n, s_star, certificate, constraints
    )
    metric = configuration.metric
    # Eq.14 takes M only inverted, so the inverse is what is built: euclidean
    # gives ones, a program declaring metric_inverse_diagonal gives its own
    # closed form, and only a genuinely dense metric (a QP's Q) is inverted here.
    minv_diag = minv_diagonal(
        metric, configuration.metric_inverse_diagonal_fn, s_star, z, n
    )
    if minv_diag is None:
        Minv = np.linalg.inv(resolved_metric(metric, s_star, z, n).cpu().numpy())
    else:
        Minv = np.diag(minv_diag)
    Pi = projector_Pi(F, d, Minv)
    if configuration.track == "vjp":
        J = Pi.T / configuration.partition
    else:
        J = Pi @ solver.prior_jacobian(s_star, z, Minv) / configuration.partition
    return torch.as_tensor(J, dtype=torch.float64)
