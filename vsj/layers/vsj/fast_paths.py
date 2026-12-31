"""The torch-family forward: solved on the cost's own device.

:func:`torch_solve` runs the interior programs on the tensors they were built
from, with no numpy round trip, for the configurations
:func:`_check_torch_supported` admits.  It operates on an
:class:`~.configuration.VSJConfiguration` (passed as ``configuration``) and
reads its resolved axes.

There is no backward beside it.  Eq.14 applied to the covector is the backward
itself (:mod:`.autograd`), and it reads the same rows and the same metric on
the same device for both families (see
:meth:`~.configuration.VSJConfiguration.interior_rows`), so a second operator
here would be a second derivation of one equation.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, List, cast

import torch

from ...programs.base import SolverKeywords
from ...programs.interior import (
    QP,
    LogBarrierLP,
    LogEntropyLP,
)

if TYPE_CHECKING:
    from .configuration import VSJConfiguration


def _check_torch_supported(configuration: "VSJConfiguration") -> None:
    """Raise ``NotImplementedError`` unless the torch path covers this config.

    Covered: no rhs_map / smoothing ``R``, and a scalar ``omega_eq`` in
    ``{0, 1}`` (STE / full projection). At full projection the program must be
    one whose Hessian the backward reads off the program itself (entropic
    ``mu diag(1/s)``, barrier ``mu diag(1/s^2)``, or the QP's own ``Q``), which
    is also what lets the backward read its rows without a certificate
    (:meth:`~.configuration.VSJConfiguration.interior_rows`); everything else
    is the numpy family's job.
    """
    blockers = []
    if configuration.rhs_map is not None:
        blockers.append("rhs_map")
    if configuration.R is not None:
        blockers.append("smoothing kernels")
    if blockers:
        raise NotImplementedError(
            "the torch path covers the plain metric-track corner; not supported "
            + "here: "
            + ", ".join(blockers)
        )
    if configuration.omega_eq is None:
        raise NotImplementedError(
            "the torch path lifts its rows without a certificate, so no "
            + "equality dual reaches omega_eq=None."
        )
    if not isinstance(configuration.omega_eq, (int, float)):
        raise NotImplementedError(
            "per-row omega_eq is not supported on the torch path."
        )
    w_eq = float(configuration.omega_eq)
    if w_eq not in (0.0, 1.0):
        raise NotImplementedError(
            "the torch path implements omega_eq in {0, 1} (STE / full "
            + f"projection); got {w_eq}. Use the numpy family for partial omega."
        )
    if w_eq == 1.0 and not isinstance(
        configuration.solver,
        (LogEntropyLP, LogBarrierLP, QP),
    ):
        raise NotImplementedError(
            "no torch interior engine for program type "
            + f"{type(configuration.solver).__name__}; use the numpy family."
        )


def torch_solve(
    configuration: "VSJConfiguration",
    c: torch.Tensor,
    solver_kwargs: SolverKeywords,
) -> torch.Tensor:
    """Torch-family fast path: solve the metric-track interior corner on the
    cost's own device. Covered configs are those :func:`_check_torch_supported`
    admits (``omega_eq`` in ``{0, 1}``); everything else is the numpy family.
    """
    if not isinstance(c, torch.Tensor):
        raise ValueError(
            "mixed array families: the program is torch-family but the cost is "
            + "not a torch tensor; keep construction and calls within one family "
            + "(no silent casting)."
        )
    if solver_kwargs:
        raise NotImplementedError("solver_kwargs are not supported on the torch path.")
    _check_torch_supported(configuration)
    solver = configuration.solver
    single = c.dim() == 1
    cs = c.unsqueeze(0) if single else c
    solutions: List[torch.Tensor] = []
    for i in range(cs.shape[0]):
        with torch.no_grad():
            solutions.append(cast(torch.Tensor, cast(Any, solver)(cs[i].detach())))
    return solutions[0] if single else torch.stack(solutions)
