"""Per-call ``b_eq / b_ub / A_eq / A_ub`` constraints: the solve they parametrize
and the gradients they carry.

``layer(c, b_eq=..., A_eq=...)`` hands the constraints to
:class:`~..autograd.EffectByResidualFn` as INPUTS, so autograd routes a
gradient back to each of them; this module holds what that one Function needs
for them.  :func:`parametrized_solve` resolves the per-call constraints against the
program's own and solves there.  The two constraint gradients the backward returns
beside ``grad_c`` are of different kinds: :func:`rhs_gradient` is the dense kind --
the per-sample RHS sensitivity ``ds*/db``
(:func:`~.sensitivity.rhs_sensitivity`) multiplied as ``grad_b = g @ J_b``;
:func:`basis_gradient` is not a Jacobian at all and delegates to
:func:`~.basis.basis_vjp`, which builds ``dL/dA = -lambda x_B^T`` from the
per-sample basis and reduces over the batch.

Scope: not combinable with rhs_map; per-call A matrices require the euclidean
metric and standard-form bounds (``x >= 0``).
"""

from dataclasses import dataclass
from typing import (
    TYPE_CHECKING,
    List,
    Optional,
    Tuple,
    Union,
)

import numpy as np
import torch
from numpy.typing import NDArray

from ....programs.base import SolverKeywords, at_sample
from ..backward import dense_vjp
from ..params.metric import NamedMetric
from ..params.omega import Constraints, normalize_constraints
from .basis import basis_vjp, check_optimality
from .sensitivity import rhs_sensitivity

if TYPE_CHECKING:
    from ..configuration import EbRConfiguration

TensorOrArray = Union[torch.Tensor, NDArray[np.float64]]


@dataclass(frozen=True)
class ParametrizedConstraints:
    """The constraints one call actually solved against.

    Parameters
    ----------
    A_eq : ndarray, optional
        The equality matrix of the call: the per-call one if given, else the program's.
    A_ub : ndarray, optional
        The inequality matrix of the call, under the same rule.
    b_eq_rows : list
        One equality right-hand side per sample.
    b_ub_rows : list
        One inequality right-hand side per sample.
    bounds : ndarray, optional
        The program's own ``(n, 2)`` lo/hi array.
    dynamic : bool
        Whether an A matrix came per call, so the backward rebuilds J against it.
    """

    A_eq: Optional[NDArray[np.float64]]
    A_ub: Optional[NDArray[np.float64]]
    b_eq_rows: List[Optional[NDArray[np.float64]]]
    b_ub_rows: List[Optional[NDArray[np.float64]]]
    bounds: Optional[NDArray[np.float64]]
    dynamic: bool

    @property
    def m_eq(self) -> int:
        """The equality row count."""
        return 0 if self.A_eq is None else int(self.A_eq.shape[0])

    @property
    def m_ub(self) -> int:
        """The inequality row count."""
        return 0 if self.A_ub is None else int(self.A_ub.shape[0])

    def per_sample(self, i: int, n: int) -> Constraints:
        """Sample ``i``'s constraints, scipy-shaped as the omega backward reads them."""
        return normalize_constraints(
            self.A_eq, self.b_eq_rows[i], self.A_ub, self.b_ub_rows[i], self.bounds, n
        )


def _np2d(v: Optional[TensorOrArray], batch: int) -> Optional[NDArray[np.float64]]:
    """One right-hand side as a ``(batch, m)`` float array, broadcast from one row."""
    if v is None:
        return None
    arr = v.detach().cpu().numpy() if isinstance(v, torch.Tensor) else np.asarray(v)
    arr = np.atleast_2d(np.asarray(arr, dtype=float))
    if arr.shape[0] == 1 and batch > 1:
        arr = np.repeat(arr, batch, axis=0)
    return arr


def _static(constraint: Optional[NDArray[np.float64]]) -> Optional[NDArray[np.float64]]:
    """The program's own constraint as a float array, or None when it carries none."""
    return None if constraint is None else np.asarray(constraint, dtype=float)


def call_constraints(
    configuration: "EbRConfiguration",
    batch: int,
    b_eq: Optional[TensorOrArray],
    b_ub: Optional[TensorOrArray],
    A_eq: Optional[torch.Tensor],
    A_ub: Optional[torch.Tensor],
) -> ParametrizedConstraints:
    """The per-call constraints resolved against the program's own.

    Parameters
    ----------
    configuration : EbRConfiguration
        The resolved axes, whose solver supplies every constraint the call omits.
    batch : int
        The number of cost samples, which the RHS rows are broadcast to.
    b_eq : tensor or ndarray, optional
        The per-call equality right-hand side.
    b_ub : tensor or ndarray, optional
        The per-call inequality right-hand side.
    A_eq : tensor, optional
        The per-call equality matrix.
    A_ub : tensor, optional
        The per-call inequality matrix.
    """
    solver = configuration.solver
    A_eq_np = (
        A_eq.detach().cpu().numpy().astype(float)
        if A_eq is not None
        else _static(solver.A_eq)
    )
    A_ub_np = (
        A_ub.detach().cpu().numpy().astype(float)
        if A_ub is not None
        else _static(solver.A_ub)
    )
    beq_np = _np2d(b_eq, batch)
    bub_np = _np2d(b_ub, batch)
    # Per-sample RHS: the batched b rows if given, else the static one repeated.
    return ParametrizedConstraints(
        A_eq=A_eq_np,
        A_ub=A_ub_np,
        b_eq_rows=(
            list(beq_np) if beq_np is not None else [_static(solver.b_eq)] * batch
        ),
        b_ub_rows=(
            list(bub_np) if bub_np is not None else [_static(solver.b_ub)] * batch
        ),
        bounds=_static(configuration.solver.bounds),
        dynamic=A_eq is not None or A_ub is not None,
    )


def require_standard_form(configuration: "EbRConfiguration", n: int) -> None:
    """Raise unless every variable is bounded ``(0, None)``.

    The basis is read off the support of ``(x, slack)``, which identifies the
    basis only when the lower bound is zero and the upper bound infinite.

    Parameters
    ----------
    configuration : EbRConfiguration
        The resolved axes, whose solver carries the bounds.
    n : int
        The ambient dimension the bounds are normalized to.
    """
    # normalize_constraints accepts every scipy-shaped bounds form, including the
    # None a bounds-free program carries.
    *_, lo, hi = normalize_constraints(
        None, None, None, None, configuration.solver.bounds, n
    )
    if not (np.all(lo == 0.0) and np.all(np.isinf(hi))):
        raise NotImplementedError(
            "per-call A matrices / validate require standard-form bounds "
            + "(0, None): the basis is read off the support."
        )


def parametrized_solve(
    configuration: "EbRConfiguration",
    c: torch.Tensor,
    b_eq: Optional[TensorOrArray],
    b_ub: Optional[TensorOrArray],
    A_eq: Optional[torch.Tensor],
    A_ub: Optional[torch.Tensor],
    solver_kwargs: SolverKeywords,
) -> Tuple[torch.Tensor, ParametrizedConstraints]:
    """Solve at the per-call constraints, returning the solution and those constraints.

    Parameters
    ----------
    configuration : EbRConfiguration
        The resolved axes, whose solver supplies every constraint the call omits.
    c : tensor
        The cost vector, or the batch of them.
    b_eq : tensor or ndarray, optional
        The per-call equality right-hand side.
    b_ub : tensor or ndarray, optional
        The per-call inequality right-hand side.
    A_eq : tensor, optional
        The per-call equality matrix.
    A_ub : tensor, optional
        The per-call inequality matrix.
    solver_kwargs : dict
        Extra per-call solver keywords, each taken at the sample being solved.
    """
    solver = configuration.solver
    if configuration.is_torch_family:
        raise NotImplementedError(
            "per-call b/A constraints are not supported for a torch-family program; "
            + "construct the program with numpy matrices."
        )
    if configuration.rhs_map is not None:
        raise ValueError(
            "rhs_map mode already parametrizes the RHS by the cost; "
            + "per-call b_eq/b_ub do not compose with it."
        )
    batched = c.dim() > 1
    c_np = np.atleast_2d(c.detach().cpu().numpy())
    constraints = call_constraints(configuration, c_np.shape[0], b_eq, b_ub, A_eq, A_ub)
    need_A = (A_eq is not None and A_eq.requires_grad) or (
        A_ub is not None and A_ub.requires_grad
    )
    if constraints.dynamic or need_A:
        if not (
            isinstance(configuration.metric, NamedMetric)
            and configuration.metric.name == "euclidean"
        ):
            raise NotImplementedError(
                "per-call A matrices require the euclidean metric (caches and "
                + "metric callables are bound to the constructor)."
            )
        require_standard_form(configuration, c_np.shape[1])

    # The constraints the backward differentiates are the constraints the solve runs on:
    # sample i is solved at its own row out of `constraints`, so no right-hand side
    # is carried a second time under a keyword and no constraint matrix has to
    # be shaped to survive the batch-length indexing the keywords go through.
    batch = c_np.shape[0]
    solutions = []
    for i in range(batch):
        named: SolverKeywords = (
            {name: at_sample(v, i, batch) for name, v in solver_kwargs.items()}
            if batched
            else dict(solver_kwargs)
        )
        if b_eq is not None:
            named["b_eq"] = constraints.b_eq_rows[i]
        if b_ub is not None:
            named["b_ub"] = constraints.b_ub_rows[i]
        if A_eq is not None:
            named["A_eq"] = constraints.A_eq
        if A_ub is not None:
            named["A_ub"] = constraints.A_ub
        solutions.append(solver(c_np[i], **named))
    s_np = np.stack(solutions) if batched else solutions[0]
    return torch.from_numpy(s_np).to(c.device, c.dtype), constraints


def rhs_gradient(
    configuration: "EbRConfiguration",
    constraints: ParametrizedConstraints,
    s: torch.Tensor,
    g: torch.Tensor,
) -> torch.Tensor:
    """``g @ ds*/db`` over both right-hand sides at once, ``b_eq`` rows first.

    The dense plan kind: the per-sample RHS sensitivity
    (:func:`~.sensitivity.rhs_sensitivity`) materialised and multiplied.  The
    two right-hand sides are two slices of this one covector, so the caller
    slices at ``m_eq`` rather than asking for either half separately.

    Parameters
    ----------
    configuration : EbRConfiguration
        The resolved axes the self-dual lift reads its metric, tol, mu and partition from.
    constraints : ParametrizedConstraints
        The constraints the call solved against.
    s : tensor
        The solution the forward returned.
    g : tensor
        The upstream covector.
    """
    m_eq, m_ub = constraints.m_eq, constraints.m_ub
    single = s.dim() == 1
    s_2d = np.atleast_2d(s.detach().cpu().numpy()).astype(float)
    M_eq = None if m_eq == 0 else np.hstack([np.eye(m_eq), np.zeros((m_eq, m_ub))])
    M_ub = None if m_ub == 0 else np.hstack([np.zeros((m_ub, m_eq)), np.eye(m_ub)])
    empty = np.zeros(0)
    per_sample = [
        rhs_sensitivity(
            A_eq=constraints.A_eq,
            A_ub=constraints.A_ub,
            rhs_map=(M_eq, M_ub),
            metric=configuration.metric,
            tol=configuration.tol,
            partition=configuration.partition,
            s_star=s_2d[i],
            z=np.concatenate(
                [
                    (
                        empty
                        if constraints.b_eq_rows[i] is None
                        else constraints.b_eq_rows[i]
                    ),
                    (
                        empty
                        if constraints.b_ub_rows[i] is None
                        else constraints.b_ub_rows[i]
                    ),
                ]
            ),
            bounds=constraints.bounds,
            mu=configuration.mu,
        )
        for i in range(s_2d.shape[0])
    ]
    J_b = (per_sample[0] if single else torch.stack(per_sample)).to(g.device, g.dtype)
    return dense_vjp(g, J_b)


def basis_gradient(
    configuration: "EbRConfiguration",
    constraints: ParametrizedConstraints,
    s: torch.Tensor,
    g: torch.Tensor,
) -> torch.Tensor:
    """``dL/dA = -lambda x_B^T`` for both constraint matrices, ``A_eq`` rows first.

    Not a Jacobian at all: it is read off the vertex basis
    (:func:`~.basis.basis_vjp`) and summed over the batch, because ``A`` is one
    matrix every sample was solved against.  The augmented slack columns the
    basis carries are dropped here, so the ``n`` columns the caller slices are
    the program's own variables.

    Parameters
    ----------
    configuration : EbRConfiguration
        The resolved axes, read for the support tolerance.
    constraints : ParametrizedConstraints
        The constraints the call solved against.
    s : tensor
        The solution the forward returned.
    g : tensor
        The upstream covector.
    """
    n = int(s.shape[-1])
    GA = basis_vjp(
        constraints.A_eq,
        constraints.A_ub,
        np.atleast_2d(s.detach().cpu().numpy()).astype(float),
        constraints.b_ub_rows,
        np.atleast_2d(g.detach().cpu().numpy()).astype(float),
        configuration.tol,
    )
    return torch.as_tensor(GA[:, :n], dtype=g.dtype).to(g.device)


def check_batch(
    configuration: "EbRConfiguration",
    constraints: ParametrizedConstraints,
    c: torch.Tensor,
    s: torch.Tensor,
) -> None:
    """Run the KKT and duality checks at every sample's solved point.

    Parameters
    ----------
    configuration : EbRConfiguration
        The resolved axes, read for the program's goal and the tolerance.
    constraints : ParametrizedConstraints
        The constraints the call solved against.
    c : tensor
        The cost vector, or the batch of them.
    s : tensor
        The solution the forward returned.
    """
    c_2d = np.atleast_2d(c.detach().cpu().numpy()).astype(float)
    s_2d = np.atleast_2d(s.detach().cpu().numpy()).astype(float)
    for i in range(c_2d.shape[0]):
        check_optimality(
            constraints.A_eq,
            constraints.A_ub,
            constraints.b_eq_rows[i],
            constraints.b_ub_rows[i],
            c_2d[i],
            s_2d[i],
            configuration.solver.goal,
            configuration.tol,
        )


__all__ = [
    "ParametrizedConstraints",
    "call_constraints",
    "check_batch",
    "basis_gradient",
    "parametrized_solve",
    "require_standard_form",
    "rhs_gradient",
]
