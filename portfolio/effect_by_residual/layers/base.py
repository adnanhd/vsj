"""Base classes for differentiable optimization layers.

Hierarchy::

    Layer
    ├── JacobianLayer                    (can materialize J)
    │   ├── FixedJacobianLayer           (J always z-independent: STE,
    │   │                                 EffectAll)
    │   └── EstimatedJacobianLayer       (J may depend on z: MCND, LSND,
    │                                     UND, EffectByResidual. EBR fast
    │                                     path is z-independent; active-set
    │                                     and non-euclidean H paths need z.)
    ├── DirectGradientLayer              (no J, direction-dependent:
    │                                     DirectionalNumDiff, DPO, IMLE)
    └── DifferentiableSolverLayer        (KKT differentiation: IntOpt,
                                          DCOL, QPTL, Sinkhorn)

Jacobian accessor contract
--------------------------

Every :class:`JacobianLayer` exposes a uniform accessor::

    jacobian(z: Optional[Union[int, NDArray[np.float64], torch.Tensor]] = None) -> torch.Tensor

interpreted as:

- ``z = None``: return J if the layer can answer without an evaluation
  point. Always valid for :class:`FixedJacobianLayer` (and the
  :class:`EffectByResidual` fast path); raises ``ValueError`` for
  per-sample estimators and z-dependent EBR configurations.
- ``z = int`` (``nE``): supplies the ambient dim explicitly; identical
  result to ``z = None`` for fixed-J layers.
- ``z = NDArray[np.float64] | torch.Tensor``: the cost vector; required when J
  depends on z (active-set, non-euclidean H, point-sampled estimators).

The return type is always a ``torch.Tensor``; subclasses that wrap a
numpy estimator convert at their layer boundary. Subclasses enforce
their own validity with a specific ``ValueError`` that says *why* a
given form is rejected.

Observation
-----------

Diagnostic state lives on **observers**, not on layers. Attach an
observer with :meth:`Layer.attach` and read its accumulated state
later via ``layer.observers[name].snapshot()``. See
:mod:`effect_by_residual.layers.observers` for the protocol and the
shipped observers (``SpectralNormObserver``, ``RankObserver``,
``ConstraintViolationObserver``, ``DriftObserver``, ``GradNormObserver``,
``DeadRatioObserver``).

Layers themselves are stateless about diagnostics; the layer's only
responsibility is to fire the observer methods at the right time
(``on_forward(J=…)`` from the forward hook, ``on_backward(grad=…)``
from the backward hook). ``observe_every`` controls how often these
fire — the J-build cost (one ``jacobian(...)`` call) is paid only on
firing steps.
"""

import functools
from typing import (
    Any,
    Callable,
    Dict,
    List,
    Optional,
    Tuple,
    Type,
    Union,
    cast,
)

import numpy as np
import torch
import torch.nn as nn
from numpy.typing import NDArray

from ..observers import LayerObserver
from ..programs.base import Program

# ---------------------------------------------------------------------------
# Shared torch plumbing of the layer (and loss) family
# ---------------------------------------------------------------------------


def apply_fn(fn: Type[torch.autograd.Function], *args: Any) -> torch.Tensor:
    """Typed wrapper around ``Function.apply``.

    ``torch.autograd.Function.apply`` is untyped in torch's stubs (it
    returns ``Any`` and is itself an untyped callable), so every direct
    ``SomeFn.apply(...)`` call trips ``--strict``'s ``no-untyped-call`` /
    ``no-any-return``. Routing through this one wrapper localises the
    single ``type: ignore`` and gives every call site a ``Tensor`` result.
    """
    return cast(torch.Tensor, fn.apply(*args))  # type: ignore[no-untyped-call]


def _vectorize(
    fn: Callable[[NDArray[np.float64]], NDArray[np.float64]], x: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Apply fn over batch dimension (numpy)."""
    if x.ndim == 1:
        return fn(x)
    return np.stack([fn(x[i]) for i in range(x.shape[0])])


def _vectorize_pt(
    fn: Callable[[NDArray[np.float64]], NDArray[np.float64]], x: torch.Tensor
) -> torch.Tensor:
    """Apply a numpy-based solver over the batch dimension of a torch tensor."""
    c_np = x.detach().cpu().numpy()
    s_np = _vectorize(fn, c_np)
    return torch.from_numpy(s_np).to(x.device, x.dtype)


# ---------------------------------------------------------------------------
# Base layer
# ---------------------------------------------------------------------------


def _layer_backward_hook(
    module: "Layer",
    grad_input: Tuple[Optional[torch.Tensor], ...],
    grad_output: Tuple[Optional[torch.Tensor], ...],
) -> None:
    """``register_full_backward_hook`` target — fan out to attached observers.

    Skips entirely when no observers are attached, when the input
    gradient is missing, or when ``step % observe_every != 0``.
    """
    if not module._observers:
        return
    if module._step % module._observe_every != 0:
        return
    g = grad_input[0]
    if g is None:
        return
    g_np = g.detach().cpu().numpy().ravel()
    for obs in module._observers.values():
        obs.on_backward(grad=g_np, layer=module, step=module._step)


class Layer(nn.Module):
    """Base layer: wraps a piecewise-affine solver with a custom backward.

    Forward: ``solve(cost) → solution``.
    Backward: surrogate gradient (subclass-specific).

    Args:
        solver: piecewise-affine solver (callable or :class:`Program`).
        partition: gradient scaling factor.
        observe_every: when observers are attached, only fire them every
            ``observe_every`` forward+backward iterations. ``1`` = every
            step (default), ``N > 1`` reduces overhead at the cost of
            recording fewer samples.
    """

    #: Type for solver: any callable c -> s or a Program instance.
    Solver = Union[
        "Program",
        Callable[[NDArray[np.float64]], NDArray[np.float64]],
    ]

    def __init__(
        self,
        solver: "Solver",
        partition: float = 1.0,
        observe_every: int = 1,
    ) -> None:
        super().__init__()
        self.solver = solver
        self.partition = partition
        self._observers: Dict[str, LayerObserver] = {}
        self._observe_every: int = max(1, int(observe_every))
        self._step: int = 0
        self.register_full_backward_hook(_layer_backward_hook)  # type: ignore[arg-type]

    # ------------------------------------------------------------------ #
    # Observer registration                                              #
    # ------------------------------------------------------------------ #

    def attach(self, observer: LayerObserver) -> "Layer":
        """Register an observer under its ``name``. Returns ``self``.

        If an observer with the same name is already attached, it is
        replaced. Chains: ``layer.attach(SpectralNormObserver()).attach(...)``.
        """
        self._observers[observer.name] = observer
        return self

    def detach(self, name: str) -> Optional[LayerObserver]:
        """Remove and return the observer with the given name (or ``None``)."""
        return self._observers.pop(name, None)

    @property
    def observers(self) -> Dict[str, LayerObserver]:
        """Read-only view of the attached observers, keyed by name."""
        return self._observers


# ---------------------------------------------------------------------------
# JacobianLayer  +  per-subgroup forward hooks
# ---------------------------------------------------------------------------


def _fixed_jacobian_hook(
    module: "FixedJacobianLayer",
    layer_input: Tuple[torch.Tensor, ...],
    layer_output: torch.Tensor,
) -> None:
    """Forward hook for :class:`FixedJacobianLayer` subclasses.

    ``jacobian(nE)`` takes the variable count, not a point of
    evaluation, because fixed Jacobians are determined entirely by
    problem structure.
    """
    if not module._observers:
        return
    module._step += 1
    if module._step % module._observe_every != 0:
        return
    nE = layer_input[0].shape[-1]
    J = module.jacobian(nE)
    for obs in module._observers.values():
        obs.on_forward(J=J, layer=module, step=module._step)


def _estimated_jacobian_hook(
    module: "EstimatedJacobianLayer",
    layer_input: Tuple[torch.Tensor, ...],
    layer_output: torch.Tensor,
) -> None:
    """Forward hook for :class:`EstimatedJacobianLayer` subclasses.

    ``jacobian(z)`` takes the actual evaluation point as a numpy array;
    estimated Jacobians sample around ``z`` (Monte Carlo, lstsq) and
    active-set Jacobians detect bound activity at ``z``.
    """
    if not module._observers:
        return
    module._step += 1
    if module._step % module._observe_every != 0:
        return
    z = layer_input[0].detach().cpu().numpy()
    J = module.jacobian(z)
    for obs in module._observers.values():
        obs.on_forward(J=J, layer=module, step=module._step)


class JacobianLayer(Layer):
    """Layer whose backward is mediated by an explicit Jacobian matrix.

    All subclasses expose the same :meth:`jacobian` accessor; see the
    "Jacobian accessor contract" section at the top of this module.

    The split into :class:`FixedJacobianLayer` and
    :class:`EstimatedJacobianLayer` records the *typical* J behaviour
    and selects an appropriate forward hook
    (:func:`_fixed_jacobian_hook` / :func:`_estimated_jacobian_hook`),
    but does NOT change the public ``jacobian`` signature.

    The parent class owns the cross-subgroup plumbing: constructor args,
    observer dict, step counter (inherited from :class:`Layer`), and the
    shared ``_resolve_nE`` helper that turns ``z`` (``None`` / ``int`` /
    array) into a concrete ambient dim.
    """

    def jacobian(
        self, z: Optional[Union[int, NDArray[np.float64], torch.Tensor]] = None
    ) -> torch.Tensor:
        """Return J. See module-level "Jacobian accessor contract".

        ``z`` is ``None`` / ``int`` / NDArray[np.float64] / torch.Tensor; the layer's
        configuration decides which forms are valid (subclasses raise
        ``ValueError`` with a specific reason when a form is rejected).
        """
        raise NotImplementedError

    def _resolve_nE(
        self, z: Optional[Union[int, NDArray[np.float64], torch.Tensor]]
    ) -> int:
        """Resolve the ambient dim from ``z`` (and the solver as fallback).

        Used by :class:`FixedJacobianLayer` subclasses and the EBR fast
        path to produce a single int regardless of whether ``z`` arrived
        as ``None``, an ``int``, or an array. When ``z`` is ``None`` and
        the solver carries a constraint matrix, ``nE`` is read from its
        column count. When neither is available, raises ``ValueError``.
        """
        if isinstance(z, (int, np.integer)):
            return int(z)
        if z is not None:
            if isinstance(z, torch.Tensor):
                return int(z.shape[-1])
            return int(np.asarray(z).shape[-1])
        # z is None: try the constraint matrices (only a Program exposes them).
        if isinstance(self.solver, Program):
            if self.solver.A_eq is not None:
                return int(np.asarray(self.solver.A_eq).shape[1])
            if self.solver.A_ub is not None:
                return int(np.asarray(self.solver.A_ub).shape[1])
        raise ValueError(
            "cannot resolve ambient dim (nE): pass z (int or array) or "
            + "use a solver carrying A_eq/A_ub"
        )


# ---------------------------------------------------------------------------
# FixedJacobianLayer
# ---------------------------------------------------------------------------


class FixedJacobianLayer(JacobianLayer):
    """Jacobian determined by problem structure, not the evaluation point.

    Subclasses implement :meth:`jacobian` with the uniform signature
    ``jacobian(z=None)``; the body resolves ``nE`` via
    :meth:`JacobianLayer._resolve_nE` and ignores ``z`` content.

    Concrete subclasses:

    - :class:`StraightThroughEstimator`: ``sign * I / partition``.
    - :class:`EffectAll`: ``sign * (I + β · off-diag) / partition``.
    """

    def __init__(
        self,
        solver: "Layer.Solver",
        partition: float = 1.0,
        observe_every: int = 1,
    ) -> None:
        super().__init__(solver, partition, observe_every=observe_every)
        self.register_forward_hook(_fixed_jacobian_hook)


# ---------------------------------------------------------------------------
# EstimatedJacobianLayer
# ---------------------------------------------------------------------------


class EstimatedJacobianLayer(JacobianLayer):
    """Jacobian that depends on the evaluation point ``z``.

    Subclasses implement ``_compute_jacobian(z: NDArray[np.float64]) -> NDArray[np.float64]``;
    the public ``jacobian(z)`` delegates through the caching pool below.

    Caching parameters
    ------------------

    Estimated Jacobians can be expensive (Monte Carlo with N solver
    calls per estimate, lstsq on a perturbation matrix, etc.). The
    pool amortises that cost:

    - ``n_cost_samples``: how many independent estimates to keep in
      the rotating pool. With stochastic estimators (MCND with random
      perturbations) ``n_cost_samples > 1`` provides variance reduction
      via cycling. Deterministic estimators set ``1``.
    - ``refresh_interval``: refresh the pool every ``N`` steps.
      ``refresh_interval=1`` recomputes every call; ``refresh_interval=0``
      computes once and never refreshes (use only when J is exactly
      input-independent — :class:`FixedJacobianLayer` is the right
      base in that case).
    - ``trust_radius``: force a refresh whenever
      ``‖z − z_anchor‖ > trust_radius``. ``inf`` (default) disables
      this trigger.
    """

    def __init__(
        self,
        solver: "Layer.Solver",
        partition: float = 1.0,
        refresh_interval: int = 1,
        n_cost_samples: int = 1,
        trust_radius: float = float("inf"),
        observe_every: int = 1,
    ) -> None:
        super().__init__(solver, partition, observe_every=observe_every)
        self._refresh_interval = refresh_interval
        self._n_cost_samples = n_cost_samples
        self._trust_radius = trust_radius
        self._pool_step = 0
        self._J_pool: List[Union[NDArray[np.float64], torch.Tensor]] = []
        self._z_anchor: Optional[NDArray[np.float64]] = None
        self.register_forward_hook(_estimated_jacobian_hook)

    def _compute_jacobian(
        self, z: NDArray[np.float64]
    ) -> Union[NDArray[np.float64], torch.Tensor]:
        """Subclass implements: build J at point ``z``. May return numpy or
        torch; the public accessor unifies to torch.Tensor at the boundary."""
        raise NotImplementedError

    def _should_refresh(self, z: NDArray[np.float64]) -> bool:
        if not self._J_pool:
            return True
        if self._refresh_interval > 0 and self._pool_step % self._refresh_interval == 0:
            return True
        if (
            self._z_anchor is not None
            and np.linalg.norm(z - self._z_anchor) > self._trust_radius
        ):
            return True
        return False

    def _get_jacobian(
        self, z: NDArray[np.float64]
    ) -> Union[NDArray[np.float64], torch.Tensor]:
        """Return a cached J at ``z``, refreshing the pool if needed."""
        if self._should_refresh(z):
            self._J_pool = [
                self._compute_jacobian(z) for _ in range(self._n_cost_samples)
            ]
            self._z_anchor = z.copy()
        self._pool_step += 1
        idx = (self._pool_step - 1) % len(self._J_pool)
        return self._J_pool[idx]

    def jacobian(
        self, z: Optional[Union[int, NDArray[np.float64], torch.Tensor]] = None
    ) -> torch.Tensor:
        """Public J accessor: goes through the cache, unifies to torch.Tensor.

        Subclasses that return a numpy array from ``_compute_jacobian``
        (the numerical-differentiation estimators) get wrapped here.
        Subclasses returning ``torch.Tensor`` pass through.

        Estimated Jacobians depend on z by construction, so a None / int z
        is rejected: there is no fixed-J fallback to short-circuit to.
        """
        if z is None or isinstance(z, (int, np.integer)):
            raise ValueError(
                "EstimatedJacobianLayer.jacobian requires an array z; "
                + "estimators have no z-independent fast path."
            )
        if isinstance(z, torch.Tensor):
            z_np = z.detach().cpu().numpy()
        else:
            z_np = np.asarray(z)
        J = self._get_jacobian(z_np)
        if isinstance(J, torch.Tensor):
            return J
        return torch.as_tensor(np.asarray(J))


# ---------------------------------------------------------------------------
# Layers without an explicit Jacobian
# ---------------------------------------------------------------------------


class DirectGradientLayer(Layer):
    """Backward depends on the incoming gradient direction — no extractable J.

    Example: :class:`~effect_by_residual.layers.directional_numdiff.DirectionalNumDiff`
    perturbs in the direction of ``dL/ds``, so a single Jacobian matrix
    does not exist. Backward observers (``GradNormObserver``,
    ``DeadRatioObserver``) still fire via the inherited backward hook;
    forward J observers do not, since there is no J to feed them.
    """

    pass


class DifferentiableSolverLayer(Layer):
    """Solves a continuous relaxation and differentiates through KKT.

    Examples: :class:`IntOpt` (interior point), :class:`DCOL`
    (cvxpylayers), :class:`QPTL` (qpth), :class:`EntropicOTLayer`
    (entropic OT). Gradients come from implicit differentiation of
    optimality conditions inside the underlying solver, not via a
    surrogate Jacobian, so these layers don't expose a ``jacobian``
    method. Backward observers still fire.
    """

    pass


# ---------------------------------------------------------------------------
# Functor factory
# ---------------------------------------------------------------------------


def _make_solver_functor(layer_cls: Type[Layer]) -> Callable[..., Any]:
    """Build a decorator that wraps a solver function as a differentiable layer.

    The returned decorator mirrors the upstream ``imle.wrapper.imle``
    convention: when called with no ``function`` it returns a
    :func:`functools.partial`, allowing the ``@<abbr>_functor(**kwargs)``
    decorator form. When ``function`` is supplied, it is wrapped into a
    plain callable that builds an instance of ``layer_cls`` with
    ``solver=function`` and forwards every call through that layer.

    The wrapped callable exposes ``.layer`` so observers can still be
    attached: ``solver_fn.layer.attach(SpectralNormObserver())``.

    Example::

        @ebr_functor(F=F_matrix, mu=0.1)
        def my_solver(z): return scipy_solver(z)

        y = my_solver(z)   # tensor in, tensor out, EbR backward
    """

    def decorator(
        function: Optional[Callable[..., Any]] = None, **kwargs: Any
    ) -> Callable[..., Any]:
        if function is None:
            return functools.partial(decorator, **kwargs)
        layer = layer_cls(solver=function, **kwargs)

        @functools.wraps(function)
        def wrapped(x: torch.Tensor, *args: Any, **kw: Any) -> torch.Tensor:
            return cast(torch.Tensor, layer(x, *args, **kw))

        wrapped.layer = layer  # type: ignore[attr-defined]
        return wrapped

    return decorator
