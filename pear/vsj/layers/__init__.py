"""Differentiable optimization layers.

The following layers are NOT auto-imported because they require
optional extras — import them directly from their module when needed:

- :class:`~vsj.layers.dcol.DCOL`
  — ``pip install -e .[cvxpy]``
- :class:`~vsj.layers.qptl.QPTL`
  — ``pip install -e .[qpth]``
- :class:`~vsj.layers.optimal_transport.EntropicOTLayer`,
  :class:`~vsj.layers.optimal_transport.QuadraticOTLayer`,
  :class:`~vsj.layers.optimal_transport.GroupLassoOTLayer`
  — ``pip install -e .[ot]``
"""

# Observer protocol re-exports — observers live in
# ``vsj.observers`` (top-level package) and cover both
# layer-attached observers (forward/backward hooks) and solution-level
# observers (manual update). Re-exported here for the convenience of
# users who only think in terms of "things that go on a layer".
from ..observers import (
    ConstraintViolationObserver,
    DeadRatioObserver,
    DriftObserver,
    GradNormObserver,
    LayerObserver,
    RankObserver,
    SpectralNormObserver,
)
from .base import (
    DifferentiableSolverLayer,
    DirectGradientLayer,
    EstimatedJacobianLayer,
    FixedJacobianLayer,
    JacobianLayer,
    Layer,
)
from .directional_numdiff import DBB, DirectionalNumDiff, dbb_functor
from .vsj import VSJ, VSJLayer, vsj_functor

# Direct Gradient layers
from .vsj.params.metric import barrier
from .effectall import EffectAll, effectall_functor
from .imle import IMLE, ImplicitMLE, imle_functor

# Differentiable Solver layers
from .implicit_sinkhorn import ImplicitSinkhorn, implicit_sinkhorn, sinkhorn_plan
from .intopt import IntOpt
from .least_squares_numdiff import LSND, LeastSquaresNumDiff, lsnd_functor

# Estimated Jacobian layers
from .monte_carlo_numdiff import MCND, MonteCarloNumDiff, mcnd_functor
from .perturbed_optimizer import DPO, PerturbedOptimizer, dpo_functor

# Fixed Jacobian layers
from .ste import STE, StraightThroughEstimator, ste_functor
from .unscented_numdiff import UND, UnscentedNumDiff, und_functor

__all__ = [
    # Base hierarchy
    "Layer",
    "JacobianLayer",
    "FixedJacobianLayer",
    "EstimatedJacobianLayer",
    "DirectGradientLayer",
    "DifferentiableSolverLayer",
    # Observers
    "LayerObserver",
    "SpectralNormObserver",
    "RankObserver",
    "ConstraintViolationObserver",
    "DriftObserver",
    "GradNormObserver",
    "DeadRatioObserver",
    # Fixed Jacobian
    "STE",
    "StraightThroughEstimator",
    "EffectAll",
    "VSJLayer",
    "VSJ",
    "barrier",
    # Estimated Jacobian
    "MCND",
    "MonteCarloNumDiff",
    "LSND",
    "LeastSquaresNumDiff",
    "UND",
    "UnscentedNumDiff",
    # Direct Gradient
    "DirectionalNumDiff",
    "DBB",
    "IMLE",
    "ImplicitMLE",
    "DPO",
    "PerturbedOptimizer",
    # Differentiable Solvers
    "IntOpt",
    "ImplicitSinkhorn",
    "implicit_sinkhorn",
    "sinkhorn_plan",
    # Functor factories — black-box solver wrappers only.
    # The DifferentiableSolverLayer subclasses (IntOpt, DCOL, QPTL,
    # EntropicOTLayer) take constraint matrices instead of a callable
    # solver, so the functor pattern does not fit them.
    "ste_functor",
    "effectall_functor",
    "vsj_functor",
    "imle_functor",
    "dpo_functor",
    "dbb_functor",
    "mcnd_functor",
    "lsnd_functor",
    "und_functor",
    # Note: DCOL / QPTL / EntropicOTLayer / QuadraticOTLayer /
    # GroupLassoOTLayer are NOT auto-imported here — they require the
    # [cvxpy] / [qpth] / [ot] extras and live at:
    #   vsj.layers.dcol               (cvxpy + cvxpylayers)
    #   vsj.layers.qptl               (qpth)
    #   vsj.layers.optimal_transport  (POT)
]
