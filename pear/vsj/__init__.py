"""
VSJ: Gradient estimation for combinatorial optimization layers.

Canonical optimization problem:

    P(z) = argmin_{s in {0,1}^|E|}  z^T s   subject to   F s = b

where F is the constraint (incidence) matrix and b is the RHS vector.
The Jacobian ds/dz is estimated by solving the relaxation  F (ds/dz) = 0
with diagonal entries fixed to +1 (STE assumption for argmax convention).

Convention:
    - Diagonal = +1 means increasing z_e increases s_e (argmax).
    - For argmin problems (e.g. shortest path), negate the Jacobian or
      the gradient at the problem level.
"""

from .backends import (
    DijkstraSolver,
    HiGHSModel,
    make_dijkstra_solver,
    solve_lp,
)
from .experimental.incidence import make_incidence_from_graph
from .functional import SurrogateGradientFn
from .jacobians import (
    vsj_algo,
    vsj_dual,
    vsj_linalg,
    null_space_projection,
    null_space_projector_diagonal,
    spectral_normalize,
)
from .layers import (
    DBB,
    DPO,
    IMLE,
    LSND,
    MCND,
    STE,
    UND,
    DirectionalNumDiff,
    VSJ,
    EffectAll,
    VSJLayer,
    ImplicitMLE,
    LeastSquaresNumDiff,
    MonteCarloNumDiff,
    PerturbedOptimizer,
    StraightThroughEstimator,
    UnscentedNumDiff,
    dbb_functor,
    dpo_functor,
    vsj_functor,
    effectall_functor,
    imle_functor,
    lsnd_functor,
    mcnd_functor,
    ste_functor,
    und_functor,
)
from .layers.directional_numdiff import (
    DBBFn,
    DirectionalNumDiffFn,
    NumDiff,
    NumDiffFn,
    dbb,
    directional_numdiff,
    directional_numdiff_gradient,
    numdiff,
    numdiff_gradient,
)
from .layers.vsj import (
    CertificateError,
    certificate_D,
    vsj,
    projector_Pi,
    solve_certificate,
)
from .layers.vsj.params.metric import barrier
from .layers.effectall import EffectAllFn, effectall, effectall_jacobian
from .layers.imle import (
    BaseNoiseDistribution,
    BaseTargetDistribution,
    IMLEFn,
    ImplicitMLEFn,
    SumOfGammaNoise,
    SumOfGammaNoiseDistribution,
    TargetDistribution,
)
from .layers.least_squares_numdiff import LeastSquaresNumDiffFn, LSNDFn, lsnd_jacobian
from .layers.monte_carlo_numdiff import MCNDFn, MonteCarloNumDiffFn, mcnd_jacobian
from .layers.ste import STEFn, StraightThroughEstimatorFn, ste, ste_jacobian
from .layers.unscented_numdiff import UNDFn, UnscentedNumDiffFn, und_jacobian
from .losses import (
    PEAR,
    IdentityUpdate,
    IdentityUpdateFn,
    PEARState,
    identity_update,
    identity_update_gradient,
    pear_gradient,
)
from .programs import (
    BIP,
    ILP,
    LP,
    MILP,
    CustomSolver,
    Program,
)

# Backward-compatibility aliases (the *Fn classes now live in their
# respective modules and are imported above; these are kept only for
# the long-form alias that didn't have a local home).
StochasticNumDiff = MonteCarloNumDiff
monte_carlo_numdiff_jacobian = mcnd_jacobian
least_squares_numdiff_jacobian = lsnd_jacobian
unscented_numdiff_jacobian = und_jacobian


#: The public API: every name above is re-exported on purpose, and
#: naming them here is what separates a re-export from an unused import.
__all__ = [
    "BIP",
    "BaseNoiseDistribution",
    "BaseTargetDistribution",
    "CertificateError",
    "CustomSolver",
    "DBB",
    "DBBFn",
    "DPO",
    "DijkstraSolver",
    "DirectionalNumDiff",
    "DirectionalNumDiffFn",
    "VSJ",
    "EffectAll",
    "EffectAllFn",
    "VSJLayer",
    "HiGHSModel",
    "ILP",
    "IMLE",
    "IMLEFn",
    "IdentityUpdate",
    "IdentityUpdateFn",
    "ImplicitMLE",
    "ImplicitMLEFn",
    "LP",
    "LSND",
    "LSNDFn",
    "LeastSquaresNumDiff",
    "LeastSquaresNumDiffFn",
    "MCND",
    "MCNDFn",
    "MILP",
    "MonteCarloNumDiff",
    "MonteCarloNumDiffFn",
    "NumDiff",
    "NumDiffFn",
    "PEAR",
    "PEARState",
    "PerturbedOptimizer",
    "Program",
    "STE",
    "STEFn",
    "StochasticNumDiff",
    "StraightThroughEstimator",
    "StraightThroughEstimatorFn",
    "SumOfGammaNoise",
    "SumOfGammaNoiseDistribution",
    "SurrogateGradientFn",
    "TargetDistribution",
    "UND",
    "UNDFn",
    "UnscentedNumDiff",
    "UnscentedNumDiffFn",
    "barrier",
    "certificate_D",
    "dbb",
    "dbb_functor",
    "directional_numdiff",
    "directional_numdiff_gradient",
    "dpo_functor",
    "vsj",
    "vsj_functor",
    "vsj_algo",
    "vsj_dual",
    "vsj_linalg",
    "effectall",
    "effectall_functor",
    "effectall_jacobian",
    "identity_update",
    "identity_update_gradient",
    "imle_functor",
    "least_squares_numdiff_jacobian",
    "lsnd_functor",
    "lsnd_jacobian",
    "make_dijkstra_solver",
    "make_incidence_from_graph",
    "mcnd_functor",
    "mcnd_jacobian",
    "monte_carlo_numdiff_jacobian",
    "null_space_projection",
    "null_space_projector_diagonal",
    "numdiff",
    "numdiff_gradient",
    "pear_gradient",
    "projector_Pi",
    "solve_certificate",
    "solve_lp",
    "spectral_normalize",
    "ste",
    "ste_functor",
    "ste_jacobian",
    "und_functor",
    "und_jacobian",
    "unscented_numdiff_jacobian",
]
