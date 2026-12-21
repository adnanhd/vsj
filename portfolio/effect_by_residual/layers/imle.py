"""Implicit Maximum Likelihood Estimation (Niepert et al., NeurIPS 2021).

Perturb-and-MAP with target distribution for gradient estimation.
The gradient is direction-dependent (uses incoming dy), so I-MLE
is a :class:`DirectGradientLayer`.

Layout mirrors the upstream ``imle`` package
(https://github.com/uclnlp/torch-imle): ABC + concrete distributions
for noise and target, an ``autograd.Function`` for the perturb-and-MAP
machinery, and an ``nn.Module`` wrapper.
"""

import math
from abc import ABC, abstractmethod
from typing import Any, Callable, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
from numpy.typing import NDArray
from torch import Size, Tensor

from ..programs import Program, goal_sign
from .base import DirectGradientLayer, _make_solver_functor, _vectorize_pt, apply_fn

# ---------------------------------------------------------------------------
# Noise distribution: ABC + Sum-of-Gamma
# ---------------------------------------------------------------------------


class BaseNoiseDistribution(ABC):
    """Abstract base class for noise distributions used in Perturb-and-MAP."""

    @abstractmethod
    def sample(self, shape: Size) -> Tensor:
        """Draw a noise tensor of the requested shape."""
        raise NotImplementedError


class SumOfGammaNoiseDistribution(BaseNoiseDistribution):
    """Sum-of-Gamma noise distribution for Perturb-and-MAP (Niepert et al., 2021).

    Args:
        k: Gamma shape parameter.
        nb_iterations: Number of Gamma samples to sum.
        device: Optional torch device for the samples.
    """

    def __init__(
        self,
        k: float = 5.0,
        nb_iterations: int = 100,
        device: Optional[torch.device] = None,
    ):
        super().__init__()
        self.k = k
        self.nb_iterations = nb_iterations
        self.device = device

    def sample(self, shape: Size) -> Tensor:
        samples = torch.zeros(shape, device=self.device)
        for i in range(1, self.nb_iterations + 1):
            concentration = torch.tensor(1.0 / self.k, device=self.device)
            rate = torch.tensor(float(i) / self.k, device=self.device)
            gamma = torch.distributions.Gamma(concentration, rate)
            samples = samples + gamma.sample(shape).to(self.device)
        return (samples - math.log(self.nb_iterations)) / self.k


#: Short-form alias for the canonical noise distribution.
SumOfGammaNoise = SumOfGammaNoiseDistribution


# ---------------------------------------------------------------------------
# Target distribution: ABC + linear target
# ---------------------------------------------------------------------------


class BaseTargetDistribution(ABC):
    """Abstract base class for I-MLE target distributions."""

    @abstractmethod
    def params(self, theta: Tensor, dy: Tensor) -> Tensor:
        """Compute the target distribution parameters from theta and dy."""
        raise NotImplementedError


class TargetDistribution(BaseTargetDistribution):
    """Linear target distribution for I-MLE gradient computation.

    ``theta_prime = alpha * theta - beta * dy``

    Args:
        alpha: Weight of the input parameters.
        beta: Weight of the downstream gradient.
    """

    def __init__(self, alpha: float = 1.0, beta: float = 10.0):
        super().__init__()
        self.alpha = alpha
        self.beta = beta

    def params(self, theta: Tensor, dy: Tensor) -> Tensor:
        return self.alpha * theta - self.beta * dy


# ---------------------------------------------------------------------------
# Solver helper
# ---------------------------------------------------------------------------

Solver = Union[Callable[[NDArray[np.float64]], NDArray[np.float64]], nn.Module]


# ---------------------------------------------------------------------------
# autograd.Function
# ---------------------------------------------------------------------------


class ImplicitMLEFn(torch.autograd.Function):
    """Perturb-and-MAP with I-MLE gradient.

    Forward: average of solver(z + noise_k) over k=1..nb_samples.
    Backward: (perturbed_output - target_output).mean(dim=samples).
    """

    @staticmethod
    def forward(
        ctx: Any,
        z: Tensor,
        solver: Solver,
        noise_dist: BaseNoiseDistribution,
        target_dist: BaseTargetDistribution,
        nb_samples: int,
        input_noise_temp: float,
        target_noise_temp: float,
        sign_agnostic: bool,
    ) -> Tensor:
        batch_size = z.shape[0]
        instance_shape = z.shape[1:]
        perturbed_shape = [batch_size, nb_samples] + list(instance_shape)

        noise = noise_dist.sample(torch.Size(perturbed_shape)).to(z.device)
        # Programs carry a goal (argmin/argmax awareness); raw callables and
        # functor-wrapped solvers have none and default to +1 (no flip).
        # sign_agnostic forces +1 so the estimator matches the upstream
        # torch-imle (and predopt) convention regardless of argmin/argmax,
        # at the cost of the sign-aware (lower-regret) behaviour on minimize.
        sign = (
            1.0
            if sign_agnostic or not isinstance(solver, Program)
            else goal_sign(solver.goal)
        )
        input_noise = noise * input_noise_temp * sign

        # (B, nb_samples, ...)
        z_expanded = z.unsqueeze(1).expand(perturbed_shape)
        perturbed_z = z_expanded + input_noise

        # Flatten to (B*nb_samples, ...) for solver
        flat_z = perturbed_z.reshape([-1] + list(instance_shape))
        flat_out = _vectorize_pt(solver, flat_z)
        perturbed_output = flat_out.reshape(perturbed_shape)

        ctx.save_for_backward(z, noise, perturbed_output)
        ctx.solver = solver
        ctx.target_dist = target_dist
        ctx.nb_samples = nb_samples
        ctx.target_noise_temp = target_noise_temp
        ctx.sign = sign

        return perturbed_output.mean(dim=1)

    @staticmethod
    def backward(
        ctx: Any, dy: Tensor
    ) -> Tuple[Tensor, None, None, None, None, None, None, None]:
        z, noise, perturbed_output = ctx.saved_tensors
        solver = ctx.solver
        target_dist = ctx.target_dist
        nb_samples = ctx.nb_samples

        batch_size = z.shape[0]
        instance_shape = z.shape[1:]
        perturbed_shape = [batch_size, nb_samples] + list(instance_shape)

        # Expand dy to match samples
        dy_expanded = dy.unsqueeze(1).expand(perturbed_shape)
        dy_flat = dy_expanded.reshape([-1] + list(instance_shape))

        sign = ctx.sign
        z_flat = (
            z.unsqueeze(1).expand(perturbed_shape).reshape([-1] + list(instance_shape))
        )
        target_input = target_dist.alpha * z_flat - sign * target_dist.beta * dy_flat
        target_input_3d = target_input.reshape(perturbed_shape)

        target_noise = noise * ctx.target_noise_temp * sign
        perturbed_target = (target_input_3d + target_noise).reshape(
            [-1] + list(instance_shape)
        )

        target_output = _vectorize_pt(solver, perturbed_target).reshape(perturbed_shape)

        gradient = sign * (perturbed_output - target_output).mean(dim=1)
        return gradient, None, None, None, None, None, None, None


#: Short-form alias for the canonical autograd.Function.
IMLEFn = ImplicitMLEFn


# ---------------------------------------------------------------------------
# Module
# ---------------------------------------------------------------------------


class ImplicitMLE(DirectGradientLayer):
    """Implicit Maximum Likelihood Estimation layer.

    Perturb-and-MAP with I-MLE gradient estimation. The gradient depends
    on the incoming gradient direction (via :class:`TargetDistribution`),
    so this is a :class:`DirectGradientLayer`.

    Args:
        solver: Combinatorial solver (callable or Solver instance).
        k: Gamma noise k parameter.
        nb_iterations: Gamma noise iterations.
        nb_samples: Number of perturbation samples.
        beta: Target distribution beta (gradient weight).
        alpha: Target distribution alpha (input weight).
        input_noise_temperature: Scale for input perturbations.
        target_noise_temperature: Scale for target perturbations.
        noise_distribution: Optional pre-built :class:`BaseNoiseDistribution`.
            If provided, ``k``/``nb_iterations`` are ignored.
        target_distribution: Optional pre-built :class:`BaseTargetDistribution`.
            If provided, ``alpha``/``beta`` are ignored.
    """

    def __init__(
        self,
        solver: Solver,
        k: float = 5.0,
        nb_iterations: int = 100,
        nb_samples: int = 1,
        beta: float = 10.0,
        alpha: float = 1.0,
        input_noise_temperature: float = 1.0,
        target_noise_temperature: float = 1.0,
        noise_distribution: Optional[BaseNoiseDistribution] = None,
        target_distribution: Optional[BaseTargetDistribution] = None,
        sign_agnostic: bool = False,
    ):
        super().__init__(solver)
        self.noise_dist = noise_distribution or SumOfGammaNoiseDistribution(
            k=k, nb_iterations=nb_iterations
        )
        self.target_dist = target_distribution or TargetDistribution(
            alpha=alpha, beta=beta
        )
        self.nb_samples = nb_samples
        self.input_noise_temperature = input_noise_temperature
        self.target_noise_temperature = target_noise_temperature
        self.sign_agnostic = sign_agnostic

    def forward(self, z: Tensor) -> Tensor:
        """Perturb-and-MAP forward.

        Args:
            z: Cost/score vector, shape (B, n).

        Returns:
            Average of perturbed solutions, shape (B, n).
        """
        return apply_fn(
            ImplicitMLEFn,
            z,
            self.solver,
            self.noise_dist,
            self.target_dist,
            self.nb_samples,
            self.input_noise_temperature,
            self.target_noise_temperature,
            self.sign_agnostic,
        )

    def extra_repr(self) -> str:
        k = (
            self.noise_dist.k
            if isinstance(self.noise_dist, SumOfGammaNoiseDistribution)
            else "?"
        )
        beta = (
            self.target_dist.beta
            if isinstance(self.target_dist, TargetDistribution)
            else "?"
        )
        return f"nb_samples={self.nb_samples}, k={k}, beta={beta}"


#: Short-form alias for the canonical class.
IMLE = ImplicitMLE


#: Decorator factory mirroring upstream ``imle.wrapper.imle``::
#:
#:    @imle_functor(target_distribution=td, noise_distribution=nd, nb_samples=10)
#:    def imle_solver(weights_batch): return torch_solver(weights_batch)
#:
#:    y = imle_solver(z)  # Perturb-and-MAP forward, I-MLE backward
imle_functor = _make_solver_functor(ImplicitMLE)


__all__ = [
    "ImplicitMLE",
    "IMLE",
    "ImplicitMLEFn",
    "IMLEFn",
    "imle_functor",
    "BaseNoiseDistribution",
    "SumOfGammaNoiseDistribution",
    "SumOfGammaNoise",
    "BaseTargetDistribution",
    "TargetDistribution",
]
