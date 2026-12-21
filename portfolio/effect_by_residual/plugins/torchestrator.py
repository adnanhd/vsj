"""The torchestrator <-> effect-by-residual bridge.

Published under the entry-point group ``torchestrator.registries`` (see
pyproject.toml), so torchestrator imports this module and runs
:func:`register` once per process. Neither library knows about the other;
this package is the one place that depends on both, so everything here is
declared flat at module level. It contributes:

- the ``solvers`` roster (``repo="solvers"`` via registry-pattern), which
  torchestrator resolves for any torchfile ``repo: solvers`` reference,
- the dispatch rule classifying every ``CustomSolver`` subclass into that
  roster at REGISTER / auto-scan time, and
- the library's public programs, layers and losses, so torchfiles need no
  ``REGISTER effect_by_residual.*`` lines.
"""

from __future__ import annotations

import inspect
import types
from typing import Any

import torch.nn as nn
from registry import TypeRegistry
from torchestrator.registries import LossRegistry, ModelRegistry
from torchestrator.registries.loader import register_dispatch

from effect_by_residual import layers, losses, programs
from effect_by_residual.programs import CustomSolver

__all__ = ["SolverRegistry", "register"]


class SolverRegistry(TypeRegistry[object], repo="solvers"):
    """Optimization program classes for solver-ending models."""


def _register_public(module: types.ModuleType, base_cls: type, registry: Any) -> None:
    """Register each public class of ``module`` that subclasses ``base_cls``.

    ``__all__`` may carry several aliases of one class (``EffectByResidual``
    / ``EbR`` / ``EBR``); registries key by ``__name__``, so each class
    registers exactly once.
    """
    seen: set[type] = set()
    for name in module.__all__:
        obj = vars(module)[name]
        if not inspect.isclass(obj) or obj in seen:
            continue
        if not issubclass(obj, base_cls):
            continue
        seen.add(obj)
        if registry.has_identifier(obj.__name__):
            continue
        registry.register_artifact(obj)


_registered = False


def register() -> None:
    """Contribute the dispatch rule and the library's public API.

    Idempotent: reached both through the ``torchestrator.registries`` entry
    point and through an explicit ``REGISTER effect_by_residual.plugins.
    torchestrator`` line in a torchfile (plain import, see below)."""
    global _registered
    if _registered:
        return
    _registered = True
    register_dispatch(CustomSolver, SolverRegistry)
    _register_public(programs, CustomSolver, SolverRegistry)
    _register_public(layers, nn.Module, ModelRegistry)
    _register_public(losses, nn.Module, LossRegistry)


register()
