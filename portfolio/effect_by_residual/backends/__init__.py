"""Solver backends for combinatorial optimization problems.

The ``BACKENDS`` set lists the backend names that resolve to a real
implementation in the current Python environment. ``"highs"`` and
``"scipy"`` are always available (both are required dependencies);
``"gurobi"`` and ``"scip"`` register only when the corresponding
optional extra has been installed (``pip install -e .[gurobi]`` or
``[scip]``).

Optional-backend availability is checked with ``importlib.util.find_spec``
(a non-import probe — does NOT execute the optional module's code,
does NOT hide errors via ``try``/``except``). If ``find_spec`` returns
a non-``None`` value, the backend module is imported at top level just
inside an ``if`` guard (the standard Python idiom for conditional
top-level imports), and any subsequent ``ImportError`` from the
optional module surfaces loudly — there is no silent fallback.

``BACKENDS`` names the external SOLVERS, the ones whose availability is a
question about the environment. Two modules here are neither external nor
optional: ``sinkhorn`` is an algorithm this package writes
itself, chosen by a program because of the structure it carries rather than
because a dependency happens to be installed, so they are exported by name
and stay out of the set.
"""

from importlib.util import find_spec
from typing import Set

from .heuristics import DijkstraSolver, make_dijkstra_solver
from .highs import HiGHSModel
from .scipy import solve_lp, solve_milp
from .sinkhorn import (
    TransportIncidence,
    solve_entropic_transport,
    transport_structure,
)

#: Set of backend names that resolve to a real implementation in the
#: current environment. Always-available backends are included
#: unconditionally; optional ones are added when their dependency is
#: importable.
BACKENDS: Set[str] = {"highs", "scipy"}

if find_spec("gurobipy") is not None:
    from . import gurobi  # noqa: F401  -- top-level import behind find_spec gate

    BACKENDS.add("gurobi")

if find_spec("pyscipopt") is not None:
    from . import scip  # noqa: F401  -- top-level import behind find_spec gate

    BACKENDS.add("scip")


_INSTALL_HINTS = {
    "gurobi": "pip install -e .[gurobi]  (requires a Gurobi license)",
    "scip": "pip install -e .[scip]",
}


def unknown_backend_error(backend: str) -> ValueError:
    """Build a helpful ``ValueError`` for an unrecognised backend name."""
    hint = _INSTALL_HINTS.get(backend)
    suffix = f" To enable, install with: {hint}." if hint else ""
    return ValueError(
        f"Unknown backend {backend!r}. Available in this environment: "
        + f"{sorted(BACKENDS)}.{suffix}"
    )


__all__ = [
    "BACKENDS",
    "DijkstraSolver",
    "HiGHSModel",
    "TransportIncidence",
    "make_dijkstra_solver",
    "solve_entropic_transport",
    "solve_lp",
    "solve_milp",
    "transport_structure",
    "unknown_backend_error",
]
