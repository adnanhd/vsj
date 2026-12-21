"""One HiGHS LP solve that does not give up on a status HiGHS cannot name.

scipy's ``linprog(method="highs")`` can return status 4, "HiGHS Status 15:
model_status is Unknown; primal_status is Feasible", on a feasible LP with a
numerically awkward cost (TSP k=40, 2026-09-09: one sample in a forward
solve and one in a certificate killed two cells of 45 h each). Status 4 is
neither infeasible (2) nor unbounded (3), so the same LP is handed to the
other HiGHS algorithms, dual simplex then interior point, before the caller
sees a failure. Every wrapper in the library solves through here.
"""

from typing import Any, Tuple

from scipy.optimize import OptimizeResult, linprog

#: the HiGHS algorithms, in the order they are tried
METHODS: Tuple[str, ...] = ("highs", "highs-ds", "highs-ipm")
#: statuses that are an answer: optimal, infeasible, unbounded
SETTLED = (0, 2, 3)


def linprog_highs(c: Any, **kwargs: Any) -> OptimizeResult:
    """``scipy.optimize.linprog`` over :data:`METHODS` until one settles."""
    res: OptimizeResult = linprog(c, method=METHODS[0], **kwargs)
    for method in METHODS[1:]:
        if res.status in SETTLED:
            break
        res = linprog(c, method=method, **kwargs)
    return res
