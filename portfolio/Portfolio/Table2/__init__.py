"""Table 2, one file per row -- the Portfolio side.

Same contract as ``Knapsack/Table2``: each ``rowN_*.py`` gives ``vendor``,
``program``, ``vsj`` and ``corner_subsume`` for one row, so the published
construction and the VSJ one can be read against each other in one place.

TWO THINGS THIS PROBLEM CARRIES THAT KNAPSACK DOES NOT.

The feasible set has NO ceiling. ``_common.blocks`` is the budget row alone,
sum(x) <= 1, and the VSJ programs declare ``bounds=(0, None)``: the budget
already caps every coordinate at 1, so an explicit x <= 1 row is redundant --
but not free, because it would be a row of F, and an arm carrying rows the
configuration does not is solving a different program.

Six of the seven vendors train over those linear blocks alone. Row 6 is the
exception: predopt's own DCOL cell keeps the risk cone x' Sigma x <= gamma in
its training forward, and the VSJ twin now carries it too, as a TANGENT row
2 Sigma s* that moves with the solution.

Each row file also carries its VENDOR CLASS, so a row is one file: the published
implementation, the program and the VSJ arm side by side. What is genuinely
shared -- the budget block and the ``_SolverArm`` training step whose sign the
whole problem turns on -- is in ``_common``. Row 6's vendor stays in
``Trainer.PO_modelsSP``, because that one predopt did ship.
"""
from . import (row1_ste, row2_sparsemax, row3_optnet, row4_entropic,
               row5_logbarrier, row6_pnorm, row7_intopt)

ROWS = {
    "1": row1_ste,
    "2": row2_sparsemax,
    "3": row3_optnet,
    "4": row4_entropic,
    "5": row5_logbarrier,
    "6": row6_pnorm,
    "7": row7_intopt,
}

#: The published arms, by the name ``--model`` uses. DCOL is upstream's.
from .row1_ste import STE
from .row2_sparsemax import QPTL, Sparsemax, KKT
from .row3_optnet import OptNet
from .row4_entropic import EntropyReg
from .row5_logbarrier import LogBarrier
from .row7_intopt import IntOpt

__all__ = ["ROWS", "STE", "QPTL", "Sparsemax", "KKT", "OptNet", "EntropyReg",
           "LogBarrier", "IntOpt"] + [
    m.__name__.rsplit(".", 1)[1] for m in ROWS.values()]
