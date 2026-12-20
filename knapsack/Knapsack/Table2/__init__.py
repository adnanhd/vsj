"""Table 2, one file per row: the published method beside the VSJ configuration.

Each ``rowN_*.py`` holds three constructions of the same corner, so they can be
read against each other without chasing them through four modules:

    vendor(...)          the published implementation, as predopt ships it
    program(...)         the Program the VSJ arm solves
    vsj(...)             the VSJ arm the RUNNER builds, from CLI arguments
    corner_subsume(...)  the same corner built through VSJLayer.subsume

The last two are the point. The runner path never calls ``subsume``: it hands
``metric``/``omega_ub``/``omega_mu`` straight to ``VSJLayer``, so the
shipped ``VSJ_CONFIGURATIONS`` table is bypassed and the two paths can disagree
without anything saying so. Row 7 is where that bites -- ``subsume("intopt",
...)`` ships ``omega_ub=None`` and ``mu=0.0``, i.e. the ADAPTIVE weighting,
while the method itself is strict. ``compare()`` prints both.

Each module also carries ``TRIPLE`` -- the (P, M, Omega) the paper states for
that row -- and ``OMEGA``, what the cell actually runs. Where they differ, the
row says so in one line rather than leaving it to be discovered.

Each row file carries its VENDOR CLASS too, so a row is one file and not three:
the published implementation, the program, and the VSJ arm sit next to each
other. ``DCOL`` and ``IntOpt`` also exist in ``Trainer.PO_models``; the versions
here are the ones the table runs -- ``IntOpt`` forwards
``diffKKT``/``dopresolve``/``box`` so the row can be paired against Eq. 8 rather
than the HSD default, and ``DCOL`` carries the row's own ``mu``. A runner doing
``from Trainer.PO_models import *`` must import THIS package second.
"""
from . import (row1_ste, row2_sparsemax, row3_optnet, row4_entropic,
               row5_logbarrier, row6_pnorm, row7_intopt)

#: The published arms, by the name ``--model`` uses.
from .row1_ste import STE
from .row2_sparsemax import Sparsemax
from .row3_optnet import OptNet
from .row4_entropic import EntropyReg
from .row5_logbarrier import LogBarrier
from .row6_pnorm import DCOL
from .row7_intopt import IntOpt

ROWS = {
    "1": row1_ste,
    "2": row2_sparsemax,
    "3": row3_optnet,
    "4": row4_entropic,
    "5": row5_logbarrier,
    "6": row6_pnorm,
    "7": row7_intopt,
}

__all__ = ["ROWS", "STE", "Sparsemax", "OptNet", "EntropyReg",
           "LogBarrier", "DCOL", "IntOpt"] + [
    m.__name__.rsplit(".", 1)[1] for m in ROWS.values()]
