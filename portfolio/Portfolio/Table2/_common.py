"""What every Portfolio Table 2 row shares: the feasible blocks and the base arm.

Portfolio arrived with SPO, DBB, CachingPO, DCOL, IMLE, DPO and FenchelYoung,
which covers two of the table's seven rows. The five here fill the rest.

ONE feasible set for both arms
------------------------------
The exact solver that scores regret is a second-order cone: maximize price.x
subject to sum(x) <= 1, x >= 0 AND x'Sigma x <= gamma, the risk cap. predopt's
own DCOL cell trains on that cone too, which is why ``optimizer_module`` says
outright that IntOpt cannot run here -- an interior-point LP solver has nowhere
to put a quadratic constraint.

The training forward is a different thing from the scored decision, and it
already is: ``EbR_models._build_program`` builds the LP / QP over the LINEAR
blocks alone (sum(x) <= 1, x >= 0) and carries the risk as objective curvature,
which is the program the paper describes -- a quadratic objective over a budget
and box, not a quadratic constraint. Every vendor here is built over those same
linear blocks, so a pair shares one forward and differs only in the backward,
and regret is still scored by the exact cone solver for both arms. Dropping the
cap from the training relaxation is also what makes row 7 runnable at all.

The risk cap is therefore absent from BOTH arms of every pair below, and
present in the evaluation of both. A cell here is not comparable to predopt's
own DCOL number, which trains on the cone; it is comparable to its VSJ twin.
"""

import numpy as np

from Trainer.PO_modelsSP import baseline


def blocks(n_stocks):
    """(G, h) for the budget row alone: sum(x) <= 1, with x >= 0 added by
    whichever layer consumes them.

    There is deliberately NO ``x <= 1`` here. ``EbR_models._build_program``
    declares ``bounds=(0, None)``, so the VSJ arm's polytope has no ceiling:
    the budget already caps every coordinate at 1, and an explicit ceiling row
    is redundant there but NOT free -- it is a row of ``F``, and a vendor that
    carries rows the configuration does not is solving a different program.
    Carrying it cost 0.56 to 0.72 relative in test_abs_regret across the QP and
    entropic rows.
    """
    G = np.ones((1, n_stocks), dtype=np.float64)
    h = np.ones(1, dtype=np.float64)
    return G, h


def _no_equalities(n_stocks):
    """Portfolio has no equality block -- the budget is an inequality. The
    A, b-style layers still want the matrices, so they get empty ones."""
    return (np.zeros((0, n_stocks), dtype=np.float64),
            np.zeros(0, dtype=np.float64))


class _SolverArm(baseline):
    """Shared training step: the decision-space loss the VSJ arm's ``obj`` loss
    uses, ``((sol - sol_hat) * y).sum``, plus the l1 penalty.

    The SIGN is the whole point of writing it out. Portfolio maximises, so the
    regret of a predicted decision against the optimal one is
    ``(sol - sol_hat) . y``, which is what ``EbR_models`` line 153 minimises and
    what predopt's own DCOL cell minimises. Written the other way round the arm
    ASCENDS: it walks away from the optimum while its twin walks toward it, and
    the pair then measures the difference between two opposite objectives rather
    than between two backwards. That is what it was doing -- every Portfolio row
    was affected, and row 1 (straight-through, whose two arms agree to 3.1e-08
    in the gradient) still landed 0.18294 against 0.02040.
    """

    def _decision(self, y_hat):
        raise NotImplementedError

    def training_step(self, batch, batch_idx):
        x, y, sol = batch
        y_hat = self(x).squeeze()
        l1penalty = sum([(param.abs()).sum() for param in self.net.parameters()])
        sol_hat = self._decision(y_hat)
        training_loss = ((sol - sol_hat) * y).sum(-1).mean() + l1penalty * self.l1_weight
        self.log("train_totalloss", training_loss, prog_bar=True, on_step=True, on_epoch=True)
        self.log("train_l1penalty", l1penalty * self.l1_weight, on_step=True, on_epoch=True)
        return training_loss

