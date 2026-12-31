"""Solver helpers and the Portfolio regret metric.

REGRET IS THE PAPER'S, sec 5.1.3
--------------------------------
    Regret = (1/|I|) sum_{i in I} sigma (c_i . s(chat_i) - c_i . s*(c_i))
                                        / |c_i . s*(c_i)|
    I = {i : |c_i . s*(c_i)| > tau},   tau = 1e-10

Two things in that definition are not decoration on this problem, and leaving
them out is what made every Portfolio number invalid:

ABSOLUTE VALUE IN THE DENOMINATOR. Portfolio returns are signed. The numerator
sigma (c.s(chat) - c.s*) is a suboptimality and is >= 0 by construction, but
c.s* itself is not: divide by the signed optimum and the whole ratio flips sign
wherever the optimal portfolio's return is negative. Measured on deg16 that is
not an edge case -- test_regret came out at -671, -740, -1343, -2756.

THE FILTER. Portfolio maximises c.x over sum(x) <= 1, x >= 0, so when every
true return is negative the optimum is x = 0 and c.s* is EXACTLY 0. The ratio
is then a division by zero, which is where the previous code's own comment
("lots of infinities where all the returns are negative") came from -- and its
answer, nan_to_num(posinf=1.0), silently replaced those instances with a regret
of 1.0 rather than dropping them. The saved per-instance CSVs still show the
raw `inf`. The paper drops them and reports |I| next to N.

`regret_list` therefore returns NaN on the instances outside I -- one row per
test instance either way, so the per-instance CSV keeps its shape -- and
`regret_fn` averages over I alone and logs |I| and N. `regret_counts` returns
the pair for a caller that wants to record it in a cell.

`abs_regret_*` is the UNNORMALISED suboptimality and the paper defines it over
all N: no denominator, so no filter, and every instance counts.

TWO CONSEQUENCES THE CALLERS HAVE TO OWN, both measured on deg16 (N = 10000):

1. |I| = 441 of 10000. 9559 instances have c.s* EXACTLY 0 -- every true return
   negative, so the optimum is x = 0 -- and the metric is defined on 4.4% of
   the test set. That is the number the paper asks to be reported next to N,
   and `regret_fn` logs it on every call.
2. A BATCH can have |I| = 0, and then the mean is undefined and this returns
   NaN rather than a 0 that would read as a perfect model. At the test
   dataloader's batch of 1000 that does not happen (|I| ~ 44). At the
   validation dataloader's batch of 32 it happens in roughly a quarter of
   batches, so `PO_modelsSP.validation_epoch_end`, which averages per-batch
   means, will produce NaN for val_regret. Averaging per-batch means is not
   the paper's metric anyway -- the paper divides one sum by one |I| over the
   whole set -- so that aggregation is the thing to fix, in PO_modelsSP.
"""

import logging

import torch
import numpy as np

log = logging.getLogger(__name__)

# sec 5.1.3. An instance is kept iff |c . s*(c)| exceeds this.
REGRET_TAU = 1e-10


def batch_solve(solver, y, relaxation=False, scale_by_best=False):
    sol = []
    for i in range(len(y)):
        sol.append(solver.solution_fromtorch(y[i], scale_by_best).reshape(1, -1))
    return torch.cat(sol, 0).double()


def _regret_parts(solver, y_hat, y_true, sol_true, minimize=False,
                  scale_by_best=False):
    """(numerator, denominator) of the paper's per-instance ratio.

    numerator   = sigma (c . s(chat) - c . s*),  sigma = +1 minimise / -1 maximise
    denominator = c . s*   (SIGNED here; the caller takes |.|)
    """
    mm = 1 if minimize else -1
    sol_hat = batch_solve(solver, y_hat, scale_by_best=scale_by_best)
    numerator = (mm * (sol_hat - sol_true) * y_true).sum(1)
    denominator = (sol_true * y_true).sum(1)
    return numerator, denominator


def regret_list(solver, y_hat, y_true, sol_true, minimize=False, tau=REGRET_TAU):
    """Per-instance relative regret, NaN on the instances the filter drops.

    Length is always len(y_hat), so a caller writing one CSV row per test
    instance keeps writing one row per test instance; the dropped ones are
    identifiable as NaN instead of being folded into the mean as 1.0.
    """
    numerator, denominator = _regret_parts(solver, y_hat, y_true, sol_true,
                                           minimize=minimize)
    keep = denominator.abs() > tau
    out = torch.full_like(numerator, float("nan"))
    out[keep] = numerator[keep] / denominator[keep].abs()
    return out


def regret_counts(solver, y_hat, y_true, sol_true, minimize=False, tau=REGRET_TAU):
    """(|I|, N) -- kept instances and total instances, for the cell to report."""
    _, denominator = _regret_parts(solver, y_hat, y_true, sol_true,
                                   minimize=minimize)
    return int((denominator.abs() > tau).sum()), int(denominator.numel())


def regret_fn(solver, y_hat, y_true, sol_true, minimize=False, tau=REGRET_TAU,
              return_counts=False):
    """Mean relative regret over I. Logs |I| and N; returns them on request.

    With |I| = 0 the metric is undefined and this returns NaN rather than a 0
    that would read as a perfect model.
    """
    per_instance = regret_list(solver, y_hat, y_true, sol_true,
                               minimize=minimize, tau=tau)
    keep = ~torch.isnan(per_instance)
    n_kept, n_total = int(keep.sum()), int(per_instance.numel())
    if n_kept:
        mean = per_instance[keep].mean()
    else:
        mean = torch.tensor(float("nan"), dtype=per_instance.dtype,
                            device=per_instance.device)
    log.info("regret: |I|=%d N=%d dropped=%d tau=%g mean=%.6f",
             n_kept, n_total, n_total - n_kept, tau, float(mean))
    if return_counts:
        return mean, n_kept, n_total
    return mean


def abs_regret_list(solver, y_hat, y_true, sol_true, minimize=False):
    """Unnormalised suboptimality, every instance -- no denominator, no filter."""
    numerator, _ = _regret_parts(solver, y_hat, y_true, sol_true,
                                 minimize=minimize, scale_by_best=True)
    return numerator


def abs_regret_fn(solver, y_hat, y_true, sol_true, minimize=False):
    return abs_regret_list(solver, y_hat, y_true, sol_true,
                           minimize=minimize).mean()


def growcache(solver, cache, y_hat):
    '''
    cache is torch array [currentpoolsize,48]
    y_hat is  torch array [batch_size,48]
    '''
    sol = batch_solve(solver, y_hat, relaxation=False).detach().numpy()
    cache_np = cache.detach().numpy()
    cache_np = np.unique(np.append(cache_np, sol, axis=0), axis=0)
    # torch has no unique function, so we need to do this
    return torch.from_numpy(cache_np).float()
