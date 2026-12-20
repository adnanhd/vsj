import torch
import numpy as np


def batch_solve(solver, y):

    sol = []
    for i in range(len(y)):
        sol.append(  solver.solve(y[i].detach().numpy()) )
    return torch.tensor(sol).double()

#: The paper's tau: the ratio is undefined where the true optimum is zero, so
#: those instances leave the average rather than entering it as a division by
#: zero. Knapsack's optimum is positive on every shipped instance, so the filter
#: is inert here -- it is present because the metric is DEFINED with it, and a
#: metric that is only right by accident of the data is not the metric.
REGRET_TAU = 1e-10


def regret_list(solver, y_hat, y_true, sol_true, minimize=False,
                tau=REGRET_TAU):
    """Per-instance relative regret, NaN on the instances the filter drops.

    The paper's Regret, verbatim:

        Regret = (1/|I|) sum_{i in I} sigma (c.s(chat) - c.s*) / |c.s*|,
        I = {i : |c.s*| > tau}

    Two things the previous form got wrong: it divided unconditionally, so a
    zero optimum produced an inf that the mean then carried, and it divided by
    the signed optimum rather than its absolute value. Neither shows on this
    benchmark -- the knapsack optimum is positive throughout -- but the code
    now states the definition instead of relying on that.
    """
    mm = 1 if minimize else -1
    sol_hat = batch_solve(solver, y_hat)
    numerator = (mm * (sol_hat - sol_true) * y_true).sum(1)
    denominator = (sol_true * y_true).sum(1)
    keep = denominator.abs() > tau
    out = torch.full_like(numerator, float("nan"))
    out[keep] = numerator[keep] / denominator[keep].abs()
    return out


def regret_fn(solver, y_hat, y_true, sol_true, minimize=False,
              tau=REGRET_TAU, return_counts=False):
    """Mean relative regret over I. With |I| = 0 the metric is undefined and
    this returns NaN rather than a 0 that would read as a perfect model."""
    per_instance = regret_list(solver, y_hat, y_true, sol_true,
                               minimize=minimize, tau=tau)
    keep = ~torch.isnan(per_instance)
    n_kept, n_total = int(keep.sum()), int(per_instance.numel())
    mean = (per_instance[keep].mean() if n_kept
            else torch.tensor(float("nan"), dtype=per_instance.dtype))
    return (mean, n_kept, n_total) if return_counts else mean


def abs_regret_list(solver, y_hat,y_true, sol_true, minimize=False):
    mm = 1 if minimize else -1    
    sol_hat = batch_solve(solver,y_hat)
    
    return ((mm*(sol_hat - sol_true)*y_true).sum(1)) 

def abs_regret_fn(solver, y_hat,y_true, sol_true, minimize=False):

    
    return abs_regret_list(solver,y_hat,y_true,sol_true,minimize).mean()

def growpool_fn(solver,cache, y_hat):
    '''
    cache is torch array [currentpoolsize,48]
    y_hat is  torch array [batch_size,48]
    '''
    sol = batch_solve(solver,y_hat).detach().numpy()
    cache_np = cache.detach().numpy()
    cache_np = np.unique(np.append(cache_np,sol,axis=0),axis=0)
    # torch has no unique function, so we have to do this
    return torch.from_numpy(cache_np).float()