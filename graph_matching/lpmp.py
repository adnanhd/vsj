"""LPMP's graph matching solver as a layer: the forward matches each pair, the backward is Blackbox's update of the
unary and pairwise costs, -(y - y') / lambda with y' the matching at the costs moved by lambda dL/dy, or its VSJ
correction."""
import numpy as np
import torch
from bindings import graph_matching_py as gm

import lpmp_vsj

LAMBDA = 80.0
ARGS = ["tmp", "-v 0", "--timeout 1000", "--primalComputationInterval 10", "--maxIter 100"]


def solve(unary, quadratic, edges_left, edges_right, duals=False):
    """0/1 masks of the assignments and of the edge pairs paid by LPMP's matching of one pair; with `duals` also the
    reparametrized unary and pairwise costs and the flow potentials of the solver's dual point."""
    instance = gm.graph_matching_input(unary, quadratic, np.array(edges_left, dtype=np.intc),
                                       np.array(edges_right, dtype=np.intc))
    solver = gm.graph_matching_message_passing_solver(ARGS)
    solver.construct(instance)
    solver.solve()
    state = None
    if duals:  # the reads move messages, so they come in the order of the research code
        solver.lower_bound()
        state = {"left": solver.reparametrized_unary_costs("left"), "right": solver.reparametrized_unary_costs("right"),
                 "pairwise": solver.reparametrized_pairwise_costs()}
        solver.factor_lower_bounds()
        solver.lp_constant()
        state["potentials"] = np.array(solver.mcf_potentials())
    assigned, paid = solver.result().result_masks(unary, quadratic, np.array(edges_left), np.array(edges_right))
    return assigned, paid, state


def numpy(x):
    return x.detach().cpu().numpy()


class Matching(torch.autograd.Function):
    """Matchings of a batch of pairs, (B, max ns, max nt) zero-padded; `vsj` is None or the mu of Adaptive VSJ."""

    @staticmethod
    def forward(ctx, edges, mu, *costs):
        unary, quadratic = costs[:len(edges)], costs[len(edges):]
        duals = mu is not None and any(c.requires_grad for c in costs)
        solved = [solve(numpy(u), numpy(q), numpy(el.T), numpy(er.T), duals)
                  for u, q, (el, er) in zip(unary, quadratic, edges)]
        out = unary[0].new_zeros(len(unary), max(u.shape[0] for u in unary), max(u.shape[1] for u in unary))
        for b, (u, (assigned, _, _)) in enumerate(zip(unary, solved)):
            out[b, :u.shape[0], :u.shape[1]] = torch.from_numpy(assigned).to(torch.float32).to(u.device)
        ctx.edges, ctx.mu, ctx.solved = edges, mu, solved
        ctx.save_for_backward(*costs)
        return out

    @staticmethod
    def backward(ctx, grad):
        costs = ctx.saved_tensors
        unary, quadratic = costs[:len(ctx.edges)], costs[len(ctx.edges):]
        grads_u, grads_q = [], []
        for b, (u, q, (el, er), (assigned, paid, state)) in enumerate(zip(unary, quadratic, ctx.edges, ctx.solved)):
            g = grad[b, :u.shape[0], :u.shape[1]]
            moved, moved_paid, _ = solve(numpy(u + LAMBDA * g.to(u.dtype)), numpy(q), numpy(el.T), numpy(er.T))
            as_tensor = lambda a: torch.from_numpy(a).to(torch.float32).to(u.device)
            if ctx.mu is None:
                grads_u.append(-(as_tensor(assigned) - as_tensor(moved)) / (LAMBDA + 1e-8))
                grads_q.append(-(as_tensor(paid) - as_tensor(moved_paid)) / (LAMBDA + 1e-8))
                continue
            gu, gq = lpmp_vsj.correct(as_tensor(assigned).to(torch.float64), as_tensor(moved).to(torch.float64),
                                      LAMBDA, q.detach().to(torch.float64), el.long(), er.long(), state, ctx.mu)
            grads_u.append(gu.to(u.dtype))
            grads_q.append(gq.to(q.dtype))
        return (None, None, *grads_u, *grads_q)
