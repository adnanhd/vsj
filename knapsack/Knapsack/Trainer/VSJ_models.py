"""VSJ arm for the knapsack benchmark.

The FORWARD is the reference method's own regularized program; the BACKWARD is
Eq.14 over it. A row names three things -- which program, which metric, which
omega -- and they are three separate choices: rows 2 and 3 are both the QP and
read M = I and M = Q off it.

metric_mu scales the forward regulariser (the method's own mu); omega_mu is the
certificate denominator.
"""

from typing import Any, Callable, Dict, Optional, Tuple, Union

import os
import numpy as np
import torch
import torch.nn as nn

from Trainer.PO_models import baseline_mse, SPO, DBB
from Trainer.comb_solver import INTOPT_PAPER_KNAPSACK_THR, knapsack_solver

from numpy.typing import NDArray
from Trainer.vsj_priors import (metric_inverse_diagonal, metric_matrix,
                                with_prior)
from vsj.layers import VSJLayer
from vsj.programs import (
    LP, QP, IntOpt, LogBarrierLP, LogEntropyLP, PNormLP)
from vsj.programs.base import Program

#: What the layer reads as M: a matrix, or the program's own Hessian, which it
#: hands over as the bound method and evaluates at s*.
Metric = Union[NDArray[np.float64], Callable[..., Optional[NDArray[np.float64]]]]

Loss = Callable[["VSJ", torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]


def build_program(
    program: str,
    w: NDArray[np.float64],
    cap: NDArray[np.float64],
    n: int,
    metric_mu: float,
    thr: float,
    damping: float,
    learned_q: bool = False,
) -> Program:
    """The forward the row solves, over the knapsack LP relaxation.

    Selected by the PRIOR token: -I -> lp, -Q_theta^-1 -> OptNet's QP,
    -H_Ent^-1 -> entropy, -H_Log^-1 -> log_barrier.
    """
    if program == "lp":
        return LP(A_ub=w, b_ub=cap, goal="maximize", bounds=(0, 1),
                  backend="scipy")
    if program == "qp":
        # prior -Q_theta^-1 names OptNet's QP, whose weight is LEARNED. Built at
        # the identity and rebound per batch through `set_q`, exactly as
        # VSJOptNet builds it, so the twin cell is bit-identical to row 3.
        return QP(Q=np.eye(n) if learned_q else metric_mu * np.eye(n),
                  A_ub=w, b_ub=cap, goal="maximize", bounds=(0, 1),
                  backend="osqp")
    if program == "cone":
        # the NORM, not its square. Singular along x, so PNormLP.metric ridges
        # it with the row's own mu.
        return PNormLP(n, mu=metric_mu, A_ub=w, b_ub=cap, bounds=(0, 1),
                       goal="maximize")
    if program == "log_barrier":
        return LogBarrierLP(A_ub=w, b_ub=cap, mu=metric_mu, goal="maximize",
                            bounds=(0, 1))
    if program == "interior_point":
        # the vendor's wiring: capacity as the EQUALITY block, no box. With the
        # box as inequality rows standardizeLP adds n slacks and Eq.14 at the
        # original dimension cannot see that coupling.
        return IntOpt(A_eq=w, b_eq=cap, thr=thr, damping=damping,
                      goal="maximize", bounds=(0, None))
    if program == "entropy":
        return LogEntropyLP(A_ub=w, b_ub=cap, mu=metric_mu, goal="maximize",
                            bounds=(0, 1), backend="scipy")
    raise ValueError("program must be one of lp|qp|cone|log_barrier|"
                     "interior_point|entropy, got %r" % (program,))


def build_metric(metric: str, forward: Program, n: int,
                 prior: str = "auto", metric_mu: float = 10.0,
                 learned_q: bool = True):
    """(M, diag(M^-1)) for the layer, read off the METRIC TOKEN.

    Previously this returned `forward.metric` for every named token,
    which tied the inner product to whichever program the cell happened to run
    and let the metric axis carry the forward with it. The token's own matrix
    at the forward's s* is what Eq.14 names.

    The two cases the old code already got right are kept verbatim, so every
    number already in the tree reproduces bit for bit: M = I is the identity,
    and P == M is the forward's own Hessian.

    The CROSS separable metrics go in as a closed-form inverse diagonal rather
    than as M. Handing over M and letting the library invert it puts a floor
    under the zeros -- at a vertex `mu/max(s, 1e-12)` inverts to 1e-13 instead
    of to an exact 0, and the Schur system then inverts those.
    """
    if metric == "I":
        return np.eye(n), None
    if prior not in (None, "auto") and metric == prior:
        return forward.metric, None
    if metric in ("H_Ent", "H_Log"):
        return (lambda s, *a, **k: metric_matrix(metric, s, metric_mu),
                metric_inverse_diagonal(metric, metric_mu))
    if metric == "Q":
        if not learned_q:
            # Token "Q" names two different matrices and the PRIOR says which,
            # exactly as `_needs_q` reads it. With no prior the row is a Panel A
            # / Table 2 reproduction -- VSJ-QP is Sparsemax's, `_M = Q = mu I,
            # fixed` -- so the curvature is the FIXED mu I the forward was built
            # with, not OptNet's learned L L^T + eps I. `set_q` is never called
            # on such a cell, so reading `_q` here raises instead of returning
            # the matrix the published number came from.
            return forward.metric, None
        # Q_theta is learned and rebound per batch; the closure reads it live.
        return (lambda s, *a, **k: metric_matrix("Q", s, metric_mu,
                                                 getattr(forward, "_q", None)), None)
    if metric in ("H_pn", "H_IP"):
        return forward.metric, None
    raise ValueError("metric must be one of I|Q|H_Ent|H_Log|H_pn|H_IP, "
                     "got %r" % (metric,))


def regret_loss(sol_hat: torch.Tensor, sol: torch.Tensor,
                y: torch.Tensor) -> torch.Tensor:
    """(sol* - sol_hat).y -- the decision's regret under the TRUE costs.

    ONE definition, used by both arms of every pair: the vendor rows import it
    rather than spelling the expression out again, so a pair can never end up
    measuring two different losses.
    """
    return ((sol.double() - sol_hat.double()) * y.double()).sum(-1).mean()


def regret(arm: "VSJ", y_hat: torch.Tensor, sol: torch.Tensor,
           y: torch.Tensor) -> torch.Tensor:
    return regret_loss(arm.layer(y_hat.double()), sol, y)


def hamming(arm: "VSJ", y_hat: torch.Tensor, sol: torch.Tensor,
            y: torch.Tensor) -> torch.Tensor:
    return (arm.layer(y_hat.double()) - sol.double()).abs().sum(dim=1).mean()


def squared_error(arm: "VSJ", y_hat: torch.Tensor, sol: torch.Tensor,
                  y: torch.Tensor) -> torch.Tensor:
    sol_hat = arm.layer(y_hat.double())
    return 0.5 * ((sol_hat - sol.double()) ** 2).sum(dim=1).mean()


#: (arm, y_hat, sol, y) -> the scalar the arm trains on. Every one of them
#: runs the VSJ layer and is a function of the decision it makes.
LOSS: Dict[str, Loss] = {"regret": regret, "hamming": hamming,
                         "squared_error": squared_error}


class _MaskOffSupport(torch.autograd.Function):
    """Identity forward; in backward, zero the covector off supp(dL/ds).

    The gm session measured on Pascal VOC-U that the projected update writes
    one-signed mass into coordinates where the loss gradient is zero, and that
    masking it recovers STE-level training. The mass only exists when dL/ds is
    SPARSE: the regret loss here is an inner product and its gradient is dense,
    so the mask is the identity under vsj_loss=regret and only bites under
    vsj_loss=hamming, whose gradient vanishes wherever s and sol agree.

    Off by default. PREDOPT_SUPPORT_MASK=1 turns it on. This is a method
    generality test, not a table configuration.
    """

    @staticmethod
    def forward(ctx: Any, c: torch.Tensor, box: Dict[str, Any]) -> torch.Tensor:
        ctx.box = box
        return c

    @staticmethod
    def backward(ctx: Any, g: torch.Tensor) -> Tuple[Any, ...]:
        m = ctx.box.get("m")
        return (g if m is None else g * m.to(g.dtype)), None


class _MaskedLayer(torch.nn.Module):
    """The layer, with the off-support part of its covector removed.

    Hook order is what makes this work: the hook on the layer's OUTPUT fires
    first and records supp(dL/ds), then the layer's own backward produces
    Pi^T w, then _MaskOffSupport (which sits on the layer's INPUT) masks it.
    """

    def __init__(self, layer: torch.nn.Module) -> None:
        super().__init__()
        self.layer = layer

    def forward(self, c: torch.Tensor) -> torch.Tensor:
        box: Dict[str, Any] = {}
        s = self.layer(_MaskOffSupport.apply(c, box))
        if s.requires_grad:
            s.register_hook(lambda w: box.__setitem__("m", w != 0) or w)
        return s


class VSJ(baseline_mse):
    """The method's regularized forward, Eq.14's projected backward."""

    def __init__(
        self,
        weights: NDArray[np.float64],
        capacity: float,
        n_items: int,
        lr: float = 1e-1,
        seed: int = 0,
        scheduler: bool = False,
        program: str = "lp",
        metric: str = "I",
        prior: str = "auto",
        omega_inequality: Optional[float] = None,
        omega_equality: Optional[float] = 1.0,
        tikhonov: float = 0.0,
        track: str = "jacobian",
        vsj_loss: str = "regret",
        metric_mu: float = 10.0,
        omega_mu: float = 0.1,
        thr: float = INTOPT_PAPER_KNAPSACK_THR,
        damping: float = 1e-3,
        **kwd: Any,
    ) -> None:
        super().__init__(weights, capacity, n_items, lr, seed, scheduler)
        if vsj_loss not in LOSS:
            raise ValueError("vsj_loss must be one of %s, got %r"
                             % (sorted(LOSS), vsj_loss))
        w = np.asarray(weights, dtype=np.float64).reshape(1, -1)
        cap = np.asarray([float(capacity)], dtype=np.float64)
        n = int(n_items)
        # Token "Q" is OptNet's LEARNED Q_theta = L L^T + eps I on BOTH axes.
        # Drawn here, at the same point of the same seeded stream row 3 draws
        # it, so the (P, M, Omega) = (-Q_theta^-1, Q_theta, I) cell is the
        # VSJOptNet twin bit for bit.
        # Token "Q" means two different matrices and the config says which by
        # whether it names a prior. A row with NO prior key is a Panel A /
        # Table 2 method reproduction -- VSJ-QP is Sparsemax's, labelled
        # `_M = Q = mu I, fixed` -- and its curvature is the FIXED mu I the
        # forward is built with. Only the (P, M) grid, which always names a
        # prior, means OptNet's learned L L^T + eps I.
        self._needs_q = (prior == "Q") or (
            metric == "Q" and prior not in (None, "auto"))
        # PREDOPT_QP_WHEN_Q=1: wherever Q_theta is named on EITHER axis, the
        # forward is the QP that carries it. Without this a cross cell solves an
        # lp/barrier program, Q_theta is nowhere in it, and the loss is exactly
        # invariant to L -- there is no gradient for the metric to learn from.
        if self._needs_q and os.environ.get("PREDOPT_QP_WHEN_Q", "0").strip() == "1":
            program = "qp"
        if self._needs_q:
            self.eps = float(kwd.get("eps", 1e-4))
            self.register_buffer("mask", torch.tril(torch.ones(n, n, dtype=torch.float64)))
            self.register_buffer("eye", torch.eye(n, dtype=torch.float64))
            # OptNet's own tril(rand) draw only where the cell IS OptNet, i.e.
            # where the prior names Q_theta and the forward carries it. On a
            # CROSS cell the forward is an LP and that draw is cond ~ 1e5-1e6,
            # which pins the adaptive rows orders of magnitude out of balance at
            # a vertex and leaves the correction doing nothing. L = I starts the
            # cell at its M = I twin and lets the rule move it from there.
            _qi = str(kwd.get("q_init", "optnet" if prior == "Q" else "identity"))
            if _qi == "identity":
                self.L = nn.Parameter(torch.eye(n, dtype=torch.float64))
            elif _qi == "optnet":
                self.L = nn.Parameter(torch.tril(torch.rand(n, n)).double())
            else:
                raise ValueError("q_init must be identity|optnet, got %r" % (_qi,))
        forward_fn = build_program(program, w, cap, n, metric_mu, thr, damping,
                                   learned_q=self._needs_q)
        forward_fn._q = None
        # Panel C varies P and M INDEPENDENTLY. The layer reads the prior off
        # the program (`solver.prior_jacobian`), and `default_prior_scale`
        # keys on `type(program).prior_jacobian`, so the override has to sit
        # on the CLASS -- an instance attribute would leave the matrix-free
        # fast paths running the default prior while the dense path ran ours.
        # Swapping __class__ to the subclass is what makes both agree; the
        # forward is untouched. Verified over the full 4x4 (prior, metric)
        # grid: J matches Pi P to 1e-15 on every pair.
        if prior not in (None, "auto"):
            forward_fn.__class__ = with_prior(type(forward_fn), prior, metric_mu)
        metric_val, inv_diag = build_metric(metric, forward_fn, n, prior, metric_mu,
                                            learned_q=self._needs_q)
        # omega None weights a block by the certificate the library computes for
        # it; a number pins every active row of that block at it.
        # track "jacobian" is Eq.14, J = Pi P. track "vjp" is Sec 4.2: no prior,
        # the operator is Pi w on the METHOD'S OWN update -- which is how SPO, DBB,
        # IMLE and the caching losses enter: their gradient is the w and the
        # layer only projects it.
        self.program = forward_fn
        self.layer = VSJLayer(solver=forward_fn, metric=metric_val,
                                      mu=omega_mu, omega_ub=omega_inequality,
                                      omega_eq=omega_equality, track=track,
                                      tikhonov=tikhonov,
                                      metric_inverse_diagonal=inv_diag)
        # Q_theta is updated with OptNet's rule dl/dQ = sym[d_z s*^T],
        # dl/dL = 2 (dl/dQ) L, wherever a row names it on the prior or metric
        # axis. When the forward is the QP that contains Q_theta this is the
        # loss derivative; when the forward is an lp or barrier program (a
        # cross cell), the loss does not depend on Q_theta and the rule is a
        # surrogate update, not a derivative.
        self._q_grad = self._needs_q
        if os.environ.get("PREDOPT_SUPPORT_MASK", "0").strip() == "1":
            self.layer = _MaskedLayer(self.layer)
        self.loss_fn = LOSS[vsj_loss]

    def weight(self) -> torch.Tensor:
        return learned_weight(self.L, self.mask, self.eye, self.eps)

    def training_step(
        self, batch: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        batch_idx: int,
    ) -> torch.Tensor:
        x, y, sol = batch
        y_hat = self(x).squeeze()
        weight = None
        if self._needs_q:
            weight = self.weight()
            q = weight.detach().cpu().numpy()
            # The prior and the metric both read `_q`; the forward reads the
            # array it closed over, so the QP is rebound IN PLACE.
            self.program._q = q
            if isinstance(self.program, QP):
                self.program.set_q(q)
        loss = self.loss_fn(self, y_hat, sol, y)
        if self._q_grad:
            cost_grad = torch.autograd.grad(loss, y_hat, retain_graph=True)[0].double()
            sol_hat = self.layer(y_hat.double())
            self.log("train_loss", loss, prog_bar=True, on_step=True, on_epoch=True)
            return loss + weight_surrogate(cost_grad, sol_hat, weight)
        self.log("train_loss", loss, prog_bar=True, on_step=True, on_epoch=True)
        return loss


def learned_weight(L: torch.Tensor, mask: torch.Tensor, eye: torch.Tensor,
                   eps: float) -> torch.Tensor:
    """Q = L L^T + eps I, with L masked lower-triangular -- OptNet's own weight."""
    low = mask * L
    return low @ low.T + eps * eye


def weight_surrogate(cost_grad: torch.Tensor, sol_hat: torch.Tensor,
                     weight: torch.Tensor) -> torch.Tensor:
    """A term whose VALUE is zero and whose gradient is dL/dQ = -g s*^T.

    Q reaches the program as numpy and carries no graph, so the weight path
    cannot ride the forward. Differentiating the QP's stationarity
    Q s - c + A^T lambda = 0 by Q_ij instead of by c returns the same system
    with -e_i s_j on the right where the cost gives +I, so dL/dQ is the outer
    product of the cost gradient Eq.14 already returns with the decision. The
    MINUS was caught by the pairing: with the plus sign the vendor's own qpth
    autograd reads cos(dL/dL) = -1.000000 at matching magnitude.

    Symmetrised because Q is -- the L chain sends any G to (G + G^T)L, so this
    changes no gradient and says dL/dQ is read on the symmetric part.
    """
    outer = -(cost_grad.t() @ sol_hat.detach())
    outer = 0.5 * (outer + outer.t())
    term = (weight * outer.detach()).sum()
    return term - term.detach()


class VSJOptNet(baseline_mse):
    """Eq.14 over a QP whose weight Q = L L^T + eps I is LEARNED.

    Two gradients come out of the one operator: the cost gradient Pi P at M = Q,
    and the weight gradient, which is the same system with a different
    right-hand side.

    ``weight_surrogate`` carries the weight path; ``learned_weight`` builds Q.
    """

    def __init__(
        self,
        weights: NDArray[np.float64],
        capacity: float,
        n_items: int,
        lr: float = 1e-1,
        seed: int = 0,
        scheduler: bool = False,
        eps: float = 1e-4,
        omega_inequality: float = 1.0,
        omega_equality: float = 1.0,
        omega_mu: float = 0.1,
        vsj_loss: str = "regret",
        **kwd: Any,
    ) -> None:
        super().__init__(weights, capacity, n_items, lr, seed, scheduler)
        if vsj_loss != "regret":
            raise ValueError("VSJOptNet implements vsj_loss='regret' only, "
                             "got %r" % (vsj_loss,))
        w = np.asarray(weights, dtype=np.float64).reshape(1, -1)
        cap = np.asarray([float(capacity)], dtype=np.float64)
        n = int(n_items)
        self.eps = float(eps)
        self.register_buffer("mask", torch.tril(torch.ones(n, n, dtype=torch.float64)))
        self.register_buffer("eye", torch.eye(n, dtype=torch.float64))
        # Drawn float32 then cast: the vendor draws tril(rand(n, n)) at the same
        # point of the same seeded stream, and a float64 draw would consume the
        # generator differently and leave the pair on different Q.
        self.L = nn.Parameter(torch.tril(torch.rand(n, n)).double())
        self.program = QP(np.eye(n), A_ub=w, b_ub=cap, goal="maximize",
                          bounds=(0, 1), backend="osqp")
        self.layer = VSJLayer(self.program, metric=self.program.metric,
                                      mu=omega_mu,
                                      omega_ub=float(omega_inequality),
                                      omega_eq=float(omega_equality))

    def weight(self) -> torch.Tensor:
        return learned_weight(self.L, self.mask, self.eye, self.eps)

    def training_step(
        self, batch: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        batch_idx: int,
    ) -> torch.Tensor:
        x, y, sol = batch
        y_hat = self(x).squeeze()
        weight = self.weight()
        # IN PLACE: QP closes its forward over the array object, so a rebind
        # would leave the forward solving the Q from construction.
        # set_q, NOT a bare `Q[:, :] = ...`. The write lands in the array but
        # the solve memo is keyed on the cost alone, so a cost the program has
        # already seen is answered at the PREVIOUS Q. Measured: a Q
        # differing by ||dQ|| = 2.5e+02 moved the solution by exactly 0.000e+00
        # under the bare write, and by 1.0 -- a whole item -- once the memo was
        # dropped. How often it bites depends on how often a cost repeats, so
        # it is worst exactly where the predictor stops moving.
        self.program.set_q(weight.detach().cpu().numpy())
        sol_hat = self.layer(y_hat.double())
        loss = regret_loss(sol_hat, sol, y)
        cost_grad = torch.autograd.grad(loss, y_hat, retain_graph=True)[0].double()
        self.log("train_loss", loss, prog_bar=True, on_step=True, on_epoch=True)
        return loss + weight_surrogate(cost_grad, sol_hat, weight)


# At the END of the module: a name listed here but defined below is invisible to
# `import *`. The list also stops a LEAK -- this module imports the library's
# program classes, IntOpt among them, and the runners do
#     from Trainer.PO_models import *
#     from Trainer.VSJ_models import *   # <- after
# so without it the library's IntOpt PROGRAM shadows the vendor's IntOpt MODEL.
# --------------------------------------------------------------------- #
# tab:vjp_results -- the propagated update, projected                     #
# --------------------------------------------------------------------- #
#: `H_Ent` and `H_Log` read the metric off the SOLUTION -- `eps*diag(1/s)` and
#: `diag(mu/s^2)` -- and SPO+/DBB hand us an LP vertex, where a coordinate held
#: at its bound is exactly 0 and both blow up. Eq.14 only ever uses the INVERSE,
#: though: `H_Ent^-1 = diag(s/mu)` and `H_Log^-1 = diag(s^2/mu)` are finite there
#: and vanish, which freezes exactly the coordinates the solve pinned. The layer
#: reads that inverse instead of materialising H when the program declares
#: `metric_inverse_diagonal` AND the metric is asked for as "auto"
#: (params/metric.py: the hook fires on that pair only).
_INV_DIAG = {
    "H_Ent": lambda s, mu: np.asarray(s, dtype=np.float64) / mu,
    "H_Log": lambda s, mu: np.asarray(s, dtype=np.float64) ** 2 / mu,
}


def with_inverse_metric(program, metric, metric_mu):
    """Return `program` re-classed to carry BOTH the metric and its inverse.

    Two methods, not one, and both are load-bearing:

    * `metric_inverse_diagonal` is what the operator actually reads
      (params/metric.py short-circuits on it before materialising H), and it is
      the only finite form at an LP vertex.
    * `metric` must ALSO be overridden, because "auto" resolves the metric off
      the program FIRST: with no override it returns `EuclideanFallback()` and
      the whole thing silently runs as the identity. Measured: without it,
      `||J_HEnt - J_I|| = 0`, i.e. every metric ran as `I` and reported success.

    Swapping `__class__` rather than setting attributes is required: the hook
    tests `type(solver).metric_inverse_diagonal is not Program.metric_inverse_diagonal`.
    """
    fn = _INV_DIAG[metric]

    def metric_inverse_diagonal(self, s):
        return fn(s, metric_mu)

    def metric_fn(self, s, z=None):
        inv = fn(s, metric_mu)
        with np.errstate(divide="ignore"):
            return np.diag(np.where(inv > 0, 1.0 / np.where(inv > 0, inv, 1.0), np.inf))

    program.__class__ = type(
        "%s_%s_inv" % (type(program).__name__, metric),
        (type(program),),
        {"metric_inverse_diagonal": metric_inverse_diagonal, "metric": metric_fn},
    )
    return program



class _ProjectUpdate(torch.autograd.Function):
    """Identity forward, ``Pi g`` backward.

    "For VJP-based methods, the propagated update is projected directly
    rather than represented by an explicit surrogate Jacobian" -- the method
    keeps its own forward and its own loss, and what VSJ replaces is only the
    update that reaches the cost.  The projection therefore sits on ``y_hat``
    as a pass-through node: the layer's OWN forward solves the program, so
    putting the layer where the method's solver is would change the forward
    as well, which is not what the table varies.

    On the vjp track the layer's operator is ``Pi^T``, and the backward
    contracts the covector against it from the left, so ``g @ J`` is exactly
    the ``Pi g`` the text asks for.
    """

    @staticmethod
    def forward(ctx, y_hat, layer):
        ctx.layer = layer
        ctx.save_for_backward(y_hat)
        return y_hat.clone()

    @staticmethod
    def backward(ctx, grad):
        (y_hat,) = ctx.saved_tensors
        z = y_hat.detach().to(torch.float64).reshape(-1, y_hat.shape[-1])
        g = grad.to(torch.float64).reshape(-1, y_hat.shape[-1])
        # The certificate is read at z, so the operator is per-sample.
        out = torch.stack(
            [g[i] @ ctx.layer.jacobian(z[i]) for i in range(g.shape[0])])
        return out.reshape(grad.shape).to(grad.dtype), None


def build_vjp_layer(
    weights: NDArray[np.float64],
    capacity: float,
    n_items: int,
    program: str = "lp",
    metric: str = "I",
    omega_inequality: Optional[float] = None,
    omega_equality: Optional[float] = 1.0,
    metric_mu: float = 10.0,
    omega_mu: float = 0.1,
    thr: float = INTOPT_PAPER_KNAPSACK_THR,
    damping: float = 1e-2,
    tikhonov: float = 0.0,
) -> VSJLayer:
    """The vjp-track layer the two VJP arms share.

    No prior is built: a vjp-track configuration is assigned none, and the
    table varies only ``M`` and ``Omega`` over the method's own update.
    """
    w = np.asarray(weights, dtype=np.float64).reshape(1, -1)
    cap = np.asarray([float(capacity)], dtype=np.float64)
    n = int(n_items)
    forward_fn = build_program(program, w, cap, n, metric_mu, thr, damping)
    if metric in _INV_DIAG:
        # The solution-read metrics go in through their inverse; "auto" is what
        # arms the hook (see with_inverse_metric).
        return VSJLayer(
            solver=with_inverse_metric(forward_fn, metric, metric_mu),
            metric="auto", mu=omega_mu, omega_ub=omega_inequality,
            omega_eq=omega_equality, track="vjp", tikhonov=tikhonov)
    # A VSJ-projected VJP arm has no learned weight, so metric "Q" has no
    # Q_theta to read and metric_matrix raises rather than quietly falling back
    # to mu I -- which is the substitution this whole change is undoing.
    _m, _inv = build_metric(metric, forward_fn, n)
    return VSJLayer(solver=forward_fn, metric=_m,
                            metric_inverse_diagonal=_inv,
                            mu=omega_mu, omega_ub=omega_inequality,
                            omega_eq=omega_equality, track="vjp",
                            tikhonov=tikhonov)


class SPOVSJ(SPO):
    """Native SPO+ forward and loss, its update projected by ``Pi``."""

    def __init__(self, weights, capacity, n_items, lr=1e-1, seed=0,
                 scheduler=False, program="lp", metric="I",
                 omega_inequality=None, omega_equality=1.0, metric_mu=10.0,
                 omega_mu=0.1, thr=INTOPT_PAPER_KNAPSACK_THR, damping=1e-2,
                 tikhonov=0.0, **kwd):
        super().__init__(weights, capacity, n_items, lr, seed, scheduler)
        self.vsj = build_vjp_layer(weights, capacity, n_items, program, metric,
                                   omega_inequality, omega_equality, metric_mu,
                                   omega_mu, thr, damping, tikhonov)

        # M = Q_theta on a VJP arm is a CROSS cell by construction: the native
        # update takes the prior's place and no QP is ever solved, so Q_theta
        # lives only in the correction metric. L starts at the identity for the
        # same reason the explicit cross cells do -- a tril(rand) draw pins the
        # adaptive rows orders of magnitude out of balance at a vertex.
        self._needs_q = (metric == "Q")
        if self._needs_q:
            self.eps = float(kwd.get("eps", 1e-4))
            self.register_buffer("mask", torch.tril(torch.ones(int(n_items), int(n_items), dtype=torch.float64)))
            self.register_buffer("eye", torch.eye(int(n_items), dtype=torch.float64))
            _qi = str(kwd.get("q_init", "identity"))
            if _qi == "identity":
                self.L = nn.Parameter(torch.eye(int(n_items), dtype=torch.float64))
            elif _qi == "optnet":
                self.L = nn.Parameter(torch.tril(torch.rand(int(n_items), int(n_items))).double())
            else:
                raise ValueError("q_init must be identity|optnet, got %r" % (_qi,))
            # Bind once here too: validation and test never call training_step,
            # and the metric closure reads `_q` on every solve.
            self._bind_weight()

    def weight(self) -> torch.Tensor:
        return learned_weight(self.L, self.mask, self.eye, self.eps)

    def _bind_weight(self):
        """Write Q_theta where the metric closure reads it, before the solve."""
        w = self.weight()
        q = w.detach().cpu().numpy()
        self.vsj.solver._q = q
        if isinstance(self.vsj.solver, QP):
            self.vsj.solver.set_q(q)
        return w

    def _weight_term(self, loss, y_raw, weight):
        """dl/dQ = sym[d_z s*^T] with d_z the CORRECTED covector.

        d_z is what reaches the raw cost after _ProjectUpdate's backward, i.e.
        exactly the projected update the arm propagates.
        """
        d_z = torch.autograd.grad(loss, y_raw, retain_graph=True,
                                  create_graph=False)[0].double()
        z = y_raw.detach().double().reshape(-1, y_raw.shape[-1])
        d_z = d_z.reshape(-1, y_raw.shape[-1])
        s = torch.stack([
            torch.as_tensor(np.asarray(self.vsj.solver(z[i].cpu().numpy()),
                                       dtype=np.float64).ravel(),
                            dtype=torch.float64)
            for i in range(z.shape[0])])
        return weight_surrogate(d_z, s, weight)

    def training_step(self, batch, batch_idx):
        x, y, sol = batch
        y_raw = self(x).squeeze()
        weight = self._bind_weight() if self._needs_q else None
        y_hat = _ProjectUpdate.apply(y_raw, self.vsj)
        loss = self.layer(y_hat, y, sol)
        self.log("train_loss", loss, prog_bar=True, on_step=True, on_epoch=True)
        if self._needs_q:
            return loss + self._weight_term(loss, y_raw, weight)
        return loss


class DBBVSJ(DBB):
    """Native blackbox forward and loss, its update projected by ``Pi``."""

    def __init__(self, weights, capacity, n_items, lambda_val=1., lr=1e-1,
                 seed=0, scheduler=False, program="lp", metric="I",
                 omega_inequality=None, omega_equality=1.0, metric_mu=10.0,
                 omega_mu=0.1, thr=INTOPT_PAPER_KNAPSACK_THR, damping=1e-2,
                 tikhonov=0.0, **kwd):
        super().__init__(weights, capacity, n_items, lambda_val, lr, seed,
                         scheduler)
        self.vsj = build_vjp_layer(weights, capacity, n_items, program, metric,
                                   omega_inequality, omega_equality, metric_mu,
                                   omega_mu, thr, damping, tikhonov)

        # M = Q_theta on a VJP arm is a CROSS cell by construction: the native
        # update takes the prior's place and no QP is ever solved, so Q_theta
        # lives only in the correction metric. L starts at the identity for the
        # same reason the explicit cross cells do -- a tril(rand) draw pins the
        # adaptive rows orders of magnitude out of balance at a vertex.
        self._needs_q = (metric == "Q")
        if self._needs_q:
            self.eps = float(kwd.get("eps", 1e-4))
            self.register_buffer("mask", torch.tril(torch.ones(int(n_items), int(n_items), dtype=torch.float64)))
            self.register_buffer("eye", torch.eye(int(n_items), dtype=torch.float64))
            _qi = str(kwd.get("q_init", "identity"))
            if _qi == "identity":
                self.L = nn.Parameter(torch.eye(int(n_items), dtype=torch.float64))
            elif _qi == "optnet":
                self.L = nn.Parameter(torch.tril(torch.rand(int(n_items), int(n_items))).double())
            else:
                raise ValueError("q_init must be identity|optnet, got %r" % (_qi,))
            # Bind once here too: validation and test never call training_step,
            # and the metric closure reads `_q` on every solve.
            self._bind_weight()

    def weight(self) -> torch.Tensor:
        return learned_weight(self.L, self.mask, self.eye, self.eps)

    def _bind_weight(self):
        """Write Q_theta where the metric closure reads it, before the solve."""
        w = self.weight()
        q = w.detach().cpu().numpy()
        self.vsj.solver._q = q
        if isinstance(self.vsj.solver, QP):
            self.vsj.solver.set_q(q)
        return w

    def _weight_term(self, loss, y_raw, weight):
        """dl/dQ = sym[d_z s*^T] with d_z the CORRECTED covector.

        d_z is what reaches the raw cost after _ProjectUpdate's backward, i.e.
        exactly the projected update the arm propagates.
        """
        d_z = torch.autograd.grad(loss, y_raw, retain_graph=True,
                                  create_graph=False)[0].double()
        z = y_raw.detach().double().reshape(-1, y_raw.shape[-1])
        d_z = d_z.reshape(-1, y_raw.shape[-1])
        s = torch.stack([
            torch.as_tensor(np.asarray(self.vsj.solver(z[i].cpu().numpy()),
                                       dtype=np.float64).ravel(),
                            dtype=torch.float64)
            for i in range(z.shape[0])])
        return weight_surrogate(d_z, s, weight)

    def training_step(self, batch, batch_idx):
        x, y, sol = batch
        y_raw = self(x).squeeze()
        weight = self._bind_weight() if self._needs_q else None
        y_hat = _ProjectUpdate.apply(y_raw, self.vsj)
        sol_hat = self.layer(y_hat, y, sol)
        loss = ((sol - sol_hat) * y).sum(-1).mean()
        self.log("train_loss", loss, prog_bar=True, on_step=True, on_epoch=True)
        if self._needs_q:
            return loss + self._weight_term(loss, y_raw, weight)
        return loss


__all__ = ["VSJ", "VSJOptNet", "regret_loss", "SPOVSJ", "DBBVSJ"]
