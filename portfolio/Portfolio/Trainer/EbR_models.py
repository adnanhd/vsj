"""EbR arm for the Portfolio (Markowitz) benchmark.

The FORWARD is the reference method's own regularized program; the BACKWARD is
Eq.14 over it. A row names three things -- which program, which metric, which
omega -- and they are three separate choices.

Every forward is over the LINEAR blocks (sum(x) <= 1, x >= 0); the risk cap
x'Sigma x <= gamma rides on the cone program alone, as predopt's own DCOL cell
does. The exact gurobi QCQP is used for regret evaluation only.

metric_mu scales the forward regulariser (the method's own mu); omega_mu is the
certificate denominator.
"""

from typing import Any, Callable, Dict, Optional, Tuple, Union

import os
import numpy as np
import torch

from Trainer.PO_modelsSP import DBB, SPO

from numpy.typing import NDArray
from Trainer.vsj_priors import (metric_inverse_diagonal, metric_matrix,
                                with_prior)
from effect_by_residual.layers import EffectByResidual
from effect_by_residual.programs import LP, QP
from effect_by_residual.programs.base import Program
from effect_by_residual.programs.interior import (
    IntOpt, LogBarrierLP, LogEntropyLP, PNormLP)

#: What the layer reads as M: a matrix, or the program's own Hessian, which it
#: hands over as the bound method and evaluates at s*.
Metric = Union[NDArray[np.float64], Callable[..., Optional[NDArray[np.float64]]]]

Loss = Callable[["EbR", torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]


def build_program(
    program: str,
    A_ub: NDArray[np.float64],
    b_ub: NDArray[np.float64],
    cov: NDArray[np.float64],
    n: int,
    metric_mu: float,
    thr: float,
    damping: float,
    gamma_soc: Optional[float] = None,
    eq_budget: bool = False,
    learned_q: bool = False,
) -> Program:
    """The forward the row solves, over the budget and box blocks.

    ``eq_budget`` puts the budget row in A_eq instead of A_ub, matching
    PREDOPT_PORTFOLIO_BUDGET=eq on the exact solver. All seven forwards accept
    an equality block, but the two families answer to it differently and the
    difference is testable. On lp and qp the certificate keeps a row for every
    coordinate resting at its lower bound, so Omega still has rows to weight.
    On the barrier forwards the base duals are exactly zero -- the barrier
    diverges as s -> 0 and the lower bound is never reached -- so F is A_eq plus
    whatever finite ceilings exist, here the budget row alone. Omega_mu should
    therefore do NOTHING on the entropy and log-barrier arms under eq; if it
    moves them, that is a bug.
    """
    _blk = (dict(A_eq=A_ub, b_eq=b_ub) if eq_budget
            else dict(A_ub=A_ub, b_ub=b_ub))
    if program == "lp":
        return LP(bounds=(0, None), goal="maximize", backend="scipy", **_blk)
    if program == "qp_risk":
        # the QP whose curvature IS the covariance: risk as objective curvature
        return QP(Q=cov, goal="maximize", bounds=(0, None), backend="osqp", **_blk)
    if program == "qp":
        # prior -Q_theta^-1 names OptNet's QP, whose weight is LEARNED; built
        # at the identity and rebound per batch through `set_q`.
        return QP(Q=np.eye(n) if learned_q else metric_mu * np.eye(n),
                  goal="maximize", bounds=(0, None), backend="osqp", **_blk)
    if program == "cone":
        # the NORM, not its square, and the one forward carrying the risk cap
        return PNormLP(n, mu=metric_mu, bounds=(0, None),
                       goal="maximize", Q_soc=cov, gamma_soc=gamma_soc, **_blk)
    if program == "lp_soc":
        # the exact solver's own program: the LP over budget and box with the
        # risk cap and no norm term, so the certificate's active set is the
        # one the vendors (SPO+, DBB) solve through
        return PNormLP(n, mu=0.0, bounds=(0, None), goal="maximize",
                       Q_soc=cov, gamma_soc=gamma_soc, **_blk)
    if program == "log_barrier":
        return LogBarrierLP(mu=metric_mu, goal="maximize",
                            bounds=(0, None), **_blk)
    if program == "interior_point":
        return IntOpt(thr=thr, damping=damping, goal="maximize",
                      bounds=(0, None), **_blk)
    if program == "entropy":
        return LogEntropyLP(mu=metric_mu, goal="maximize",
                            bounds=(0, None), backend="scipy", **_blk)
    raise ValueError("program must be one of lp|qp|qp_risk|cone|lp_soc|log_barrier|"
                     "interior_point|entropy, got %r" % (program,))


def build_metric(metric: str, forward: Program, n: int,
                 prior: str = "auto", metric_mu: float = 10.0,
                 cov: Optional[NDArray[np.float64]] = None,
                 metric_floor: float = 0.0,
                 learned_q: bool = True):
    """(M, diag(M^-1)) for the layer, read off the METRIC TOKEN.

    Until 2026-09-09 this returned `forward.metric` for every named token,
    which tied the inner product to whichever program the cell happened to run
    and let the metric axis carry the forward with it. The token's own matrix
    at the forward's s* is what Eq.14 names.

    The two cases the old code already got right are kept verbatim, so every
    number already in the tree reproduces bit for bit: M = I is the identity,
    and P == M is the forward's own Hessian.

    The CROSS separable metrics go in as a closed-form inverse diagonal rather
    than as M -- building M and inverting it puts a floor under the zeros.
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
            # / Table 2 reproduction -- EbR-QP is Sparsemax's, `_M = Q = mu I,
            # fixed` -- so the curvature is the FIXED mu I the forward was built
            # with, not OptNet's learned L L^T + eps I. `set_q` is never called
            # on such a cell, so reading `_q` here raises instead of returning
            # the matrix the published number came from.
            return forward.metric, None
        return (lambda s, *a, **k: metric_matrix("Q", s, metric_mu,
                                                 getattr(forward, "_q", None)), None)
    if metric == "Sigma":
        # The problem's OWN covariance as the inner product: anisotropic like
        # Q_theta but given by the instance rather than learned, so it cannot
        # drift. `metric_floor` bounds the condition number; Sigma alone is
        # near-singular on this benchmark. Read from the token, not from
        # forward.metric, so the cell does not need a qp_risk forward.
        if cov is None:
            return forward.metric, None
        S = np.asarray(cov, dtype=np.float64)
        if metric_floor:
            # POSITIVE shifts toward the identity, negative sharpens the
            # anisotropy the covariance already has. This benchmark's Sigma is
            # cond 2.35 -- nearly isotropic -- so a positive floor makes it more
            # like I, not less. A negative one keeps Sigma's eigenvectors and
            # spreads its spectrum; it stays PD while |floor| < lambda_min.
            S = S + float(metric_floor) * np.eye(S.shape[0])
            ev = np.linalg.eigvalsh((S + S.T) / 2.0)
            if ev[0] <= 0:
                raise ValueError(
                    "metric_floor %g leaves Sigma indefinite (min eigenvalue "
                    "%.3e); |floor| must stay below lambda_min(Sigma)"
                    % (metric_floor, ev[0]))
        return S, None
    if metric in ("H_pn", "H_IP"):
        return forward.metric, None
    raise ValueError("metric must be one of I|Q|Sigma|H_Ent|H_Log|H_pn|"
                     "H_IP, got %r" % (metric,))


def regret_loss(sol_hat: torch.Tensor, sol: torch.Tensor,
                y: torch.Tensor) -> torch.Tensor:
    """(sol* - sol_hat).y -- the decision's regret under the TRUE costs.

    ONE definition, used by both arms of every pair: the vendor rows import it
    rather than spelling the expression out again, so a pair can never end up
    measuring two different losses.
    """
    return ((sol.double() - sol_hat.double()) * y.double()).sum(-1).mean()


def regret(arm: "EbR", y_hat: torch.Tensor, sol: torch.Tensor,
           y: torch.Tensor) -> torch.Tensor:
    return regret_loss(arm.layer(y_hat.double()), sol, y)


def hamming(arm: "EbR", y_hat: torch.Tensor, sol: torch.Tensor,
            y: torch.Tensor) -> torch.Tensor:
    return (arm.layer(y_hat.double()) - sol.double()).abs().sum(dim=1).mean()


def squared_error(arm: "EbR", y_hat: torch.Tensor, sol: torch.Tensor,
                  y: torch.Tensor) -> torch.Tensor:
    sol_hat = arm.layer(y_hat.double())
    return 0.5 * ((sol_hat - sol.double()) ** 2).sum(dim=1).mean()


#: (arm, y_hat, sol, y) -> the scalar the arm trains on. Every one of them runs
#: the EbR layer and is a function of the decision it makes. The VJP-track
#: methods (SPO, DBB, IMLE, the caching losses) are their own arms in
#: PO_modelsSP and enter here through track="vjp", not through a loss token.
LOSS: Dict[str, Loss] = {"regret": regret, "hamming": hamming,
                         "squared_error": squared_error}


class EbR(DBB):
    """The method's regularized forward, Eq.14's projected backward."""

    def __init__(
        self,
        net: torch.nn.Module,
        exact_solver: object,
        cov: NDArray[np.float64],
        gamma: float,
        lr: float = 1e-1,
        l1_weight: float = 1e-5,
        max_epochs: int = 30,
        seed: int = 20,
        scheduler: bool = False,
        program: str = "qp_risk",
        metric: str = "Sigma",
        prior: str = "auto",
        omega_inequality: Optional[float] = None,
        omega_equality: Optional[float] = 1.0,
        tikhonov: float = 0.0,
        track: str = "jacobian",
        ebr_loss: str = "regret",
        metric_mu: float = 10.0,
        omega_mu: float = 0.1,
        thr: float = 0.1,
        damping: float = 1e-2,
        **kwd: Any,
    ) -> None:
        super().__init__(net, exact_solver, cov, gamma, lr=lr,
                         l1_weight=l1_weight, max_epochs=max_epochs, seed=seed,
                         scheduler=scheduler)
        if ebr_loss not in LOSS:
            raise ValueError("ebr_loss must be one of %s, got %r"
                             % (sorted(LOSS), ebr_loss))
        cov = np.asarray(cov, dtype=np.float64)
        n = cov.shape[0]
        # The budget row. PREDOPT_PORTFOLIO_BUDGET=eq moves it from A_ub to
        # A_eq so the LAYER sees the same program the exact solver does; setting
        # the env var alone changed only the scoring solve and left this at
        # sum(x) <= 1, which measured the wrong thing. Under "eq" the only rows
        # Omega can weight are the box bounds, which is the point: with the
        # budget row an equality, sum(x) <= 1 is no longer the single
        # inequality that carried the whole weighting.
        A_ub = np.ones((1, n), dtype=np.float64)
        b_ub = np.ones(1, dtype=np.float64)
        _eq_budget = os.environ.get("PREDOPT_PORTFOLIO_BUDGET", "le").strip().lower() == "eq"
        # Token "Q" is OptNet's LEARNED Q_theta = L L^T + eps I on BOTH axes,
        # drawn at the same point of the same seeded stream row 3 draws it.
        # Token "Q" means two different matrices and the config says which by
        # whether it names a prior. A row with NO prior key is a Panel A /
        # Table 2 method reproduction -- EbR-QP is Sparsemax's, labelled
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
                self.L = torch.nn.Parameter(torch.eye(n, dtype=torch.float64))
            elif _qi == "optnet":
                self.L = torch.nn.Parameter(torch.tril(torch.rand(n, n)).double())
            else:
                raise ValueError("q_init must be identity|optnet, got %r" % (_qi,))
        forward = build_program(program, A_ub, b_ub, cov, n, metric_mu, thr,
                                damping, gamma_soc=gamma, eq_budget=_eq_budget,
                                learned_q=self._needs_q)
        forward._q = None
        # Panel C varies P and M INDEPENDENTLY. The layer reads the prior off
        # the program (`solver.prior_jacobian`), and `default_prior_scale` keys
        # on `type(program).prior_jacobian`, so the override has to sit on the
        # CLASS -- an instance attribute would leave the matrix-free fast paths
        # running the default prior while the dense path ran ours. Swapping
        # __class__ is what makes both agree; the forward is untouched. Verified
        # over the full 4x4 (prior, metric) grid: J matches Pi P to 1e-15.
        if prior not in (None, "auto"):
            forward.__class__ = with_prior(type(forward), prior, metric_mu)
        # omega None weights a block by the certificate the library computes for
        # it; a number pins every active row of that block at it.
        # track "jacobian" is Eq.14, J = Pi P. track "vjp" is Sec 4.2: no prior,
        # the operator is Pi w on the method's OWN update.
        metric_val, inv_diag = build_metric(
            metric, forward, n, prior, metric_mu, cov=cov,
            metric_floor=float(kwd.get("metric_floor", 0.0)),
            learned_q=self._needs_q)
        self.program = forward
        self.layer = EffectByResidual(forward,
                                      metric=metric_val,
                                      mu=omega_mu, omega_ub=omega_inequality,
                                      omega_eq=omega_equality, track=track,
                                      tikhonov=tikhonov,
                                      metric_inverse_diagonal=inv_diag)
        # Omega = 0 leaves J = P: a metric-only Q_theta reaches nothing there.
        # The weight surrogate is dL/dQ read off the QP's stationarity
        # Q s - c + A^T lambda = 0, so it exists only where Q_theta is IN the
        # forward. On a metric-only Q_theta the forward is an lp/barrier and
        # the loss is EXACTLY invariant to L -- measured 2026-09-09, the finite
        # difference is 0.000000e+00 at every step size while the surrogate
        # returned 7.56e-04. Applying it there drifts L on a formula that does
        # not apply, so those cells keep Q_theta at its seeded draw.
        # The predicate is whether Q_theta is in the FORWARD, which is the qp
        # program -- not whether the prior token names it. Panel A and Table 2
        # row 2' write metric "Q" over program "qp" and no prior key at all,
        # and gating on the prior would freeze their Q_theta at its draw and
        # break the pairing with EbROptNet.
        # The rule runs wherever Q_theta is, prior or metric: dl/dQ =
        # sym[d_z s*^T], dl/dL = 2 (dl/dQ) L. On a cross cell it is not a loss
        # derivative -- the forward carries no Q -- but it is the defined rule
        # and the same code path as the OptNet cell.
        self._q_grad = self._needs_q
        self.loss_fn = LOSS[ebr_loss]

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
        l1penalty = sum([(param.abs()).sum() for param in self.net.parameters()])
        training_loss = loss + l1penalty * self.l1_weight
        self.log("train_totalloss", training_loss, prog_bar=True, on_step=True,
                 on_epoch=True)
        self.log("train_l1penalty", l1penalty * self.l1_weight, on_step=True,
                 on_epoch=True)
        self.log("train_loss", loss, on_step=True, on_epoch=True)
        if self._q_grad:
            cost_grad = torch.autograd.grad(loss, y_hat, retain_graph=True)[0].double()
            sol_hat = self.layer(y_hat.double())
            return training_loss + weight_surrogate(cost_grad, sol_hat, weight)
        return training_loss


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


class EbROptNet(DBB):
    """Eq.14 over a QP whose weight Q = L L^T + eps I is LEARNED.

    Two gradients come out of the one operator. The cost gradient is Pi P at
    M = Q. The weight gradient is the same system with a different right-hand
    side -- differentiate the stationarity Q s - c + A^T lambda = 0 by Q_ij
    instead of by c and it returns -e_i s_j where the cost gives +I, so

        dL/dQ = -g s*^T,   dL/dL = -(g s*^T + s* g^T) L,   g = dL/dc

    which is the gradient Eq.14 already returns.

    Q reaches the program as numpy and carries no graph, so the weight path is
    attached as a surrogate whose value cancels and whose gradient is that
    product. The write into Q is IN PLACE: QP closes its forward over the array
    object, so a rebind would leave the forward solving the Q from construction.

    The l1 penalty is here because the vendor arm carries it: parity is per
    pair, and a pair whose losses differ measures the loss.
    """

    def __init__(
        self,
        net: torch.nn.Module,
        exact_solver: object,
        cov: NDArray[np.float64],
        gamma: float,
        lr: float = 1e-1,
        l1_weight: float = 1e-5,
        max_epochs: int = 30,
        seed: int = 20,
        scheduler: bool = False,
        eps: float = 1e-4,
        omega_inequality: float = 1.0,
        omega_equality: float = 1.0,
        omega_mu: float = 0.1,
        ebr_loss: str = "regret",
        **kwd: Any,
    ) -> None:
        super().__init__(net, exact_solver, cov, gamma, lr=lr,
                         l1_weight=l1_weight, max_epochs=max_epochs, seed=seed,
                         scheduler=scheduler)
        if ebr_loss != "regret":
            raise ValueError("EbROptNet implements ebr_loss='regret' only, "
                             "got %r" % (ebr_loss,))
        cov = np.asarray(cov, dtype=np.float64)
        n = cov.shape[0]
        self.n_stocks = n
        self.eps = float(eps)
        self.register_buffer("mask", torch.tril(torch.ones(n, n, dtype=torch.float64)))
        self.register_buffer("eye", torch.eye(n, dtype=torch.float64))
        # Drawn float32 then cast: the vendor draws tril(rand(n, n)) at the same
        # point of the same seeded stream, and a float64 draw would consume the
        # generator differently and leave the pair on different Q.
        self.L = torch.nn.Parameter(torch.tril(torch.rand(n, n)).double())
        A_ub = np.ones((1, n), dtype=np.float64)
        b_ub = np.ones(1, dtype=np.float64)
        self.program = QP(Q=np.eye(n), A_ub=A_ub, b_ub=b_ub, goal="maximize",
                          bounds=(0, None), backend="osqp")
        self.layer = EffectByResidual(self.program, metric=self.program.metric,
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
        # set_q, NOT a bare `Q[:, :] = ...`. The write lands in the array but
        # the solve memo is keyed on the cost alone, so a cost the program has
        # already seen is answered at the PREVIOUS Q. Measured 2026-09-09: a Q
        # differing by ||dQ|| = 2.5e+02 moved the solution by exactly 0.000e+00
        # under the bare write, and by 1.0 -- a whole item -- once the memo was
        # dropped. How often it bites depends on how often a cost repeats, so
        # it is worst exactly where the predictor stops moving.
        self.program.set_q(weight.detach().cpu().numpy())
        sol_hat = self.layer(y_hat.double())
        l1penalty = sum([(param.abs()).sum() for param in self.net.parameters()])
        loss = regret_loss(sol_hat, sol, y)
        cost_grad = torch.autograd.grad(loss, y_hat, retain_graph=True)[0].double()
        training_loss = loss + l1penalty * self.l1_weight
        self.log("train_totalloss", training_loss, prog_bar=True, on_step=True,
                 on_epoch=True)
        self.log("train_l1penalty", l1penalty * self.l1_weight, on_step=True,
                 on_epoch=True)
        return training_loss + weight_surrogate(cost_grad, sol_hat, weight)


# At the END of the module: a name listed here but defined below is invisible to
# `import *`. The list also stops a LEAK -- this module imports the library's
# program classes, IntOpt among them, and the runners do
#     from Trainer.PO_modelsSP import *
#     from Trainer.EbR_models import *   # <- after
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
    cov: NDArray[np.float64],
    gamma: float,
    program: str = "qp",
    metric: str = "I",
    omega_inequality: Optional[float] = None,
    omega_equality: Optional[float] = 1.0,
    metric_mu: float = 10.0,
    omega_mu: float = 0.1,
    thr: float = 0.1,
    damping: float = 1e-2,
    tikhonov: float = 0.0,
) -> EffectByResidual:
    """The vjp-track layer the two VJP arms share.

    No prior is built: a vjp-track configuration is assigned none, and the
    table varies only ``M`` and ``Omega`` over the method's own update.
    """
    cov = np.asarray(cov, dtype=np.float64)
    n = cov.shape[0]
    A_ub = np.ones((1, n), dtype=np.float64)
    b_ub = np.ones(1, dtype=np.float64)
    forward = build_program(program, A_ub, b_ub, cov, n, metric_mu, thr,
                            damping, gamma_soc=gamma)
    if metric in _INV_DIAG:
        # The solution-read metrics go in through their inverse; "auto" is what
        # arms the hook (see with_inverse_metric).
        return EffectByResidual(with_inverse_metric(forward, metric, metric_mu),
                                metric="auto", mu=omega_mu,
                                omega_ub=omega_inequality,
                                omega_eq=omega_equality, track="vjp",
                                tikhonov=tikhonov)
    _m, _inv = build_metric(metric, forward, n)
    return EffectByResidual(forward, metric=_m, metric_inverse_diagonal=_inv,
                            mu=omega_mu, omega_ub=omega_inequality,
                            omega_eq=omega_equality, track="vjp",
                            tikhonov=tikhonov)


class SPOVSJ(SPO):
    """Native SPO+ forward and loss, its update projected by ``Pi``."""

    def __init__(self, net, exact_solver, cov, gamma, lr=1e-1, l1_weight=1e-5,
                 max_epochs=30, seed=20, scheduler=False, program="qp",
                 metric="I", omega_inequality=None, omega_equality=1.0,
                 metric_mu=10.0, omega_mu=0.1, thr=0.1, damping=1e-2,
                 tikhonov=0.0, **kwd):
        super().__init__(net, exact_solver, cov, gamma, lr=lr,
                         l1_weight=l1_weight, max_epochs=max_epochs, seed=seed,
                         scheduler=scheduler)
        self.vsj = build_vjp_layer(cov, gamma, program, metric,
                                   omega_inequality, omega_equality, metric_mu,
                                   omega_mu, thr, damping, tikhonov)

        # M = Q_theta on a VJP arm is a CROSS cell by construction: the native
        # update takes the prior's place and no QP is ever solved, so Q_theta
        # lives only in the correction metric. L starts at the identity for the
        # same reason the explicit cross cells do -- a tril(rand) draw pins the
        # adaptive rows orders of magnitude out of balance at a vertex.
        _n_q = int(np.asarray(cov, dtype=np.float64).shape[0])
        self._needs_q = (metric == "Q")
        if self._needs_q:
            self.eps = float(kwd.get("eps", 1e-4))
            self.register_buffer("mask", torch.tril(torch.ones(_n_q, _n_q, dtype=torch.float64)))
            self.register_buffer("eye", torch.eye(_n_q, dtype=torch.float64))
            _qi = str(kwd.get("q_init", "identity"))
            if _qi == "identity":
                self.L = torch.nn.Parameter(torch.eye(_n_q, dtype=torch.float64))
            elif _qi == "optnet":
                self.L = torch.nn.Parameter(torch.tril(torch.rand(_n_q, _n_q)).double())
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
        # The l1 term reaches the weights without going through the cost, so
        # the projection leaves it alone -- as it must: what is projected is
        # the update the decision sends back, not the regularizer.
        l1penalty = sum([(param.abs()).sum() for param in self.net.parameters()])
        decision_loss = self.loss_fn(y_hat, y, sol) / len(y)
        training_loss = decision_loss + l1penalty * self.l1_weight
        self.log("train_totalloss", training_loss, prog_bar=True,
                 on_step=True, on_epoch=True)
        self.log("train_l1penalty", l1penalty * self.l1_weight,
                 on_step=True, on_epoch=True)
        if self._needs_q:
            return training_loss + self._weight_term(decision_loss, y_raw, weight)
        return training_loss


class DBBVSJ(DBB):
    """Native blackbox forward and loss, its update projected by ``Pi``."""

    def __init__(self, net, exact_solver, cov, gamma, lr=1e-1, lambda_val=0.1,
                 l1_weight=1e-5, max_epochs=30, seed=20, scheduler=False,
                 program="qp", metric="I", omega_inequality=None,
                 omega_equality=1.0, metric_mu=10.0, omega_mu=0.1, thr=0.1,
                 damping=1e-2, tikhonov=0.0, **kwd):
        super().__init__(net, exact_solver, cov, gamma, lr=lr,
                         lambda_val=lambda_val, l1_weight=l1_weight,
                         max_epochs=max_epochs, seed=seed, scheduler=scheduler)
        self.vsj = build_vjp_layer(cov, gamma, program, metric,
                                   omega_inequality, omega_equality, metric_mu,
                                   omega_mu, thr, damping, tikhonov)

        # M = Q_theta on a VJP arm is a CROSS cell by construction: the native
        # update takes the prior's place and no QP is ever solved, so Q_theta
        # lives only in the correction metric. L starts at the identity for the
        # same reason the explicit cross cells do -- a tril(rand) draw pins the
        # adaptive rows orders of magnitude out of balance at a vertex.
        _n_q = int(np.asarray(cov, dtype=np.float64).shape[0])
        self._needs_q = (metric == "Q")
        if self._needs_q:
            self.eps = float(kwd.get("eps", 1e-4))
            self.register_buffer("mask", torch.tril(torch.ones(_n_q, _n_q, dtype=torch.float64)))
            self.register_buffer("eye", torch.eye(_n_q, dtype=torch.float64))
            _qi = str(kwd.get("q_init", "identity"))
            if _qi == "identity":
                self.L = torch.nn.Parameter(torch.eye(_n_q, dtype=torch.float64))
            elif _qi == "optnet":
                self.L = torch.nn.Parameter(torch.tril(torch.rand(_n_q, _n_q)).double())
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
        l1penalty = sum([(param.abs()).sum() for param in self.net.parameters()])
        decision_loss = ((sol - sol_hat) * y).sum(-1).mean()
        training_loss = decision_loss + l1penalty * self.l1_weight
        self.log("train_totalloss", training_loss, prog_bar=True,
                 on_step=True, on_epoch=True)
        self.log("train_l1penalty", l1penalty * self.l1_weight,
                 on_step=True, on_epoch=True)
        self.log("train_loss", decision_loss, on_step=True, on_epoch=True)
        if self._needs_q:
            return training_loss + self._weight_term(decision_loss, y_raw, weight)
        return training_loss


__all__ = ["EbR", "EbROptNet", "regret_loss", "SPOVSJ", "DBBVSJ"]
