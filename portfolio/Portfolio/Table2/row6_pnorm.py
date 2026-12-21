"""Row 6 -- Second-order-cone (pnorm) regularization, predopt's DCOL.

    TRIPLE  (P, M, Omega) = (-H_pn^-1, H_pn, I)
    OMEGA the cell runs: adaptive, omega_inequality=cert with omega_mu=1e-4

    H_pn = (mu/||s||)(I - s_hat s_hat')

||s|| is homogeneous of degree one, so H_pn s_hat = 0: the curvature is singular
along s, H_R > 0 fails, and -H_pn^-1 does not exist. ``PNormLP.metric`` returns
H_pn + mu I, the row's own mu.

THIS IS THE ONE ROW THAT CARRIES THE RISK CONE. predopt's DCOL cell keeps
x' Sigma x <= gamma in its training forward, and the VSJ twin carries it too --
as a TANGENT row 2 Sigma s*, which moves with the solution and so cannot live in
the blocks fixed at construction. Without it the two arms differ exactly on the
instances where the cap binds.

TRIPLE AND OMEGA DISAGREE, on purpose. At Omega = I every kept row takes d_i = 0
and F comes out 52 x 50 at rank 50 -- 50 box rows, the budget, the cone tangent
-- so the hard block spans R^50 and Pi is EXACTLY zero: the arm trains on
nothing wherever the solve has a live solution. The cell therefore runs the
adaptive weighting, which is this paper's own proposal and not what the
published method does. ``vsj_strict`` is the paper's own setting, kept so the
difference can be measured rather than argued.

AND THE SOLVE IS AT THE ORIGIN ALMOST EVERYWHERE. On the shipped data the
optimum is x* = 0 on 95.6% of the deg-16 test split (439 of 10000 instances have
a non-zero optimum; at deg 4, none do), because returns are negative almost
everywhere. mu ||x||_2 is not twice differentiable at the origin, so this row's
hypotheses fail on most of the benchmark whatever Omega is.
"""
from Trainer.PO_modelsSP import baseline
from Trainer.optimizer_module import cvxsolver
from Trainer.EbR_models import EbR
from ._common import blocks


# predopt's OWN DCOL cell, copied here VERBATIM from ``Trainer.PO_modelsSP`` so
# this row is one file. Not a rewrite: the body below is upstream's, sign and
# commented-out block included. Its loss reads ``(sol_hat - sol) . y`` where
# every arm written for this table reads ``(sol - sol_hat) . y`` -- that is
# upstream's, it is what the frozen row 6 vendor number was produced with, and
# it is not corrected here.
class DCOL(baseline):
    '''
    Implementation of
    Differentiable Convex Optimization Layers
    '''
    def __init__(self,net,exact_solver,cov, gamma, lr=1e-1, l1_weight=1e-5,max_epochs=30, seed=20,mu=0.1,regularizer='quadratic', scheduler= False,**kwd):
        super().__init__(net,exact_solver, cov, gamma, lr, l1_weight,max_epochs, seed, scheduler)
        self.layer = cvxsolver( cov=cov, gamma=gamma,  mu=mu, regularizer=regularizer)
    def training_step(self, batch, batch_idx):
   
        x,y, sol = batch
        y_hat =  self(x).squeeze()
        loss = 0
        l1penalty = sum([(param.abs()).sum() for param in self.net.parameters()])

        sol_hat = self.layer.solution(y_hat)
        training_loss =  ((sol_hat - sol)*y).sum(-1).mean() + l1penalty * self.l1_weight

        # for ii in range(len(y)):
        #     sol_hat = self.layer.shortest_pathsolution(y_hat[ii])
        #     ### The loss is regret but c.dot(y) is constant so need not to be considered
        #     loss +=  (sol_hat ).dot(y[ii])
 
        # training_loss=  loss/len(y)  + l1penalty * self.l1_weight
        self.log("train_totalloss",training_loss, prog_bar=True, on_step=True, on_epoch=True, )
        self.log("train_l1penalty",l1penalty * self.l1_weight,  on_step=True, on_epoch=True, )
        self.log("train_loss",loss/len(y),  on_step=True, on_epoch=True, )
        return training_loss 


PROGRAM = "cone"
PRIOR   = "-H_pn^-1"
METRIC  = "H_pn"
OMEGA   = None   # adaptive: omega_ub unset, D = (r + mu)/lambda
TRIPLE  = (PRIOR, METRIC, OMEGA)


def vendor(net, exact_solver, cov, gamma, *, mu=1.0, **kw):
    """predopt's own DCOL cell: cvxsolver with the quadratic regulariser, which
    is ``mu*cp.pnorm(x, p=2)`` -- the norm, not its square -- and which keeps
    the risk cone."""
    return DCOL(net, exact_solver, cov=cov, gamma=gamma, mu=mu,
                regularizer="quadratic", **kw)


def vsj(net, exact_solver, cov, gamma, *, metric_mu=1.0, omega_mu=1e-4, **kw):
    """As the cell runs it: adaptive weighting, so omega_ub is left unset."""
    return EbR(net, exact_solver, cov=cov, gamma=gamma, program=PROGRAM, metric=METRIC,
               metric_mu=metric_mu, omega_mu=omega_mu, **kw)


def vsj_strict(net, exact_solver, cov, gamma, *, metric_mu=1.0, **kw):
    """The TRIPLE's weighting. Measured: Pi is exactly zero on the instances
    that have a live solution."""
    return EbR(net, exact_solver, cov=cov, gamma=gamma, program=PROGRAM, metric=METRIC,
               metric_mu=metric_mu, omega_inequality=OMEGA, **kw)
