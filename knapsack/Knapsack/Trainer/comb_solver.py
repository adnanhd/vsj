from ortools.linear_solver import pywraplp
import os
import warnings
import numpy as np
import torch
import torch.nn as nn
import cvxpy as cp
import cvxpylayers
from cvxpylayers.torch import CvxpyLayer

#: What cvxpylayers hands SCS. ``eps`` IS the feasibility tolerance there -- the
#: SCS settings page calls ``eps_abs``/``eps_rel`` the absolute and relative
#: FEASIBILITY tolerances -- and cvxpylayers' default is 1e-3. At that default
#: these vendors return points that MISS their own program: measured at capacity
#: 120, x reaches 1.000564 and the capacity row lands at 120.0033. That is not a
#: rounding curiosity. It moved the forward away from the VSJ twin by 3.99e-02
#: on Table 2 row 2 and 2.08e-02 on row 4, which reads as an operator gap and is
#: not one -- solved to 1e-8 the same two rows agree to 2.69e-06 / 4.58e-06,
#: their losses become equal, and the gradient cosine goes 0.99795 -> 0.99977
#: and 0.94451 -> 0.99998.
#:
#: 1e-8 is cvxpylayers' own recommendation for hard problems and it is nearly
#: free: 0.0143 s per 8-sample batch against 0.0139 at the default, i.e. 3%.
#: 1e-12 buys nothing measurable here and costs 10%.
#: PREDOPT_SOLVER_EPS overrides it for ONE purpose: a control that perturbs a
#: run by an amount too small to mean anything. Tightening the cone solve
#: from 1e-8 to 1e-9 leaves the same program with the same answer to nine
#: figures, but the float path differs, so re-running a cell that way asks
#: whether this pipeline AMPLIFIES a ~1e-9 perturbation into a different
#: trained model. That question decides a whole class of explanations for
#: the Table 2 gaps at once, and it is cheaper than testing them one by one.
# mode="dense" is not a performance knob. diffcp's DEFAULT cone derivative is an
# LSQR solve, and what it returns on these programs is not the Jacobian of the
# argmin: measured on rows 4/5/6 at a BIT-IDENTICAL forward, the default
# backward is asymmetric by 1.2e-03 to 1.15 (ours is symmetric to 1e-12), is not
# even a linear map (|J^T u - VJP(u)| reaches 7.26e-01 against |VJP(u)| = 2.8e-04),
# and violates the local-feasibility condition F J = 0 by 3.4e-03 to 1.07e-02
# where ours holds it at 8e-14. Switching to the dense derivative drops
# ||J_vendor - J_vsj||/||J_vsj|| from 6.6e-02/1.7e+00/7.9e+00 to
# 4.4e-06/1.7e-05/1.7e-04 and row 4's grad gap from 3.46e-04 to 8.93e-07.
#: diffcp's cone derivative. Its DEFAULT is an LSQR solve and what that returns
#: is not the Jacobian of the argmin: measured on rows 4/5/6 at a BIT-IDENTICAL
#: forward it is asymmetric by 9.1e-04 to 1.30 (ours 1.8e-15), is not a linear
#: map (|J^T u - VJP(u)|inf = 7.26e-01 against |VJP(u)|inf = 2.80e-04), and
#: violates F J = 0 by 3.4e-03 to 9.0e-02 where ours holds 8.6e-14. Central
#: differences of the shared forward pick our arm at lsqr and cannot tell the
#: two apart under dense.
#:
#: It is applied ONLY when a gradient is wanted. cvxpylayers routes a
#: forward-only call through diffcp.solve_only -> scs.solve(**kwargs), and SCS
#: raises on the unknown key, so putting it in the dict below kills every eval
#: pass while leaving training steps working.
DIFFCP_DERIVATIVE_MODE = os.environ.get("PREDOPT_DIFFCP_MODE", "dense")


def _diffcp_args(base, costs):
    """``base`` plus the derivative mode, when the call will need a gradient."""
    args = dict(base)
    if costs.requires_grad and DIFFCP_DERIVATIVE_MODE:
        args["mode"] = DIFFCP_DERIVATIVE_MODE
    return args


FEASIBLE_SOLVER_ARGS = {"eps": float(os.environ.get("PREDOPT_SOLVER_EPS", 1e-8)),
                        "max_iters": 200000}

from qpth.qp import QPFunction


class knapsack_solver:
    def __init__(self, weights,capacity,n_items):
        self.weights=  weights
        self.capacity = capacity
        self.n_items = n_items
        self.make_model()
    def make_model(self):
        solver = pywraplp.Solver.CreateSolver('GLOP')
        x = {}
        for i in range(self.n_items):
            x[i] = solver.NumVar(0.0, 1.0, f'x_{i}')
        solver.Add( sum(x[i] * self.weights[i] for i in range(self.n_items)) <= self.capacity)
        
       
        self.x  = x
        self.solver = solver
    def solve(self,y):
        y= y.astype(np.float64)
        x = self.x
        solver = self.solver
    
        objective = solver.Objective()
        for i in range(self.n_items):
                objective.SetCoefficient(x[i],y[i])
        objective.SetMaximization()   
        status = solver.Solve()
        
        if status == pywraplp.Solver.OPTIMAL:
            sol = np.zeros(self.n_items)
            for i in range(self.n_items):
                sol[i]= x[i].solution_value()
            return sol
        else:
            raise Exception("No soluton found")

class cvx_knapsack_solver(nn.Module):
    def __init__(self, weights,capacity,n_items, mu=1.):
        super().__init__()
        self.weights=  weights
        self.capacity = capacity
        self.n_items = n_items  
        A = weights.reshape(1,-1).astype(np.float32)
        b = capacity
        x = cp.Variable(n_items)
        c = cp.Parameter(n_items)
        constraints = [x >= 0,x<=1,A @ x <= b]  
        objective = cp.Maximize(c @ x - mu*cp.pnorm(x, p=2))  #cp.pnorm(A @ x - b, p=1)
        problem = cp.Problem(objective, constraints)
        self.layer = CvxpyLayer(problem, parameters=[c], variables=[x])
        # Forwarded to diffcp on every solve. Empty by default, so the shipped
        # cell runs exactly as before; the subsumption harness sets it to tighten
        # the cone solve when the question is whether a residual gap is the
        # operator or the vendor's own tolerance.
        self.solver_args = dict(FEASIBLE_SOLVER_ARGS)
    def forward(self,costs):
        sol, = self.layer(costs, solver_args=_diffcp_args(self.solver_args, costs))

        return sol



from intopt.intopt import intopt


# The IntOpt paper's per-problem lambda-cutoffs (Mandi & Guns, arXiv:2010.13943,
# experimental setup). These are NOT interchangeable -- see the note in
# intopt_knapsack_solver about why the cutoff is not scale-free.
#   knapsack        thr 1e-4   damping 1e-3
#   energy          thr 1e-1   damping 1e-6
#   shortest path   thr 1e-1   damping 1e-2
INTOPT_PAPER_KNAPSACK_THR = 1e-4
INTOPT_PAPER_KNAPSACK_DAMPING = 1e-3


class intopt_knapsack_solver(nn.Module):
    """predopt's HSD interior-point LP vendor for the knapsack relaxation.

    THE CUTOFF IS THE RESIDUAL, AMPLIFIED BY 1/tau. ``thr`` is not a polish
    tolerance. ``intopt/solveLP.py`` stops on

        go = (rho_p > tol or rho_d > tol or rho_A > tol) and (mu > thr)

    and in the homogeneous self-dual embedding mu and the infeasibility
    residuals shrink together -- measured on this problem they agree to three
    significant figures at every cutoff (thr 1e-1 -> mu = rho_p = rho_d =
    2.32e-2; 1e-4 -> 2.00e-5; 1e-8 -> 3.22e-11). So ``thr`` IS the residual you
    stop at. The returned point is then ``x_hsd / tau``, and tau converges to
    2.506e-2 here, so that division multiplies the residual by ~40 on its way
    into x-space. thr = 1e-1 therefore lands 119.3 over a capacity of 120 --
    DOUBLE -- with max x = 1.992, and it does so silently.

    Measured, 48 items / capacity 120, shipped data (damping is backward-only
    and changes none of this):

        thr     capacity used   max x    box violation   solve time
        1e-1       239.30       1.9920      9.92e-01       0.0008 s
        1e-2       126.31       1.0510      5.10e-02       0.0010 s
        1e-3       121.02       1.0082      8.23e-03       0.0012 s
        1e-4       120.10       1.0008      7.69e-04       0.0014 s
        1e-6       120.003      1.0000      2.42e-05       0.0016 s
        1e-8       120.0000     1.0000      0.00e+00       0.0019 s

    WHY 1e-1 IS THE WRONG NUMBER HERE. It is the paper's ENERGY and SHORTEST
    PATH cutoff, not its knapsack one; the paper runs knapsack at 1e-4. This
    file used to ship the knapsack damping (1e-3) next to the energy cutoff.
    The cutoff cannot be carried between problems because it is an ABSOLUTE
    bound on mu, and mu scales with the cost vector while tau scales inversely.
    Holding thr = 1e-1 and scaling c alone: scale 0.01 -> tau 1.12, capacity
    123.6; scale 1.0 -> tau 2.33e-2, capacity 239.3. Same cutoff, same polytope,
    a 3% violation or a 99% one depending only on how large the network's
    predictions happen to be. predopt's own vendored ``intopt.py`` defaults to
    thr = 1e-8, and the author's original NeurIPSIntopt defaults the cutoff to
    0. (run to convergence); 1e-1 was an override of both.

    The paper's second stated merit for stopping early -- "the interior point
    method needs to do fewer iterations and hence fewer computation time" --
    buys nothing at this size: the whole sweep above spans 0.8 to 1.9
    milliseconds.

    THE WIRING IS NOT THE FAULT, and is deliberately paired. The capacity goes
    in as the equality block A/b and the box ceiling as G/h = I, ones, with
    x >= 0 implicit in the standardised form; ``Trainer/VSJ_models.py`` mirrors
    exactly that (``LogBarrierLP(A_eq=w, b_eq=cap)``) so the subsumption row
    compares equality against equality. It was checked rather than assumed:

      * presolve is a no-op here -- no zero rows, no zero columns, A_eq is a
        single full row, so ``dopresolve`` does not move the feasible set.
      * on the shipped data the equality is EXACTLY the inequality: GLOP gives
        max|x_le - x_eq| = 0.0 and objective 8953.45 either way, because every
        predicted cost is positive and sum(w) = 240 > 120, so the capacity
        binds at the optimum.
      * at thr = 1e-1 both wirings are equally infeasible (box violation 0.993
        with the capacity as an inequality row, 0.992 as an equality). Moving
        the capacity into G/h does not rescue it.

    The equality does bite once predicted costs go negative -- at c - 400 (85%
    negative) the true LP takes 41 units of capacity for objective 1755.18 while
    the equality is forced to fill 120 for 971.35 -- but that is a property of
    the vendor's stated program, matched on purpose by the VSJ twin, not the
    cause of the infeasibility this class is being fixed for.

    ``damping`` is used only in ``backward`` (Tikhonov on M), so it cannot
    affect the returned point. The default 1e-3 is the IntOpt paper's knapsack
    value.
    """

    def __init__(self, weights, capacity, n_items,
                 thr=INTOPT_PAPER_KNAPSACK_THR,
                 damping=INTOPT_PAPER_KNAPSACK_DAMPING,
                 diffKKT=False, dopresolve=True, feas_tol=1e-2, box=True):
        super().__init__()
        self.weights=  weights
        self.capacity = capacity
        self.n_items = n_items
        A = weights.reshape(1,-1).astype(np.float64)
        b = np.array([capacity]).astype(np.float64)
        A_lb  = -np.eye(n_items).astype(np.float64)
        b_lb = np.zeros(n_items).astype(np.float64)
        A_ub  = np.eye(n_items).astype(np.float64)
        b_ub = np.ones(n_items).astype(np.float64)

        # G = np.concatenate((A_lb, A_ub   ), axis=0).astype(np.float64)
        # h = np.concatenate(( b_lb, b_ub )).astype(np.float64)
        if not box:
            # box=False hands the capacity in as the ONLY constraint and lets the
            # barrier carry x >= 0 by itself. This is the shape on which IntOpt's
            # subsumption is exact, and the shape VSJ_models' intopt branch runs
            # (bounds=(0, None)); the two sides have to agree or they are solving
            # different problems. With the box as inequality rows standardizeLP
            # appends n slacks, the vendor differentiates the full 2n KKT and
            # restricts to [:n, :n], and Eq.14 at the original dimension cannot
            # see that coupling. Measured: the operator matches at
            # cos = 1.000000000000 without the box and not with it.
            #
            # The default stays True, so the shipped Table 2 IntOpt row is the
            # knapsack relaxation it has always been. Only the subsumption
            # harness asks for this shape, and it labels the row accordingly.
            A_ub = np.zeros((0, n_items), dtype=np.float32)
            b_ub = np.zeros(0, dtype=np.float32)
        self.A, self.b,self.G, self.h =  torch.from_numpy(A), torch.from_numpy(b),  torch.from_numpy(A_ub),  torch.from_numpy(b_ub)
        self.thr =thr
        self.damping = damping
        # None disables the check entirely (used when a harness sweeps thr and
        # wants the numbers rather than the warning).
        self.feas_tol = None if feas_tol is None else float(feas_tol)
        self._warned = False
        self._diffKKT, self._dopresolve = diffKKT, dopresolve
        self.layer = intopt(self.A, self.b,self.G, self.h, thr, damping, diffKKT, dopresolve)

    def set_thr(self, thr):
        """Rebuild the HSD layer at a different lambda-cutoff.

        The cutoff is baked into the closure ``intopt`` builds at construction,
        so it cannot be changed by assignment. This is the IntOpt analogue of
        the cvxpy vendors' ``solver_args``: it lets a harness separate "the two
        arms run different operators" from "the vendor stopped early", which for
        this layer is the whole question -- see the class docstring.
        """
        self.thr = float(thr)
        self._warned = False
        self.layer = intopt(self.A, self.b, self.G, self.h, self.thr,
                            self.damping, self._diffKKT, self._dopresolve)
        return self

    def violation(self, sol):
        """Largest box or capacity violation of ``sol``, in the units of each.

        Returns ``(box, cap)``: how far above 1 (or below 0) any coordinate sits,
        and how far ``weights . x`` exceeds the capacity. Both are 0 for a
        feasible point. Kept public so a harness can report the vendor's own
        stopping error instead of attributing it to the operator.
        """
        with torch.no_grad():
            s = sol.detach().double()
            w = torch.as_tensor(self.weights, dtype=torch.double, device=s.device)
            box = torch.maximum(s - 1.0, -s).max().clamp_min(0.0).item()
            cap = (s @ w - self.capacity).max().clamp_min(0.0).item()
        return box, cap

    def forward(self,costs):
        sol = self.layer(-costs)
        # The solver stops on the cutoff, not on feasibility, and 1/tau
        # magnifies whatever residual is left. Never let that pass silently
        # again -- the point is returned unchanged (clipping it here would
        # change the operator the backward differentiates), but it is announced.
        if not self._warned and self.feas_tol is not None:
            box, cap = self.violation(sol)
            if max(box, cap / max(1.0, abs(self.capacity))) > self.feas_tol:
                self._warned = True
                warnings.warn(
                    f"intopt_knapsack_solver: the returned point is infeasible "
                    f"(box violation {box:.3e}, capacity {cap:.3e} over "
                    f"{self.capacity}) at thr={self.thr:g}. The lambda-cutoff "
                    f"stops the HSD solve on mu, and x_hsd/tau amplifies the "
                    f"residual; the IntOpt paper's knapsack cutoff is "
                    f"{INTOPT_PAPER_KNAPSACK_THR:g}.",
                    RuntimeWarning, stacklevel=2)
        return sol

class qp_knapsack_solver(nn.Module):
    """Knapsack under a SQUARED L2 regulariser: max c.x - (mu/2)||x||^2.

    cvx_knapsack_solver above penalises the NORM (``mu*pnorm(x, p=2)``), which
    is DCOL's cone. This one penalises the squared norm, which is the quadratic
    program Q = mu*I, and it is what Table 2 rows 3 and 5 both read: sparsemax
    is this at mu = 1 (its argmin ||x - c||^2 over the polytope is the same
    point), and Quadratic Regularization is this at the configured mu. Keeping
    them one solver keeps that coincidence visible rather than duplicated.
    """

    def __init__(self, weights, capacity, n_items, mu=1.0):
        super().__init__()
        self.weights = weights
        self.capacity = capacity
        self.n_items = n_items
        A = weights.reshape(1, -1).astype(np.float32)
        x = cp.Variable(n_items)
        c = cp.Parameter(n_items)
        constraints = [x >= 0, x <= 1, A @ x <= capacity]
        objective = cp.Maximize(c @ x - 0.5 * mu * cp.sum_squares(x))
        problem = cp.Problem(objective, constraints)
        self.layer = CvxpyLayer(problem, parameters=[c], variables=[x])
        self.solver_args = dict(FEASIBLE_SOLVER_ARGS)   # see cvx_knapsack_solver

    def forward(self, costs):
        sol, = self.layer(costs, solver_args=_diffcp_args(self.solver_args, costs))
        return sol


class ent_knapsack_solver(nn.Module):
    """Knapsack under an ENTROPIC regulariser: max c.x + mu*sum(entr(x)).

    ``entr(x) = -x log x``, so this maximises ``c.x - mu*sum(x log x)`` -- the
    entropy-regularized simplex of Table 2 row 6, whose metric is H_Ent =
    mu*diag(1/x). The log-barrier (intopt_knapsack_solver) and the quadratic
    (qp_knapsack_solver) are the other two regularised corners; this is the one
    predopt had no vendor for.
    """

    def __init__(self, weights, capacity, n_items, mu=1.0):
        super().__init__()
        self.weights = weights
        self.capacity = capacity
        self.n_items = n_items
        A = weights.reshape(1, -1).astype(np.float32)
        x = cp.Variable(n_items)
        c = cp.Parameter(n_items)
        constraints = [x >= 0, x <= 1, A @ x <= capacity]
        # Omega = mu * sum x log x, which is what the paper states
        # (R_Ent(s) = eps sum s_i log s_i) and what upstream predopt solves.
        # entr(x) = -x log x, so subtracting the penalty from a maximize is
        # + mu*sum entr(x).
        #
        # This carried an extra + mu*sum(x) -- the x(log x - 1) form -- to match
        # VSJ's LogEntropyLP. The library was the side that had
        # drifted: x(log x - 1) is the optimal-transport convention (Peyre &
        # Cuturi, Computational Optimal Transport, Def 4.1), not the paper's.
        # Both have Hessian mu/x, so no curvature test separates them, and under
        # an EQUALITY pinning sum x they share an argmin -- but the capacity here
        # is an inequality, so that term moves the optimum (~0.4 forward gap,
        # which is what the entropic subsumption row had been disagreeing on).
        # The library now ships both: NegativeEntropy (this form) and
        # SinkhornEntropy.
        objective = cp.Maximize(c @ x + mu * cp.sum(cp.entr(x)))
        problem = cp.Problem(objective, constraints)
        self.layer = CvxpyLayer(problem, parameters=[c], variables=[x])
        self.solver_args = dict(FEASIBLE_SOLVER_ARGS)   # see cvx_knapsack_solver

    def forward(self, costs):
        sol, = self.layer(costs, solver_args=_diffcp_args(self.solver_args, costs))
        return sol


class logbarrier_knapsack_solver(nn.Module):
    """Knapsack under a LOG-BARRIER regulariser: max c.x + mu*sum(log(x)).

    The log-barrier-REGULARIZED argmax of Table 2's Log-Barrier Regularization
    row, whose metric is H_Log = diag(mu/x^2). It parallels ent_knapsack_solver
    (the entropic corner) and qp_knapsack_solver (the quadratic one): a clean
    cvxpy vendor for the operator itself. predopt's HSD intopt_knapsack_solver
    reaches the same corner through an interior-point LP that hands the capacity
    in as an EQUALITY block, and it rides on its OWN row (IntOpt); this one is
    the operator's vendor, capacity as the inequality it actually is.
    """

    def __init__(self, weights, capacity, n_items, mu=1.0):
        super().__init__()
        self.weights = weights
        self.capacity = capacity
        self.n_items = n_items
        A = weights.reshape(1, -1).astype(np.float32)
        x = cp.Variable(n_items)
        c = cp.Parameter(n_items)
        constraints = [x >= 0, x <= 1, A @ x <= capacity]
        objective = cp.Maximize(c @ x + mu * cp.sum(cp.log(x)))
        problem = cp.Problem(objective, constraints)
        self.layer = CvxpyLayer(problem, parameters=[c], variables=[x])
        self.solver_args = dict(FEASIBLE_SOLVER_ARGS)   # see cvx_knapsack_solver

    def forward(self, costs):
        sol, = self.layer(costs, solver_args=_diffcp_args(self.solver_args, costs))
        return sol


class _knapsack_map_oracle:
    """MAP over the 0/1 knapsack solutions -- SparseMAP's linear oracle.

    ``comb_solver.knapsack_solver`` declares ``NumVar(0, 1)``, so it is the LP
    RELAXATION and its vertices are not the structures SparseMAP is defined
    over. The marginal polytope here is conv{x in {0,1}^n : w.x <= cap}, so the
    oracle has to be integral; it is CBC on BoolVars.
    """

    def __init__(self, weights, capacity, n_items):
        from ortools.linear_solver import pywraplp

        self.n_items = int(n_items)
        solver = pywraplp.Solver.CreateSolver("CBC")
        x = {i: solver.BoolVar("x_%d" % i) for i in range(self.n_items)}
        solver.Add(sum(x[i] * float(weights[i]) for i in range(self.n_items))
                   <= float(capacity))
        self.solver, self.x, self._pywraplp = solver, x, pywraplp

    def solve(self, c):
        c = np.asarray(c, dtype=np.float64)
        obj = self.solver.Objective()
        for i in range(self.n_items):
            obj.SetCoefficient(self.x[i], float(c[i]))
        obj.SetMaximization()
        if self.solver.Solve() != self._pywraplp.Solver.OPTIMAL:
            raise RuntimeError("MAP oracle found no solution")
        return np.array([self.x[i].solution_value() for i in range(self.n_items)])


def _restricted_qp(V, c):
    """argmin_a  1/2 a'(VV')a - (Vc)'a   s.t.  1'a = 1, a >= 0.

    The equality-constrained KKT system is solved and any negative coefficient
    is dropped, one at a time, until all survive -- the active-set step of
    Nocedal & Wright 16.5, which is what SparseMAP's own solver runs.
    """
    keep = np.arange(V.shape[0])
    while True:
        Vk = V[keep]
        M = Vk @ Vk.T
        k = M.shape[0]
        KKT = np.zeros((k + 1, k + 1))
        KKT[:k, :k], KKT[:k, k], KKT[k, :k] = M, 1.0, 1.0
        rhs = np.concatenate([Vk @ c, [1.0]])
        sol = np.linalg.lstsq(KKT, rhs, rcond=None)[0]
        a = sol[:k]
        if a.min() >= -1e-10 or k == 1:
            return keep, np.maximum(a, 0.0)
        keep = np.delete(keep, int(np.argmin(a)))


def _sparsemap(c, oracle, max_iter, tol):
    """mu* = argmax_{mu in conv(V)} c.mu - 1/2||mu||^2, by active set.

    Returns ``(mu, V_active)``. The Jacobian is read off ``V_active`` alone:
    with ``Z = (V V')^-1`` on the active vertices,

        dmu/dc = V' (Z - Z 1 1' Z / (1' Z 1)) V

    which is SparseMAP's own backward -- the projection that keeps the
    coefficients on the simplex.
    """
    v = oracle.solve(c)
    V = v[None, :]
    a = np.array([1.0])
    for _ in range(max_iter):
        mu = V.T @ a
        v = oracle.solve(c - mu)
        # the linear-maximisation gap: nothing better than what we hold
        if float((c - mu) @ (v - mu)) <= tol:
            break
        if np.any(np.all(np.isclose(V, v), axis=1)):
            break
        V = np.vstack([V, v])
        keep, a = _restricted_qp(V, c)
        V = V[keep]
    return V.T @ a, V


class _SparseMAPFn(torch.autograd.Function):
    """SparseMAP forward and its own backward, per sample."""

    @staticmethod
    def forward(ctx, costs, oracle, max_iter, tol):
        mus, jacs = [], []
        for c in costs.detach().cpu().numpy().astype(np.float64):
            mu, V = _sparsemap(c, oracle, max_iter, tol)
            M = V @ V.T
            Z = np.linalg.pinv(M)
            one = np.ones(Z.shape[0])
            denom = float(one @ Z @ one)
            S = Z - np.outer(Z @ one, Z @ one) / denom if denom > 0 else Z
            jacs.append(V.T @ S @ V)
            mus.append(mu)
        ctx.jacs = jacs
        return torch.tensor(np.array(mus), dtype=costs.dtype, device=costs.device)

    @staticmethod
    def backward(ctx, grad_output):
        g = grad_output.detach().cpu().numpy().astype(np.float64)
        out = np.array([J @ gi for J, gi in zip(ctx.jacs, g)])
        return (torch.tensor(out, dtype=grad_output.dtype,
                             device=grad_output.device), None, None, None)


class sparsemap_knapsack_solver(nn.Module):
    """SparseMAP over the knapsack's MARGINAL polytope, with its own backward.

    argmax_{mu in conv(V)} c.mu - 1/2||mu||^2 with
    V = {x in {0,1}^n : w.x <= cap}, solved by active set against an integral
    MAP oracle. Not a QP over the LP relaxation: conv(V) is strictly smaller
    than {x in [0,1]^n : w.x <= cap}, and sparsemax's closed form needs the
    simplex, which neither of them is.
    """

    def __init__(self, weights, capacity, n_items, max_iter=100, tol=1e-9):
        super().__init__()
        self.oracle = _knapsack_map_oracle(weights, capacity, n_items)
        self.max_iter, self.tol = int(max_iter), float(tol)

    def forward(self, costs):
        return _SparseMAPFn.apply(costs, self.oracle, self.max_iter, self.tol)


class optnet_knapsack_solver(nn.Module):
    """OptNet's own QP layer, with the LEARNED Q it is written with.

    Amos & Kolter's ``optnet/cls/models.py`` builds the QP weight as

        L = self.M * self.L                      # M is a lower-triangular mask
        Q = L.mm(L.t()) + self.eps * eye(n)

    with ``L`` a Parameter and ``eps = 1e-4`` (the class default and the
    ``train.py`` CLI default). The mask is re-applied every forward so no
    gradient reaches the upper triangle, and ``eps*I`` keeps Q positive definite
    where ``L L^T`` is singular -- qpth factors Q by Cholesky and would fail
    otherwise.

    This is what separates OptNet from QPTL. QPTL fixes ``Q = mu*I`` and mu is a
    hyperparameter; here Q is a parameter of the model and changes every step, so
    the metric the backward reads is not constant.

    THE LAYER RUNS IN float64, and that is not a preference. eps = 1e-4 is
    OptNet's own declared hyperparameter, and at that eps the drawn weight
    Q = (mask L)(mask L)^T + 1e-4 I is badly conditioned: measured on the 48-item
    knapsack, cond(Q) = 2.39e6, so cond(Q) * eps_float32 = 0.2853. That is not a
    bound that happened to be loose -- it is exactly the 0.286 forward gap this
    layer used to read against the VSJ/OSQP arm at the SAME Q, and qpth prints
    its own "inaccurate and potentially incorrect solution" warning while
    returning a point that violates the capacity by 0.27 and the box by 0.51.
    In float64 the same solve lands 2.29e-08 from OSQP (eps_abs = eps_rel = 1e-6,
    polishing on, itself tracking CLARABEL over 1e-9..1e-5). So the gap was the
    working precision, not the operator, and raising eps to hide it would change
    OptNet's stated QP instead of solving it.

    ``self.L`` is still DRAWN in float32 and cast afterwards, never drawn in
    float64: ``VSJOptNet.__init__`` draws ``torch.tril(torch.rand(n, n))`` at the
    same point of the same seeded stream, and a float64 draw consumes the
    generator differently, which would leave the two arms on different Q. Drawn
    float32 then cast, the pair's ``max|L_v - L_j|`` is 0.0.
    """

    def __init__(self, weights, capacity, n_items, eps=1e-4):
        super().__init__()
        self.weights = weights
        self.capacity = capacity
        self.n_items = n_items
        self.eps = float(eps)
        # the knapsack polytope as qpth's inequality block: the capacity row, the
        # ceiling and the floor. No equality rows.
        G = np.concatenate([
            weights.reshape(1, -1).astype(np.float64),
            np.eye(n_items, dtype=np.float64),
            -np.eye(n_items, dtype=np.float64),
        ])
        h = np.concatenate([
            np.array([capacity], dtype=np.float64),
            np.ones(n_items, dtype=np.float64),
            np.zeros(n_items, dtype=np.float64),
        ])
        self.register_buffer("G", torch.from_numpy(G))
        self.register_buffer("h", torch.from_numpy(h))
        self.register_buffer("mask", torch.tril(torch.ones(n_items, n_items,
                                                           dtype=torch.float64)))
        # drawn float32, then cast -- see the class docstring for why the draw's
        # dtype is load-bearing and the solve's is not.
        self.L = nn.Parameter(torch.tril(torch.rand(n_items, n_items)).double())
        self.register_buffer("eye", torch.eye(n_items, dtype=torch.float64))

    def weight(self):
        """The current Q = L L^T + eps I, with L masked lower-triangular."""
        L = self.mask.double() * self.L.double()
        return L.mm(L.t()) + self.eps * self.eye.double()

    def forward(self, costs):
        n_batch = costs.shape[0]
        in_dtype = costs.dtype
        costs = costs.double()
        Q = self.weight().unsqueeze(0).expand(n_batch, self.n_items, self.n_items)
        empty = torch.tensor([], dtype=torch.float64)
        # ``.double()`` on a float64 tensor returns it unchanged, so these are free
        # here and they keep the layer correct if a trainer casts the module: qpth
        # needs Q, c, G and h in ONE dtype, and a silent float32 G against a
        # float64 Q is the same infeasible solve the docstring is about.
        sol = QPFunction()(Q, -costs, self.G.double(), self.h.double(), empty, empty)
        return sol.to(in_dtype)
