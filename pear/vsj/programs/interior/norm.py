"""Norm-regularized LP -- ``min/max c^T x -/+ mu ||x||_2`` over linear constraints.

The penalty is the NORM ITSELF, not its square. That is a second-order cone and
not a quadratic program, which is the whole reason this file exists beside
:mod:`.quadratic`: DCOL's cell in the predopt benchmark is written
``cvxpy.Maximize(c @ x - mu * cvxpy.pnorm(x, p=2))``, so the method whose
Jacobian Table 2's implicit-KKT row claims to reproduce differentiates a cone,
while ``QP`` differentiates ``Q = mu I``. Running the implicit-KKT row off ``QP``
makes it the quadratic-regularization row rather than its own row.

The curvature that distinction turns on:

    Omega(x) = mu ||x||,   grad Omega = mu x / ||x||,
    grad^2 Omega = (mu / ||x||) (I - x_hat x_hat^T),   x_hat = x / ||x||

which is DENSE -- so no ``hessian_diagonal`` and no
``metric_inverse_diagonal`` here; the operator has to take its dense path -- and
it is SINGULAR: ``grad^2 Omega @ x = 0``, because ``||x||`` is homogeneous of
degree one, so the Hessian annihilates the radial direction and has rank n-1 with
a zero eigenvalue. Eq.14 reads ``M^-1`` and is the projection under ``M`` only
where ``M > 0``, so ``-H^-1`` does not exist for this regulariser as written.

:meth:`hessian` returns the true (semidefinite) curvature; :meth:`metric` returns
``H + mu I``, which the backward can invert. The added term is the row's OWN
``mu`` -- the same weight the penalty carries and the same one the vendor cell
runs (``cvx_knapsack_solver(..., mu=1.)``) -- so nothing new is introduced. The
eigenvalues are then ``mu/||x|| + mu`` (n-1 of them) and ``mu``, giving a
condition number ``1 + 1/||x||`` that does not depend on ``mu`` at all.
"""

from typing import Any, Optional

import numpy as np

from ..._typing import NDArray
from ..base import BoundsInput, Goal, Program, _normalize_bounds


class NormRegularizedLP(Program):
    """``max c^T x - mu ||x||_2`` (or the minimize sense) over ``A x <= b``, box.

    Solved with cvxpy, which is also what the vendor cell uses, so the forward is
    the vendor's forward and not a re-derivation of it.

    Parameters mirror :class:`~..lp.LP` / :class:`~.quadratic.QP`: ``A_eq``,
    ``b_eq``, ``A_ub``, ``b_ub``, ``bounds``, ``goal``. ``mu`` is the penalty
    weight (the vendor's ``mu``), and it is also what :meth:`metric` adds to make
    the curvature invertible -- see the module docstring.
    """

    def __init__(
        self,
        n: int,
        mu: float = 1.0,
        A_eq: Optional[NDArray] = None,
        b_eq: Optional[NDArray] = None,
        A_ub: Optional[NDArray] = None,
        b_ub: Optional[NDArray] = None,
        bounds: BoundsInput = (0.0, 1.0),
        *,
        goal: Goal = "minimize",
        solver: Optional[str] = None,
    ) -> None:
        if mu <= 0.0:
            raise ValueError(
                "mu must be > 0: the norm Hessian is singular along x (||x|| is "
                + "homogeneous of degree one), and metric() adds mu*I to make "
                + "what Eq.14 inverts positive definite"
            )
        self.n = int(n)
        self.mu = float(mu)
        self.A_eq = A_eq
        self.b_eq = b_eq
        self.A_ub = A_ub
        self.b_ub = b_ub
        self.bounds = _normalize_bounds(bounds, self.n)
        self.solver = solver
        super().__init__(fn=self._solve, goal=goal)

    # ---------------------------------------------------------------- forward

    def _solve(self, c: NDArray) -> NDArray:
        import cvxpy

        x = cvxpy.Variable(self.n)
        cost = np.asarray(c, dtype=np.float64).ravel()
        penalty = self.mu * cvxpy.pnorm(x, p=2)
        if self.goal == "maximize":
            objective = cvxpy.Maximize(cost @ x - penalty)
        else:
            objective = cvxpy.Minimize(cost @ x + penalty)

        constraints = []
        lo, hi = self.bounds[:, 0], self.bounds[:, 1]
        if np.any(np.isfinite(lo)):
            constraints.append(x >= np.where(np.isfinite(lo), lo, -np.inf))
        if np.any(np.isfinite(hi)):
            constraints.append(x <= np.where(np.isfinite(hi), hi, np.inf))
        if self.A_ub is not None:
            constraints.append(
                np.asarray(self.A_ub, dtype=np.float64) @ x
                <= np.asarray(self.b_ub, dtype=np.float64).ravel()
            )
        if self.A_eq is not None:
            constraints.append(
                np.asarray(self.A_eq, dtype=np.float64) @ x
                == np.asarray(self.b_eq, dtype=np.float64).ravel()
            )

        problem = cvxpy.Problem(objective, constraints)
        problem.solve(solver=self.solver) if self.solver else problem.solve()
        if x.value is None:
            raise RuntimeError(
                f"NormRegularizedLP: cvxpy returned status {problem.status!r}"
            )
        return np.asarray(x.value, dtype=np.float64)

    # ---------------------------------------------------------------- curvature

    def hessian(self, s_star: Optional[NDArray] = None) -> NDArray:
        """``(mu / ||s*||) (I - s_hat s_hat^T)`` -- the TRUE curvature.

        Positive semidefinite and singular: it sends ``s*`` to zero. Use
        :meth:`metric` for anything that inverts it.
        """
        if s_star is None:
            raise ValueError("NormRegularizedLP.hessian needs the solver output s*")
        s = np.asarray(s_star, dtype=np.float64).ravel()
        norm = float(np.linalg.norm(s))
        if norm <= 0.0:
            # At the origin ||x|| is not differentiable; the curvature has no
            # value there. Report the isotropic limit rather than a nan matrix.
            return np.zeros((self.n, self.n), dtype=np.float64)
        unit = s / norm
        return (self.mu / norm) * (np.eye(self.n) - np.outer(unit, unit))

    def metric(
        self, s_star: Optional[NDArray] = None, z: Optional[NDArray] = None
    ) -> NDArray:
        """The Hessian plus ``mu * I`` -- the part Eq.14 can invert.

        Read by ``metric="auto"``: ``resolve_metric`` binds this method, so the
        curvature is re-evaluated at every backward from that step's ``s*``,
        which is what makes this metric solution-dependent where ``QP``'s is
        constant.
        """
        return self.hessian(s_star) + self.mu * np.eye(self.n)

    # NOTE deliberately no `hessian_diagonal` and no `metric_inverse_diagonal`:
    # this curvature is DENSE. Declaring an inverse diagonal would make the
    # operator read a diagonal approximation of a matrix that has none, and
    # `minv_diagonal` correctly returns None for it (its off-diagonal max is not
    # zero), keeping the dense-J path.
