"""The penalty ``Omega``, declared once.

Each regularized program used to write its penalty four or five times over:
once as a cvxpy expression for the conic forward, once in numpy, once as the
gradient the certificate reads, and once (or twice, with the inverse) as the
curvature EbR projects under. Those were independent pieces of code for one
function, so they could drift -- and drift here does not crash. The forward
solves one program and Eq. 14 projects under the curvature of a different one,
which reads as a subsumption gap and gets blamed on the operator. It happened:
the entropic penalty was ``mu sum x log x`` and became ``mu sum x(log x - 1)``,
both have Hessian ``mu/x``, so every Hessian-derived test stayed green while
the FORWARD moved, and on a capacity inequality the two land 0.397 apart.

A :class:`Regularizer` is that one function as one object. The program holds it
in ``self.omega`` and its ``_omega`` / ``_omega_grad`` / ``hessian_diagonal`` /
``hessian_inverse_diagonal`` / ``_cvxpy_penalty`` become one-line reads of it,
so the four spellings cannot disagree: there is one place to change and the
program's own method names -- which ``subsume/`` binds by name and predopt
imports -- keep pointing at it.

The declarations, and nothing else, live here. The solve does not: what cvxpy
cannot supply is the metric ``H_f = grad^2 Omega(s*)``, the prior scale, and the
certificate row map, and those stay with the program.

    LogBarrier         Omega = -mu sum log x        H = mu diag(1/x^2)
    NegativeEntropy    Omega =  mu sum x log x       H = mu diag(1/x)
    SinkhornEntropy    Omega =  mu sum x(log x - 1)  H = mu diag(1/x)
    EuclideanNorm      Omega =  mu ||x||_2          H = (mu/r)(I - x x^T/r^2)

The first two are SEPARABLE, so their Hessian is its own diagonal and EbR takes
the O(n) applied backward. The third is not: ``||x||`` couples every coordinate,
its Hessian is dense, and it is singular along ``x`` (positive homogeneity of
degree one gives ``H x = 0``). It therefore declares no diagonal at all, which
is what keeps :class:`~.norm.PNormLP` on the dense-J path.
"""

import sys
from importlib.util import find_spec
from typing import Any

import numpy as np
from numpy.typing import NDArray

# cvxpy is OPTIONAL (the ``[cvxpy]`` extra): the ``cvxpy()`` declarations below
# are only ever evaluated by the conic forward, which ``InteriorPointLP._solve_conic``
# gates on the same probe. Imported at top level behind a ``find_spec`` gate --
# no try/except -- as ``backends/__init__`` declares its optional solvers.
if find_spec("cvxpy") is not None:
    import cvxpy


def _is_torch(x: Any) -> bool:
    """True when ``x`` is a torch tensor -- without importing torch.

    Type detection via ``sys.modules`` keeps torch a soft dependency: if the
    caller never imported torch, nothing they pass can be a torch tensor.
    """
    t = sys.modules.get("torch")
    return t is not None and isinstance(x, t.Tensor)


def _point(x: Any) -> Any:
    """``x`` as the array it will be read in: a detached tensor, or float64.

    The curvature follows the family of the point it is read at -- a torch
    central-path point gets a torch metric on its own device, a numpy one stays
    numpy -- which is the convention the whole torch story rests on.
    """
    return x.detach() if _is_torch(x) else np.asarray(x, dtype=np.float64)


class Regularizer:
    """One penalty ``Omega``: its value, its gradient, its curvature and its
    cvxpy spelling, in one object.

    ``mu`` is fixed at construction, as it is on the program that owns it: the
    conic forward compiles the penalty into a cvxpy problem once and reuses it,
    so a ``mu`` changed afterwards would be read by neither.
    """

    #: ``Omega = sum_i w(x_i)``, so the Hessian IS its diagonal and EbR can take
    #: the O(n) applied range-space backward without ever forming ``(n, n)``.
    #: False for a penalty that couples coordinates; such a penalty declares no
    #: diagonal and the operator keeps its dense path.
    separable: bool = True

    def __init__(self, mu: float) -> None:
        self.mu = float(mu)

    def __call__(self, x: NDArray[np.float64]) -> float:
        """``Omega(x)`` as a number -- the reference the rest must differentiate
        to."""
        raise NotImplementedError

    def gradient(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        """``grad Omega(x)``, which stationarity reads to recover the duals."""
        raise NotImplementedError

    def cvxpy(self, x: Any) -> Any:
        """``Omega`` as a cvxpy expression, for the conic forward."""
        raise NotImplementedError

    def hessian_diagonal(self, x: Any) -> Any:
        """Diagonal of ``grad^2 Omega(x)``; separable penalties only."""
        raise NotImplementedError

    def hessian_inverse_diagonal(self, x: Any) -> Any:
        """Diagonal of the INVERSE curvature, as its own closed form.

        Never ``1 / hessian_diagonal``: the curvature diverges at a coordinate
        the forward drove to zero and its inverse does not, so the inverse is
        the quantity that survives float64 there. Eq. 14 takes only this.
        """
        raise NotImplementedError

    def hessian(self, x: Any) -> Any:
        """``grad^2 Omega(x)`` as a matrix.

        Built from the diagonal for a separable penalty, in the family the
        point arrived in; a coupling penalty writes its own.
        """
        d = self.hessian_diagonal(x)
        if _is_torch(d):
            return sys.modules["torch"].diag(d)
        return np.diag(d)


class LogBarrier(Regularizer):
    """``Omega = -mu sum_i log x_i`` -- IntOpt's corner.

    Diverges as ``x -> 0`` outright, which is why the FLOOR duals of a program
    carrying it are exactly zero: no lower bound is ever reached whatever the
    cost. It diverges at a finite CEILING too, so no upper bound is reached
    either.
    """

    def __call__(self, x: NDArray[np.float64]) -> float:
        return -self.mu * float(np.sum(np.log(np.maximum(x, 1e-300))))

    def gradient(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        return -self.mu / x

    def cvxpy(self, x: Any) -> Any:
        return -self.mu * cvxpy.sum(cvxpy.log(x))

    def hessian_diagonal(self, x: Any) -> Any:
        return self.mu / _point(x) ** 2

    def hessian_inverse_diagonal(self, x: Any) -> Any:
        return _point(x) ** 2 / self.mu


class NegativeEntropy(Regularizer):
    """``Omega = mu sum_i x_i log x_i`` -- Shannon negative entropy.

    THIS IS THE ONE THE PAPER STATES. `iclr2027_conference.tex` writes
    ``R_Ent(s) = epsilon sum_i s_i log s_i``, and predopt's own vendor solves
    ``-mu*sum(entr(x))``, which is the same thing since ``entr(x) = -x log x``.
    Verified against the upstream file on 2026-08-18.

    :class:`SinkhornEntropy` is the OTHER convention, ``x(log x - 1)``, and the
    two are not interchangeable here -- see its docstring. This class carried
    that one until 2026-08-18, which put the library and the paper on opposite
    conventions and made predopt's Table 2 row 4 report a regularizer the paper
    does not define.

    Its gradient ``mu(log x + 1)`` is FINITE at a finite ceiling, so unlike the
    barrier an entropic optimum can sit against an upper bound, and that bound's
    dual is read off the solve rather than assumed zero.
    """

    def __call__(self, x: NDArray[np.float64]) -> float:
        xe = np.maximum(x, 1e-300)
        return self.mu * float(np.sum(x * np.log(xe)))

    def gradient(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        g: NDArray[np.float64] = self.mu * (np.log(x) + 1.0)
        return g

    def cvxpy(self, x: Any) -> Any:
        # ``entr(x) = -x log x``, so ``sum x log x`` is ``-sum entr(x)``.
        return self.mu * (-cvxpy.sum(cvxpy.entr(x)))

    def hessian_diagonal(self, x: Any) -> Any:
        return self.mu / _point(x)

    def hessian_inverse_diagonal(self, x: Any) -> Any:
        return _point(x) / self.mu


class SinkhornEntropy(Regularizer):
    """``Omega = mu sum_i x_i (log x_i - 1)`` -- the optimal-transport
    convention, and NOT what this repo's paper states.

    Peyre and Cuturi, *Computational Optimal Transport*, Definition 4.1, writes
    the coupling entropy as ``H(P) = -sum P(log P - 1)``, so the regularizer
    ``-eps H`` carries the ``- 1``. Cuturi's original *Sinkhorn Distances*
    (2013) uses the Shannon form instead. Both are called "Sinkhorn's", and in
    BALANCED transport the marginals pin ``sum P``, so the ``- 1`` is a constant
    offset and the argmin is identical -- which is why the literature carries
    both without distinguishing them.

    **It is not a constant offset here.** It shifts the penalty by
    ``-mu sum x``, and this repo's programs constrain ``sum x`` with an
    INEQUALITY (a knapsack capacity, a portfolio budget), which does not pin it.
    Measured: the two spellings land 0.397 apart on a capacity row. Both have
    Hessian ``mu/x``, so no curvature test can tell them apart, and no
    Hessian-derived subsumption check will either -- which is the whole reason
    the value, the gradient and the curvature are declared in one place here.

    Use this where the transport convention is what is wanted. Use
    :class:`NegativeEntropy` for the paper's ``R_Ent``.
    """

    def __call__(self, x: NDArray[np.float64]) -> float:
        xe = np.maximum(x, 1e-300)
        return self.mu * float(np.sum(x * (np.log(xe) - 1.0)))

    def gradient(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        g: NDArray[np.float64] = self.mu * np.log(x)
        return g

    def cvxpy(self, x: Any) -> Any:
        # ``entr(x) = -x log x``, so ``sum x (log x - 1)`` is ``-sum entr(x)
        # - sum x``.
        return self.mu * (-cvxpy.sum(cvxpy.entr(x)) - cvxpy.sum(x))

    def hessian_diagonal(self, x: Any) -> Any:
        return self.mu / _point(x)

    def hessian_inverse_diagonal(self, x: Any) -> Any:
        return _point(x) / self.mu


class EuclideanNorm(Regularizer):
    """``Omega = mu ||x||_2`` -- DCOL's corner. The NORM, not its square.

    That distinction is the whole reason :mod:`.norm` exists beside
    :mod:`.quadratic`: the norm is a second-order cone and not a quadratic
    program, so the method whose Jacobian Table 2's implicit-KKT row claims to
    reproduce differentiates a cone while ``QP`` differentiates ``Q = mu I``.

        grad Omega = mu x / ||x||,
        grad^2 Omega = (mu / ||x||) (I - x_hat x_hat^T),   x_hat = x / ||x||

    DENSE, so ``separable`` is False and no diagonal is declared: the operator
    has to take its dense path, and declaring an inverse diagonal here would
    make it read a diagonal approximation of a matrix that has none. SINGULAR
    too -- ``||x||`` is positively homogeneous of degree one, so Euler gives
    ``H x = 0`` and rank n-1 -- so ``-H^-1`` does not exist for this
    regulariser as written, and the program ridges it before inverting.

    ``n`` is carried because the curvature at the origin is a matrix and the
    origin is where ``||x||`` has no derivative: the isotropic limit is reported
    as a zero matrix of the program's own size rather than a matrix of nans.
    """

    separable = False

    def __init__(self, mu: float, n: int) -> None:
        super().__init__(mu)
        self.n = int(n)

    def __call__(self, x: NDArray[np.float64]) -> float:
        return self.mu * float(np.linalg.norm(np.asarray(x, dtype=np.float64).ravel()))

    def gradient(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        s = np.asarray(x, dtype=np.float64).ravel()
        norm = float(np.linalg.norm(s))
        if norm <= 0.0:
            return np.zeros(self.n, dtype=np.float64)
        g: NDArray[np.float64] = self.mu * s / norm
        return g

    def cvxpy(self, x: Any) -> Any:
        return self.mu * cvxpy.pnorm(x, p=2)

    def hessian(self, x: Any) -> Any:
        s = np.asarray(x, dtype=np.float64).ravel()
        norm = float(np.linalg.norm(s))
        if norm <= 0.0:
            # At the origin ||x|| is not differentiable; the curvature has no
            # value there. Report the isotropic limit rather than a nan matrix.
            return np.zeros((self.n, self.n), dtype=np.float64)
        unit = s / norm
        return (self.mu / norm) * (np.eye(self.n) - np.outer(unit, unit))
