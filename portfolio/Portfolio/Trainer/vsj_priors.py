"""Panel C icin P ve M'i AYIRAN prior'lar.

Eq.14'un J = Pi_{M,Omega} P'sinde P = -H_R^-1, yani kisitsiz forward
min c's + R(s)'nin duyarliligi. Dolayisiyla PRIOR token'i forward'in
regularizer'ini ADLANDIRIR ve forward prior'dan secilir:

    -I           -> duz LP (solver'in kendisi)
    -Q_theta^-1  -> OptNet'in QP'si, Q_theta = L L^T + eps I, OGRENILEN
    -H_Ent^-1    -> entropik program (mu_metric)
    -H_Log^-1    -> log-barrier program (mu_metric)

METRIC yalnizca projeksiyonun ic carpimidir, forward'i degistirmez; forward'in
s*'inda bir matristir: I; Q_theta (dense, ayni L); mu diag(1/s); diag(mu/s^2).

2026-09-09'a kadar token "Q" her iki eksende de eye/mu ile kosuyordu -- yani
-I'nin skaler kati -- ve ogrenilen bir L hic yoktu; ayrica forward metric'ten
seciliyordu. Ikisi de duzeltildi.
"""
from typing import Callable, Optional

import numpy as np
from effect_by_residual.programs.base import goal_sign


def _vec(s_star) -> np.ndarray:
    return np.asarray(s_star, dtype=np.float64).ravel()


def prior_matrix(token, s_star, mu, q=None):
    """-P, the inverse curvature the prior names. Q_theta comes in per batch."""
    s = _vec(s_star)
    n = s.shape[0]
    if token == "I":
        return np.eye(n)
    if token == "Q":
        if q is None:
            raise ValueError("prior 'Q' is the LEARNED Q_theta; pass the weight")
        return np.linalg.inv(np.asarray(q, dtype=np.float64))
    if token == "H_Ent":
        return np.diag(s) / mu
    if token == "H_Log":
        return np.diag(s * s) / mu
    raise ValueError("prior must be I|Q|H_Ent|H_Log, got %r" % (token,))


def metric_matrix(token, s_star, mu, q=None):
    """M at the forward's s*. Q is Q_theta, dense and learned."""
    s = _vec(s_star)
    n = s.shape[0]
    if token == "I":
        return np.eye(n)
    if token == "Q":
        if q is None:
            raise ValueError("metric 'Q' is the LEARNED Q_theta; pass the weight")
        return np.asarray(q, dtype=np.float64)
    if token == "H_Ent":
        return mu * np.diag(1.0 / s)
    if token == "H_Log":
        return mu * np.diag(1.0 / (s * s))
    raise ValueError("metric must be I|Q|H_Ent|H_Log, got %r" % (token,))


def metric_inverse_diagonal(token, mu) -> Optional[Callable[..., np.ndarray]]:
    """Closed-form diag(M^-1) for the SEPARABLE metrics, None for dense Q_theta.

    Handed to the layer instead of M itself. Building M and letting the library
    invert it puts a floor under the zeros: at an LP vertex `mu/max(s, 1e-12)`
    inverts to 1e-13 rather than to an exact zero, the Schur system inverts
    those, and the gradient becomes a function of the floor constant. The
    closed form is exactly zero where s is.
    """
    if token == "I":
        return lambda s, *a, **k: np.ones_like(_vec(s))
    if token == "H_Ent":
        return lambda s, *a, **k: _vec(s) / mu
    if token == "H_Log":
        return lambda s, *a, **k: _vec(s) ** 2 / mu
    return None


_CACHE = {}


def with_prior(program_cls, prior_token, mu):
    """A subclass of `program_cls` whose prior is P = -prior_token^-1.

    The override sits on the CLASS because `default_prior_scale` keys on
    `type(program).prior_jacobian`; an instance patch would leave the
    matrix-free fast paths on the default prior. The learned Q_theta still
    varies per batch, so its VALUE is read off the instance (`_q`), which the
    trainer writes before each solve.
    """
    key = (program_cls, prior_token, mu)
    if key in _CACHE:
        return _CACHE[key]

    class _WithPrior(program_cls):
        _prior_token = prior_token
        _prior_mu = mu
        _q = None

        def prior_jacobian(self, s_star, z, metric_inverse):
            return goal_sign(self.goal) * prior_matrix(
                self._prior_token, s_star, self._prior_mu, self._q)

    _WithPrior.__name__ = "%s_P%s" % (program_cls.__name__, prior_token)
    _CACHE[key] = _WithPrior
    return _WithPrior
