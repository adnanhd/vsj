"""Per-axis parameter modules for the VSJ layer: metric, omega, prior,
projector, smoothing.  Each defines its spec/type and a resolver, kept out of
the layer.

:mod:`.projector` carries the VSJ operator
``Pi = I - M^-1 F^T (F M^-1 F^T + D)^-1 F``; :mod:`.omega` supplies that
operator's inputs (the per-sample certificate, the active rows ``F``, and the
row weights behind ``D = Gamma^-1``, ``d_i = (r_i + mu) / y_i``).
:mod:`.metric` resolves the ``M`` of the inner product and :mod:`.prior` the
``P`` it multiplies, giving ``J = Pi P``.  :mod:`.smoothing` is the additive
backward kernel.
"""
