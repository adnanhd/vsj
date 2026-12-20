"""VSJ Eq.14: ``Pi = I - M^-1 F^T (F M^-1 F^T + D)^-1 F``, ``J = Pi P``."""

from typing import Optional, Tuple

import numpy as np
import torch

from ...._typing import NDArray
from ....backends.sinkhorn import TransportIncidence
from .omega import Certificate, Constraints, OmegaSpec, _row_omegas
from .prior import Track

#: One row's ``(lambda, r)``: the dual the paper's weighting divides by and the
#: residual it adds ``mu`` to.
RowCertificate = Tuple[NDArray, NDArray]


def _normalize_rows(rows: NDArray) -> Tuple[NDArray, NDArray, NDArray]:
    """Unit-normalize constraint rows and report their scales and support."""
    scales = np.linalg.norm(rows, axis=1)
    nonzero = scales > 0.0
    safe_scales = np.where(nonzero, scales, 1.0)
    return rows / safe_scales[:, None], scales, nonzero


def relaxation_D(duals: NDArray, residuals: NDArray, mu: float) -> NDArray:
    """The paper's own per-row diagonal ``d = (r + mu) / lambda`` (l.402-416).

    The paper assigns this weight to inequality and bound rows. A row with no
    dual (``lambda == 0``) is not in the active set: its ``d`` is infinite and
    Eq.14 sends an infinite ``d`` to zero contribution, so the row is not there
    at all. That is exact arithmetic and not a tolerance, and the ``0/0`` of
    ``lambda = r = mu = 0`` takes the same branch.
    """
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        relaxed: NDArray = np.where(duals == 0.0, np.inf, (residuals + mu) / duals)
    return relaxed


def equality_D(
    omega_eq: "Optional[OmegaSpec]",
    n_eq: int,
    certificate: Optional[RowCertificate] = None,
    mu: float = 0.0,
) -> NDArray:
    """Eq.14's ``d`` for ``n_eq`` equality rows, from a named weight or a dual.

    A named weight is read off alone: ``omega = 1`` pins the row at ``d = 0``,
    ``omega = 0`` sends ``d`` to infinity, Eq.14 sends an infinite ``d`` to no
    row at all, and anything between the two gives ``(1 - omega) / omega``.

    ``omega_eq = None`` is an extension that asks for :func:`relaxation_D`
    instead, giving the equality row the same ``d = (r + mu) / lambda`` form as
    an inequality. The paper path uses the default ``omega_eq = 1`` and pins
    equalities at ``d = 0``. The row's own dual and residual arrive in
    ``certificate`` for the optional relaxed mode.

    The two modes are asymmetric because the callers are. A program that
    describes its equality block structurally has no ``A_eq`` for
    :func:`certificate_D` to read a dual off, and the torch family lifts its
    rows once per device without solving a certificate at all; both name a
    weight, and asking them for none is refused here rather than pinned
    silently. :class:`~..layer.VSJLayer` refuses that pairing at
    construction, so this raise is the backstop and not the report.
    """
    if n_eq == 0:
        return np.zeros(0)
    if omega_eq is None:
        if certificate is None:
            raise ValueError(
                "omega_eq=None asks for the certificate weighting "
                + "d = (r + mu) / lambda, and these equality rows reach Eq.14 "
                + "without a certificate to read a dual off: a structurally "
                + "described block, or the torch family's lifted rows. Name a "
                + "weight for them."
            )
        return relaxation_D(certificate[0], certificate[1], mu)
    om = _row_omegas(omega_eq, n_eq, "omega_eq")
    with np.errstate(divide="ignore"):
        weighted: NDArray = np.where(om > 0.0, (1.0 - om) / om, np.inf)
    return weighted


def _equality_certificate(
    A_eq: Optional[NDArray],
    b_eq: Optional[NDArray],
    x: NDArray,
    y_eq: Optional[NDArray],
) -> Optional[RowCertificate]:
    """The equality rows' own ``(lambda, r)``, or None when there is none.

    The residual is ``|A_eq x - b|``, which is zero at a solved point and is
    measured rather than assumed: a certificate the program supplied itself is
    not required to be exactly feasible, and the paper's ``r`` is whatever it
    is there.
    """
    if A_eq is None or b_eq is None or y_eq is None:
        return None
    rows = np.asarray(A_eq, dtype=np.float64)
    residual = np.abs(rows @ x - np.asarray(b_eq, dtype=np.float64))
    return np.asarray(y_eq, dtype=np.float64), residual


def spanning_D(d_eq: NDArray) -> NDArray:
    """:func:`equality_D` over the rows a structural block's Schur solve runs on.

    A transport polytope's marginal rows sum to the same total mass on both
    sides, so the block has rank ``m + n - 1`` by construction and its Gram is
    singular exactly when nothing damps it. Undamped, that redundant row is
    left out here rather than discovered by a pseudo-inverse at the solve: Eq.14
    reads the projector onto the row space, which any spanning subset of the
    rows describes, and what is left of the Gram is nonsingular. Damped, every
    row carries its own diagonal entry, the Gram is nonsingular as it stands,
    and leaving a row out would be a different operator.

    The test is on the weights and it is made here, on the host, because by the
    time ``d`` reaches :func:`marginal_projected_covector` it is a device tensor
    and reading it back is the stall the drop exists to remove.
    """
    return d_eq[:-1] if not d_eq.any() else d_eq


def certificate_D(
    cert: Certificate,
    constraints: Constraints,
    mu: float,
    omega_eq: "Optional[OmegaSpec]" = 1.0,
    omega_ub: "Optional[OmegaSpec]" = None,
) -> Tuple[NDArray, NDArray]:
    """Active rows ``F`` and their Eq.14 relaxation ``d``.

    Under adaptive or fractional inequality weighting, a dense row ``f`` with
    ``kappa = ||f||_2 > 0`` is represented as ``f / kappa``. Its slack and dual
    are transformed alongside it as ``r / kappa`` and ``kappa * y`` before
    computing ``d = (r + mu) / y``. Signed one-hot bound rows already have unit
    norm. Zero-norm inequality rows are then locally degenerate and omitted.
    Named binary weights retain the original rows and arithmetic: normalization
    cannot affect a dropped or hard-pinned row. Equality rows likewise remain
    in the program's representation.

    Every inequality/bound constraint the program carries is a candidate row, in
    source order -- the ``A_ub`` rows, then the finite lower/upper bound rows in
    variable order -- so the ``i``-th candidate is source constraint ``i`` and a
    per-row ``omega_ub`` is read straight at that index. The ``A_eq`` rows come
    first in ``F`` and carry ``omega_eq``, which at ``None`` is the same
    ``(r + mu) / y`` quotient measured on the equality dual and the equality
    residual (:func:`equality_D`).

    A row with no dual (``y == 0``) is not in the active set: its ``d`` is
    infinite, and Eq.14 sends an infinite ``d`` to zero contribution, so it is
    returned as no row at all. That is exact arithmetic, not a tolerance, and it
    holds against a supplied ``omega_ub`` too -- the weight weights the active
    rows, it does not make an inactive one active. A ``d`` too large to be a
    double goes the same way, which is the same statement: the row's own weight
    ``1/d`` has underflowed to zero by then.

    A bound row is a signed one-hot, so it is carried as its variable index and
    its sign until the active-set test has run, and written out as a dense row
    only if it survives. The test reads the duals and the slacks, never the row,
    so nothing here is (n, n): a program bounding every coordinate has n bound
    candidates, and at an interior point every one of them is dropped without
    ever being built. Building them first and slicing afterwards is what made
    the backward quadratic in n.
    """
    A_eq, b_eq, A_ub, b_ub, lo, hi = constraints
    x, y_eq, y_ub, y_lo, y_hi = cert
    n = x.shape[0]
    # The bound rows are now selected by index rather than one at a time, so
    # the certificate's own arrays are read with fancy indexing: a torch
    # certificate (the interior programs return one) comes across here.
    x = np.asarray(x, dtype=np.float64)
    y_lo, y_hi = np.asarray(y_lo, np.float64), np.asarray(y_hi, np.float64)

    equality_rows = (
        np.zeros((0, n)) if A_eq is None else np.asarray(A_eq, dtype=np.float64)
    )

    n_eq = 0 if A_eq is None else A_eq.shape[0]
    n_ub = 0 if A_ub is None else A_ub.shape[0]
    n_bounds = int(np.isfinite(lo).sum() + np.isfinite(hi).sum())
    specified_omegas = (
        None
        if omega_ub is None
        else _row_omegas(omega_ub, n_ub + n_bounds, "omega_ub")
    )
    normalize_ub = (
        np.ones(n_ub, dtype=bool)
        if specified_omegas is None
        else (specified_omegas[:n_ub] != 0.0) & (specified_omegas[:n_ub] != 1.0)
    )

    ub_duals: NDArray
    ub_slacks: NDArray
    if A_ub is None:
        represented_ub = np.zeros((0, n))
        nonzero_ub = np.zeros(0, dtype=bool)
        ub_duals, ub_slacks = np.zeros(0), np.zeros(0)
    else:
        assert y_ub is not None
        inequality_rows = np.asarray(A_ub, dtype=np.float64)
        normalized_ub, ub_scales, nonzero_ub = _normalize_rows(inequality_rows)
        safe_ub_scales = np.where(nonzero_ub, ub_scales, 1.0)
        represented_ub = np.where(
            normalize_ub[:, None], normalized_ub, inequality_rows
        )
        raw_ub_duals = np.asarray(y_ub, dtype=np.float64)
        raw_ub_slacks = np.maximum(b_ub - A_ub @ x, 0.0)
        ub_duals = np.where(
            normalize_ub, raw_ub_duals * ub_scales, raw_ub_duals
        )
        ub_slacks = np.where(
            normalize_ub, raw_ub_slacks / safe_ub_scales, raw_ub_slacks
        )

    # Candidate bound rows in source order: for each variable its finite lower
    # bound (row -e_i) then its finite upper bound (row +e_i). The sort key
    # 2i (lower) / 2i + 1 (upper) is that order, so a per-row omega_ub still
    # lands on the constraint it was written for.
    at_lo, at_hi = np.flatnonzero(np.isfinite(lo)), np.flatnonzero(np.isfinite(hi))
    source_order = np.argsort(np.concatenate([2 * at_lo, 2 * at_hi + 1]))
    bound_at = np.concatenate([at_lo, at_hi])[source_order]
    bound_sign = np.concatenate([-np.ones(at_lo.size), np.ones(at_hi.size)])[
        source_order
    ]
    bound_duals = np.concatenate([y_lo[at_lo], y_hi[at_hi]])[source_order]
    bound_slacks = np.concatenate(
        [np.maximum(x[at_lo] - lo[at_lo], 0.0), np.maximum(hi[at_hi] - x[at_hi], 0.0)]
    )[source_order]

    # The equality dual and residual are measured only for the weighting that
    # reads them; a named omega_eq costs no matvec.
    eq_cert = (
        None if omega_eq is not None else _equality_certificate(A_eq, b_eq, x, y_eq)
    )
    eq_d = equality_D(omega_eq, n_eq, eq_cert, mu)
    y = np.concatenate([ub_duals, bound_duals])
    slacks = np.concatenate([ub_slacks, bound_slacks])
    ub_d = relaxation_D(y, slacks, mu)
    if specified_omegas is not None:
        with np.errstate(divide="ignore"):
            spec_d = np.where(
                specified_omegas > 0.0,
                (1.0 - specified_omegas) / specified_omegas,
                np.inf,
            )
        ub_d = np.where(np.isfinite(ub_d), spec_d, np.inf)
    d = np.concatenate([eq_d, ub_d])
    keep = np.isfinite(d)
    keep[n_eq : n_eq + n_ub] &= nonzero_ub | ~normalize_ub

    # Only now, and only for the rows that survived, is anything (k, n) built.
    keep_eq, keep_ub = keep[:n_eq], keep[n_eq : n_eq + n_ub]
    keep_bound = keep[n_eq + n_ub :]
    F_eq = equality_rows[keep_eq]
    F_ub = represented_ub[keep_ub]
    kept_at = bound_at[keep_bound]
    F_bound = np.zeros((kept_at.size, n))
    F_bound[np.arange(kept_at.size), kept_at] = bound_sign[keep_bound]
    F = np.concatenate([F_eq, F_ub, F_bound])
    return F, d[keep]


def _schur_inv(S: torch.Tensor) -> torch.Tensor:
    """Inverse of Eq.14's Schur complement, taken on a unit diagonal.

    ``S = F M^-1 F^T + diag(d)`` and a damped row carries a large ``d``: a scale
    on that row and column, not a rank deficiency. Left in, it sets both the
    rank test and the pseudo-inverse's singular-value cutoff, which then
    truncates the undamped block along with it. So the solve runs on ``S``
    symmetrically scaled to a unit diagonal, where the only small singular
    values left are the dependent rows, and is scaled back. Every reflexive
    inverse of ``S`` gives one ``F^T S^-1 F``, so this is the same operator and
    not a second convention. It is the rank test that needs the scaling and not
    the arithmetic: a plain LU solve pivots for itself, and the reduced block
    below is left as it comes.

    ``S`` is symmetric by construction -- ``F M^-1 F^T`` for a symmetric
    ``M^-1``, plus a diagonal -- so both the conditioning and the
    pseudo-inverse are read off its eigenvalues rather than off a general SVD,
    over the whole ``(B, k, k)`` stack at once.

    Both sides of the branch are load-bearing, measured over the 1164 distinct
    Schur complements the suite inverts and by running the suite with each side
    alone. The pseudo-inverse cannot be taken everywhere: it fails four tests,
    the sparsemax Jacobian's exactly non-positive diagonal at ``+2.220e-16``
    and the six-epoch trajectories of qptl, dcol and optnet at 1.574e-13
    against a 1e-13 budget. Nor can the direct inverse: 561 of those matrices
    are dependent row sets, 78 of them come back non-finite through ``inv_ex``
    and the rest reach entries of 5.99e+33 where the pseudo-inverse's are
    O(1), and the suite fails 152 tests.

    So the cut is a real question, and it is asked of the dtype rather than
    written down. ``eps`` is the relative error a float64 arithmetic step
    carries, an inverse at condition number ``kappa`` carries about
    ``kappa * eps``, and the point where that has eaten half the mantissa is
    ``kappa = 1/sqrt(eps)``, which is what ``ill`` compares against. Past it
    the direct inverse has no accuracy left to prefer it for, and the
    pseudo-inverse's truncation is the better answer. The suite never comes
    near the question: those ratios are two populations, one topping out at
    2.35e+05 and one starting at 1.33e+15, 9.75 decades of empty space between
    them, and the cut sits 2.46 decades above the first and 7.30 below the
    second. It is a comparison and never a value -- numpy and torch disagree on
    the condition number by up to 16.2 decades on these same matrices -- and it
    is the gap, not the constant, that makes the port safe.

    Which side each matrix takes is decided on the device and selected with
    ``torch.where``, never with boolean-mask indexing, which would synchronise;
    and the two sides are ``inv_ex``, which stalls the host not at all, and the
    symmetric pseudo-inverse, which stalls it once. With the eigenvalues that
    is two stalls a backward against the four a literal ``cond``-then-``pinv``
    translation measures.
    """
    dg = S.diagonal(dim1=-2, dim2=-1)
    scale = torch.sqrt(torch.where(dg > 0.0, dg, torch.ones_like(dg)))
    gram = scale.unsqueeze(-1) * scale.unsqueeze(-2)
    unit = S / gram
    eigenvalues = torch.linalg.eigvalsh(unit).abs()
    half_the_mantissa = torch.finfo(S.dtype).eps ** 0.5
    ill = eigenvalues.amax(-1) * half_the_mantissa > eigenvalues.amin(-1)
    inverse = torch.where(
        ill.reshape(ill.shape + (1, 1)),
        torch.linalg.pinv(unit, hermitian=True),
        torch.linalg.inv_ex(unit, check_errors=False)[0],
    )
    return inverse / gram


def schur_multipliers(S: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Eq.14's multipliers ``S^-1 v``, over the batch at once.

    Which inverse each sample takes is its own row set's business -- a marginal
    block written out into ``F`` is rank deficient at ``D = 0``, a simplex face
    is not -- and :func:`_schur_inv` decides that per matrix, on the device, so
    the batch is one ``(B, k, k)`` stack rather than a walk, and never anything
    of size ``n``. The multiply rides with it: a ``(B, k, k)`` by ``(B, k, 1)``
    reduces in a different order than one sample's ``(k, k)`` by ``(k,)``, and
    the exact zeros several tests read off Eq.14 survive it because they are a
    kernel property -- the covector those tests use satisfies ``F w = 0``
    exactly, so this solve is applied to an exactly zero right-hand side and
    returns exactly zero whatever the reduction order was. An empty row set has
    no multiplier to solve for.
    """
    if S.shape[-1] == 0:
        return v
    return (_schur_inv(S) @ v.unsqueeze(-1)).squeeze(-1)


def _marginal_multipliers(
    incidence: TransportIncidence,
    minv: torch.Tensor,
    d: torch.Tensor,
    rows: torch.Tensor,
) -> torch.Tensor:
    """Eq.14's multipliers over a structurally described equality block.

    ``rows`` is the vector ``F`` is applied to, scattered onto the two marginals
    each variable sits in; what comes back is ``S^-1 F rows``, gathered from by
    the two callers.  The two differ only in where ``M^-1`` sits, which is what
    parts ``Pi^T w`` from ``Pi w``, so the solve itself is written once.

    ``d`` is as long as the rows the solve runs on, which is the whole block
    when it is damped and one row short of it when it is not. The marginal
    rows of a transport polytope sum to the same total mass on both sides, so
    the block has rank ``m + n - 1`` whatever the numbers are; at ``d = 0``
    that deficiency is the Gram's, and the row that carries it can be left out
    instead of discovered. Its multiplier is then zero and the rest are a
    nonsingular solve, which is what the shortened ``d`` asks for. Eq.14 reads
    only ``F^T lam``, and a projector onto a row space does not depend on which
    spanning subset describes it, so the two agree to 3.4e-15 relative on the
    real marginal Grams and the gradients they give to 1.6e-15 -- at no host
    stall, against the two the guarded inverse costs. Which of the two it is,
    is the caller's to decide and not this function's: it is decided where the
    row weights are read, on the host, and ``d`` arrives here as a device
    tensor no branch may look inside.

    The rank is ``m + n - 1`` for any strictly positive ``M^-1``, which is what
    an entropic plan has; in float64 it is that while the plan's support stays
    connected to working precision. Read against a 60-digit reference taken off
    the same ``M^-1``, on a 4x4 transport, the reduced solve is the more
    accurate of the two routes at every temperature: 2.72e-16 against the whole
    block's 7.02e-16 at ``mu = 1``, 5.31e-16 against 9.86e-15 at ``mu = 0.05``,
    1.74e-08 against 4.61e-07 at ``mu = 0.01``. Colder than that the plan
    decouples, the Gram's numerical rank falls below ``m + n - 1`` and the
    reference stops existing with it; the two then fail differently, this one
    to a non-finite answer and the pseudo-inverse to a finite one that is 23
    percent from exact at ``mu = 0.005``, and neither is the projector.
    """
    marginal, side = incidence.marginal_index(rows.device)
    reduced = torch.zeros(
        rows.shape[:-1] + (incidence.n_rows,), dtype=torch.float64, device=rows.device
    )
    reduced = reduced.index_add(-1, marginal, rows).index_add(-1, side, rows)
    spanning = d.shape[-1]
    if spanning == incidence.n_rows:
        return schur_multipliers(
            incidence.gram_batch(minv) + torch.diag_embed(d), reduced
        )
    lam, _ = torch.linalg.solve_ex(
        incidence.gram_batch(minv)[..., :spanning, :spanning],
        reduced[..., :spanning].unsqueeze(-1),
    )
    return torch.cat([lam.squeeze(-1), torch.zeros_like(reduced[..., spanning:])], -1)


def marginal_projected_covector(
    incidence: TransportIncidence,
    minv: torch.Tensor,
    d: torch.Tensor,
    w: torch.Tensor,
) -> torch.Tensor:
    """``Pi^T w`` over an equality block described by its index vectors.

    The same ``Pi^T w = w - F^T S^-1 F M^-1 w`` as the written-out rows, with
    the three places ``F`` appears read off the structure instead: ``S`` is the
    marginal Gram ``F M^-1 F^T``, ``F M^-1 w`` is a scatter-add of the weighted
    covector onto the two marginals each variable sits in, and ``F^T v`` is the
    gather back.  Neither ``F`` nor ``F M^-1`` is ever a ``(k, n)`` array, which
    is the whole reason a transport plan's backward stays linear in ``n``.

    The two index vectors and the Gram are the incidence's own, read on the
    covector's device (:meth:`~....backends.sinkhorn.TransportIncidence.marginal_index`,
    :meth:`~....backends.sinkhorn.TransportIncidence.gram_batch`), so a
    backward on a GPU rebuilds neither of them on the host.

    The solve itself, and what ``d`` being shorter than the block means, are
    :func:`_marginal_multipliers`.
    """
    marginal, side = incidence.marginal_index(w.device)
    v = _marginal_multipliers(incidence, minv, d, minv * w)
    return w - (v[..., marginal] + v[..., side])


def marginal_projected_update(
    incidence: TransportIncidence,
    minv: torch.Tensor,
    d: torch.Tensor,
    w: torch.Tensor,
) -> torch.Tensor:
    """``Pi w`` over an equality block described by its index vectors.

    :func:`marginal_projected_covector` with ``M^-1`` moved from the scatter to
    the gather: ``Pi w = w - M^-1 F^T S^-1 F w`` instead of
    ``Pi^T w = w - F^T S^-1 F M^-1 w``.  The Gram, and so the solve, is the same
    one either way.
    """
    marginal, side = incidence.marginal_index(w.device)
    v = _marginal_multipliers(incidence, minv, d, w)
    return w - minv * (v[..., marginal] + v[..., side])


def projected_covector(
    incidence: Optional[TransportIncidence],
    F: torch.Tensor,
    d: torch.Tensor,
    minv: torch.Tensor,
    w: torch.Tensor,
) -> torch.Tensor:
    """``Pi^T w``: Eq.14's projector applied to the upstream covector.

    ``M^-1`` and ``S`` are symmetric, so ``Pi = I - M^-1 F^T S^-1 F`` transposes
    to ``Pi^T = I - F^T S^-1 F M^-1``, and every step below is ``O(k n)`` or
    ``O(k^2)`` in the kept-row count ``k``: ``F`` is ``(k, n)`` and the
    ``(n, n)`` the name ``Pi`` stands for is never built. A structurally
    described equality block is not even ``(k, n)`` and goes through
    :func:`marginal_projected_covector` instead.
    """
    if incidence is not None:
        return marginal_projected_covector(incidence, minv, d, w)
    F_minv = F * minv.unsqueeze(-2)
    S = F_minv @ F.mT + torch.diag_embed(d)
    lam = schur_multipliers(S, (F_minv @ w.unsqueeze(-1)).squeeze(-1))
    return w - (F.mT @ lam.unsqueeze(-1)).squeeze(-1)


def projected_update(
    incidence: Optional[TransportIncidence],
    F: torch.Tensor,
    d: torch.Tensor,
    minv: torch.Tensor,
    w: torch.Tensor,
) -> torch.Tensor:
    """``Pi w``: Eq.14's projector applied to a native VJP update.

    The paper's Section 4.2 operator, ``g* = Pi g``.  A VJP-track method hands
    over an update rather than a covector, so ``Pi`` acts from the left and
    there is no prior to multiply.  ``Pi`` is self-adjoint under ``M`` and not
    under the identity, so this is :func:`projected_covector` with ``M^-1``
    moved from the scatter onto the gather -- ``w - M^-1 F^T S^-1 F w`` against
    ``w - F^T S^-1 F M^-1 w`` -- and the two coincide only at ``M = I``.  The
    left form is the one that keeps ``F g = 0 => g* = g``: the correction is
    then ``M^-1 F^T S^-1 (F g)`` and ``F g`` is already zero, while the
    covector form weights ``g`` by ``M^-1`` before it ever reaches ``F``.

    Same cost as the covector form, the same Schur complement and the same
    single ``(k, n)`` array. A genuinely dense ``M^-1`` is applied as the matrix
    it is and the ``(n, n)`` operator is still never built, which the Jacobian
    track cannot say: there the prior has to meet ``Pi`` as a matrix product.
    """
    if incidence is not None:
        return marginal_projected_update(incidence, minv, d, w)
    dense = minv.dim() == 3
    F_minv = F @ minv if dense else F * minv.unsqueeze(-2)
    S = F_minv @ F.mT + torch.diag_embed(d)
    lam = schur_multipliers(S, (F @ w.unsqueeze(-1)).squeeze(-1))
    row = (F.mT @ lam.unsqueeze(-1)).squeeze(-1)
    return w - ((minv @ row.unsqueeze(-1)).squeeze(-1) if dense else minv * row)


def _schur_inv_np(S: NDArray) -> NDArray:
    """:func:`_schur_inv` at the ndarray boundary the accessors are specified at.

    The accessors (``jacobian``, ``active_rows``, ``relaxation``,
    ``stiffness``, ``weights``) are ndarray-in and ndarray-out by signature, and
    the two projectors below serve them. One Schur inverse serves both them and
    the operator, so what an accessor reports is the inverse the backward ran
    on and not a second spelling of it.
    """
    inverse: NDArray = _schur_inv(torch.as_tensor(S, dtype=torch.float64)).cpu().numpy()
    return inverse


def projector_Pi(F: NDArray, d: NDArray, Minv: NDArray) -> NDArray:
    """Bare Eq.14 projector ``Pi = I - M^-1 F^T (F M^-1 F^T + D)^-1 F``."""
    n = Minv.shape[0]
    if F.shape[0] == 0:
        return np.eye(n)
    D = np.diag(d)
    S = F @ Minv @ F.T + D
    Pi: NDArray = np.eye(n) - Minv @ F.T @ _schur_inv_np(S) @ F
    return Pi


def projector_K(F: NDArray, d: NDArray, Minv: NDArray) -> NDArray:
    """Dense ``K = Pi M^-1``."""
    if F.shape[0] == 0:
        return Minv.copy()
    D = np.diag(d)
    S = F @ Minv @ F.T + D
    K: NDArray = Minv - Minv @ F.T @ _schur_inv_np(S) @ F @ Minv
    return K


def dense_projected_covector(
    F: torch.Tensor,
    d: torch.Tensor,
    minv: torch.Tensor,
    prior: torch.Tensor,
    w: torch.Tensor,
) -> torch.Tensor:
    """``w J`` for a program whose ``J = Pi P`` is ``(n, n)`` for real.

    A full QP ``Q`` inverts to a dense ``M^-1``, and a program may supply a
    prior matrix no diagonal describes; either way there is no matrix-free form
    left to apply, so the projector is built, multiplied by the prior and
    applied to the covector -- over the whole batch, on the covector's own
    device. The same ``Pi`` :func:`projector_Pi` returns, in the same order:
    ``I - M^-1 F^T S^-1 F``, then ``Pi P``, then ``w`` against it. An empty row
    set is that same ``Pi = I`` with nothing to solve for, the STE corner, and
    it is written out because a zero-width Schur complement has no conditioning
    to read.
    """
    if F.shape[-2] == 0:
        return (w.unsqueeze(-2) @ prior).squeeze(-2)
    S = F @ minv @ F.mT + torch.diag_embed(d)
    identity = torch.eye(minv.shape[-1], dtype=torch.float64, device=minv.device)
    Pi = identity - minv @ F.mT @ _schur_inv(S) @ F
    return (w.unsqueeze(-2) @ (Pi @ prior)).squeeze(-2)


def effect_covector(
    incidence: Optional[TransportIncidence],
    F: torch.Tensor,
    d: torch.Tensor,
    minv: torch.Tensor,
    prior: torch.Tensor,
    w: torch.Tensor,
    track: Track = "jacobian",
) -> torch.Tensor:
    """The operator applied to what the caller propagated, one row per sample.

    On the Jacobian track that is ``w J`` for Eq.14's ``J = Pi_{M,Omega} P``.
    ``w J = (Pi P)^T w = P (Pi^T w)`` as long as ``P`` is the diagonal it
    usually is, so neither factor is formed: :func:`projected_covector` applies
    ``Pi^T`` and the prior multiplies the result coordinatewise. A dense
    ``M^-1`` or a program's own prior matrix has an ``(n, n)`` ``J`` for real
    and takes :func:`dense_projected_covector` instead; the shape ``minv`` came
    back in is the test, and it is the only thing that tells the two apart.

    On the VJP track (Section 4.2) there is no prior and ``w`` is the method's
    own update, so the operator is ``Pi w`` and the prior is not read at all --
    including in the dense case, where a program's own prior matrix would be
    dropped rather than applied, which is why the layer refuses that pairing at
    construction.
    """
    if track == "vjp":
        return projected_update(incidence, F, d, minv, w)
    if minv.dim() == 3:
        return dense_projected_covector(F, d, minv, prior, w)
    return prior * projected_covector(incidence, F, d, minv, w)


__all__ = [
    "certificate_D",
    "dense_projected_covector",
    "effect_covector",
    "equality_D",
    "marginal_projected_covector",
    "marginal_projected_update",
    "projected_covector",
    "projected_update",
    "projector_Pi",
    "projector_K",
    "relaxation_D",
    "schur_multipliers",
    "spanning_D",
]
