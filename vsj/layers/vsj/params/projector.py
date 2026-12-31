"""VSJ Eq.14: ``Pi = I - M^-1 F^T (F M^-1 F^T + D)^-1 F``, ``J = Pi P``."""

from typing import Any, Optional, Tuple, cast, overload

import numpy as np
import torch
from numpy.typing import NDArray

from ....backends.sinkhorn import TransportIncidence
from .omega import Certificate, Constraints, OmegaSpec, _row_omegas
from .prior import Track

#: One row's ``(lambda, r)``: the dual the paper's weighting divides by and the
#: residual it adds ``mu`` to.
RowCertificate = Tuple[NDArray[np.float64], NDArray[np.float64]]


def _normalize_rows(
    rows: NDArray[np.float64],
) -> Tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.bool_]]:
    """Unit-normalize constraint rows and report their scales and support."""
    scales = np.linalg.norm(rows, axis=1)
    nonzero = scales > 0.0
    safe_scales = np.where(nonzero, scales, 1.0)
    return rows / safe_scales[:, None], scales, nonzero


def relaxation_D(
    duals: NDArray[np.float64], residuals: NDArray[np.float64], mu: float
) -> NDArray[np.float64]:
    """The paper's own per-row diagonal ``d = (r + mu) / lambda`` (l.402-416).

    The paper assigns this weight to inequality and bound rows. A row with no
    dual (``lambda == 0``) is not in the active set: its ``d`` is infinite and
    Eq.14 sends an infinite ``d`` to zero contribution, so the row is not there
    at all. That is exact arithmetic and not a tolerance, and the ``0/0`` of
    ``lambda = r = mu = 0`` takes the same branch.
    """
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        relaxed: NDArray[np.float64] = np.where(
            duals == 0.0, np.inf, (residuals + mu) / duals
        )
    return relaxed


def equality_D(
    omega_eq: "Optional[OmegaSpec]",
    n_eq: int,
    certificate: Optional[RowCertificate] = None,
    mu: float = 0.0,
) -> NDArray[np.float64]:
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
        weighted: NDArray[np.float64] = np.where(om > 0.0, (1.0 - om) / om, np.inf)
    return weighted


def _equality_certificate(
    A_eq: Optional[NDArray[np.float64]],
    b_eq: Optional[NDArray[np.float64]],
    x: NDArray[np.float64],
    y_eq: Optional[NDArray[np.float64]],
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


def spanning_D(d_eq: NDArray[np.float64]) -> NDArray[np.float64]:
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
    tangent: "Optional[Tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]]" = None,
    slacks: "Optional[Tuple[Optional[NDArray[np.float64]], Optional[NDArray[np.float64]], Optional[NDArray[np.float64]]]]" = None,
    tikhonov: float = 0.0,
) -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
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

    ``slacks`` lets a program hand in the slacks it MEASURED, as
    ``(ub, lo, hi)``: an ``A_ub``-length vector and two n-length vectors, each
    optional. Without it the slack is recomputed here as ``b - A x`` clamped at
    zero, and for a program that returns an ``x`` a hair outside its own face
    that clamp lands on exactly zero -- which sets ``d = mu / y``, and at
    ``mu = 0`` pins the row hard. An interior-point program does not have to
    guess: its own slack VARIABLE is a positive number carried through the
    solve, and handing it in is the difference between the row being weighted by
    the barrier and the row being pinned. Measured on the portfolio budget under
    IntOpt: exact agreement where the row is slack, and the two instances where
    it binds are the two where the recomputed slack had clamped to zero while
    the barrier's own value was 2.8e-03.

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

    s_ub, s_lo, s_hi = slacks if slacks is not None else (None, None, None)

    def _clip(v: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.maximum(np.asarray(v, dtype=np.float64).reshape(-1), 0.0)

    equality_rows = (
        np.zeros((0, n)) if A_eq is None else np.asarray(A_eq, dtype=np.float64)
    )

    n_eq = 0 if A_eq is None else A_eq.shape[0]
    n_ub = 0 if A_ub is None else A_ub.shape[0]
    n_bounds = int(np.isfinite(lo).sum() + np.isfinite(hi).sum())
    specified_omegas = (
        None if omega_ub is None else _row_omegas(omega_ub, n_ub + n_bounds, "omega_ub")
    )
    normalize_ub = (
        np.ones(n_ub, dtype=bool)
        if specified_omegas is None
        else (specified_omegas[:n_ub] != 0.0) & (specified_omegas[:n_ub] != 1.0)
    )

    ub_duals: NDArray[np.float64]
    ub_slacks: NDArray[np.float64]
    represented_ub: NDArray[np.float64]
    nonzero_ub: NDArray[np.bool_]
    if A_ub is None:
        represented_ub = np.zeros((0, n))
        nonzero_ub = np.zeros(0, dtype=bool)
        ub_duals, ub_slacks = np.zeros(0), np.zeros(0)
    else:
        assert y_ub is not None
        inequality_rows = np.asarray(A_ub, dtype=np.float64)
        normalized_ub, ub_scales, nonzero_ub = _normalize_rows(inequality_rows)
        safe_ub_scales = np.where(nonzero_ub, ub_scales, 1.0)
        represented_ub = np.where(normalize_ub[:, None], normalized_ub, inequality_rows)
        raw_ub_duals = np.asarray(y_ub, dtype=np.float64)
        # cast: an A_ub block always comes with its b_ub in Constraints
        b_ub_nn = cast("NDArray[np.float64]", b_ub)
        raw_ub_slacks = _clip(s_ub) if s_ub is not None else _clip(b_ub_nn - A_ub @ x)
        ub_duals = np.where(normalize_ub, raw_ub_duals * ub_scales, raw_ub_duals)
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
    lo_slacks = _clip(s_lo)[at_lo] if s_lo is not None else _clip(x[at_lo] - lo[at_lo])
    hi_slacks = _clip(s_hi)[at_hi] if s_hi is not None else _clip(hi[at_hi] - x[at_hi])
    bound_slacks = np.concatenate([lo_slacks, hi_slacks])[source_order]

    # The equality dual and residual are measured only for the weighting that
    # reads them; a named omega_eq costs no matvec.
    eq_cert = (
        None if omega_eq is not None else _equality_certificate(A_eq, b_eq, x, y_eq)
    )
    eq_d = equality_D(omega_eq, n_eq, eq_cert, mu)
    y = np.concatenate([ub_duals, bound_duals])
    residuals = np.concatenate([ub_slacks, bound_slacks])
    ub_d = relaxation_D(y, residuals, mu)
    if specified_omegas is not None:
        with np.errstate(divide="ignore"):
            spec_d = np.where(
                specified_omegas > 0.0,
                (1.0 - specified_omegas) / specified_omegas,
                np.inf,
            )
        ub_d = np.where(np.isfinite(ub_d), spec_d, np.inf)
    if tikhonov:
        # The additive Tikhonov seat of a vendor's damped Schur solve: Eq.14's
        # Schur is F M^-1 F^T + D, and a solver that stabilises with
        # ``+ damping I`` over ITS rows is this same system with
        # ``d_row += damping`` in the RAW row's units (derived and locked
        # bitwise against the vendored IntOpt Eq-8 backward:
        # d = x_s/z_s + damping reproduces it to 6.6e-24; the paper's own
        # L657-668 frames D as the Tikhonov regulariser of this complement).
        # A row represented normalized (f / kappa) sees the offset as
        # tikhonov / kappa^2, which is the same raw-space constant.
        eq_d = eq_d + tikhonov
        ub_scale_sq = np.concatenate(
            [
                (
                    np.where(normalize_ub, np.where(nonzero_ub, ub_scales, 1.0), 1.0)
                    ** 2
                    if A_ub is not None
                    else np.zeros(0)
                ),
                np.ones(bound_at.size),
            ]
        )
        ub_d = ub_d + tikhonov / ub_scale_sq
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
    d_kept = d[keep]

    # A CURVED constraint contributes its TANGENT, not a stored row. Eq.14's F is
    # not required to be the program's linear blocks -- it is required to span
    # the tangent space of the active constraints, and for a smooth
    # `g(x) <= v` that tangent is `grad g(s*)^T`. For an ellipsoid
    # `x^T Q x <= gamma` that is `2 Q s*`, which MOVES with the solution, so it
    # arrives per SAMPLE here instead of out of blocks fixed at construction.
    #
    # Appended after the bound rows are selected, deliberately: `keep_bound`
    # slices `keep` by position, so putting these into `d` any earlier shifts
    # that slice and silently mis-selects the bound rows.
    #
    # Its `d` is the same quotient every other row gets, `(slack + mu)/y` with
    # the constraint's own slack `gamma - s^T Q s` and cvxpy's dual, so an
    # inactive ellipsoid leaves exactly as smoothly as an inactive bound and no
    # threshold is introduced for it.
    if tangent is not None:
        t_rows, t_duals, t_slacks = tangent
        t_rows = np.asarray(t_rows, dtype=np.float64).reshape(-1, n)
        t_duals = np.asarray(t_duals, dtype=np.float64).reshape(-1)
        t_slacks = np.maximum(np.asarray(t_slacks, dtype=np.float64).reshape(-1), 0.0)
        if t_rows.shape[0]:
            with np.errstate(divide="ignore", invalid="ignore"):
                t_d = np.where(t_duals > 0.0, (t_slacks + mu) / t_duals, np.inf)
            live = np.isfinite(t_d)
            if live.any():
                F = np.concatenate([F, t_rows[live]])
                d_kept = np.concatenate([d_kept, t_d[live]])
    return F, d_kept


def _unit_diagonal(S: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """``S`` scaled to a unit diagonal, and the scaling that undoes it."""
    dg = S.diagonal(dim1=-2, dim2=-1)
    scale = torch.sqrt(torch.where(dg > 0.0, dg, torch.ones_like(dg)))
    gram = scale.unsqueeze(-1) * scale.unsqueeze(-2)
    return S / gram, gram


def _diagonal_scale(S: torch.Tensor) -> torch.Tensor:
    """The square root of ``S``'s diagonal, ``1`` where that is not positive."""
    dg = S.diagonal(dim1=-2, dim2=-1)
    return torch.sqrt(torch.where(dg > 0.0, dg, torch.ones_like(dg)))


def _eigh_on_support(unit: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """``torch.linalg.eigh`` of a PSD stack, taken on each matrix's SUPPORT.

    A zero diagonal entry of a PSD matrix is a zero row and column (``S_ii =
    F_i M^-1 F_i^T = 0`` means ``M^-1/2 F_i^T = 0``, so every ``S_ij`` is 0):
    an exactly null direction. A metric whose inverse is exactly zero on the
    coordinates the forward pinned -- ``s/mu`` at an LP vertex, 740 of 780 on
    TSP k=40 -- leaves ``S`` with that many empty rows at ``d = 0``, and
    LAPACK's ``syevd`` does not converge on them ("too many repeated
    eigenvalues", measured). Their eigenpairs
    are known, 0 on the unit vector, so the factorization runs on the nonzero
    block alone and is embedded back, sample by sample; a stack whose every
    matrix has a full support takes the batched call as before.
    """
    dg = unit.diagonal(dim1=-2, dim2=-1)
    support = dg != 0.0
    if bool(support.all()):
        full_values, full_vectors = torch.linalg.eigh(unit)
        return full_values, full_vectors
    k = unit.shape[-1]
    flat = unit.reshape(-1, k, k)
    on = support.reshape(-1, k)
    values = torch.zeros(flat.shape[:-1], dtype=unit.dtype, device=unit.device)
    vectors = torch.zeros_like(flat)
    for b in range(flat.shape[0]):
        idx = torch.nonzero(on[b]).reshape(-1)
        null = torch.nonzero(~on[b]).reshape(-1)
        m = idx.numel()
        # ascending over the whole spectrum: the null directions' zeros come
        # first, the block's eigenvalues follow in their own order
        vectors[b, null, torch.arange(null.numel(), device=unit.device)] = 1.0
        if m == 0:
            continue
        v, q = torch.linalg.eigh(flat[b][idx][:, idx])
        values[b, k - m :] = v
        vectors[b, idx.unsqueeze(-1), torch.arange(k - m, k, device=unit.device)] = q
    return values.reshape(unit.shape[:-1]), vectors.reshape(unit.shape)


def _ill_conditioned(S: torch.Tensor) -> torch.Tensor:
    """Per matrix: is the unit-diagonal ``S`` past the half-mantissa cut."""
    unit, _gram = _unit_diagonal(S)
    eigenvalues = _eigh_on_support(unit)[0].abs()
    half_the_mantissa = torch.finfo(S.dtype).eps ** 0.5
    top = eigenvalues.amax(-1)
    past_cut: torch.Tensor = top * half_the_mantissa > eigenvalues.amin(-1)
    # A ratio test says nothing at 0/0. When the whole spectrum is zero -- which
    # happens when d = 0 meets a metric whose inverse is exactly zero on every
    # active coordinate -- the comparison above reads 0 > 0, answers ``well
    # conditioned, and inv_ex inverts the zero matrix and returns non-finite
    # values with check_errors=False. Send that case to the pseudo-inverse.
    both: torch.Tensor = past_cut | (top <= 0.0)
    return both


def _schur_inv(S: torch.Tensor, rank: Optional[torch.Tensor] = None) -> torch.Tensor:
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

    ``rank``, when :func:`schur_solve` knows it, is the row rank of
    ``[F | diag d]``, and the pseudo-inverse then keeps exactly that many
    eigen-directions. The cut above is asked of the dtype; the rank is a fact
    about the rows, and where the two disagree the rows are right. At a fully
    pinned vertex under ``Omega = I`` -- every coordinate on a bound, the box
    rows and the equality block together, ``d = 0`` throughout -- ``F`` has
    rank ``n`` against ``k > n`` rows, so ``S = F M^-1 F^T`` is singular by
    ``k - n`` directions in exact arithmetic and ``Pi`` is exactly zero. In
    float64 those directions come back at roundoff, and the roundoff is graded
    by ``M^-1``: at OptNet's ``Q = L L^T + 1e-4 I`` (cond 7e5) they sit near
    ``eps * cond``, 1e-10 of the largest, two decades ABOVE the ``eps * k``
    cut ``pinv`` applies, and inverting them is a 1e10 amplification of noise.
    Measured on the matching polytope at the trainers' cost scale:
    ``max|J|`` 8.6 from the cut, 3.5e-09 from the rank, against an exact zero
    (``subsume/tests/framework/test_graded_schur_rank.py``). The same rows go
    dependent OFF the vertex too -- a degree row whose other coordinates are
    pinned at zero is a consequence of the box rows -- and there ``Pi`` is not
    zero and the cut alone returned an operator 10x off (3.4 on 0.33,
    ``subsume/tests/jacobian/test_optnet_learned_weight.py``), the regime a
    training run spends most of its steps in. A direction the rank keeps but
    the dtype cannot resolve -- an eigenvalue at or below the cut -- is still
    left out: the rank bounds the count from above, it never inverts roundoff.
    """
    unit, gram = _unit_diagonal(S)
    if rank is not None:
        values, vectors = _eigh_on_support(unit)
        k = values.shape[-1]
        order = torch.arange(k, device=values.device).expand(values.shape)
        kept = torch.as_tensor(rank, device=values.device)
        cut = torch.finfo(values.dtype).eps * k * values.abs().amax(-1, keepdim=True)
        keep = (order >= (k - kept).unsqueeze(-1)) & (values > cut)
        inv_values = torch.where(keep, 1.0 / values, torch.zeros_like(values))
        truncated: torch.Tensor = (vectors * inv_values.unsqueeze(-2)) @ vectors.mT
        return truncated / gram
    ill = _ill_conditioned(S)
    # ``torch.where`` evaluates both branches, so the pseudo-inverse -- an SVD
    # -- used to be paid on every call even when no matrix in the batch was
    # ill-conditioned (measured by predopt on Knapsack: 2x at k = 12 to 29x at
    # k = 96 of pure overhead). The selection is unchanged; only the branch
    # that no matrix takes is left unbuilt.
    inverse: torch.Tensor
    if not bool(ill.any()):
        inverse = torch.linalg.inv_ex(unit, check_errors=False)[0]
    elif bool(ill.all()):
        inverse = torch.linalg.pinv(unit, hermitian=True)
    else:
        inverse = torch.where(
            ill.reshape(ill.shape + (1, 1)),
            torch.linalg.pinv(unit, hermitian=True),
            torch.linalg.inv_ex(unit, check_errors=False)[0],
        )
    return inverse / gram


_SCHUR_METHODS = ("solve", "inverse")
_schur_method = "solve"


def set_schur_method(method: str) -> str:
    """Choose how Eq.14's Schur system is solved, and return the method used before.

    ``"solve"`` is :func:`schur_solve`. ``"inverse"`` multiplies by the inverse of the unit-diagonal ``S``, or by its
    pseudo-inverse past the half-mantissa cut. The two agree up to float64 rounding on well-conditioned systems.
    """
    global _schur_method
    if method not in _SCHUR_METHODS:
        raise ValueError(f"method must be one of {_SCHUR_METHODS}, got {method!r}")
    before, _schur_method = _schur_method, method
    return before


def _plain_schur_inv(S: torch.Tensor) -> torch.Tensor:
    """The inverse of ``S`` on a unit diagonal, chosen per matrix by its condition number."""
    unit, gram = _unit_diagonal(S)
    eigenvalues = torch.linalg.eigvalsh(unit).abs()
    half_the_mantissa = torch.finfo(S.dtype).eps ** 0.5
    ill = eigenvalues.amax(-1) * half_the_mantissa > eigenvalues.amin(-1)
    inverse = torch.where(
        ill.reshape(ill.shape + (1, 1)),
        torch.linalg.pinv(unit, hermitian=True),
        torch.linalg.inv_ex(unit, check_errors=False)[0],
    )
    return inverse / gram


def _qr_rank(F: torch.Tensor, shape_max: Optional[int] = None) -> torch.Tensor:
    """Numerical row rank of ``F`` from an unpivoted QR, batched, on ``F``'s
    own device. The ``R`` diagonal against ``matrix_rank``'s own tolerance
    (``sigma_max * max(shape) * eps``, sigma_max bounded by the largest
    ``|R_ii|``) is ~100x cheaper than the SVD ``matrix_rank`` runs and agrees
    with it on the structured incidence blocks Eq.14 sees (48/48 across
    seeds, sizes, dependency structures and column permutations).
    Unpivoted QR is not rank-revealing on an adversarial ordering; this is
    the accelerator arm only, where the numerics already carry the device's
    rounding, and the CPU path keeps the SVD."""
    m = F.mT if F.shape[-2] < F.shape[-1] else F
    R = torch.linalg.qr(m, mode="r").R
    dg = R.diagonal(dim1=-2, dim2=-1).abs()
    span = max(F.shape[-2:]) if shape_max is None else shape_max
    cut = dg.amax(-1, keepdim=True) * (span * torch.finfo(F.dtype).eps)
    rank: torch.Tensor = (dg > cut).sum(-1)
    return rank


def _spectrum_solve(S: torch.Tensor, V: torch.Tensor, F: torch.Tensor) -> torch.Tensor:
    """``S^+ V`` on an accelerator, the whole chain resident on the device.

    The two-device op profile makes the SVD-based
    rank test the one op the device loses (H100 8.1 s vs MKL 5.4 s at
    Warcraft's 7584 x 7744) -- and the utilization trace then showed that
    host-side rank leaving the GPU idle ~80% of the backward. An UNPIVOTED
    QR reads the same row rank ~100x cheaper (0.64 s on the device, against
    62 s for the device SVD), so the rank is taken here on ``F``'s device
    and the whole backward stays on it: gram, eigh and this rank all run
    where the network already is, no host round-trip. ``_schur_inv``'s rank
    branch then truncates the pseudo-inverse to that row rank exactly as on
    the CPU path -- the dtype cut alone would invert graded roundoff
    (9f62296). The CPU path does not come through here and stays bit-for-bit
    what the budgets were measured on."""
    solved: torch.Tensor = _schur_inv(S, _qr_rank(F)) @ V
    return solved


def schur_solve(
    S: torch.Tensor,
    V: torch.Tensor,
    F: Optional[torch.Tensor] = None,
    d: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """``S^-1 V`` as a solve, never as an inverse applied.

    ``S = F M^-1 F^T + diag(d)`` inherits the grading of ``M^-1``. At an
    interior-point iterate ``M^-1 = diag(x/z)`` spans fourteen orders (6.0e-09
    to 2.7e+07 on the min-cut LP at thr 1e-3), ``S`` is then positive definite
    with eigenvalues down to 1e-15 of its largest, and an explicit ``S^-1``
    carries entries of size ``1/lambda_min``, each wrong by about
    ``eps * cond``; past the half-mantissa cut :func:`_schur_inv` truncates the
    smallest directions outright. The right-hand side Eq.14 applies it to,
    ``F M^-1 w``, is graded the same way, so the product cancels back to order
    one and keeps that error. Measured against the vendored IntOpt backward on
    the SAME matrix (``S`` against predopt's ``A diag(x/z) A^T``: relative
    2.0e-16): the inverse applied came back 8.9e+03 off on min-cut, 2.2e-01 on
    transport, 1.2e+01 on tsp at thr 1e-4, 2.3e+02 on the simplex, and on the
    PyEPO grid at thr 1e-2, where the cut is not reached, 2.5e-05. A Cholesky
    solve against the graded right-hand side never forms those entries -- it
    is the vendor's own ``solve(M, r, assume_a="pos")`` -- and on the same
    objects reproduces it to 4.4e-09, 1.3e-10, 1.8e-09, 1.1e-09 and 1.1e-07.
    Against a 60-digit evaluation of Eq.14 on the same ``(F, d, M^-1)``: tsp at
    thr 1e-3 exact to 8.5e-10 where the vendor's float32 cast is 1.2e-07 off;
    min-cut at thr 1e-3 4.6e-09 off on a Jacobian of 2.7e-07 built from
    1e+07-sized terms, the vendor 5.3e-09 off the same value.

    Cholesky refuses a matrix that is not positive definite in float64, which
    is the dtype's own test and not a number written here. A dependent
    equality block at ``d = 0`` (an incidence block, the transport marginals)
    makes ``S`` exactly singular, and there :func:`_schur_inv` still decides
    between the inverse and the pseudo-inverse; where roundoff lets such a
    matrix factorize the solve is as exact as the pseudo-inverse was (4.2e-17
    against 60 digits on the transport marginals). Which path a matrix takes
    is decided on the device with ``torch.where``, as the inverse is, so a
    batch mixing the two takes one path each. The rank the row test measured
    goes to :func:`_schur_inv` with the matrix, so a singular ``S`` is
    inverted on exactly the directions its rows span and on no roundoff.
    """
    if _schur_method == "inverse":
        return _plain_schur_inv(S) @ V
    # The solve runs on the unit-diagonal ``S`` (the same preconditioning the
    # inverse uses), and only where that matrix is numerically nonsingular by
    # the standard rank tolerance (``matrix_rank``'s default, ``sigma_max * n *
    # eps``): a dependent equality block at ``d = 0`` (the transport marginals)
    # has an eigenvalue at machine epsilon there and takes the pseudo-inverse,
    # the minimum-norm solution the vendors compute; IntOpt's graded ``S`` has
    # eigenvalues 6e-11 .. 2e-8 of its largest, well above epsilon and below the
    # half-mantissa cut that decides whether an INVERSE may be formed, and takes
    # the solve. ``F``, when handed over, is the same test on the rows.
    if S.device.type != "cpu" and F is not None and d is not None and not bool(d.any()):
        # the accelerator arm of the d = 0 regime: see _spectrum_solve
        return _spectrum_solve(S, V, F)
    unit, _gram = _unit_diagonal(S)
    scale = _diagonal_scale(S)
    L, info = torch.linalg.cholesky_ex(unit)
    factorized = info == 0
    # ``S = [F M^-1/2 | diag(sqrt d)] [..]^T`` is positive definite exactly when
    # ``[F | diag(d)]`` has full row rank, and that rank does not depend on the
    # metric (a positive diagonal or a PD block scales columns, never the row
    # rank). A dependent equality block at ``d = 0`` fails it; IntOpt's
    # dependent rows carry ``d > 0`` and pass it. Without the rows, the
    # unit-diagonal ``S`` itself is tested by the same standard tolerance.
    rank: Optional[torch.Tensor] = None
    if F is None or d is None:
        definite = torch.linalg.matrix_rank(unit) == unit.shape[-1]
    else:
        rows = torch.cat([F, torch.diag_embed(d)], dim=-1)
        # ``matrix_rank`` is an SVD of ``(k, n + k)`` on every call and the
        # dominant cost of the whole backward at large ``k`` (combsolvers:
        # 16.6 s of a 23 s backward at k = 7937). Its answer is certified
        # without the SVD whenever every ``d_i`` clears the tolerance:
        # ``sigma_min([F | diag d]) >= min_i d_i`` (the diagonal block alone
        # bounds it) and ``sigma_max <= ||rows||_F``, so the default cut
        # ``sigma_max * max(shape) * eps`` is at most ``||rows||_F *
        # max(shape) * eps`` -- when ``min_i d_i`` exceeds that, the SVD's
        # rank is full for that sample with certainty, and the decision is
        # bit-identical to the one it would have made. Rows with a zero
        # ``d_i`` (the exact regime the graded-rank fix was measured on) fail
        # the certificate and take the SVD exactly as before.
        eps = torch.finfo(rows.dtype).eps
        cut = rows.norm(dim=(-2, -1)) * max(rows.shape[-2:]) * eps
        certified = d.abs().amin(-1) > cut
        if bool(certified.all()):
            rank = torch.full(
                rows.shape[:-2], rows.shape[-2], dtype=torch.int64, device=rows.device
            )
        elif not bool(d.any()):
            # ``d`` identically zero appends zero columns to ``F``: the
            # singular values of ``[F | 0]`` are exactly those of ``F``, and
            # ``matrix_rank``'s cut is ``sigma_max * max(shape) * eps`` with
            # the max taken over the PADDED shape -- so counting ``F``'s own
            # singular values against that same cut is the identical integer
            # at (k, n) instead of (k, n + k) SVD cost, the ``Omega = I``
            # exact regime's whole batch (combsolvers: this SVD alone was
            # 16.6 s of a 23 s backward at k = 7937).
            # the same integer as matrix_rank at that tolerance, from an
            # unpivoted QR instead of the (k, n) SVD
            rank = _qr_rank(F, shape_max=max(rows.shape[-2:]))
        else:
            rank = torch.linalg.matrix_rank(rows)
        definite = rank == rows.shape[-2]
    take = (factorized & definite).reshape(factorized.shape + (1, 1))
    right = V / scale.unsqueeze(-1)
    solved = torch.cholesky_solve(
        right,
        torch.where(take, L, torch.eye(L.shape[-1], dtype=L.dtype, device=L.device)),
    )
    solved = solved / scale.unsqueeze(-1)
    # ``torch.where`` evaluates both branches, so the pseudo-inverse fallback
    # used to be computed on every call; when every matrix in the batch took
    # the factorized path the selected value is ``solved`` unchanged, and the
    # fallback is only worth building when at least one did not.
    if bool(take.all()):
        return solved
    return torch.where(take, solved, _schur_inv(S, rank) @ V)


def schur_multipliers(
    S: torch.Tensor,
    v: torch.Tensor,
    F: Optional[torch.Tensor] = None,
    d: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Eq.14's multipliers ``S^-1 v``, over the batch at once.

    Which solve each sample takes is its own row set's business -- a marginal
    block written out into ``F`` is rank deficient at ``D = 0``, a simplex face
    is not -- and :func:`schur_solve` decides that per matrix, on the device, so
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
    return schur_solve(S, v.unsqueeze(-1), F, d).squeeze(-1)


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
    lam = schur_multipliers(S, (F_minv @ w.unsqueeze(-1)).squeeze(-1), F, d)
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
    lam = schur_multipliers(S, (F @ w.unsqueeze(-1)).squeeze(-1), F, d)
    row = (F.mT @ lam.unsqueeze(-1)).squeeze(-1)
    return w - ((minv @ row.unsqueeze(-1)).squeeze(-1) if dense else minv * row)


def _schur_solve_np(
    S: NDArray[np.float64],
    V: NDArray[np.float64],
    F: Optional[NDArray[np.float64]] = None,
    d: Optional[NDArray[np.float64]] = None,
) -> NDArray[np.float64]:
    """:func:`schur_solve` at the ndarray boundary the accessors are specified at.

    The accessors (``jacobian``, ``active_rows``, ``relaxation``,
    ``stiffness``, ``weights``) are ndarray-in and ndarray-out by signature, and
    the two projectors below serve them. One Schur solve serves both them and
    the operator, so what an accessor reports is the solve the backward ran
    on and not a second spelling of it.
    """
    solved: NDArray[np.float64] = (
        schur_solve(
            torch.as_tensor(S, dtype=torch.float64),
            torch.as_tensor(V, dtype=torch.float64),
            None if F is None else torch.as_tensor(F, dtype=torch.float64),
            None if d is None else torch.as_tensor(d, dtype=torch.float64),
        )
        .cpu()
        .numpy()
    )
    return solved


def projector_Pi(
    F: NDArray[np.float64], d: NDArray[np.float64], Minv: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Bare Eq.14 projector ``Pi = I - M^-1 F^T (F M^-1 F^T + D)^-1 F``.

    A 1-D ``Minv`` is the diagonal metric as a vector and is applied by
    broadcast; multiplying by the ``np.diag`` matrix instead only ever adds
    exact zeros, so the two are bit-identical and the dense one is never
    built.
    """
    n = Minv.shape[0] if Minv.ndim == 1 else Minv.shape[-1]
    if F.shape[0] == 0:
        return np.eye(n)
    if Minv.ndim == 1:
        S = (F * Minv[None, :]) @ F.T + np.diag(d)
        Pi: NDArray[np.float64] = np.eye(n) - (Minv[:, None] * F.T) @ _schur_solve_np(
            S, F, F, d
        )
        return Pi
    S = F @ Minv @ F.T + np.diag(d)
    dense_Pi: NDArray[np.float64] = np.eye(n) - Minv @ F.T @ _schur_solve_np(S, F, F, d)
    return dense_Pi


def projector_K(
    F: NDArray[np.float64], d: NDArray[np.float64], Minv: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Dense ``K = Pi M^-1``."""
    if F.shape[0] == 0:
        return Minv.copy()
    D = np.diag(d)
    S = F @ Minv @ F.T + D
    K: NDArray[np.float64] = Minv - Minv @ F.T @ _schur_solve_np(S, F @ Minv, F, d)
    return K


@overload
def projector_K_primal(
    F: NDArray[np.float64], d: NDArray[np.float64], M: NDArray[np.float64]
) -> NDArray[np.float64]: ...


@overload
def projector_K_primal(
    F: torch.Tensor, d: torch.Tensor, M: torch.Tensor
) -> torch.Tensor: ...


def projector_K_primal(F: Any, d: Any, M: Any) -> Any:
    """``K = Pi M^-1`` from Eq.14 BEFORE the Woodbury step -- no ambient ``M^-1``.

    :func:`projector_K` evaluates Eq.14 as the paper prints it, and the paper
    prints it *after* "applying the Woodbury identity", which assumes ``M^-1``
    exists. It does not always. The pnorm cone's curvature
    ``H = (mu/||s||)(I - s_hat s_hat^T)`` is singular along ``s`` -- ``||s||`` is
    homogeneous of degree one -- so the shipped path either dies in
    ``np.linalg.inv`` or has to be handed a ridged stand-in ``H + mu I``, which is
    a DIFFERENT operator (measured: 0.733 relative, an order-one departure, not a
    tolerance).

    Going back one step in the paper's own derivation removes the assumption. Sec
    3.4 poses

        J* = argmin  1/2 tr((J - P)' M (J - P)) + 1/2 tr(J' F' Gamma F J)

    whose normal equations are ``(M + F' Gamma F) J = M P``. On the Jacobian track
    ``P = -M^-1``, so ``M P = -I`` and **the inverse cancels**:

        J* = -(M + F' Gamma F)^-1

    with ``Gamma = D^-1``, i.e. ``Gamma_i = 1/d_i``. Rows pinned hard (``d = 0``,
    ``Omega = I``) are the ``Gamma -> inf`` limit, which is not a large number to
    pick but a constraint: ``F0 J = 0``. Solving the same problem under it gives
    the one form below, over ``N0 = null(F0)``:

        J* = N0 (N0' (M + F+' Gamma+ F+) N0)^-1 N0'

    ``M + F' Gamma F`` is positive definite whenever ``M`` is positive definite on
    ``ker(F)`` even if it is singular on the ambient space: for ``v != 0``, either
    ``F v != 0`` and the second term is positive, or ``v in ker(F)`` where ``M``
    is. That is exactly the pnorm case, since ``ker(H) = span{s}`` and ``s`` leaves
    ``ker(F)`` whenever a constraint row is live.

    A strict generalisation, not a variant. Measured against :func:`projector_K`
    on an invertible ``M`` (n=8, 3 constraint rows): all-hard ``d=0`` 4.12e-16,
    all-soft adaptive ``d>0`` 2.78e-17, mixed 4.16e-17 -- the same operator. On a
    singular ``M``, where :func:`projector_K` cannot run at all, this returns the
    reduced/full-KKT-block sensitivity to **0.00e+00**, against 3.66 for the
    ridged stand-in.
    """
    n = M.shape[0]
    torch_in = isinstance(M, torch.Tensor)
    # Stays in whatever it was handed. The backward calls this with torch on the
    # device the solve ran on, and converting to numpy and back would cost a sync
    # per sample AND drop the graph -- which is exactly why a learned metric
    # (OptNet's Q = L L^T + eps I) has no gradient path today.
    lib: Any = torch if torch_in else np
    eye = torch.eye(n, dtype=M.dtype, device=M.device) if torch_in else np.eye(n)
    if F.shape[0] == 0:
        return lib.linalg.inv(M)
    d_flat = d.reshape(-1)
    hard = d_flat == 0.0
    A = M
    if bool((~hard).any()):
        F_soft = F[~hard]
        gamma = 1.0 / d_flat[~hard]
        A = A + F_soft.T @ (gamma[:, None] * F_soft)
    if bool(hard.any()):
        F_hard = F[hard]
        rank = int(lib.linalg.matrix_rank(F_hard))
        N0 = lib.linalg.svd(F_hard)[2][rank:].T
        if N0.shape[1] == 0:  # the hard rows span everything: nothing survives
            return (
                torch.zeros_like(M) if torch_in else np.zeros((n, n), dtype=np.float64)
            )
    else:
        N0 = eye
    K = N0 @ lib.linalg.inv(N0.T @ A @ N0) @ N0.T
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
    if _schur_method == "inverse":  # the products in the order of the inverse form
        Pi = identity - minv @ F.mT @ _plain_schur_inv(S) @ F
    else:
        Pi = identity - minv @ F.mT @ schur_solve(S, F, F, d)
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
    "schur_solve",
    "set_schur_method",
    "spanning_D",
]
