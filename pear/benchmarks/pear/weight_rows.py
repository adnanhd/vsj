"""The constraint weights that replace the adaptive ones in Fig. 4(a) (run_ablation.sh)."""

from __future__ import annotations

import hashlib

import numpy as np

import benchmarks.pear.library  # noqa: F401  (the vsj library)
from vsj.layers.vsj.params.projector import relaxation_D

WEIGHT_MODES = ("adaptive", "shuffled", "zero")
ROW_GROUPS = ("capacity", "lower", "upper")


def row_ids(certificate, constraints, mu, capacity_scale):
    """(group, index) of each row group_weighted_rows keeps, in its order: capacity rows, then lower and upper per item."""
    _, _, A, b, lo, hi = constraints
    point, _, dual, lower, upper = certificate
    scales = np.linalg.norm(A, axis=1)
    slack = np.maximum(b - A @ point, 0.0) / np.where(scales > 0, scales, 1.0)
    dual = dual * scales
    keep = (dual > 0) & (scales > 0) & np.isfinite(relaxation_D(dual, slack, mu))
    keep &= np.isfinite(relaxation_D(dual, slack, mu * capacity_scale))
    ids = [("capacity", int(i)) for i in np.flatnonzero(keep)]
    for i in range(len(point)):
        for group, bound, y, residual in (
            ("lower", lo[i], lower[i], max(point[i] - lo[i], 0.0)),
            ("upper", hi[i], upper[i], max(hi[i] - point[i], 0.0)),
        ):
            if np.isfinite(bound) and y > 0 and np.isfinite(relaxation_D(y, residual, mu)):
                ids.append((group, i))
    return ids


def row_permutation(ids, permutation_seed, group):
    """One fixed permutation per set of rows and seed."""
    priorities = [hashlib.sha256(
        f"knapsack-mechanism-v1:{permutation_seed}:{group}:{int(i)}".encode()
    ).digest() for i in ids]
    return np.array(sorted(range(len(ids)), key=lambda k: (priorities[k], int(ids[k]))), dtype=int)


def shuffle_within_groups(d, ids, permutation_seed):
    """Permute the weights inside the capacity, lower and upper rows."""
    if len(d) != len(ids):
        raise RuntimeError("Row identities do not align with the rows")
    shuffled = d.copy()
    for group in ROW_GROUPS:
        positions = np.array([k for k, (g, _) in enumerate(ids) if g == group], dtype=int)
        if len(positions) > 1:
            sources = [ids[k][1] for k in positions]
            shuffled[positions] = d[positions[row_permutation(sources, permutation_seed, group)]]
    return shuffled


def replaced_rows(F, d, certificate, constraints, configuration):
    """The adaptive rows F with other weights, as d = 1 / gamma.

    shuffled: the adaptive weights, permuted within row groups; zero: no correction."""
    mode = configuration.weight_mode
    if mode == "shuffled":
        ids = row_ids(certificate, constraints, configuration.mu, configuration.capacity_mu_scale)
        return F, shuffle_within_groups(d, ids, configuration.permutation_seed)
    if mode == "zero":
        n = len(certificate[0])
        return np.zeros((1, n)), np.ones(1)
    raise ValueError(f"Unknown weight mode {mode!r}")
