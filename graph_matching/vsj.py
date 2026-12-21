"""The paper's loss-dependent VSJ correction of Blackbox's update, on the program LPMP solves:

    g* = (M + F^T Gamma F)^-1 M g = g - M^-1 F^T (F M^-1 F^T + D)^-1 F g,   D = diag(1 / gamma_k),

with M = Q_theta held by its diagonal, the equalities strict (d = 0) and the matching inequalities and box faces
weighted adaptively, gamma_k = lambda_k / (r_k + mu), lambda_k read off LPMP's dual point. The program is the lifted
one of the paper's squared-loss runs: x (ns*nt assignments), the left unaries (ns*(nt+1)) and right unaries
(nt*(ns+1)) of LPMP's two MRFs with their non-assignment label, and one (nt+1)^2 pairwise block per directed edge of
the left graph. The Schur system is solved by Jacobi-preconditioned conjugate gradients to an absolute residual of
1e-4 in at most min(500, rows) iterations, as in those runs."""
import torch

CG_TOL, CG_ITERS = 1e-4, 500


def lifted_point(s, el):
    """The matching s (ns, nt) in the lifted variables."""
    ns, nt = s.shape
    mu_l = torch.cat([s, (1.0 - s.sum(1)).unsqueeze(1)], dim=1)
    mu_r = torch.cat([s.T, (1.0 - s.sum(0)).unsqueeze(1)], dim=1)
    labels = torch.where(s.sum(1) > 0, s.argmax(1), torch.full_like(s.sum(1), nt).long())
    pair = torch.zeros(el.shape[1], (nt + 1) * (nt + 1), dtype=s.dtype, device=s.device)
    pair[torch.arange(el.shape[1], device=s.device), labels[el[0]] * (nt + 1) + labels[el[1]]] = 1.0
    return torch.cat([s.reshape(-1), mu_l.reshape(-1), mu_r.reshape(-1), pair.reshape(-1)])


def sparse(rows, cols, values, shape):
    return torch.sparse_coo_tensor(torch.stack([rows, cols]), values, shape).coalesce()


def constraints(ns, nt, el):
    """The equality rows (simplices, couplings x = mu^L = mu^R, marginalizations of each pairwise block) and the
    matching inequality rows (sum_j x_ij <= 1, sum_i x_ij <= 1) of the lifted program, as sparse matrices."""
    dev, e1 = el.device, el.shape[1]
    ar = lambda k: torch.arange(k, device=dev)
    n_x, w = ns * nt, (nt + 1) * (nt + 1)
    off_l, off_r = n_x, n_x + ns * (nt + 1)
    off_p = off_r + nt * (ns + 1)
    n = off_p + e1 * w
    i, j, lab, e = ar(ns).repeat_interleave(nt), ar(nt).repeat(ns), ar(nt + 1), ar(e1)
    blk = off_p + e * w
    rows, cols, vals = [], [], []

    def add(r, c, v):
        rows.append(r.reshape(-1))
        cols.append(c.reshape(-1))
        vals.append(torch.full(c.reshape(-1).shape, v, dtype=torch.float64, device=dev))

    add(ar(ns).repeat_interleave(nt + 1), off_l + ar(ns).unsqueeze(1) * (nt + 1) + lab, 1.0)
    add(ns + ar(nt).repeat_interleave(ns + 1), off_r + ar(nt).unsqueeze(1) * (ns + 1) + ar(ns + 1), 1.0)
    base = ns + nt
    for offset, stride, node, label in ((off_l, nt + 1, i, j), (off_r, ns + 1, j, i)):
        add(base + ar(n_x), i * nt + j, 1.0)
        add(base + ar(n_x), offset + node * stride + label, -1.0)
        base += n_x
    for side in (0, 1):
        r = base + (e.unsqueeze(1) * (nt + 1) + lab).reshape(-1)
        a, b = (lab.reshape(1, -1, 1), lab) if side == 0 else (lab, lab.reshape(1, -1, 1))
        add(r.repeat_interleave(nt + 1), blk.reshape(-1, 1, 1) + a * (nt + 1) + b, 1.0)
        add(r, off_l + el[side].repeat_interleave(nt + 1) * (nt + 1) + lab.repeat(e1), -1.0)
        base += e1 * (nt + 1)
    equalities = sparse(torch.cat(rows), torch.cat(cols), torch.cat(vals), (base, n))
    degree = sparse(torch.cat([i, ns + j]), torch.cat([i * nt + j, i * nt + j]),
                    torch.ones(2 * n_x, dtype=torch.float64, device=dev), (ns + nt, n))
    return equalities, degree


def face_duals(table):
    """Multipliers of the lower and upper box face of each entry of a reparametrized factor row: the excess over the
    row minimum, and the gap to the runner-up on the entries at the minimum."""
    finite = torch.where(torch.isfinite(table), table, torch.full_like(table, torch.inf))
    lower = table - finite.min(dim=-1, keepdim=True).values
    two = torch.topk(finite, min(2, finite.shape[-1]), dim=-1, largest=False).values
    gap = (two[..., -1] - two[..., 0]).unsqueeze(-1)
    gap = torch.where(torch.isfinite(gap), gap, torch.zeros_like(gap))
    return lower, torch.where(lower <= 0, gap.expand_as(lower), torch.zeros_like(lower))


def wall_duals(state, ns, nt, el):
    """LPMP's multipliers of the matching inequalities (flow potentials against the non-assignment terminal) and of
    the lower and upper box face of every lifted variable (from the reparametrized factors)."""
    as64 = lambda a: torch.as_tensor(a, dtype=torch.float64).to(el.device)
    pot = as64(state["potentials"])
    terminal = pot[ns + nt] if pot.numel() else pot.new_zeros(())
    lam_ub = torch.cat([(pot[:ns] - terminal).abs(), (pot[ns:ns + nt] - terminal).abs()]) if pot.numel() \
        else pot.new_zeros(ns + nt)
    lo_l, hi_l = face_duals(as64(state["left"]))
    lo_r, hi_r = face_duals(as64(state["right"]))
    lows, highs = [lo_l[:, :nt].reshape(-1), lo_l.reshape(-1), lo_r.reshape(-1)], \
        [hi_l[:, :nt].reshape(-1), hi_l.reshape(-1), hi_r.reshape(-1)]
    w = nt + 1
    by_pair = {(int(row[0]), int(row[1])): row[2:] for row in as64(state["pairwise"])}
    for a, b in el.T.tolist():
        table = by_pair.get((min(a, b), max(a, b)))
        if table is None:
            lows.append(lam_ub.new_zeros(w * w))
            highs.append(lam_ub.new_zeros(w * w))
            continue
        table = table[:w * w].reshape(w, w)
        lo, hi = face_duals((table.T if a > b else table).reshape(1, -1))
        lows.append(lo.reshape(-1))
        highs.append(hi.reshape(-1))
    return lam_ub, torch.cat(lows), torch.cat(highs)


class Walls:
    """The kept rows F: sparse structural rows, then signed unit rows of box faces; d their relaxation 1 / gamma."""

    def __init__(self, rows, box_idx, box_sign, d):
        self.rows, self.rows_t, self.box_idx, self.box_sign, self.d = rows, rows.t().coalesce(), box_idx, box_sign, d

    def mv(self, v):
        """F v."""
        return torch.cat([torch.sparse.mm(self.rows, v.unsqueeze(1)).squeeze(1), self.box_sign * v[self.box_idx]])

    def rmv(self, u):
        """F^T u."""
        k = self.rows.shape[0]
        out = torch.sparse.mm(self.rows_t, u[:k].unsqueeze(1)).squeeze(1)
        return out.index_add_(0, self.box_idx, self.box_sign * u[k:])

    def schur_diagonal(self, minv):
        """diag(F M^-1 F^T + D)."""
        idx, vals = self.rows.indices(), self.rows.values()
        head = torch.zeros(self.rows.shape[0], dtype=vals.dtype, device=vals.device)
        head.index_add_(0, idx[0], minv[idx[1]] * vals * vals)
        return torch.cat([head, minv[self.box_idx]]) + self.d


def conjugate_gradients(matvec, b, precond):
    """Jacobi-preconditioned conjugate gradients, stopped at |r|_inf <= CG_TOL or after min(CG_ITERS, len(b)) steps."""
    x, r = torch.zeros_like(b), b.clone()
    z = precond * r
    p, rz = z.clone(), r @ z
    for _ in range(min(CG_ITERS, b.shape[0])):
        if float(r.abs().max()) <= CG_TOL:
            break
        sp = matvec(p)
        alpha = rz / (p @ sp).clamp_min(1e-300)
        x = x + alpha * p
        r = r - alpha * sp
        z = precond * r
        rz_next = r @ z
        p = z + (rz_next / rz.clamp_min(1e-300)) * p
        rz = rz_next
    return x


def walls(point, ns, nt, el, state, mu):
    """F and D at the solver's solution: every equality with d = 0, and every matching inequality and box face with a
    nonzero multiplier, normalized to a unit row, with d = (r + mu) / lambda."""
    equalities, degree = constraints(ns, nt, el)
    lam_ub, lam_lo, lam_hi = wall_duals(state, ns, nt, el)
    slack = torch.ones(ns + nt, dtype=point.dtype, device=point.device) - degree @ point
    idx, vals = degree.indices(), degree.values()
    kappa = torch.zeros(degree.shape[0], dtype=vals.dtype, device=vals.device).index_add_(0, idx[0], vals * vals)
    kappa = kappa.sqrt().clamp_min(1e-30)
    keep, keep_lo, keep_hi = lam_ub > 1e-9, lam_lo > 1e-9, lam_hi > 1e-9
    d_rows = (slack[keep] / kappa[keep] + mu) / (kappa[keep] * lam_ub[keep])
    d_box = torch.cat([(point[keep_lo] + mu) / lam_lo[keep_lo], (1.0 - point[keep_hi] + mu) / lam_hi[keep_hi]])
    where = torch.full((degree.shape[0],), -1, dtype=torch.long, device=point.device)
    where[keep.nonzero(as_tuple=True)[0]] = torch.arange(int(keep.sum()), device=point.device)
    take = where[idx[0]] >= 0
    kept = torch.sparse_coo_tensor(torch.stack([where[idx[0]][take], idx[1][take]]),
                                   (vals * (1.0 / kappa)[idx[0]])[take], (int(keep.sum()), degree.shape[1])).coalesce()
    eq_idx, kept_idx = equalities.indices(), kept.indices()
    rows = torch.sparse_coo_tensor(
        torch.cat([eq_idx, torch.stack([kept_idx[0] + equalities.shape[0], kept_idx[1]])], dim=1),
        torch.cat([equalities.values(), kept.values()]),
        (equalities.shape[0] + kept.shape[0], degree.shape[1])).coalesce()
    lo, hi = keep_lo.nonzero(as_tuple=True)[0], keep_hi.nonzero(as_tuple=True)[0]
    sign = torch.cat([-torch.ones_like(lo, dtype=point.dtype), torch.ones_like(hi, dtype=point.dtype)])
    d = torch.cat([torch.zeros(equalities.shape[0], dtype=point.dtype, device=point.device), d_rows, d_box])
    return Walls(rows, torch.cat([lo, hi]), sign, d)


def correct(s, s_moved, lam, quadratic, el, er, state, mu):
    """Blackbox's update -(y - y') / lambda in the lifted variables, corrected by VSJ; read back as the gradient of the
    unary costs (ns, nt) and of the pairwise costs (E1, E2)."""
    ns, nt = s.shape
    point = lifted_point(s, el)
    g = -(point - lifted_point(s_moved, el)) / (lam + 1e-8)
    f = walls(point, ns, nt, el, state, mu)
    minv = 1.0 / q_diagonal(quadratic, el, er, ns, nt, point.shape[0]).clamp_min(1e-30)
    x = conjugate_gradients(lambda p: f.mv(minv * f.rmv(p)) + f.d * p, f.mv(g),
                            1.0 / f.schur_diagonal(minv).clamp_min(1e-30))
    out = g - minv * f.rmv(x)
    slots = ns * nt + ns * (nt + 1) + nt * (ns + 1) + torch.arange(el.shape[1], device=el.device).unsqueeze(1) * (
        (nt + 1) * (nt + 1)) + (er[0] * (nt + 1) + er[1]).unsqueeze(0)
    return out[:ns * nt].reshape(ns, nt), out[slots.reshape(-1)].reshape(el.shape[1], er.shape[1])


def q_diagonal(quadratic, el, er, ns, nt, n):
    """Diagonal of Q_theta on the lifted variables: 1 plus, on each assignment, half the |pairwise cost| of every edge
    pair that couples it; 1 elsewhere."""
    q = torch.zeros(ns * nt, dtype=torch.float64, device=quadratic.device)
    mass = 0.5 * quadratic.abs().reshape(-1)
    for a, b in ((el[0], er[0]), (el[1], er[1])):
        q.index_add_(0, (a.unsqueeze(1) * nt + b.unsqueeze(0)).reshape(-1), mass)
    diag = torch.ones(n, dtype=q.dtype, device=q.device)
    diag[:ns * nt] = 1.0 + q
    return diag
