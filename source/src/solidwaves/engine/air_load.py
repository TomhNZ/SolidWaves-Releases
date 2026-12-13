"""Low-frequency air mass on the inside face of a driver (B-056).

The datasheet Mms holds the air load of both faces as measured in free air or an infinite baffle, 2 m_a with
m_a = 8 rho a^3 / 3. A face that radiates gets its air load from its radiator in the network. A face that opens into
an inside space (a chamber, a line, a junction) does not get it from the network: a lumped chamber is a pure
compliance and a line starts at the driver's surface as a plane wave. The mass that face really carries is that of
an Sd piston (radius a, uniform velocity) at the outer end of its cut-out's bore (radius b, length t: the panel), the
bore opening into the space. In a box that mass differs from m_a: Sealed_box 2.90 g (centred) against 3.67 g;
Ported_Box 3.64 g (the cut-out 4 mm from a side wall, FEM) against the same 3.67 g.

Two static (k -> 0) mode matchings, both with the bore's axisymmetric duct modes J0(g_n r), J1(g_n b) = 0 (each a
cosh / sinh segment over t), pressure (potential) and velocity matched over the aperture r < b (Lommel's integral
for the overlaps):
  `near_field_mass`: the space a coaxial semi-infinite round duct of radius B (modes J0(k_m r), J1(k_m B) = 0). Used
    for a line face (the line's cross-section as B) and for a chamber whose walls are not on the axes;
  `box_near_field_mass`: the space a rectangular box Lx x Ly x D with the cut-out at (x0, y0) on one end wall (modes
    cos(m pi x / Lx) cos(n pi y / Ly), each closed at the depth D: potential coth(k D) / k). It holds the side walls'
    images, so an off-centre driver (a cut-out near a wall) carries more mass than a centred one.
The space's plane mode carries no mass in either (its compliance is the chamber's); `chamber_face_mass` adds its
first-order inertance, Sd^2 times the integral of rho / S(z) (V_beyond(z) / V)^2 dz along the driver axis
(`section_profile`: the space's real sections from its boundary triangles; rho D / (3 S) for a prism) and weights
each part by the share of the chamber's compliance beyond it (the bore's own air is compressed too: the flow falls
along the bore by its volume over the total). `section_rectangle` gives the box form's cross-section in the driver's
own frame (a tilted baffle's chamber).

Limits reproduced (tests/test_v91_b056_box_mass.py): B -> infinity with a = b, t = 0 gives the baffled piston
8 rho a^3 / 3; a long bore gives rho t / (pi b^2) Sd^2 plus the two end terms; Kergomard & Garcia's step; the
rectangular mode matching at 20 Hz of test_v87 (a / b 0.2-1.0, bore 0-60 mm) and the FEM of Ported_Box. A few
thousand modes and one dense solve of 39 unknowns per driver face: a few milliseconds, once per run.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

NB = 40                              # bore modes (the aperture velocity's expansion)
MODES_PER_B = 12                     # space modes per bore mode and per B / b (at least 400)
B_CAP = 8.0                          # B / b above which the mass is extrapolated linearly in b / B from B_CAP and
                                     # B_CAP / 2 (the space's wall term falls as a / B: a large chamber, a small driver)
BOX_MODES = (80, 400)                # box modes per axis: 15 L / b within these (converged to 0.05 %)


@lru_cache(maxsize=16)
def _zeros(n: int) -> np.ndarray:
    """0 and the first n - 1 zeros of J1: scipy for the first 20, McMahon's expansion (4 terms, error < 1e-12 from
    the 20th zero on) beyond."""
    from scipy.special import jn_zeros
    k = min(n - 1, 20)
    m = np.arange(k + 1, n)
    beta = (m + 0.25) * np.pi
    mc = beta - 3 / (8 * beta) + 4 * 3 * 3 / (3 * (8 * beta) ** 3) - 32 * 3 * (83 * 16 - 982 * 4 + 3779) / (15 * (8 * beta) ** 5)
    return np.concatenate([[0.0], jn_zeros(1, k), mc])


def _overlaps(g, k, b):
    """<psi_n, Phi_m> over the aperture r < b: psi_n = J0(g_n r) (bore), Phi_m with the angular mean J0(k_m r)."""
    from scipy.special import j0, j1
    G_, K_ = g[:, None], k[None, :]
    den = K_ ** 2 - G_ ** 2
    same = np.abs(den) < 1e-12 * K_ ** 2
    return 2 * np.pi * np.where(same, b * b / 2 * j0(G_ * b) ** 2,
                                b * K_ * j0(G_ * b) * j1(K_ * b) / np.where(same, 1.0, den))


def _bore_norms(g, b):
    from scipy.special import j0
    return np.where(g == 0, np.pi * b * b, np.pi * b * b * j0(g * b) ** 2)


def _solve(G, g, a, b, t, rho, piston=True) -> float:
    """The bore of radius b and length t between the source (z = 0) and the aperture (z = t), the space's aperture
    operator G (bore-mode potential at the aperture = -G c, c the aperture's modal velocities): the mass referred to
    the piston (piston=True, an Sd piston of radius a) or to an equipotential disk of radius b with the volume velocity
    Sd (piston=False)."""
    from scipy.special import j1
    Nb = _bore_norms(g, b)
    Sd = np.pi * a * a
    th = np.tanh(g[1:] * t)
    sech = 1 / np.cosh(np.minimum(g[1:] * t, 700.0))
    if piston:
        P = np.where(g == 0, Sd, 2 * np.pi * a * j1(g * a) / np.where(g == 0, 1.0, g))   # piston projections
        V = P / Nb                                                # its modal velocities (unit velocity)
        # bore modes n >= 1: c_n / g_n + tanh(g_n t) (G c)_n = V_n sech / g_n, with c_0 = V_0 (flux)
        A = np.diag(1 / g[1:]) + th[:, None] * G[1:, 1:]
        rhs = V[1:] * sech / g[1:] - th * G[1:, 0] * V[0]
        c = np.concatenate([[V[0]], np.linalg.solve(A, rhs)])
        phi_t = -(G @ c)                                         # potential at the aperture (bore modes)
        phi_0 = np.concatenate([[phi_t[0] - V[0] * t], phi_t[1:] * sech - V[1:] * th / g[1:]])
        return float(-rho * (phi_0 * P).sum())                   # Sd * mean pressure / (j w v), v = 1
    # equipotential disk at z = 0 over r < b with volume velocity Sd: phi_n(0) = 0 for n >= 1, so
    # c_n = g_n phi_n(t) / tanh(g_n t) (n >= 1)
    V0 = Sd / Nb[0]
    if t <= 0:
        return float(rho * Sd * (G[0, 0] * V0 - G[0, 1:] @ np.linalg.solve(G[1:, 1:], G[1:, 0] * V0)))
    A = G[1:, 1:] + np.diag(th / g[1:])                          # (G c)_n + c_n tanh / g_n = 0 for n >= 1
    c = np.concatenate([[V0], np.linalg.solve(A, -G[1:, 0] * V0)])
    phi_t0 = -(G[0] @ c)
    return float(rho * Sd * (V0 * t - phi_t0))


def near_field_mass(a: float, b: float, t: float, B: float, rho: float, piston: bool = True) -> float:
    """Mechanical air mass (kg, referred to the piston velocity) of a piston of radius a at the outer end of a round
    bore (radius b >= a, length t >= 0) opening into a coaxial semi-infinite duct of radius B >= b (the inside space),
    without the space's plane-wave term. piston=False: the bore's outer end an equipotential disk of radius b
    carrying the same volume velocity (what a line extraction starts from)."""
    from scipy.special import j0
    a, b, t = float(a), max(float(b), float(a)), max(float(t), 0.0)
    B = max(float(B), b)
    if B > B_CAP * b:
        m1, m2 = (near_field_mass(a, b, t, x * b, rho, piston) for x in (B_CAP, B_CAP / 2))
        return float(m1 + (m1 - m2) * (1 - B_CAP * b / B))
    if B <= b * (1 + 1e-9):                                       # no step: the bore goes on as the space
        g = _zeros(NB) / b
        return _solve(np.diag(np.r_[0.0, 1 / g[1:]]), g, a, b, t, rho, piston)
    g = _zeros(NB) / b                                            # bore modes
    nm = max(400, int(MODES_PER_B * NB * B / b))
    k = _zeros(nm + 1)[1:] / B                                    # space modes without the plane mode
    I = _overlaps(g, k, b)
    NB_ = np.pi * B * B * j0(k * B) ** 2
    G = (I / (k * NB_)[None, :]) @ I.T / _bore_norms(g, b)[:, None]
    return _solve(G, g, a, b, t, rho, piston)


def box_near_field_mass(a: float, b: float, t: float, Lx: float, Ly: float, x0: float, y0: float, D: float,
                        rho: float) -> float:
    """Mechanical air mass (kg) of an Sd piston (radius a) at the outer end of a round bore (radius b, length t) that
    opens at (x0, y0) on the end wall of a closed rectangular box Lx x Ly, D deep (the inside space), without the
    box's plane-wave term. The cut-out is kept inside the wall (x0 in [b, Lx - b])."""
    a, b, t = float(a), max(float(b), float(a)), max(float(t), 0.0)
    x0 = float(np.clip(x0, b, max(Lx - b, b)))
    y0 = float(np.clip(y0, b, max(Ly - b, b)))
    g = _zeros(NB) / b
    mx, my = (int(np.clip(15 * L / b, *BOX_MODES)) for L in (Lx, Ly))
    m, n = np.meshgrid(np.arange(mx), np.arange(my), indexing="ij")
    m, n = m.ravel()[1:], n.ravel()[1:]                           # without the plane mode (0, 0)
    k = np.sqrt((m * np.pi / Lx) ** 2 + (n * np.pi / Ly) ** 2)
    at = np.cos(m * np.pi * x0 / Lx) * np.cos(n * np.pi * y0 / Ly)   # the mode at the cut-out's centre: its angular
    lam = np.where(m == 0, 1.0, 0.5) * np.where(n == 0, 1.0, 0.5) * Lx * Ly   # mean over a circle is at * J0(k r)
    I = _overlaps(g, k, b) * at[None, :]
    G = (I / (k * np.tanh(np.minimum(k * D, 50.0)) * lam)[None, :]) @ I.T / _bore_norms(g, b)[:, None]
    return _solve(G, g, a, b, t, rho)


def _frame(axis):
    """Unit vectors e1, e2 across a unit axis with e1 x e2 = axis."""
    ax = np.asarray(axis, float)
    e1 = np.cross(ax, [1.0, 0, 0] if abs(ax[0]) < 0.9 else [0, 1.0, 0])
    e1 /= np.linalg.norm(e1)
    return e1, np.cross(ax, e1)


def _canonical(P, T):
    """(points, triangles) on canonical vertices: points within 1e-9 m are one vertex (a whole chamber's parts are
    stacked with their own copies of the interface's points, tier1._whole_chamber)."""
    P = np.asarray(P, float)
    _, first, inv = np.unique(np.round(P / 1e-9).astype(np.int64), axis=0, return_index=True, return_inverse=True)
    return P[first], np.asarray(inv, int).ravel()[np.asarray(T, int)]


def _cut_loops(P, Tc, n_tri, u, z, ax, e1, e2, o):
    """The plane u = z through a closed, outward-oriented triangle surface (Tc on canonical ids, n_tri the triangles'
    normals): its section's boundary loops. Returns (A, segs, lab, inside0) or None when the plane cuts nothing: A the
    signed area of each loop (outer boundaries counter-clockwise about the axis, positive; holes negative), segs the
    oriented segments (k, 2, 2) in the plane's (e1, e2) coordinates about the axis point, lab each segment's loop,
    inside0 whether each loop's own interior holds the axis point (crossing test along +e1)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    h = u[Tc] - z
    pos = h > 0
    cut = pos.any(axis=1) & ~pos.all(axis=1)
    if not cut.any():
        return None
    idx = np.nonzero(cut)[0]
    pts, keys = [], []
    for i, j in ((0, 1), (1, 2), (2, 0)):
        e = pos[idx, i] != pos[idx, j]
        a, b = Tc[idx, i], Tc[idx, j]
        lo_, hi_ = np.minimum(a, b), np.maximum(a, b)         # the same point from both triangles of an edge
        ha, hb = u[lo_] - z, u[hi_] - z
        with np.errstate(divide="ignore", invalid="ignore"):
            s = np.where(e, ha / (ha - hb), 0.0)
        X = P[lo_] + (P[hi_] - P[lo_]) * s[:, None]
        pts.append(np.where(e[:, None], X, np.nan))
        keys.append(np.where(e, lo_ * (int(Tc.max()) + 1) + hi_, -1))
    pts, keys = np.stack(pts, 1), np.stack(keys, 1)           # (m, 3 edges, 3), (m, 3)
    two = (keys >= 0).sum(axis=1) == 2
    pts, keys, idx = pts[two], keys[two], idx[two]
    order = np.argsort(keys < 0, axis=1, kind="stable")[:, :2]   # the two crossing edges of each triangle
    k2 = np.take_along_axis(keys, order, 1)
    p2 = np.take_along_axis(pts, order[:, :, None], 1)
    uk, inv = np.unique(k2.ravel(), return_inverse=True)
    inv = inv.reshape(-1, 2)
    g = coo_matrix((np.ones(len(inv)), (inv[:, 0], inv[:, 1])), shape=(len(uk), len(uk)))
    _, comp = connected_components(g, directed=False)
    lab = comp[inv[:, 0]]
    Q = np.stack([(p2 - o) @ e1, (p2 - o) @ e2], -1)           # (k, 2 ends, 2)
    m = n_tri[idx] - (n_tri[idx] @ ax)[:, None] * ax          # the section boundary's outward normal in the plane
    d = p2[:, 1] - p2[:, 0]
    flip = np.einsum("ij,ij->i", np.cross(d, ax), m) < 0      # outward normal to the right of the travel
    Q[flip] = Q[flip][:, ::-1]
    nl = int(lab.max()) + 1
    A = 0.5 * np.bincount(lab, Q[:, 0, 0] * Q[:, 1, 1] - Q[:, 1, 0] * Q[:, 0, 1], minlength=nl)
    y0, y1 = Q[:, 0, 1], Q[:, 1, 1]
    with np.errstate(divide="ignore", invalid="ignore"):
        xc = Q[:, 0, 0] + (Q[:, 1, 0] - Q[:, 0, 0]) * (-y0) / (y1 - y0)
    hit = ((y0 > 0) != (y1 > 0)) & (xc > 0)
    inside0 = np.bincount(lab, hit.astype(float), minlength=nl) % 2 == 1
    return A, Q, lab, inside0


def _piece(loops):
    """The piece of a plane's section that holds the axis point (the air there touches the driver face along the
    axis): the innermost outer loop round the point, less its holes (loops inside it that are not inside another of
    its holes). Returns (area, segment mask) or (0, None) when no air holds the point."""
    A, Q, lab, inside0 = loops
    cand = np.nonzero(inside0 & (A > 0))[0]
    if not len(cand):
        return 0.0, None
    O = cand[np.argmin(A[cand])]
    sO = Q[lab == O]

    def within(pt, segs):
        y0, y1 = segs[:, 0, 1] - pt[1], segs[:, 1, 1] - pt[1]
        with np.errstate(divide="ignore", invalid="ignore"):
            xc = segs[:, 0, 0] + (segs[:, 1, 0] - segs[:, 0, 0]) * (-y0) / (y1 - y0)
        return bool(np.count_nonzero(((y0 > 0) != (y1 > 0)) & (xc > pt[0])) % 2)
    first = {int(k): Q[np.argmax(lab == k), 0] for k in range(len(A)) if k != O}
    inner = [k for k, pt in first.items() if within(pt, sO)]
    holes = [k for k in inner if A[k] < 0]
    keep = [k for k in holes if not any(within(first[k], Q[lab == j]) for j in holes if j != k)]
    mask = np.isin(lab, [O] + keep)
    return float(A[O] + sum(A[k] for k in keep)), mask


def connected_sections(points, triangles, origin, axis, z) -> np.ndarray:
    """B-062: the area (m^2) of the piece of the space's section at each u = z (u along `axis` from `origin`, the
    driver plane) that holds the axis point: the air in line with the driver face, not the same space's air elsewhere
    on that plane (an L-shaped chamber's leg beside a 3D-modelled driver). 0 where the axis is in no air."""
    P = np.asarray(points, float)
    T = np.asarray(triangles, int)
    ax = np.asarray(axis, float) / np.linalg.norm(axis)
    o = np.asarray(origin, float)
    e1, e2 = _frame(ax)
    Pc, Tc = _canonical(P, T)
    X = Pc[Tc]
    n_tri = np.cross(X[:, 1] - X[:, 0], X[:, 2] - X[:, 0])
    u = (Pc - o) @ ax
    out = np.zeros(len(np.atleast_1d(z)))
    for k, zk in enumerate(np.atleast_1d(z)):
        loops = _cut_loops(Pc, Tc, n_tri, u, float(zk), ax, e1, e2, o + float(zk) * ax)
        out[k] = 0.0 if loops is None else max(_piece(loops)[0], 0.0)
    return out


RECESS_STEP = 0.0015                 # recess_bore: one section per this depth (at least 6, at most 40)


def recess_bore(points, triangles, origin, axis, t: float, rc: float) -> dict | None:
    """B-091: the air behind a driver's cut-out (radius rc, the driver plane at `origin`, `axis` into the space) over
    its recess (depth t, definition._recess), from the space's outward boundary triangles. At each depth s the section
    loop round the axis point gives the hole's radius r(s) = sqrt(A / pi), its outer wall only: a motor proxy on the
    axis is a hole in that loop, not a wall. Capped at rc (a hole wider than the cut-out is not counted: the bore keeps
    the cut-out's size there, as before). Returns dict(neck, length, s, r): the narrowest radius and the length of a
    bore of that radius with the same plane-wave inertance as the measured one, length = neck^2 * integral of
    ds / r(s)^2. None where fewer than half the sections hold the axis point. FINAL's mid driver: a 99 mm cut-out
    4 mm deep, then a hole of r 39.7 mm widening to 48 mm, the neck 39.7 mm."""
    if t <= 0 or rc <= 0:
        return None
    n = int(np.clip(np.ceil(t / RECESS_STEP), 6, 40))
    P = np.asarray(points, float)
    ax = np.asarray(axis, float) / np.linalg.norm(axis)
    o = np.asarray(origin, float)
    e1, e2 = _frame(ax)
    Pc, Tc = _canonical(P, np.asarray(triangles, int))
    X = Pc[Tc]
    n_tri = np.cross(X[:, 1] - X[:, 0], X[:, 2] - X[:, 0])
    u = (Pc - o) @ ax
    s = (np.arange(n) + 0.5) * t / n
    r = np.full(n, np.nan)
    for k, sk in enumerate(s):
        loops = _cut_loops(Pc, Tc, n_tri, u, float(sk), ax, e1, e2, o + float(sk) * ax)
        if loops is None:
            continue
        A, _Q, _lab, inside0 = loops
        cand = np.nonzero(inside0 & (A > 0))[0]
        if len(cand):
            r[k] = min(float(np.sqrt(A[cand].min() / np.pi)), rc)
    ok = np.isfinite(r)
    if ok.sum() < n / 2:
        return None
    rr = r[ok]
    neck = float(rr.min())
    return dict(neck=neck, length=float(neck * neck * t * np.mean(1 / rr ** 2)), s=s[ok], r=rr)


def section_profile(points, triangles, origin, axis, z0: float = 0.0, n: int = 800, connected: bool = False) -> dict:
    """The section profile of a closed space along an axis, from its outward-oriented boundary triangles (m): u the
    coordinate along `axis` from `origin` (the driver plane). By the divergence theorem with F = (u - z)_+ e_u (zero on
    the plane u = z, so the cut needs no cap), the volume beyond the plane u = z is V_beyond(z) = sum over triangles of
    A n_u <(u - z)_+> and the section S(z) = -dV_beyond / dz = sum of A n_u <H(u - z)>; both exact on a planar facet
    (a triangle's share above the plane in closed form). Sampled at the midpoints of n equal steps from z0 to the
    farthest air D. Returns dict(z, dz, S, Vb, D, V (the mesh's volume), behind (the air at u < 0)). connected (B-062):
    S(z) is the piece of each section in line with the face (connected_sections), where the plane cuts the space in
    more than one piece; V_beyond stays all the air beyond the plane (its compliance is fed through the face's piece or
    from the side, B-061). "all" holds the whole section then."""
    P = np.asarray(points, float)
    T = np.asarray(triangles, int)
    ax = np.asarray(axis, float) / np.linalg.norm(axis)
    u = (P - np.asarray(origin, float)) @ ax
    X = P[T]
    au = np.cross(X[:, 1] - X[:, 0], X[:, 2] - X[:, 0]) @ ax / 2      # A n_u: the triangle's area projected on u
    U = u[T]
    V = float(np.einsum("ij,ij->i", X[:, 0], np.cross(X[:, 1], X[:, 2])).sum() / 6)
    D = float(u.max())
    keep = np.abs(au) > 0                                             # walls along the axis carry nothing
    au, U = au[keep], U[keep]
    z0 = float(min(max(z0, 0.0), D))
    dz = (D - z0) / n if D > z0 else 0.0
    z = z0 + (np.arange(n) + 0.5) * dz
    lo, hi = U.min(axis=1), U.max(axis=1)
    order = np.argsort(lo)                                            # wholly beyond z: lo > z, suffix sums
    cs0 = np.r_[np.cumsum(au[order][::-1])[::-1], 0.0]
    cs1 = np.r_[np.cumsum((au * U.mean(axis=1))[order][::-1])[::-1], 0.0]
    j = np.searchsorted(lo[order], z, side="right")
    S, Vb = cs0[j], cs1[j] - z * cs0[j]
    c = max(1, int(2e6 // max(len(U), 1)))                           # planes at a time (memory)
    for k in range(0, n, c):                                          # the triangles the plane cuts
        zk = z[k:k + c]
        p, q = np.nonzero((lo[None, :] <= zk[:, None]) & (hi[None, :] > zk[:, None]))
        f0, f1 = _above(U[q] - zk[p, None])
        S[k:k + c] += np.bincount(p, f0 * au[q], minlength=len(zk))
        Vb[k:k + c] += np.bincount(p, f1 * au[q], minlength=len(zk))
    f0, f1 = _above(-U[None])                                         # the air behind the driver plane (u < 0)
    out = dict(z=z, dz=dz, S=np.maximum(S, 0.0), Vb=np.maximum(Vb, 0.0), D=D, V=V,
               behind=float(max(float((f1 @ -au)[0]), 0.0)), z0=z0)
    if connected and n:
        Sc = np.minimum(connected_sections(P, T, origin, ax, z), out["S"])
        out.update(all=out["S"], S=Sc)
    return out


def _above(h):
    """A triangle's share above the plane, h its three vertex heights over it (last axis): the area fraction <H(h)>
    and the mean of h_+ (<h_+> over the whole triangle), exact for a linear h. One vertex above (h_i > 0 >= h_j, h_k):
    the triangle at h_i with sides h_i / (h_i - h_j), fraction h_i^2 / ((h_i - h_j)(h_i - h_k)), <h_+> its h_i / 3 times
    that; two above: the whole less the one vertex below, mirrored."""
    pos = h > 0
    npos = pos.sum(axis=-1)
    mean = h.mean(axis=-1)
    hs = np.sort(h, axis=-1)                                          # h0 <= h1 <= h2
    h0, h1, h2 = hs[..., 0], hs[..., 1], hs[..., 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        one = h2 * h2 / ((h2 - h1) * (h2 - h0))                        # only h2 > 0
        two = h0 * h0 / ((h2 - h0) * (h1 - h0))                        # only h0 <= 0
    f0 = np.where(npos == 3, 1.0, np.where(npos == 2, 1 - two, np.where(npos == 1, one, 0.0)))
    f1 = np.where(npos == 3, mean, np.where(npos == 2, mean - h0 * two / 3, np.where(npos == 1, h2 * one / 3, 0.0)))
    return np.nan_to_num(f0), np.nan_to_num(f1)


def section_rectangle(points, triangles, origin, axis, z: float, connected: bool = False):
    """The section of a closed surface by the plane u = z (u along `axis` from `origin`): its smallest enclosing
    rectangle (a side on an edge of the section's convex hull) as (Lx, Ly, x0, y0), x0, y0 the axis' point in it,
    or None when the plane cuts nothing. The box near field's cross-section in the driver's own frame (a tilted
    baffle's chamber is still a box there). connected (B-062): the piece of the section that holds the axis point
    only (connected_sections)."""
    from scipy.spatial import ConvexHull
    P = np.asarray(points, float)
    T = np.asarray(triangles, int)
    ax = np.asarray(axis, float) / np.linalg.norm(axis)
    o = np.asarray(origin, float)
    h = (P - o) @ ax - z
    H = h[T]
    cut = (H.min(axis=1) < 0) & (H.max(axis=1) > 0)
    if not cut.any():
        return None
    e1, e2 = _frame(ax)
    if connected:
        Pc, Tc = _canonical(P, T)
        X3 = Pc[Tc]
        loops = _cut_loops(Pc, Tc, np.cross(X3[:, 1] - X3[:, 0], X3[:, 2] - X3[:, 0]), (Pc - o) @ ax,
                           float(z), ax, e1, e2, o + float(z) * ax)
        mask = _piece(loops)[1] if loops is not None else None
        if mask is None:
            return None
        Q = loops[1][mask].reshape(-1, 2)                     # (about the axis point: the same e1, e2 coordinates)
    else:
        pts = []
        for i, j in ((0, 1), (1, 2), (2, 0)):
            e = cut & ((H[:, i] > 0) != (H[:, j] > 0))
            hi_, hj = H[e, i], H[e, j]
            Pi, Pj = P[T[e, i]], P[T[e, j]]
            pts.append(Pi + (Pj - Pi) * (hi_ / (hi_ - hj))[:, None])
        X = np.vstack(pts)
        Q = np.c_[(X - o) @ e1, (X - o) @ e2]
    try:
        hull = Q[ConvexHull(Q).vertices]
    except Exception:                                                 # noqa: BLE001 - degenerate section
        return None
    best = None
    for k in range(len(hull)):
        d = hull[(k + 1) % len(hull)] - hull[k]
        if np.hypot(*d) <= 0:
            continue
        d = d / np.hypot(*d)
        R = np.c_[hull @ d, hull @ np.array([-d[1], d[0]])]
        lo, hi = R.min(axis=0), R.max(axis=0)
        A = float(np.prod(hi - lo))
        if best is None or A < best[0]:
            best = (A, hi - lo, -lo)                                  # the axis (0, 0) in the rectangle: -lo
    if best is None:
        return None
    (Lx, Ly), (x0, y0) = best[1], best[2]
    return float(Lx), float(Ly), float(x0), float(y0)


def near_section(section: dict, b: float) -> float:
    """The mean section (m^2) of a profile (section_profile) over its first b from z0: the area of the coaxial duct
    the near field sees (its first evanescent mode decays as exp(-3.83 z / B), to 2 % at z = b)."""
    near = section["z"] <= section["z0"] + b
    return float(np.mean(section["S"][near] if near.any() else section["S"]))


def plane_inertance(section: dict, Vc: float, rho: float) -> float:
    """rho times the integral of 1 / S(z) (V_beyond(z) / Vc)^2 dz over a section profile (section_profile): the
    plane-wave inertance (kg/m^4) of the closed space beyond z0 at low frequency, each section weighted by the share of
    the compliance beyond it; Vc the volume the flow at z0 feeds (the air behind the driver plane is fed from the side
    and carries no plane-wave mass here). A prism of depth D and area S: rho D / (3 S)."""
    S, Vb = section["S"], section["Vb"]
    ok = (S > 0) & (Vb > 0)
    return float(rho * section["dz"] * np.sum((Vb[ok] / Vc) ** 2 / S[ok]))


MOTOR_H = 120                        # axisymmetric grid: the smallest cell b / MOTOR_H at the corners, growing by
MOTOR_GROW = 1.1                     # MOTOR_GROW per cell (Sealed_box: 0.525 g, 0.524 g at half the cell)


def _graded(keys, L: float, hmin: float, hmax: float, grow: float) -> np.ndarray:
    """Cell edges on [0, L] with every key point an edge, the cells hmin at the keys growing by `grow` away from them
    (at most hmax)."""
    keys = np.array(sorted({0.0, float(L), *(float(k) for k in keys if 0 < k < L)}))
    out = [0.0]
    while out[-1] < L - 1e-12:
        p = out[-1]
        h = min(hmax, hmin + (grow - 1) * float(np.min(np.abs(keys - p))))
        k = float(keys[np.searchsorted(keys, p + 1e-12)])         # the next key: an edge
        out.append(k if p + h >= k - 0.3 * hmin else p + h)
    return np.array(out)


def _axi_mass(a, b, t, B, D, flow, motor, rho, split: bool = False):
    """The low-frequency mass (kg, referred to the piston velocity) of an Sd piston (radius a) at z = 0 at the outer
    end of a bore (radius b, to z = t) opening into a closed coaxial space of radius B to z = D, with a rigid coaxial
    cylinder motor = (rm, z1, z2) or None; flow(z) the share of the piston's flow through the section at z (the
    compliance beyond it). Axisymmetric finite volumes (two-point fluxes on a tensor grid whose edges hold every
    corner): div grad phi = the compression (each slab's share of the flow, spread by volume), the piston's flux at
    z = 0, rigid elsewhere; the mass rho times the kinetic energy integral of |grad phi|^2. Also returns the 1D
    plane-wave mass on the same sections and flows, rho Sd^2 integral of flow^2 / S dz; split: also its part in the
    bore (z < t)."""
    import scipy.sparse as sp
    from scipy.sparse.linalg import spsolve
    hmin, hmax = b / MOTOR_H, max(B, D) / 30
    rk, zk = [a, b, B], [t]
    if motor is not None:
        rk.append(motor[0])
        zk += list(motor[1:])
    R, Z = _graded(rk, B, hmin, hmax, MOTOR_GROW), _graded(zk, D, hmin, hmax, MOTOR_GROW)
    rc, zc = (R[:-1] + R[1:]) / 2, (Z[:-1] + Z[1:]) / 2
    RC, ZC = np.meshgrid(rc, zc, indexing="ij")
    fluid = (ZC > t) | (RC < b)
    if motor is not None:
        fluid &= ~((RC < motor[0]) & (ZC > motor[1]) & (ZC < motor[2]))
    ring = np.pi * (R[1:] ** 2 - R[:-1] ** 2)
    vol = ring[:, None] * np.diff(Z)[None, :] * fluid
    idx = -np.ones(fluid.shape, int)
    idx[fluid] = np.arange(int(fluid.sum()))
    n = int(fluid.sum())
    p, q, g = [], [], []
    for G, (di, dj) in ((2 * np.pi * R[1:-1, None] * np.diff(Z)[None, :] / np.diff(rc)[:, None], (1, 0)),
                        (ring[:, None] / np.diff(zc)[None, :], (0, 1))):
        I, J = np.nonzero(fluid[:fluid.shape[0] - di, :fluid.shape[1] - dj] & fluid[di:, dj:])
        p.append(idx[I, J])
        q.append(idx[I + di, J + dj])
        g.append(G[I, J])
    p, q, g = np.concatenate(p), np.concatenate(q), np.concatenate(g)
    A = sp.coo_matrix((np.r_[g, g, -g, -g], (np.r_[p, q, p, q], np.r_[p, q, q, p])), shape=(n, n)).tocsc()
    Sd = np.pi * a * a
    rhs = np.zeros(n)
    share = np.clip((np.minimum(R[1:], a) ** 2 - np.minimum(R[:-1], a) ** 2) / (R[1:] ** 2 - R[:-1] ** 2), 0, 1)
    on = (share > 0) & fluid[:, 0]
    rhs[idx[on, 0]] += share[on] * ring[on]                       # the piston, unit velocity
    fz = np.where(Z <= t, 1.0, np.clip([flow(z) for z in Z], 0.0, 1.0))
    fz[-1] = 0.0
    col = vol.sum(0)
    sink = Sd * (fz[:-1] - fz[1:])
    for j in np.nonzero((col > 0) & (sink != 0))[0]:
        f = fluid[:, j]
        rhs[idx[f, j]] -= sink[j] * vol[f, j] / col[j]
    keep = np.arange(n - 1)                                       # phi = 0 at the last cell (the flux is balanced)
    phi = np.zeros(n)
    phi[keep] = spsolve(A[keep][:, keep], rhs[keep])
    M = rho * float((g * (phi[p] - phi[q]) ** 2).sum())
    S = (ring[:, None] * fluid).sum(0)
    fm = (fz[:-1] + fz[1:]) / 2
    dM1 = rho * Sd * Sd * np.diff(Z) * fm ** 2 / np.maximum(S, 1e-12)
    M1 = float(np.sum(dM1))
    if split:
        return M, M1, float(np.sum(dM1[zc < t]))
    return M, M1


def motor_excess_mass(a: float, b: float, t: float, S: float, D: float, motor, rho: float, flow=None,
                      planes: bool = False):
    """The extra air mass (kg, referred to the piston velocity) a motor proxy (a rigid cylinder on the driver axis:
    motor = (radius, z1, z2), z from the driver plane = the piston) adds to a chamber face beyond the plane-wave
    profile's share (the section it takes from S(z) is already in plane_inertance): the flow from the cone has to turn
    round the magnet. The closed coaxial space of area S (the section beyond the aperture without the motor) and depth
    D (the farthest air from the driver plane), the flow beyond each section flow(z) (the chamber's own V_beyond / V;
    None: the coaxial space's), solved with and without the motor (_axi_mass): the excess of the mass over its 1D
    plane wave with the motor, less the same without it. Sealed_box (10" in 61 L, motor 140 x 70 mm 50 mm behind):
    0.52 g; with the plane wave the motor adds 0.57 g to the rear mass, the FEM 0.55-0.56 g; about 0.05 s.
    A motor that starts inside the bore (z1 < t, a baffle thicker than the gap to the magnet) is kept there when it
    fits the bore (radius below 0.95 b); else it starts at the bore's end. planes: returns dict(excess, P1, P1_bore,
    P0_bore) instead, the plane waves with the motor (whole and in the bore) and without it (in the bore), for the
    caller's plane-wave terms that do not hold the motor's section (the bore's closed form; a prism's uniform S)."""
    a, b, t = float(a), max(float(b), float(a)), max(float(t), 0.0)
    B = float(np.sqrt(max(S, np.pi * b * b) / np.pi))
    rm, z1, z2 = (float(x) for x in motor)
    rm = min(rm, 0.95 * B)
    lo = b / MOTOR_H if rm < 0.95 * b else t + b / MOTOR_H        # in the bore only where it fits the bore
    z1, z2 = max(z1, lo), min(z2, D - b / MOTOR_H)
    zero = dict(excess=0.0, P1=0.0, P1_bore=0.0, P0_bore=0.0)
    if rm <= 0 or z2 <= z1 or D <= t:
        return zero if planes else 0.0
    if flow is None:
        flow = lambda z: max(D - z, 0.0) / (D - t)                # noqa: E731 - the prism's share beyond z
    M0, P0, P0b = _axi_mass(a, b, t, B, D, flow, None, rho, split=True)
    M1, P1, P1b = _axi_mass(a, b, t, B, D, flow, (rm, z1, z2), rho, split=True)
    ex = float((M1 - P1) - (M0 - P0))
    return dict(excess=ex, P1=float(P1), P1_bore=float(P1b), P0_bore=float(P0b)) if planes else ex


def chamber_face_mass(a: float, b: float, t: float, V: float, D: float, rho: float, box=None, section=None,
                      motor=None) -> dict:
    """The air mass (kg) of an Sd piston face into a lumped chamber: volume V (the bore's air included), depth D along
    the driver axis from the aperture to the far wall, the cut-out (radius b) at the end of its bore (length t).
    box = (Lx, Ly, x0, y0): the chamber's cross-section and the cut-out's centre in it (box_near_field_mass); None:
    the coaxial duct of the same area (near_field_mass). section: the space's section profile from the aperture on
    (section_profile with z0 = t; its D from the driver plane): the plane wave from it (plane_inertance) and the
    coaxial duct's area from its mean over the first 2 b; None: a prism, S = (V - bore) / D. motor = (radius, z1, z2)
    from the driver plane: a motor proxy on the axis in this space (B-064), its obstruction's excess over the plane
    wave (motor_excess_mass) added like the near field, and the motor's plane-wave share where the plane wave in use
    does not hold its section (in the bore; for a prism, its local section in place of the volume spread over D).
    Returns dict(m, near, bore, plane, weight, S, clamped, motor): the near field with the bore, the bore's plane wave
    rho t / (pi b^2) Sd^2, the chamber's plane wave (rho D / (3 S) Sd^2 for a prism), the compliance weighting
    x = V_bore / V, the area the coaxial duct took, the clamps applied (names) and the motor's terms as added to m
    (kg, weighted; 0 without one).

    Weighting (the low-frequency expansion Z = 1 / (j w C) + j w M of a closed series of spaces, M = integral of
    rho / S(z) (V_beyond(z) / V)^2 dz): the flow falls along the bore by x, so the bore's plane wave counts
    1 - x + x^2 / 3, the piston's own near field (at z = 0) 1, and everything at and beyond the aperture (1 - x)^2."""
    a, b, t = float(a), max(float(b), float(a)), max(float(t), 0.0)
    Sd = np.pi * a * a
    Vb = np.pi * b * b * t
    clamped = []
    if section is not None:
        D = max(float(section["D"]) - t, 0.0)
        Vc = max(float(section["V"]) - Vb, 1e-12)
        plane = plane_inertance(section, Vc, rho) * Sd * Sd
        S = near_section(section, b)
    else:
        S = (V - Vb) / D if D > 0 else 0.0
        plane = None
    if S < np.pi * b * b:
        clamped.append("area")
        S = np.pi * b * b
    if plane is None:
        plane = rho * D / (3 * S) * Sd * Sd
    if box is not None:
        near = box_near_field_mass(a, b, t, *box, D, rho)
    else:
        near = near_field_mass(a, b, t, np.sqrt(S / np.pi), rho)
    bore = rho * t / (np.pi * b * b) * Sd * Sd
    tl = 4 * b                                                    # the piston's end field alone (decayed by e^-15)
    end = near_field_mass(a, b, tl, b, rho) - rho * tl / (np.pi * b * b) * Sd * Sd if a < b and t > 0 else 0.0
    x = Vb / V if V > 0 else 0.0
    if x > 0.5:
        clamped.append("bore")
        x = 0.5
    mot = 0.0
    wb, wc = 1 - x + x * x / 3, (1 - x) ** 2
    if motor is not None:
        if section is not None:                     # the profile holds the motor's section beyond the aperture
            zs, fb = section["z"], section["Vb"] / Vc
            S0 = float(section["S"][0]) + (np.pi * motor[0] ** 2 if motor[1] < zs[0] else 0.0)
            r = motor_excess_mass(a, b, t, S0, float(section["D"]), motor, rho, planes=True,
                                  flow=lambda z: float(np.interp(z, zs, fb, left=1.0, right=0.0)))
            mot = wc * r["excess"] + wb * (r["P1_bore"] - r["P0_bore"])
        else:                                       # a prism: its uniform S has the motor's volume spread over D;
            rm, z1, z2 = (float(v) for v in motor)  # the coaxial space without it, the local plane wave in its place
            inside = max(min(z2, D + t) - max(z1, t), 0.0)
            So = S + np.pi * rm * rm * inside / D if D > 0 else S
            r = motor_excess_mass(a, b, t, So, D + t, motor, rho, planes=True)
            mot = (wc * (r["excess"] + (r["P1"] - r["P1_bore"]) - plane) + wb * (r["P1_bore"] - r["P0_bore"])
                   if r["P1"] > 0 else 0.0)
    m = end + wb * bore + wc * (near - bore - end + plane) + mot
    return dict(m=float(m), near=float(near), bore=float(bore), plane=float(plane), weight=float(x), S=float(S),
                clamped=clamped, motor=float(mot))


STATIC_TOL = 1e-6                    # block L: static_mass_matrix's relative residual. M is the flows' energy, its error
#                                      second order in theirs: PORTED11's array chamber, 227,000 points, M within 2e-8 of
#                                      plain aggregation at 1e-11, 32 cycles a terminal against 98 (1e-8: 1.5e-10, 40)
STATIC_DIRECT_MAX = 12_000           # static_mass_matrix: a direct factorisation up to this many mesh points, multigrid
                                     # with CG beyond (one hierarchy for every terminal; Ported_Box, 40,800 points:
                                     # 2.9 s against 25 s for the factorisation)


def static_mass_matrix(md, terminals, weights=None, order: int = 2, rho: float = 1.2) -> dict:
    """B-083 / B-061: the static (k -> 0) mass matrix (kg/m^4) of one space with N terminals, on its mesh md (every
    element of md is the space; meshing.MeshData with md.facets[terminal]). phi_i: the potential flow of a unit volume
    velocity in through terminal i (moving with its weight w(x, n) over its facets, an Sd piston or a 3D cone's n . axis
    as tier2's terminals; uniform without one), every other wall and terminal rigid, the compression a uniform sink
    (the low-frequency expansion Z_ij = 1 / (j w C) + j w M_ij of a closed space). M_ij = rho integral grad phi_i .
    grad phi_j = rho phi_j . r_i (r_i the load vector of phi_i): the self masses on the diagonal (a driver face's air
    mass is M_ii Sd^2) and the mutual masses between terminals off it (in a prism, its plane wave: + rho D / (3 S) for
    two terminals on one end wall, - rho D / (6 S) on opposite ones). The Galerkin energy converges from below (a
    finer mesh: a larger mass).
    Returns dict(M (N, N), A (each terminal's integral w dS), V, ndof)."""
    import scipy.sparse.linalg as sla
    from skfem import Basis, BilinearForm, ElementTetP1, ElementTetP2, FacetBasis, LinearForm, asm
    from skfem.helpers import dot, grad

    from .fem import WEIGHT_INTORDER
    from .meshing import facet_mapping
    m = md.mesh
    e = ElementTetP1() if order == 1 else ElementTetP2()
    ib = Basis(m, e, intorder=4)
    K = asm(BilinearForm(lambda u, v, w: dot(grad(u), grad(v))), ib).tocsr()
    mv = asm(LinearForm(lambda v, w: v), ib)
    V = float(mv.sum())
    fmap = facet_mapping(m)
    weights = weights or {}
    R, A = [], []
    for t in terminals:
        wt = weights.get(t)
        fb = FacetBasis(m, e, facets=np.asarray(md.facets[t], int), intorder=6 if wt is None else WEIGHT_INTORDER,
                        mapping=fmap)
        bt = asm(LinearForm(lambda v, w: v), fb) if wt is None else \
            asm(LinearForm(lambda v, w, wt=wt: wt(w.x, w.n) * v), fb)
        a = float(bt.sum())
        if a <= 0:
            raise ValueError(f"opening {t} has no area in the mesh")
        A.append(a)
        R.append(bt / a - mv / V)                    # a unit volume velocity in, the compression's uniform sink
    R = np.column_stack(R)
    keep = np.arange(1, K.shape[0])                  # one point held at 0: the flux in equals the sink
    Kk = K[keep][:, keep].tocsc()
    X = np.zeros_like(R)
    if len(keep) <= STATIC_DIRECT_MAX:
        X[keep] = sla.splu(Kk).solve(R[keep])
    else:
        from .extraction import amg_cg, amg_for, spd_solve
        Kk = Kk.tocsr()
        for j in range(R.shape[1]):                  # block L: smoothed aggregation (SA_SMOOTH) to STATIC_TOL, plain
            r = R[keep, j]                           # aggregation to 1e-11 if that fails. V4: PARDISO's one factor
            X[keep, j] = spd_solve(Kk, r, STATIC_TOL, 800, rhs=R.shape[1])   # for all the faces
            if np.linalg.norm(r - Kk @ X[keep, j]) > 10 * STATIC_TOL * np.linalg.norm(r):
                X[keep, j] = amg_cg(amg_for(Kk, plain=True), r, 1e-11, 800)
    M = rho * (X.T @ R)
    return dict(M=0.5 * (M + M.T), A=np.asarray(A), V=V, ndof=int(K.shape[0]))
