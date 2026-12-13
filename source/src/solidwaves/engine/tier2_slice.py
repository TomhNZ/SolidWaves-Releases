"""The Tier 2 FEM field on a plane (design section 6, items 1, 2, 4, 5): the section plot inside the enclosure.

The plane cuts the kept mesh (tier2_field.FemField, "mesh" or "disk"): each tetrahedron the plane crosses gives a
triangle or a quadrilateral (two triangles), and each is subdivided (SUB per edge) so the quadratic (P2) field shows
within a cell. Every point keeps its own tetrahedron and its reference coordinates there, so the values come from
that element's DOFs alone: across a split diaphragm (fem_split, two copies of each node) the two lips are separate
elements and the plot shows the pressure jump, the force per area on the cone. A frequency costs one sparse product
(the point matrices do not depend on it).

Quantities (complex RMS p in Pa, at the network's terminal flows U of the shown result):
    SPL           20 log10(|p| / 20 uPa)                           at the drive; 120-150 dB inside is normal
    phase         arg p in degrees
    deviation     20 log10 |p| / p_rms                             p_rms the rms pressure over the point's space
                                                                   (FemField.region_rms, B-067); bounded at a cavity
                                                                   mode, where the space's complex mean vanishes (a
                                                                   pure mode's antinodes: +3 dB axial, up to +6 / +9
                                                                   dB tangential / oblique). |p| only: a phase ramp
                                                                   (travelling wave) reads 0 dB; lumped_spread sees it
    velocity      sqrt(2) |grad p| / (omega rho)                   the peak particle velocity, m/s (per space:
                                                                   region_velocity, 1 % of the volume above)

A point of the plane outside every kept mesh is not drawn: the view's grey section cap shows there.

A curved (second-order) mesh (the whole-interior rule, tier2.GEOMETRY_ORDER): the plane cuts the straight tetrahedra of
its vertices, so the drawn points lie in the plane; in a curved cell each point's reference coordinates come from the
isoparametric map (Probe.reference: Newton), so its value is the field at that point. Where a curved wall bulges
into the straight cell the point is clipped onto the cell (the wall's value). Velocities use the curved Jacobian.
"""
from __future__ import annotations

import numpy as np

from .tier2_field import ON_MESH, RomU, restricted, u_rows

SUB = 4                               # subdivisions per edge of a cut triangle (16 sub-triangles; cells about h/4)
SUB_LARGE = 2                         # ... when the plane crosses more than LARGE tetrahedra
LARGE = 20000


def _lattice(m: int):
    """Barycentric points (q, 3) and triangles (m^2, 3) of a triangle subdivided m times per edge."""
    idx, pts = {}, []
    for i in range(m + 1):
        for j in range(m + 1 - i):
            idx[i, j] = len(pts)
            pts.append((1 - (i + j) / m, i / m, j / m))
    tris = []
    for i in range(m):
        for j in range(m - i):
            tris.append((idx[i, j], idx[i + 1, j], idx[i, j + 1]))
            if i + j < m - 1:
                tris.append((idx[i + 1, j], idx[i + 1, j + 1], idx[i, j + 1]))
    return np.array(pts, float), np.array(tris, np.int64)


def _cut(P, T, s):
    """cut_tets for signed distances s (N,) with no zero: (corners (n, 3, 3), tetrahedron (n,))."""
    S = s[T]
    pos = S > 0
    npos = pos.sum(axis=1)
    cut = (npos > 0) & (npos < 4)
    tets = np.nonzero(cut)[0]
    if not len(tets):
        return np.zeros((0, 3, 3)), np.zeros(0, np.int64)
    Tc, Sc, pc, nc = T[tets], S[tets], pos[tets], npos[tets]
    order = np.argsort(~pc, axis=1, kind="stable")             # the positive corners first
    V = np.take_along_axis(Tc, order, axis=1)
    W = np.take_along_axis(Sc, order, axis=1)

    def x(i, j, rows):
        a, b = V[rows, i], V[rows, j]
        sa, sb = W[rows, i], W[rows, j]
        t = (sa / (sa - sb))[:, None]
        return P[a] + t * (P[b] - P[a])

    tris, owner = [], []
    for lone, others in ((0, (1, 2, 3)), (3, (0, 1, 2))):       # one corner apart: npos 1 (it is first) or 3 (last)
        rows = np.nonzero(nc == (1 if lone == 0 else 3))[0]
        if len(rows):
            tris.append(np.stack([x(lone, o, rows) for o in others], axis=1))
            owner.append(tets[rows])
    rows = np.nonzero(nc == 2)[0]                               # two and two: the quadrilateral ac, ad, bd, bc
    if len(rows):
        q = [x(0, 2, rows), x(0, 3, rows), x(1, 3, rows), x(1, 2, rows)]
        tris += [np.stack([q[0], q[1], q[2]], axis=1), np.stack([q[0], q[2], q[3]], axis=1)]
        owner += [tets[rows], tets[rows]]
    return np.concatenate(tris), np.concatenate(owner)


def cut_tets(P, T, origin, normal):
    """The plane through origin with normal (m) cutting the tetrahedra T (M, 4) of points P (N, 3): (corners (n, 3,
    3) of the cut triangles, their tetrahedron (n,)). A tetrahedron crossed with one corner apart gives a triangle,
    two and two a quadrilateral (two triangles).

    A plane through a layer of mesh nodes: corners on the plane count as on its positive side, so a face in the plane
    is drawn once, from the tetrahedron below it. A face in the plane with no tetrahedron below (the mesh's boundary on
    the negative side: a wall, an end, a terminal) is drawn from the tetrahedron above it, so the plot does not depend
    on which way the normal points (a split diaphragm in the plane: its front lip only, the two lips coincide)."""
    P = np.asarray(P, float)
    T = np.asarray(T, np.int64)
    n = np.asarray(normal, float)
    n = n / np.linalg.norm(n)
    s = (P - np.asarray(origin, float)) @ n
    tiny = 1e-12 * max(float(np.ptp(P, axis=0).max()), 1e-9)
    on = np.abs(s) < tiny
    corners, owner = _cut(P, T, np.where(on, tiny, s))
    if not on.any():
        return corners, owner
    if len(corners):                                            # tetrahedra touching the plane at a corner or an
        A = np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1)
        keep = A > (tiny * 1e6) ** 2                            # edge only: zero-area pieces dropped
        corners, owner = corners[keep], owner[keep]
    O = on[T]
    face = O.sum(axis=1) == 3                                   # a face in the plane
    if not face.any():
        return corners, owner
    S = s[T]
    other = np.where(O, 0.0, S).sum(axis=1)                     # the fourth corner's side

    def keys(rows):
        """Each face's three corners by position (rounded): a split diaphragm's two node copies give one key."""
        F = T[rows][O[rows]].reshape(-1, 3)
        X = np.round(P[F] / (tiny * 1e3)).astype(np.int64)      # (n, 3 corners, 3)
        return [tuple(sorted(map(tuple, f.tolist()))) for f in X]

    below = np.nonzero(face & (other < 0))[0]
    above = np.nonzero(face & (other > 0))[0]
    if not len(above):
        return corners, owner
    have = set(keys(below))
    add = above[np.array([k not in have for k in keys(above)], bool)]
    if not len(add):
        return corners, owner
    c2, o2 = _cut(P, T[add], np.where(on, -tiny, s))
    o2 = add[o2]
    return np.concatenate([corners, c2]), np.concatenate([owner, o2])


class Slice:
    """The plane through one kept field's mesh: points X (n, 3) m, triangles (m, 3), each point's tetrahedron and
    space (labels, '' where the mesh has none), and the point matrices (V, G) of FemField's Probe."""

    def __init__(self, field, origin, normal, sub: int | None = None):
        d = field.data
        if d.get("mode") not in ON_MESH:
            raise ValueError("the field was kept at path points only")
        pr = field.get_probe()
        P, T = pr.mesh.p[:, :pr.mesh.nvertices].T, pr.mesh.t.T   # (a curved mesh: its vertices; p holds the
        #                                                           mid-edge nodes after them)
        corners, owner = cut_tets(P, T, origin, normal)
        if sub is None:
            sub = SUB if len(corners) <= LARGE else SUB_LARGE
        bary, lt = _lattice(int(sub))
        nt, q = len(corners), len(bary)
        self.X = np.einsum("qk,nkd->nqd", bary, corners).reshape(-1, 3)
        self.cells = np.repeat(owner, q)
        self.tris = (lt[None, :, :] + (np.arange(nt) * q)[:, None, None]).reshape(-1, 3)
        self.cells, R = pr.reference(self.X, self.cells)        # (a curved cell: the isoparametric inverse)
        self.V, self.G = pr.matrices_at(self.cells, R)
        lab = np.full(len(T), "", dtype=object)
        for r, tets in (d.get("elements") or {}).items():
            lab[np.asarray(tets, np.int64)] = r
        self.space = lab[self.cells] if len(self.cells) else np.zeros(0, dtype=object)
        self.ntets = int(len(np.unique(owner)))
        self.field = field

    def __len__(self):
        return len(self.X)

    @property
    def nbytes(self) -> int:
        """Memory of the points and the point matrices (B)."""
        n = sum(m.data.nbytes + m.indices.nbytes + m.indptr.nbytes for m in (self.V, *self.G))
        return int(n + self.X.nbytes + self.tris.nbytes + self.cells.nbytes + 8 * len(self.space))

    def pressure(self, k: int, U):
        """(p (n,) complex Pa, grad p (n, 3)) at frequency index k for terminal flows U."""
        if self.field.U is None:
            raise ValueError("the FEM field was cleared")
        if isinstance(self.field.U, RomU):                       # the reduced model: only the rows the plane touches
            if getattr(self, "_restricted", None) is None:
                self._restricted = restricted(self.V, self.G)
            cols, V, G = self._restricted
            u = self.field.U.rows(k, cols) @ np.asarray(U, complex)
            return V @ u, np.column_stack([g @ u for g in G])
        u = np.asarray(self.field.U[k]).astype(complex) @ np.asarray(U, complex)
        return self.V @ u, np.column_stack([g @ u for g in self.G])

    def smooth(self, v):
        """Values averaged over the points at one place (the corners shared by neighbouring cells' cuts): the
        gradient of the P2 field jumps between cells, the average is the usual nodal recovery (the velocity only;
        the pressure is continuous, except across a split diaphragm, where its jump must show)."""
        inv = getattr(self, "_inv", None)
        if inv is None:
            _u, inv = np.unique(np.round(self.X / 1e-7).astype(np.int64), axis=0, return_inverse=True)
            self._inv = inv = np.asarray(inv).ravel()
        v = np.asarray(v, float)
        n = np.bincount(inv)
        return (np.bincount(inv, weights=v) / np.maximum(n, 1))[inv]

    def shape(self, psi):
        """A mode shape psi (ndof,) on the slice points."""
        return self.V @ np.asarray(psi, float)


def quantity(sl: Slice, k: int, U, omega: float, rho: float, what: str, gain: float = 1.0, phase=None):
    """The values drawn on the slice for `what` ("spl", "phase", "deviation", "velocity") at frequency index k, the
    drive gain (pressure scales with it) and, for "spl" / "velocity" while the animation plays, the phase (rad): the
    instant pressure sqrt(2) Re{p e^(j phase)} in Pa, or the instant velocity magnitude in m/s."""
    from .medium import spl
    p, g = sl.pressure(k, U)
    p, g = p * gain, g * gain
    if what == "spl":
        return np.sqrt(2) * np.real(p * np.exp(1j * phase)) if phase is not None else spl(p)
    if what == "phase":
        return np.degrees(np.angle(p))
    if what == "velocity":
        v = -g / (1j * omega * rho)
        if phase is not None:
            return sl.smooth(np.sqrt(2) * np.linalg.norm(np.real(v * np.exp(1j * phase)), axis=1))
        return sl.smooth(np.sqrt(2) * np.sqrt((np.abs(v) ** 2).sum(axis=1)))
    if what == "deviation":
        ref = deviation_ref(sl.field, k, U)
        r = np.array([ref.get(s, ref.get(None, np.nan)) if s else ref.get(None, np.nan) for s in sl.space], float)
        with np.errstate(divide="ignore", invalid="ignore"):
            return 20 * np.log10(np.abs(p) / (r * gain))
    raise ValueError(what)


def deviation_ref(field, k: int, U) -> dict:
    """{space: the Deviation's reference pressure} (B-067): the rms pressure over the space's volume (FemField.
    region_rms; key None: the whole field). A points-only field (no mesh): |mean| of the field (the old reference)."""
    U = np.asarray(U, complex)
    rms = field.region_rms(k, U)
    if rms:
        return rms
    return {None: abs(field.mean(k, U))}


def mean_ratio(field, k: int, U) -> dict:
    """{space: |volume mean| / rms} at frequency index k: 1 for a uniform (lumped) space, near 0 at a cavity mode of
    the space (its mean vanishes; the Deviation's reference is the rms for that reason)."""
    U = np.asarray(U, complex)
    rms = field.region_rms(k, U)
    means = field.region_means(k, U)
    return {s: abs(means[s]) / rms[s] for s in means if rms.get(s)}


LUMPED_SPREAD = 10 ** (1 / 20) - 1    # 0.122: the +1 dB factor of the Deviation key, as a complex rms spread


def lumped_spread(field, k: int, U) -> dict:
    """{space: rms |p - p_mean| / p_rms} at frequency index k (B-067): the space's complex spread about its volume
    mean, sqrt(1 - (|mean| / rms)^2), 0 only for a uniform complex p (Cauchy-Schwarz). It sees what |p| / p_rms (the
    Deviation) cannot: a phase that varies across the space with |p| uniform (a travelling wave, energy flowing to a
    port or mouth). A space with a spread above LUMPED_SPREAD is not one lumped volume. Closed forms (1D, length L):
    a travelling wave e^-jkx gives sqrt(1 - sinc^2(kL/2)), above the limit from kL 0.42 (phase span 24 degrees; a
    lumped chamber feeding a matched tube is then 0.7 dB / 23 degrees off its input impedance); a standing wave
    cos kx from kL 0.87 (near f_lim, kL = pi/4)."""
    return {s: float(np.sqrt(max(0.0, 1.0 - r * r))) for s, r in mean_ratio(field, k, U).items()}


SHARE = 0.01                          # the velocity readout: the speed exceeded in this share of a space's volume


_REF = np.array([[0.25, 0.25, 0.25], [0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], float)   # cell centre first
CHUNK = 20000                         # tetrahedra per block of region_velocity (bounds its temporary memory)


def region_velocity(field, k: int, U, omega: float, rho: float) -> dict:
    """{space: dict(v99, vmax, at)} at frequency index k, peak particle velocities in m/s: v99 the speed exceeded in
    SHARE (1 %) of the space's volume (cell centres, volume-weighted), the readout for a port or a slot that is its
    own space or holds more than SHARE of its space's volume (its bore flows nearly uniform; a smaller port inside a
    chamber's space is not what v99 measures); vmax the largest at any cell corner, at the point `at` (m). Inviscid flow round a sharp
    edge (a panel's end at a fold, a port's rim) is singular, so vmax there grows as the mesh is refined: it marks
    where the flow turns hardest, not a value to design to.

    Each cell's gradient is its DOFs times the reference gradients (affine cells: constant per reference point),
    in blocks of CHUNK cells: nothing is kept on the field."""
    d = field.data
    if d.get("mode") not in ON_MESH or field.U is None:
        return {}
    pr = field.get_probe()
    mp = pr.basis.mapping if pr.curved else None                 # (curved cells: the Jacobian per point)
    dref = np.stack([np.asarray(pr.elem.lbasis(_REF.T, j)[1], float) for j in range(pr.basis.Nbfun)])   # (nb,3,q)
    edofs = pr.basis.element_dofs                                # (nb, ne)
    u = np.asarray(field.U[k]).astype(complex) @ np.asarray(U, complex)
    out = {}
    for r, tets in (d.get("elements") or {"": np.arange(len(pr.x0))}).items():
        tets = np.asarray(tets, np.int64)
        if not len(tets):
            continue
        vc, vol, best = [], [], (-1.0, None)
        for a in range(0, len(tets), CHUNK):
            tt = tets[a:a + CHUNK]
            gr = np.einsum("bm,bdq->mqd", u[edofs[:, tt]], dref)          # (m, q, 3) reference gradients
            if mp is None:
                g = np.einsum("mji,mqj->mqi", pr.invJ[tt], gr)             # J^-T: physical gradients
                vol.append(1.0 / (6.0 * np.abs(np.linalg.det(pr.invJ[tt]))))
            else:                                                          # isoparametric: J at each point
                g = np.einsum("jimq,mqj->mqi", mp.invDF(_REF.T, tind=tt), gr)
                vol.append(np.abs(mp.detDF(_REF.T[:, :1], tind=tt)[:, 0]) / 6.0)
            v = np.sqrt(2) * np.sqrt((np.abs(g) ** 2).sum(axis=2)) / (omega * rho)   # (m, q)
            vc.append(v[:, 0])
            i = int(np.argmax(v))
            if float(v.flat[i]) > best[0]:
                m, q = divmod(i, v.shape[1])
                at = (pr.x0[tt[m]] + np.linalg.solve(pr.invJ[tt[m]], _REF[q]) if mp is None
                      else mp.F(_REF[q][:, None], tind=np.array([tt[m]]))[:, 0, 0])
                best = (float(v.flat[i]), at)
        vc, vol = np.concatenate(vc), np.concatenate(vol)
        o = np.argsort(vc)
        cw = np.cumsum(vol[o]) / max(float(vol.sum()), 1e-300)
        v99 = float(vc[o][min(int(np.searchsorted(cw, 1 - SHARE)), len(o) - 1)])
        out[r] = dict(v99=v99, vmax=best[0], at=best[1])
    return out


def probe_series(field, X, flows: dict, grad: bool = False) -> dict:
    """The complex pressure at the points X (n, 3) m at each frequency index: {k: p (n,)} for flows {k: U}; one read
    of the store's rows that the points touch (a disk store pages in only those; a reduced-model field: V's rows only,
    tier2_field.u_rows). grad: {k: (p (n,), grad p (n, 3))} from the same read (the Probe tab's velocity, B-362)."""
    V, G, ok = field.get_probe().matrices(np.asarray(X, float).reshape(-1, 3))
    cols, Vc, Gc = restricted(V, G) if grad else restricted(V)
    out = {}
    for k, U in flows.items():
        u = u_rows(field.U, k, cols) @ np.asarray(U, complex)       # (ncols,)
        out[k] = (Vc @ u, np.column_stack([g @ u for g in Gc])) if grad else Vc @ u
    return out, ok
