"""Check paths on voxels (Paths method "voxel"): routes, pockets, symmetry and Tier 1's lengths without meshing.

Each air space is voxelised from the build's own boundary mesh of the space (5-12 mm cells, the braces filled when
they are ignored). Then, on the voxels:

    routes     a grid Dijkstra (26 neighbours, no corner cutting) gives the distance from every opening and
               driver side; the route from A to B is the corridor of voxels whose detour dA + dB - L is under one
               local channel width (the half-width of the channel the voxel lies in, from the distance transform)
    pockets    air on no route: dead-end side volumes (with their depth, quarter-wave frequency and a cut across
               their opening: an interface there makes the pocket a closed line of its own, tapped on the path)
    parallel   a route's corridor cut into slabs of equal dA / (dA + dB): two or more pieces of real size in a slab
               are paths side by side; each is "divided duct" (equal passages next to each other), "mirror pair"
               (equal paths mirrored across a plane of symmetry) or "parallel" (paths of their own length: a cut on
               each, a setup error as in the mesh method)
    potential  the same Laplace problem as Tier 1 on the voxels (finite volumes, closed lines in Tier 1's two
               steps), on one layer when the space is an extrusion; the length and the taps by the co-area formula
               x(phi) = int |grad phi| dV / int |grad phi|^2 dV (Tier 1's x = int S dphi / Q)
    centreline a width-weighted shortest path (stays in the middle of the channel and always in the air)

The result is a paths.Paths like the mesh method's, so the panel, the tree and the view take either.
"""
from __future__ import annotations

import os
import time

import numpy as np

from .definition import terminal_caps
from .medium import AIR

MAX_VOXELS = 700_000                 # per space (the pitch grows for a large space)
POT_VOXELS = 160_000                 # the 3D potential on at most about this many voxels (a coarser grid)
S26 = np.ones((3, 3, 3), bool)
S6 = np.array([[[0, 0, 0], [0, 1, 0], [0, 0, 0]], [[0, 1, 0], [1, 1, 1], [0, 1, 0]], [[0, 0, 0], [0, 1, 0], [0, 0, 0]]], bool)


def _numba_env():
    if not os.environ.get("NUMBA_CACHE_DIR"):           # compiled kernels kept between runs (each job is a new process)
        from .memo import cache_dir
        d = cache_dir("numba")
        if d is not None:
            os.environ["NUMBA_CACHE_DIR"] = str(d)


_K = {}


def _kernels():
    if _K:
        return _K
    _numba_env()
    import numba

    @numba.njit(cache=True)
    def fill(A, B, C, lo, g, n, jx, jy):
        """Inside of a closed triangulated surface on a grid of cell centres: ray parity along z."""
        occ = np.zeros((n[0], n[1], n[2]), np.bool_)
        nt = A.shape[0]
        cnt = np.zeros(n[0] * n[1], np.int64)
        I0 = np.empty(nt, np.int64); I1 = np.empty(nt, np.int64); J0 = np.empty(nt, np.int64); J1 = np.empty(nt, np.int64)
        for t in range(nt):
            x0 = min(A[t, 0], B[t, 0], C[t, 0]); x1 = max(A[t, 0], B[t, 0], C[t, 0])
            y0 = min(A[t, 1], B[t, 1], C[t, 1]); y1 = max(A[t, 1], B[t, 1], C[t, 1])
            I0[t] = max(int(np.floor((x0 - lo[0]) / g - 0.5)), 0); I1[t] = min(int(np.ceil((x1 - lo[0]) / g - 0.5)), n[0] - 1)
            J0[t] = max(int(np.floor((y0 - lo[1]) / g - 0.5)), 0); J1[t] = min(int(np.ceil((y1 - lo[1]) / g - 0.5)), n[1] - 1)
            for i in range(I0[t], I1[t] + 1):
                for j in range(J0[t], J1[t] + 1):
                    cnt[i * n[1] + j] += 1
        start = np.zeros(n[0] * n[1] + 1, np.int64)
        for k in range(n[0] * n[1]):
            start[k + 1] = start[k] + cnt[k]
        lst = np.empty(start[-1], np.int64)
        pos = start[:-1].copy()
        for t in range(nt):
            for i in range(I0[t], I1[t] + 1):
                for j in range(J0[t], J1[t] + 1):
                    k = i * n[1] + j
                    lst[pos[k]] = t
                    pos[k] += 1
        zs = np.empty(8192)
        for i in range(n[0]):
            px = lo[0] + (i + 0.5) * g + jx
            for j in range(n[1]):
                py = lo[1] + (j + 0.5) * g + jy
                k = i * n[1] + j
                m = 0
                for q in range(start[k], start[k + 1]):
                    t = lst[q]
                    ax, ay = A[t, 0] - px, A[t, 1] - py
                    bx, by = B[t, 0] - px, B[t, 1] - py
                    cx, cy = C[t, 0] - px, C[t, 1] - py
                    w0 = bx * cy - by * cx
                    w1 = cx * ay - cy * ax
                    w2 = ax * by - ay * bx
                    if (w0 >= 0 and w1 >= 0 and w2 >= 0) or (w0 <= 0 and w1 <= 0 and w2 <= 0):
                        s = w0 + w1 + w2
                        if s != 0.0 and m < 8192:
                            zs[m] = (w0 * A[t, 2] + w1 * B[t, 2] + w2 * C[t, 2]) / s
                            m += 1
                if m < 2:
                    continue
                z = np.sort(zs[:m])
                for p in range(0, m - 1, 2):
                    k0 = max(int(np.ceil((z[p] - lo[2]) / g - 0.5)), 0)
                    k1 = min(int(np.floor((z[p + 1] - lo[2]) / g - 0.5)), n[2] - 1)
                    for kk in range(k0, k1 + 1):
                        occ[i, j, kk] = True
        return occ

    @numba.njit(cache=True)
    def dijkstra(occ, src, pen, g):
        """Grid Dijkstra on the air voxels, 26 neighbours, a diagonal step only with its axis neighbours in the air
        (no leak through a thin slanted wall). pen: cost factor per voxel. Returns (distance, predecessor)."""
        nx, ny, nz = occ.shape
        INF = 1e300
        dist = np.full(occ.shape, INF)
        pred = np.full(nx * ny * nz, -1, np.int64)
        cap = max(1 << 16, 4 * nx * ny * nz)
        hk = np.empty(cap)
        hv = np.empty(cap, np.int64)
        hn = 0
        for s in range(src.shape[0]):
            a, b, c = src[s, 0], src[s, 1], src[s, 2]
            if occ[a, b, c] and dist[a, b, c] > 0:
                dist[a, b, c] = 0.0
                i = hn
                hk[i] = 0.0
                hv[i] = (a * ny + b) * nz + c
                hn += 1
                while i > 0:
                    p = (i - 1) >> 1
                    if hk[p] <= hk[i]:
                        break
                    hk[p], hk[i] = hk[i], hk[p]
                    hv[p], hv[i] = hv[i], hv[p]
                    i = p
        while hn > 0:
            k, v = hk[0], hv[0]
            hn -= 1
            hk[0] = hk[hn]
            hv[0] = hv[hn]
            i = 0
            while True:
                l = 2 * i + 1
                r = l + 1
                m = i
                if l < hn and hk[l] < hk[m]:
                    m = l
                if r < hn and hk[r] < hk[m]:
                    m = r
                if m == i:
                    break
                hk[m], hk[i] = hk[i], hk[m]
                hv[m], hv[i] = hv[i], hv[m]
                i = m
            a = v // (ny * nz)
            b = (v // nz) % ny
            c = v % nz
            if k > dist[a, b, c]:
                continue
            for da in range(-1, 2):
                for db in range(-1, 2):
                    for dc in range(-1, 2):
                        if da == 0 and db == 0 and dc == 0:
                            continue
                        x, y, z = a + da, b + db, c + dc
                        if x < 0 or y < 0 or z < 0 or x >= nx or y >= ny or z >= nz or not occ[x, y, z]:
                            continue
                        if da != 0 and not occ[a + da, b, c]:
                            continue
                        if db != 0 and not occ[a, b + db, c]:
                            continue
                        if dc != 0 and not occ[a, b, c + dc]:
                            continue
                        if da != 0 and db != 0 and not occ[a + da, b + db, c]:
                            continue
                        if da != 0 and dc != 0 and not occ[a + da, b, c + dc]:
                            continue
                        if db != 0 and dc != 0 and not occ[a, b + db, c + dc]:
                            continue
                        nd = k + g * np.sqrt(da * da + db * db + dc * dc) * 0.5 * (pen[a, b, c] + pen[x, y, z])
                        if nd < dist[x, y, z]:
                            dist[x, y, z] = nd
                            pred[(x * ny + y) * nz + z] = v
                            if hn < cap:
                                i = hn
                                hk[i] = nd
                                hv[i] = (x * ny + y) * nz + z
                                hn += 1
                                while i > 0:
                                    p = (i - 1) >> 1
                                    if hk[p] <= hk[i]:
                                        break
                                    hk[p], hk[i] = hk[i], hk[p]
                                    hv[p], hv[i] = hv[i], hv[p]
                                    i = p
        return dist, pred

    _K.update(fill=fill, dijkstra=dijkstra)
    return _K


# ---- voxels -----------------------------------------------------------------------------------------------------
class Grid:
    def __init__(self, occ, lo, g):
        self.occ, self.lo, self.g = occ, np.asarray(lo, float), float(g)

    def xyz(self, I):
        return self.lo + (np.asarray(I, float) + 0.5) * self.g

    def index(self, X):
        I = np.floor((np.asarray(X, float) - self.lo) / self.g).astype(int)
        ok = np.all((I >= 0) & (I < np.array(self.occ.shape)), axis=-1)
        return I, ok


def voxelise(P, T, g) -> Grid:
    """The inside of a closed triangulation (m) on a grid of pitch g (m)."""
    K = _kernels()
    lo = P.min(0) - g
    n = np.ceil((P.max(0) + g - lo) / g).astype(np.int64)
    occ = K["fill"](P[T[:, 0]], P[T[:, 1]], P[T[:, 2]], lo, float(g), n, 1.3e-7, 0.7e-7)
    return Grid(occ, lo, g)


def _samples(P, T, step):
    """Points on triangles about `step` apart (with each point's unit normal)."""
    A, B, C = P[T[:, 0]], P[T[:, 1]], P[T[:, 2]]
    N = np.cross(B - A, C - A)
    nn = N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-30)
    pts, nrm = [], []
    for t in range(len(T)):
        e = max(np.linalg.norm(B[t] - A[t]), np.linalg.norm(C[t] - A[t]), np.linalg.norm(C[t] - B[t]))
        k = max(2, int(np.ceil(e / step)))
        u, v = np.meshgrid(np.linspace(0, 1, k + 1), np.linspace(0, 1, k + 1))
        m = (u + v) <= 1
        pts.append(A[t] + u[m][:, None] * (B[t] - A[t]) + v[m][:, None] * (C[t] - A[t]))
        nrm.append(np.repeat(nn[t][None], int(m.sum()), 0))
    return np.vstack(pts), np.vstack(nrm)


def wall(grid: Grid, P, T, front=None):
    """A diaphragm inside the space made a wall two voxels thick (watertight for the 26-neighbour steps); returns
    the air voxels on its two sides (front first when `front` (a direction) is given)."""
    Q, N = _samples(P, T, 0.4 * grid.g)
    if front is not None:
        N = N * np.where(N @ np.asarray(front, float) < 0, -1.0, 1.0)[:, None]
    for off in (-0.55, 0.0, 0.55):
        I, ok = grid.index(Q + off * grid.g * N)
        I = I[ok]
        grid.occ[I[:, 0], I[:, 1], I[:, 2]] = False
    out = []
    for sg in (1.0, -1.0):
        I, ok = grid.index(Q + sg * 1.6 * grid.g * N)
        I = I[ok]
        I = I[grid.occ[I[:, 0], I[:, 1], I[:, 2]]]
        out.append(np.unique(I, axis=0))
    return out


def seeds_on(grid: Grid, P, T):
    """Air voxels next to a surface (an opening, an interface, a driver on the space's boundary)."""
    from scipy.spatial import cKDTree
    air = np.argwhere(grid.occ)
    if not len(air):
        return np.zeros((0, 3), int)
    tree = cKDTree(grid.xyz(air))
    Q, _ = _samples(P, T, grid.g)
    dd, ii = tree.query(Q, 1)
    return air[np.unique(ii[dd < 1.8 * grid.g])]


def dijkstra(grid: Grid, src, pen=None):
    K = _kernels()
    pen = np.ones(grid.occ.shape) if pen is None else pen
    if not len(src):
        return np.full(grid.occ.shape, np.inf), None
    d, pred = K["dijkstra"](grid.occ, np.ascontiguousarray(np.atleast_2d(src).astype(np.int64)), pen, grid.g)
    d[d > 1e299] = np.inf
    return d, pred


def opening_distances(region: dict, surfaces: dict, names) -> dict | None:
    """Route lengths (m) through a space between its openings `names`, pair by pair: a voxel Dijkstra from each
    opening's air. region: a display build's region (its boundary "mesh"); surfaces: the build's surfaces (each
    with its "mesh"). None when a mesh is missing or an opening has no air next to it."""
    msh = region.get("mesh_closed") or region.get("mesh")   # every face: the drawn mesh leaves CAD slits out, open
    if msh is None or not len(msh["triangles"]) or any("mesh" not in surfaces.get(n, {}) for n in names):
        return None
    V = float(region["volume"])
    g = max(float(np.clip(V ** (1 / 3) / 70, 0.005, 0.012)), (V / MAX_VOXELS) ** (1 / 3))
    grid = voxelise(np.asarray(msh["points"], float), np.asarray(msh["triangles"]), g)
    seeds = {n: seeds_on(grid, np.asarray(surfaces[n]["mesh"]["points"], float),
                         np.asarray(surfaces[n]["mesh"]["triangles"])) for n in names}
    if any(not len(sd) for sd in seeds.values()):
        return None
    out = {}
    for i, a in enumerate(names):
        d = dijkstra(grid, seeds[a])[0]
        for b in names[i + 1:]:
            x = float(np.min(d[tuple(seeds[b].T)]))
            if not np.isfinite(x):
                return None
            out[(a, b)] = x
    return out


def trace(pred, shape, I):
    out = [int(np.ravel_multi_index(tuple(I), shape))]
    while pred[out[-1]] >= 0 and len(out) < 10 ** 6:
        out.append(int(pred[out[-1]]))
    return np.array(np.unravel_index(np.array(out[::-1]), shape)).T


def widths(grid: Grid):
    """Distance to the walls (m) and, per voxel, the half-width of its channel (the distance of the nearest ridge
    voxel of that distance field)."""
    from scipy import ndimage
    dbf = ndimage.distance_transform_edt(grid.occ) * grid.g
    ridge = grid.occ & (dbf >= ndimage.maximum_filter(dbf, size=3) - 1e-12) & (dbf > grid.g)
    if not ridge.any():
        return dbf, dbf
    _, ind = ndimage.distance_transform_edt(~ridge, return_indices=True)
    W = dbf[tuple(ind)]
    return dbf, np.where(grid.occ, np.maximum(W, dbf), 0.0)


# ---- the potential on the voxels ----------------------------------------------------------------------------------
def _laplacian(occ):
    import scipy.sparse as sp
    n = occ.shape
    flat = np.flatnonzero(occ.ravel())
    idx = -np.ones(occ.size, np.int64)
    idx[flat] = np.arange(len(flat))
    I3 = np.array(np.unravel_index(flat, n)).T
    rows, cols = [], []
    for o in ((1, 0, 0), (0, 1, 0), (0, 0, 1)):
        J = I3 + o
        ok = np.all(J < n, axis=1)
        tgt = idx[np.ravel_multi_index(J[ok].T, n)]
        good = tgt >= 0
        rows.append(np.flatnonzero(ok)[good])
        cols.append(tgt[good])
    r, c = np.concatenate(rows), np.concatenate(cols)
    A = sp.coo_matrix((np.ones(len(r)), (r, c)), shape=(len(flat),) * 2)
    A = (A + A.T).tocsr()
    L = (sp.diags(np.asarray(A.sum(1)).ravel()) - A).tocsr()
    return L, idx, I3


def _solve(L, fixed, val, rhs):
    import pyamg
    free = ~fixed
    Aff = L[free][:, free].tocsr()
    b = rhs[free] - L[free][:, fixed] @ val[fixed]
    x = val.copy()
    if Aff.shape[0]:
        ml = pyamg.smoothed_aggregation_solver(Aff, symmetry="symmetric", max_coarse=500)
        x[free] = ml.solve(b, tol=1e-7, accel="cg", maxiter=300)
    return x


def _grad(phi, I3, shape, g):
    """|grad phi| per air voxel (central differences, one-sided at walls)."""
    full = np.full(shape, np.nan)
    full[tuple(I3.T)] = phi
    gn2 = np.zeros(len(phi))
    for k in range(3):
        if shape[k] == 1:
            continue
        fp = np.roll(full, -1, axis=k)
        fm = np.roll(full, 1, axis=k)
        sl = [slice(None)] * 3
        sl[k] = -1
        fp[tuple(sl)] = np.nan
        sl[k] = 0
        fm[tuple(sl)] = np.nan
        a, c0, b = fp[tuple(I3.T)], phi, fm[tuple(I3.T)]
        d = np.where(np.isfinite(a) & np.isfinite(b), (a - b) / (2 * g),
                     np.where(np.isfinite(a), (a - c0) / g, np.where(np.isfinite(b), (c0 - b) / g, 0.0)))
        gn2 += d * d
    return np.sqrt(gn2)


def potential(occ, g, A_vox, C_vox, diaphragm=False):
    """phi on the air voxels between A (None: a closed line, Tier 1's two steps) and C; returns (phi per voxel in
    np.flatnonzero order, |grad phi|, I3, x0 (the closed end's length behind phi = 0))."""
    L, idx, I3 = _laplacian(occ)
    N = len(I3)
    fl = lambda V: idx[np.ravel_multi_index(tuple(np.atleast_2d(V).T), occ.shape)]   # noqa: E731
    c_ = fl(C_vox)
    c_ = c_[c_ >= 0]
    val = np.zeros(N)
    fixed = np.zeros(N, bool)
    x0 = 0.0
    if A_vox is None:
        fixed[c_] = True                                 # 1. uniform compression, the exit at C
        u = _solve(L, fixed, val, np.full(N, g * g))
        from .extraction import DEAD_END_SHARE, dead_end_ratio
        t = np.sqrt(np.clip(1 - dead_end_ratio(L, u, 2.0 if diaphragm else DEAD_END_SHARE), 0, 1))   # each dead end
                                                         # against its own peak (with a diaphragm inside: the highest)
        d0 = np.nonzero(t <= 0.02)[0]
        gt = _grad(t, I3, occ.shape, g)
        band = np.abs(t - 0.03) < 0.01
        S0 = float(gt[band].sum() * g ** 3 / 0.02)
        x0 = float(len(d0) * g ** 3 / S0) if S0 > 1e-6 else 0.0   # (no band beside it: the end has no length)
        fixed[:] = False
        fixed[d0] = True
    else:
        a_ = fl(A_vox)
        fixed[a_[a_ >= 0]] = True
    fixed[c_] = True
    val[c_] = 1.0
    phi = _solve(L, fixed, val, np.zeros(N))
    return phi, _grad(phi, I3, occ.shape, g), I3, x0


STILL = 0.15                         # |grad phi| below this share of its slab's flux density: the air stands still


def _unseeded(occ, seeds) -> bool:
    """The layer's air holds a piece without a seed: its potential has no value there (a closed line's uniform
    compression is singular). A true extrusion's layer is one piece; a box-like section passes the extrusion test
    across the panels too (COMPOUND2 v2 1x24: the Y layer through the short and long channels, two pieces with the diaphragm wall)."""
    from scipy import ndimage
    lab, n = ndimage.label(occ)
    if n <= 1:
        return False
    return bool(set(range(1, n + 1)) - set(lab[tuple(np.atleast_2d(seeds).T)].tolist()))


def _line_potential(grid, msh, walls_def, A, C):
    """phi between the seeds A (None: a closed line) and C on the space's voxels: on one layer across the extrusion
    axis when the space is extruded, else in 3D (on a coarser grid when large). Returns dict(phi, gp, I3, x0, occ
    (the potential's voxels), to (main-grid voxels -> potential voxels), lay, ax, g, gp_grid)."""
    g = grid.g
    ax = _extruded(grid.occ)
    occ_p, lay = grid.occ, None
    if ax is not None:
        k_ = grid.occ.shape[ax] // 2
        lay = k_
        sl = [slice(None)] * 3
        sl[ax] = slice(k_, k_ + 1)
        occ_p = np.ascontiguousarray(grid.occ[tuple(sl)])

    def onlayer(I):
        if lay is None:
            return I
        J = I[np.abs(I[:, ax] - lay) <= 1].copy()
        J[:, ax] = 0
        return J[occ_p[tuple(J.T)]] if len(J) else J
    A_p = None if A is None else onlayer(A)
    C_p = onlayer(C)
    g_p, gp_grid = g, None
    if lay is not None and (not len(C_p) or (A_p is not None and not len(A_p))
                            or _unseeded(occ_p, C_p if A_p is None else np.vstack([A_p, C_p]))):
        occ_p, lay, A_p, C_p = grid.occ, None, A, C
    to_p = onlayer
    if lay is None and grid.occ.sum() > POT_VOXELS:      # a large 3D space: the potential on a coarser grid
        g_p = g * float(np.ceil((grid.occ.sum() / POT_VOXELS) ** (1 / 3) * 10) / 10)
        gp_grid = voxelise(np.asarray(msh["points"], float), np.asarray(msh["triangles"]), g_p)
        for P_, T_, fr_ in walls_def:
            wall(gp_grid, P_, T_, front=fr_)

        def onto(I):
            J, ok = gp_grid.index(grid.xyz(I))
            J = J[ok]
            return np.unique(J[gp_grid.occ[tuple(J.T)]], axis=0) if len(J) else J
        occ_p, A_p, C_p, to_p = gp_grid.occ, (None if A is None else onto(A)), onto(C), onto
    phi, gp, I3, x0 = potential(occ_p, g_p, A_p, C_p, diaphragm=bool(walls_def))
    return dict(phi=phi, gp=gp, I3=I3, x0=x0, occ=occ_p, to=to_p, lay=lay, ax=ax if lay is not None else None, g=g_p,
                gp_grid=gp_grid)


def _flowing(grid, pot, closed=False, nbin=40):
    """The air of the main grid that carries the flow: |grad phi| at least STILL times the flux-weighted mean of its
    slab of phi (a side pocket's air stands still; a closed line's phi = 0 zone counts as flowing - it is the end of
    the line). pot: from _line_potential (one layer, 3D or a coarser grid)."""
    phi, gp, I3, occ_p, ax, gp_grid = (pot[k] for k in ("phi", "gp", "I3", "occ", "ax", "gp_grid"))
    kb = np.minimum((phi * nbin).astype(int), nbin - 1)
    ref = np.bincount(kb, weights=gp * gp, minlength=nbin) / np.maximum(np.bincount(kb, weights=gp, minlength=nbin), 1e-30)
    ok_p = (gp >= STILL * ref[kb]) | (closed & (phi <= 1e-6))
    full = np.zeros(occ_p.shape, bool)
    full[tuple(I3.T)] = ok_p
    I = np.argwhere(grid.occ)
    if ax is not None:
        J = I.copy()
        J[:, ax] = 0
        val = full[tuple(J.T)]
    elif gp_grid is not None:
        J, ok = gp_grid.index(grid.xyz(I))
        val = np.zeros(len(I), bool)
        val[ok] = full[tuple(J[ok].T)]
    else:
        val = full[tuple(I.T)]
    out = np.zeros(grid.occ.shape, bool)
    out[tuple(I.T)] = val
    return out


def _extruded(occ, frac=0.95):
    """The axis along which the voxels are (nearly) the same in every layer (a driver's cut-out may change a few
    per cent of a layer, as Tier 1's 2.5D check exempts the ends), or None. When several axes pass (a box shape can
    look extruded two ways), the one whose layers match best: the most layers the same, then the smallest mean
    difference (B-054: the first axis that passed was taken, X for the COMPOUND2 1x18 whose real axis is Z)."""
    best, key = None, None
    for k in range(3):
        if occ.shape[k] < 6:
            continue
        mid = np.take(occ, occ.shape[k] // 2, axis=k)
        if mid.sum() < 20:
            continue
        same = 0
        tot = 0
        diff = 0.0
        for i in range(2, occ.shape[k] - 2):
            lay = np.take(occ, i, axis=k)
            if lay.sum() == 0:
                continue
            tot += 1
            d = (lay ^ mid).sum()
            diff += d / mid.sum()
            if d <= (1 - frac) * mid.sum():
                same += 1
        if tot and same / tot >= 0.9:
            score = (same / tot, -diff / tot)
            if key is None or score > key:
                best, key = k, score
    return best


# ---- one space ---------------------------------------------------------------------------------------------------
def _slab_pieces(corr, s, nb):
    """Per slab of s (0..1) the connected pieces of the corridor: [(labels array, sizes, bbox slice)]."""
    from scipy import ndimage
    k = np.minimum((np.where(corr, s, 0) * nb).astype(int), nb - 1)
    out = []
    for i in range(nb):
        m = corr & (k == i)
        if not m.any():
            out.append(None)
            continue
        idx = np.argwhere(m)
        sl = tuple(slice(int(idx[:, j].min()), int(idx[:, j].max()) + 1) for j in range(3))
        lab, n = ndimage.label(m[sl], S26)
        out.append((lab, np.bincount(lab.ravel())[1:], sl, n))
    return out


def _route(grid, dA, dB, W, nb=40):
    """The corridor of the route A -> B, its slabs and the stretches where it is in several pieces."""
    occ = grid.occ
    tot = np.where(occ, dA + dB, np.inf)
    L = float(np.min(tot))
    if not np.isfinite(L):
        return None
    corr = occ & (tot - L < 2.0 * np.maximum(W, 2 * grid.g))
    with np.errstate(invalid="ignore", divide="ignore"):
        s = np.clip(np.nan_to_num(dA / np.maximum(dA + dB, 1e-12), nan=0.0, posinf=1.0), 0, 1)
    pieces = _slab_pieces(corr, s, nb)
    multi = []
    for i, p in enumerate(pieces):
        if p is None:
            multi.append(0)
            continue
        v = np.sort(p[1])[::-1]
        multi.append(int(np.sum(v >= 0.15 * v.sum())) if len(v) else 0)
    return dict(L=L, corr=corr, s=s, pieces=pieces, multi=multi)


def _cut(grid, mask, normal_hint, at_point, role="interface"):
    """Boundary params of a section interface across the air of `mask` near `at_point` (m): a plane normal to the
    local direction (snapped to an axis plane), points of the piece on the plane, clipped to the piece."""
    from .assistant import _axis_snap
    k, nrm = _axis_snap(np.asarray(normal_hint, float), 55.0)
    P = grid.xyz(np.argwhere(mask))
    if not len(P):
        return None
    on = P[np.abs((P - at_point) @ nrm) <= 0.75 * grid.g]
    if len(on) < 2:
        on = P[np.argsort(np.abs((P - at_point) @ nrm))[:16]]
    near = on - np.outer((on - at_point) @ nrm, nrm)
    pick = near[np.argsort(np.linalg.norm(near - near.mean(0), axis=1))[:4]]
    pts = [[float(x) for x in q] for q in pick]
    lo, hi = on.min(0) - 1.5 * grid.g, on.max(0) + 1.5 * grid.g
    clip = [float(x) for x in np.r_[lo, hi]]
    if k is not None:
        v = float(at_point[k])
        return dict(method="section", axis=int(k), value=v, point=pts[0], points=pts, role=role, clip=clip)
    return dict(method="section", origin=[float(x) for x in at_point], normal=[float(x) for x in nrm], offset=0.0,
                point=pts[0], points=pts, role=role, clip=clip)


def _marks(grid, seed_sets):
    """A mask of the given seed voxels (the ends of the space: air that is surely not in a pocket)."""
    out = np.zeros(grid.occ.shape, bool)
    for sd in seed_sets:
        if len(sd):
            out[tuple(np.asarray(sd).T)] = True
    return out & grid.occ


def _pocket_cut(grid, mask, inward, po, depth, main=None, avoid=None, line=None):
    """An interface that closes a pocket off: a plane normal to `inward` (snapped to an axis) from just outside its
    opening into it, the piece of air it crosses there clipped out. Of the planes that separate the pocket's deep end
    from the main air (`main`: the space's ends; the large model triangles run beside the tunnel behind a diagonal wall, so a
    plane near the opening also crosses tunnel air) and keep most of the pocket on its side, the one nearest the
    opening (6x6.5: the centre gap, not one arm of the channel behind it), never one through a driver (`avoid`)."""
    from scipy import ndimage
    from .assistant import _axis_snap
    k, nrm = _axis_snap(np.asarray(inward, float), 55.0)
    nrm = np.asarray(nrm, float)
    if nrm @ np.asarray(inward, float) < 0:              # into the pocket
        nrm = -nrm
    I = np.argwhere(grid.occ)
    P = grid.xyz(I)
    d_all = (P - po) @ nrm
    Im = np.argwhere(mask)
    dm = (grid.xyz(Im) - po) @ nrm
    deep = tuple(Im[int(np.argmax(dm))])                 # the pocket's far end
    vm = len(Im)
    ref = np.argwhere(main) if main is not None and main.any() else None
    step = grid.g if depth < 40 * grid.g else 2 * grid.g

    def closes(t, touch=False):
        """The piece of the plane at t on the pocket's axis, if cutting it closes the pocket off: (area, piece, at).
        touch: the piece may lie next to a driver's air (not in it)."""
        on = np.abs(d_all - t) <= 0.5 * grid.g
        J = I[on]
        if not len(J):
            return None
        slab = np.zeros(grid.occ.shape, bool)
        slab[tuple(J.T)] = True
        lab, n = ndimage.label(slab, S26)
        at = po + nrm * t
        Pj = grid.xyz(J)
        lat = Pj - at - np.outer((Pj - at) @ nrm, nrm)    # the piece on the pocket's axis
        q = lab[tuple(J[int(np.argmin(np.linalg.norm(lat, axis=1)))])]
        piece = lab == q
        if avoid is not None and ((piece if touch else ndimage.binary_dilation(piece, S26)) & avoid).any():
            return None
        rest, nr = ndimage.label(grid.occ & ~piece, S26)
        side = rest[deep]
        if side == 0:
            return None
        far = rest == side
        if ref is not None and far[tuple(ref.T)].any():  # still joined to the main air: not closed off
            return None
        kept = (far & mask).sum()
        if kept < 0.6 * vm or far.sum() > 1.6 * vm:      # most of the pocket, and not much more
            return None
        Ip = np.argwhere(piece) + np.round(nrm).astype(int)   # behind the piece, into the pocket: the pocket's side
        Ip = Ip[np.all((Ip >= 0) & (Ip < np.array(grid.occ.shape)), axis=1)]   # (a plane across the tunnel and a
        Ip = Ip[grid.occ[tuple(Ip.T)]]                   # triangle's mouth at once separates the triangle too)
        if len(Ip) and far[tuple(Ip.T)].mean() < 0.85:
            return None
        return int(piece.sum()), piece, at

    best, touch = None, False
    for touch in ((False, True) if avoid is not None else (False,)):   # a cell clear of the drivers' air first; else
        t = -3 * grid.g                                 # next to it (COMPOUND2 v2 1x24: the cut-out ends 17 mm before
        while t <= max(0.6 * depth, 3 * grid.g):        # the short channel joins the exit, under two cells)
            best = closes(t, touch)
            if best is not None:
                break
            t += step
        if best is None:                                # none inside: the opening's planes are bypassed (COMPOUND1 v3:
            t = -4 * grid.g                             # the short channel's four brace pockets open at both ends run beside
            while t >= -depth:                          # it; only the short channel's exit plane, past the pockets' ends,
                best = closes(t, touch)                 # closes it): out from the opening, one cell at a time
                if best is not None:
                    break
                t -= grid.g
        if best is not None:
            break
    if best is not None and line is not None:           # out along the same channel to where it opens, short of the
        a0, t0 = best[0], t                             # main path's centreline (COMPOUND2 v2: the short channel's still air ends
        while t0 - step >= -depth:                      # 100 mm before the panel end where it joins the exit)
            nb = closes(t0 - step, touch)
            if nb is None or nb[0] > 1.15 * a0 or (nb[1] & line).any():
                break
            best, t0 = nb, t0 - step
    if best is None:
        return None
    _, piece, at = best
    if touch:                                           # next to a driver's air: the plane half a cell towards it,
        Pa = grid.xyz(np.argwhere(ndimage.binary_dilation(piece, S26) & avoid))   # between the two (COMPOUND2 v2 1x24:
        if len(Pa):                                     # x 816 mm, between the cut-out's edge at 803 and the panel's
            s_ = float(np.sign(np.mean((Pa - at) @ nrm)))   # end at 820; the cell's centre at 821 is past it)
            at = at + s_ * 0.5 * grid.g * nrm
    Pp = grid.xyz(np.argwhere(piece))
    near = Pp - np.outer((Pp - at) @ nrm, nrm)
    pick = near[np.argsort(np.linalg.norm(near - near.mean(0), axis=1))[:4]]
    pts = [[float(x) for x in q_] for q_ in pick]
    lo, hi = Pp.min(0) - 1.5 * grid.g, Pp.max(0) + 1.5 * grid.g
    clip = [float(x) for x in np.r_[lo, hi]]
    if k is not None:
        return dict(method="section", axis=int(k), value=float(at[k]), point=pts[0], points=pts, role="interface",
                    clip=clip)
    return dict(method="section", origin=[float(x) for x in at], normal=[float(x) for x in nrm], offset=0.0,
                point=pts[0], points=pts, role="interface", clip=clip)


def _mirror_planes(grid, min_overlap=0.97):
    """Planes x[k] = c with the air mirrored onto itself (overlap share), searched around the centroid."""
    occ, lo, g = grid.occ, grid.lo, grid.g
    I = np.argwhere(occ)
    if len(I) < 50:
        return []
    cen = grid.xyz(I.mean(0))
    out = []
    tot = occ.sum()
    for k in range(3):
        n = occ.shape[k]
        if n < 6:
            continue
        best = (0.0, None)
        for c in cen[k] + np.arange(-6, 7) * g / 2:
            i = np.arange(n)
            x = lo[k] + (i + 0.5) * g
            j = np.round((2 * c - x - lo[k]) / g - 0.5).astype(int)
            ok = (j >= 0) & (j < n)
            share = float((np.take(occ, i[ok], axis=k) & np.take(occ, j[ok], axis=k)).sum() / tot)
            if share > best[0]:
                best = (share, float(c))
        if best[0] >= min_overlap:
            out.append((k, best[1], best[0]))
    return sorted(out, key=lambda t: -t[2])


def _nature(grid, groups, dA, dB, planes):
    """divided duct / mirror pair / parallel for the pieces of one slab stretch (see the module docstring)."""
    from scipy import ndimage
    lens = [float(np.min(np.where(gm, dA + dB, np.inf))) for gm in groups]
    if max(lens) > 1.1 * min(lens):
        return "parallel", lens
    gaps = []
    for i in range(len(groups)):
        d = ndimage.distance_transform_edt(~groups[i]) * grid.g
        gaps.append([float(d[groups[j]].min()) if j != i else 0.0 for j in range(len(groups))])
    near = [[i != j and gaps[i][j] <= max(0.03, 4 * grid.g) for j in range(len(groups))] for i in range(len(groups))]
    seen, todo = {0}, [0]
    while todo:
        i = todo.pop()
        for j in range(len(groups)):
            if near[i][j] and j not in seen:
                seen.add(j)
                todo.append(j)
    if len(seen) == len(groups):
        return "divided duct", lens
    cs = [grid.xyz(np.argwhere(gm).mean(0)) for gm in groups]
    for k, c, _ in planes:
        tol = 3 * grid.g + 0.05 * max(float(np.linalg.norm(a - b)) for i, a in enumerate(cs) for b in cs[i + 1:])
        def paired(i):
            q = cs[i].copy()
            q[k] = 2 * c - q[k]
            return abs(cs[i][k] - c) <= tol or any(np.linalg.norm(q - cs[j]) <= tol for j in range(len(cs)) if j != i)
        if all(paired(i) for i in range(len(cs))) and any(abs(x[k] - c) > tol for x in cs):
            return "mirror pair", lens
    return "parallel", lens


def _forks(name, grid, R, dA, dB, planes, nb=40):
    """The stretches of a route in several pieces: Fork objects (nature, lengths, cuts on parallel paths)."""
    from .paths import Fork
    multi = R["multi"]
    share = float(np.mean([m >= 2 for m in multi]))
    out = []
    from .assistant import BRANCH_SHARE
    if share < BRANCH_SHARE:
        return out, share
    i = 0
    while i < nb:
        if multi[i] < 2:
            i += 1
            continue
        j = i
        while j + 1 < nb and multi[j + 1] >= 2:
            j += 1
        if (j - i + 1) / nb >= BRANCH_SHARE / 2:
            mid = (i + j) // 2
            lab, sizes, sl, n = R["pieces"][mid]
            keep = [q + 1 for q in np.argsort(sizes)[::-1] if sizes[q] >= 0.15 * sizes.sum()]
            groups = []
            for q in keep:
                gm = np.zeros(grid.occ.shape, bool)
                gm[sl] = lab == q
                groups.append(gm)
            nature, lens = _nature(grid, groups, dA, dB, planes)
            at = grid.xyz(np.argwhere(R["corr"] & (np.minimum((R["s"] * nb).astype(int), nb - 1) == max(i - 1, 0))).mean(0))
            cuts = []
            if nature != "divided duct":
                ip = min(i + 1, nb - 1)               # a cut on each path just past the split
                pl = R["pieces"][ip]
                for gm in groups:
                    if pl is None:
                        break
                    lab2, _, sl2, _ = pl
                    sub = np.zeros(grid.occ.shape, bool)
                    sub[sl2] = lab2 > 0
                    from scipy import ndimage
                    here = sub & (ndimage.binary_dilation(gm, S26, iterations=max(2, int((j - i) / 4))) | gm)
                    if not here.any():
                        continue
                    pc = grid.xyz(np.argwhere(here).mean(0))
                    gdir = grid.xyz(np.argwhere(gm).mean(0)) - at
                    c = _cut(grid, here, gdir if np.linalg.norm(gdir) > 1e-6 else np.array([0, 0, 1.0]), pc)
                    if c is not None:
                        cuts.append(c)
            out.append(Fork(name, [float(x) for x in at], "split", len(groups), share, cuts, nature, lens))
        i = j + 1
    return out, share


def _where(c) -> str:
    from .paths import _cut_where
    return _cut_where(c)


def _voxel_misfit(grid, c, S_line, ext_axis) -> str:
    """paths._cut_misfit on the voxels (rule R2): normal to the space's extrusion axis, or paths.CUT_SIZE x the
    line's mean section or more (area: the voxels within half a cell of the plane, inside the cut's clip box)."""
    from .paths import CUT_SIZE
    if ext_axis is not None and c.get("axis") == ext_axis:
        return f"normal to the extrusion axis {'xyz'[ext_axis]}"
    if c.get("axis") is not None:
        o, n = np.eye(3)[c["axis"]] * c["value"], np.eye(3)[c["axis"]]
    else:
        n = np.asarray(c["normal"], float) / np.linalg.norm(c["normal"])
        o = np.asarray(c["origin"], float) + n * c.get("offset", 0.0)
    P = grid.xyz(np.argwhere(grid.occ))
    on = np.abs((P - o) @ n) <= 0.5 * grid.g
    if c.get("clip") is not None:
        cb = np.asarray(c["clip"], float)
        on &= np.all((P >= cb[:3]) & (P <= cb[3:]), axis=1)
    A = float(on.sum()) * grid.g ** 2
    if A > CUT_SIZE * S_line:
        return f"{A * 1e4:.0f} cm² against a {S_line * 1e4:.0f} cm² line section"
    return ""


def _branch_core(grid, m, seed_sets):
    """A branch without the still films along the walls that join it to still corners elsewhere in the space (COMPOUND2
    v2: the short channel's still air reached the long channel's corners in a layer one or two voxels thick): the part of m, opened by
    one voxel, that holds the drivers' sides, grown back to m."""
    from scipy import ndimage
    core = ndimage.binary_opening(m, S6)
    lab, n = ndimage.label(core, S26)
    if n < 2:
        return m
    at = ndimage.binary_dilation(_marks(grid, seed_sets), S26, iterations=2) & core
    ids = np.unique(lab[at])
    ids = ids[ids > 0]
    if not len(ids):
        return m
    keep = np.isin(lab, ids)
    keep = ndimage.binary_dilation(keep, S26) & m
    if keep.sum() < 0.5 * m.sum():                      # not a film: the branch itself is split, leave it
        return m
    return keep


def _pockets(name, grid, corr, dist_c, V, f_limit, line_area, seeds, drivers, side_taps, ends=(), route=None,
             line=None):
    """Air off the main route, by connected part: a "pocket" (a dead-end side volume), a "branch" carrying driver
    sides (6x6.5: the channel behind the baffles) or the way to another opening of the space (part of the network,
    left as it is). A pocket or a branch gets its volume, depth, the quarter-wave frequency of a closed stub that long
    and a cut across its opening: an interface there makes it a closed line of its own (a branch's drivers are then
    tapped along it). Ticked (proposed) when modelling it as a path changes the results measurably: its dip lies
    below f_limit, it is not small against the space and the line's section, and it is a stub (at least as deep
    as it is wide)."""
    from scipy import ndimage
    lab, n = ndimage.label(grid.occ & ~corr, S26)
    out = []
    if not n:
        return out
    vols = np.bincount(lab.ravel()) * grid.g ** 3
    near_corr = ndimage.binary_dilation(corr, S26)
    owner, zone = {}, set()                             # which seeds lie in which part
    for key, sd in seeds.items():
        if not len(sd):
            continue
        lq = lab[tuple(np.asarray(sd).T)]
        ls, cnt = np.unique(lq, return_counts=True)
        for q, k in zip(ls, cnt):
            if q <= 0:
                continue
            owner.setdefault(int(q), []).append(key)
            if k < 0.8 * len(lq) and key.rsplit(" ", 1)[0] in drivers:
                zone.add(int(q))                         # a driver partly in it, partly in the flow: its tap zone
    drv_mask = _marks(grid, [sd for k, sd in seeds.items() if k.rsplit(" ", 1)[0] in drivers])
    cands = []                                          # (mask, seed keys in it, the air it opens to)
    for q in range(1, n + 1):
        vol = float(vols[q])
        if vol < max(0.005 * V, 5e-4):
            continue
        keys = owner.get(q, [])
        m = lab == q
        if any(k in side_taps for k in keys):            # the way to another opening: part of the network
            continue
        if q in zone or any(k in ends for k in keys):    # beside an end (its potential fixed there) or the air around
            near = [k for k in keys if k in ends or q in zone]       # a driver it feeds: that air is part of the
            sd = np.vstack([seeds[k] for k in near])     # line; what lies farther off in the part (the large model: a corner
            R = max(3 * grid.g, 0.5 * np.sqrt(len(sd) * grid.g ** 2 / 2 / np.pi))   # triangle beside the driver's
            dz = dijkstra(Grid(m, grid.lo, grid.g), sd[m[tuple(sd.T)]])[0]           # rear) is still a candidate
            keep = m & (dz >= R)
            sub, ns = ndimage.label(keep, S26)
            for j in range(1, ns + 1):
                mj = sub == j
                if mj.sum() * grid.g ** 3 >= max(0.005 * V, 5e-4):
                    # driver sides that lie in it stay with it (COMPOUND2 v2: the short channel touches the mouth's corner of the
                    # exit, and the driver's rear sits inside it: a branch, not a pocket beside the driver)
                    kin = [k for k in keys if k not in near and np.mean(mj[tuple(np.asarray(seeds[k]).T)]) >= 0.8]
                    cands.append((mj, kin, corr | (m & ~keep)))
            continue
        cands.append((m, keys, corr))
    for m, keys, base in cands:
        drv = [k for k in keys if k.rsplit(" ", 1)[0] in drivers]
        if drv:
            m = _branch_core(grid, m, [seeds[k] for k in drv])
        vol = float(m.sum() * grid.g ** 3)
        opening = m & (near_corr if base is corr else ndimage.binary_dilation(base, S26))
        if not opening.any():
            continue
        dq = dist_c[m]
        dq = dq[np.isfinite(dq)]
        if not len(dq):
            continue
        Io = np.argwhere(opening)
        po = grid.xyz(Io.mean(0))
        do = float(np.median(dist_c[tuple(Io.T)]))
        depth = float(max(dq.max() - do, grid.g)) if np.isfinite(do) else float(np.ptp(dq))
        Pm = grid.xyz(np.argwhere(m).mean(0))
        area = vol / max(depth, grid.g)
        f_q = AIR.c / (4 * (depth + 0.6 * np.sqrt(area / np.pi)))      # a closed stub with its end correction
        f5 = 0.38 * AIR.c / (2 * np.pi * max(depth, 1e-3))             # lumped volume within 5 % below this
        measurable = (f_q < f_limit and vol >= max(1e-3, 0.02 * V)       # a branch with a driver's side is always a
                      and (bool(drv) or (area >= 0.1 * line_area      # path; a pocket when it is a stub, not a bulge of
                                         and depth >= np.sqrt(area))))  # the wall (that stays lumped)
        inward = Pm - po
        cut = (_pocket_cut(grid, m, inward if np.linalg.norm(inward) > 1e-6 else np.array([0, 0, 1.0]), po, depth,
                           route, drv_mask, line) if vol >= 1e-3 or measurable else None)
        if drv:
            text = (f"branch {vol * 1e3:.1f} L, {depth * 1e3:.0f} mm, with {_sides_text(drv)}. Cut off, it is a closed "
                    f"line with the drivers along it, tapped where it joins. Quarter-wave dip near {f_q:.0f} Hz.")
        else:
            text = (f"pocket {vol * 1e3:.1f} L, {depth * 1e3:.0f} mm deep. Lumped, it is within 5 % below {f5:.0f} Hz. "
                    f"Cut off, it is a closed line with a quarter-wave dip near {f_q:.0f} Hz.")
        out.append(dict(kind="branch" if drv else "pocket", drivers=drv, volume=vol, depth=depth,
                        point=[float(x) for x in po], centre=[float(x) for x in Pm], f_quarter=float(f_q),
                        f_lumped=float(f5), measurable=bool(measurable), cut=cut, text=text,
                        **({"detail": _sides_detail(drv)} if _sides_detail(drv) else {})))
    return out


def _sides_text(keys) -> str:
    """Driver sides in a branch text: 'Driver 1 front' / 'Driver 1 front and Driver 2 front'; 3 or more drivers
    counted (the user, 13.11): "3 drivers' front sides" (the names: _sides_detail)."""
    from .definition import drivers_counted
    if not drivers_counted(keys):
        return " and ".join(keys)
    n = len({k.rsplit(" ", 1)[0] for k in keys})
    parts = sorted({k.rsplit(" ", 1)[1] for k in keys}, key=lambda x: (x != "front", x))
    return f"{n} drivers' {' and '.join(parts)} sides"


def _sides_detail(keys) -> str:
    """The sides _sides_text counts, by name ('Drivers 1-3 front'; the tooltip), '' when it names them."""
    from .definition import drivers_counted
    if not drivers_counted(keys):
        return ""
    from .paths import sides_label
    return sides_label(keys)


def _space(step_path, definition, b, r, kind, reason, f_limit, say):
    """The Space (paths.Space) of one line from its voxels."""
    tm = {}
    t_ = [time.time()]

    def mark(k):
        tm[k] = round(time.time() - t_[0], 2)
        t_[0] = time.time()
    from .paths import Space, _plan, _side, _nature_text
    from .tier1 import GROUP
    name = r["name"]
    sp = Space(name, kind, reason, r["volume"], list(np.mean(np.reshape(r["bbox"], (2, 3)), axis=0)),
               ends={cp: list(b.surfaces[cp]["centre"]) for cp in terminal_caps(b, r) if cp in b.surfaces})
    msh = r.get("mesh")
    if msh is None or not len(msh["triangles"]):
        sp.reason += ". The space has no boundary mesh"
        return sp
    V = r["volume"]
    g = float(np.clip(V ** (1 / 3) / 70, 0.005, 0.012))
    g = max(g, (V / MAX_VOXELS) ** (1 / 3))
    grid = voxelise(np.asarray(msh["points"], float), np.asarray(msh["triangles"]), g)
    occ_v = grid.occ.sum() * g ** 3
    if occ_v <= 0:
        sp.reason += "; no voxels"
        return sp
    sp.centroid = [float(x) for x in grid.xyz(np.argwhere(grid.occ).mean(0))]
    drivers = set(b.drivers)
    seeds = {}
    walls_def = []                                      # diaphragms inside the space: made walls on every grid
    for dn, bd in b.drivers.items():
        s_ = b.surfaces.get(dn)
        if s_ is None or "mesh" not in s_:
            continue
        P, T = np.asarray(s_["mesh"]["points"], float), np.asarray(s_["mesh"]["triangles"])
        if bd["front"] == bd["rear"] == name:
            sg = float(definition.get(dn).params.get("front_sign", 1) or 1)
            fr, re_ = wall(grid, P, T, front=np.asarray(s_["normal"], float) * sg)
            seeds[f"{dn} front"], seeds[f"{dn} rear"] = fr, re_
            walls_def.append((P, T, np.asarray(s_["normal"], float) * sg))
    for cp in terminal_caps(b, r):                       # (a driver's rear sealed in the driver: a wall)
        s_ = b.surfaces.get(cp)
        if s_ is None or "mesh" not in s_:
            continue
        sd = seeds_on(grid, np.asarray(s_["mesh"]["points"], float), np.asarray(s_["mesh"]["triangles"]))
        if not len(sd):
            continue
        key = cp if cp not in drivers else f"{cp} {_side(b, cp, name)}"
        seeds[key] = sd
    a_n, c_n, taps, both, side_taps = _plan(b, definition, r, stubs=sp.stubs)

    def key(x):
        """The seed key of a line end: a driver end is its side in this space; the drivers of a driver-fed line
        (one end, tier1.GROUP) are one seed set, as Tier 1 meshes them."""
        if x is None or x in seeds:
            return x
        ks = [k for k in (f"{p} {_side(b, p, name)}" for p in x.split(GROUP) if p in drivers) if k in seeds]
        if len(ks) == 1:
            return ks[0]
        if ks:
            seeds[x] = np.unique(np.vstack([seeds[k] for k in ks]), axis=0)
        return x
    a, c = key(a_n), key(c_n)
    if c is None or c not in seeds or (a is not None and a not in seeds):
        sp.reason += ". No two ends to measure between"
        return sp
    sp.a, sp.b = a_n, c_n
    say(f"Check paths, Voxel: {name}, {grid.occ.sum():,} voxels of {g * 1e3:.0f} mm")
    mark("voxels")
    dbf, W = widths(grid)
    mark("widths")
    dist = {k: dijkstra(grid, seeds[k])[0] for k in {c, a} if k is not None}
    mark("distances")
    if a is None:                                       # closed line: from the air farthest from the exit
        dm = np.where(grid.occ & np.isfinite(dist[c]), dist[c], -1)
        far = np.array(np.unravel_index(int(np.argmax(dm)), grid.occ.shape))
        dist["far"] = dijkstra(grid, far[None])[0]
        seeds["far"] = far[None]
        A = "far"
    else:
        A = a
    planes = [p for p in _mirror_planes(grid) if p[0] != _extruded(grid.occ)]
    if planes:
        sp.mirror_plane = planes[0]
    main = _route(grid, dist[A], dist[c], W)
    if main is None:
        sp.reason += ". Its ends are not connected in the voxel grid"
        return sp
    sides = [k for k in seeds if k not in (A, c, "far") and (k.rsplit(" ", 1)[0] in drivers or k in side_taps)]
    mark("routes")
    fk, share = _forks(name, grid, main, dist[A], dist[c], planes)
    ext = _extruded(grid.occ)
    sp.dropped = []
    S_line = sp.volume / max(float(main["L"]), 1e-3)     # the line's mean section (its area profile comes later)
    for f in fk:                                         # R2 as in the Mesh method: no cut along the extrusion axis
        if not f.error:                                  # nor one much larger than the line's section
            continue
        keep = []
        for c_ in f.cuts:
            why = _voxel_misfit(grid, c_, S_line, ext)
            if why:
                sp.dropped.append(f"fork cut in {name} {_where(c_)} left out. Reason: {why}.")
            else:
                keep.append(c_)
        f.cuts = keep
    sp.forks = fk
    mark("forks")
    # the potential: Tier 1's length and taps
    say(f"Check paths, Voxel: {name}, flow solve")
    pot = _line_potential(grid, msh, walls_def, None if a is None else seeds[a], seeds[c])
    phi, gp, I3, x0, occ_p, to_p, lay, ax, g_p = (pot[k] for k in ("phi", "gp", "I3", "x0", "occ", "to", "lay", "ax", "g"))
    mark("potential")
    Q = float((gp ** 2).sum())
    sp.length = float(gp.sum() / max(Q, 1e-30)) + x0
    if a is None:                                       # a closed line: the length against the route from the
        route = float(dist[c][tuple(seeds["far"][0])])  # farthest air to the exit. Far off (TH2: the dead end
        if np.isfinite(route) and not 0.3 * route < sp.length < 2.0 * route:   # beyond the diaphragm's wall
            pot = _line_potential(grid, msh, walls_def, seeds["far"], seeds[c])   # in the voxels: 6e7 m), the
            phi, gp, I3, x0, occ_p, to_p, lay, ax, g_p = (pot[k] for k in   # potential from that farthest air
                                                          ("phi", "gp", "I3", "x0", "occ", "to", "lay", "ax", "g"))
            Q = float((gp ** 2).sum())
            sp.length = float(gp.sum() / max(Q, 1e-30)) + x0
    if not np.isfinite(sp.length) or sp.length > 100.0:
        sp.length = 0.0
        sp.reason += ". The voxel grid gives no flow between its ends. Try the Mesh method"
        return sp
    order = np.argsort(phi)
    cum = np.cumsum(gp[order]) / max(Q, 1e-30)
    full = np.full(occ_p.shape, np.nan)
    full[tuple(I3.T)] = phi
    for key in sides:
        J = to_p(seeds[key])
        if not len(J) and lay is not None:              # a side off the layer (COMPOUND2 v2's short channel is extruded along Y
            J = np.array(seeds[key])                    # too; the driver's rear is in its cut-out above the layer):
            J[:, ax] = 0                                # projected onto it
            Jin = J[occ_p[tuple(J.T)]]
            if not len(Jin) and occ_p.any():            # its cut-out is solid in the layer (no motor proxy: the
                from scipy.spatial import cKDTree       # COMPOUND2 1x24's rear tap was lost): the nearest layer air,
                air = np.argwhere(occ_p)                # within 0.1 m
                dd, ii = cKDTree(air).query(J)
                Jin = air[ii[dd * g_p <= 0.1]]
            J = Jin
        if not len(J) and lay is None and occ_p.any():   # 3D: the side's voxels are solid on the potential's
            pg = pot.get("gp_grid") or grid              # (coarser) grid (no motor proxy: COMPOUND2 1x24's rear in
            Jall, ok = pg.index(grid.xyz(seeds[key]))    # its cut-out): the nearest air of it, within 0.1 m
            if ok.any():
                from scipy.spatial import cKDTree
                air = np.argwhere(occ_p)
                dd, ii = cKDTree(air).query(Jall[ok])
                J = air[ii[dd * g_p <= 0.1]]
        if not len(J):
            continue
        ph = float(np.nanmedian(full[tuple(J.T)])) if np.isfinite(full[tuple(J.T)]).any() else np.nan
        if not np.isfinite(ph):                         # no potential where the side sits (the air of a cut-out
            from scipy.spatial import cKDTree           # off the line's flow, no motor proxy: COMPOUND2 1x24's rear):
            fin = np.argwhere(np.isfinite(full))        # the nearest air of the line, within 0.1 m
            if len(fin):
                dd, ii = cKDTree(fin).query(J)
                near = fin[ii[dd * g_p <= 0.1]]
                if len(near):
                    ph = float(np.median(full[tuple(near.T)]))
        if not np.isfinite(ph):
            continue
        x = float(np.interp(ph, phi[order], cum)) + x0
        pt = grid.xyz(seeds[key].mean(0))
        sp.taps[key] = ([float(v) for v in pt], x)
    nbin = 40                                           # S(x) range: flux per slab of phi over its thickness
    kb = np.minimum((phi * nbin).astype(int), nbin - 1)
    if lay is not None:                                 # one layer: a cell is g x g times the depth of the extrusion
        H = float(np.sum(np.any(grid.occ, axis=tuple(i for i in range(3) if i != ax)))) * g
        cell = g * g * H
    else:
        cell = g_p ** 3
    S = np.bincount(kb, weights=gp, minlength=nbin) * cell * nbin
    S = S[S > 0]
    if len(S):                                          # by length: a slab of equal phi is S / Q long (B-051 follow-up)
        from .paths import section_range
        sp.area_range = section_range(S, S, sp.volume / max(sp.length, 1e-9))
    # centrelines: the main route and each driver side's route, through the middle of the channels
    pen = np.where(grid.occ, 1.0 / np.maximum(dbf / np.maximum(W, g), 0.15) ** 2, 1.0)
    dmc, pred = dijkstra(grid, seeds[c], pen)
    polys = []
    for key in [A] + sides:
        src = seeds[key]
        j = int(np.argmin(dmc[tuple(src.T)]))
        if not np.isfinite(dmc[tuple(src[j])]):
            continue
        P = grid.xyz(trace(pred, grid.occ.shape, src[j]))
        if len(P) > 8:
            P = _smooth(P, 3)
        polys.append(P)
    if polys:
        main_pl = polys[0]
        if c_n in sp.ends:
            main_pl = np.vstack([main_pl, sp.ends[c_n]])
        if a_n is not None and a_n in sp.ends:
            main_pl = np.vstack([sp.ends[a_n], main_pl])
        elif a is None:
            sp.closed_end = [float(x) for x in main_pl[0]]
        polys[0] = main_pl
    sp.polylines, sp.branch, sp.main = polys, [False] + [True] * (len(polys) - 1), 0
    sp.view_lines = polys
    mark("centrelines")
    # pockets: air on no route where the flow stands still
    mean_S = sp.volume / max(sp.length, 1e-3)
    flow = _flowing(grid, pot, closed=a is None)
    line = None
    if polys:                                           # the main path's centreline: a pocket cut stays off it
        from scipy import ndimage
        J, ok = grid.index(polys[0])
        line = np.zeros(grid.occ.shape, bool)
        line[tuple(J[ok].T)] = True
        line = ndimage.binary_dilation(line, S26) & grid.occ
    sp.pockets = _pockets(name, grid, main["corr"] | flow, dist[c], V, f_limit, mean_S, seeds, drivers, side_taps,
                          ends=(A, c), route=_marks(grid, [seeds[A], seeds[c]]), line=line)
    _propose_pockets(sp)
    for f in fk:
        for c_ in f.cuts:
            sp.proposals.append(dict(kind="fork" if f.error else "mirror", cut=c_, ticked=f.error,
                                     text=("separates parallel paths of different length" if f.error else
                                           "splits a mirror pair. Not needed when the drive is symmetric too")))
    sp.nature = _nature_text(fk, share)
    if fk:
        sp.reason += f". {sp.nature[:1].upper()}{sp.nature[1:]}"
    if sp.pockets:
        sp.reason += f". {len(sp.pockets)} {'pocket' if len(sp.pockets) == 1 else 'pockets'}"
    mark("pockets")
    sp.timing = tm
    return sp


DAMPED_NOTE = (" Unticked, as such pockets are usually fibre-filled. Tick it if it is empty, or tick it and give the new "
               "line stuffing.")                     # the compound horn's angle-brace pockets: empty as a closed line, a notch


def _propose_pockets(sp):
    """Proposals for the pockets and branches with a cut. A branch with drivers in it is ticked when it changes the
    results measurably; a dead-end pocket without drivers is offered unticked (see DAMPED_NOTE)."""
    for pk in sp.pockets:
        if pk["cut"] is not None:
            tick = pk["measurable"] and pk["kind"] == "branch"
            note = ("" if tick else " No measurable effect, so left lumped." if not pk["measurable"] else DAMPED_NOTE)
            sp.proposals.append(dict(kind=pk["kind"], cut=dict(pk["cut"], pocket=True), ticked=tick,
                                     text=pk["text"] + note, drivers=list(pk.get("drivers") or [])))


def _chamber(definition, b, r, sp, f_limit, say):
    """A chamber's pockets (a chamber is lumped, but a deep pocket off it has its own quarter-wave dip: the large model's
    tunnel and its four corner triangles): the route from a driver side (or a second opening) to its largest
    opening, and the air off it."""
    from .paths import _side
    msh = r.get("mesh")
    if msh is None or not len(msh["triangles"]):
        return sp
    V = r["volume"]
    g = max(float(np.clip(V ** (1 / 3) / 70, 0.005, 0.012)), (V / MAX_VOXELS) ** (1 / 3))
    drivers = set(b.drivers)
    opens = [cp for cp in r["caps"] if cp not in drivers and cp in b.surfaces and "mesh" in b.surfaces[cp]]
    sides = [dn for dn, bd in b.drivers.items() if r["name"] in (bd["front"], bd["rear"]) and dn in b.surfaces
             and "mesh" in b.surfaces[dn] and not bd["front"] == bd["rear"]]
    if not opens or len(opens) + len(sides) < 2:
        return sp
    grid = voxelise(np.asarray(msh["points"], float), np.asarray(msh["triangles"]), g)
    seeds = {}
    for cp in opens + sides:
        s_ = b.surfaces[cp]
        sd = seeds_on(grid, np.asarray(s_["mesh"]["points"], float), np.asarray(s_["mesh"]["triangles"]))
        if len(sd):
            seeds[cp if cp not in drivers else f"{cp} {_side(b, cp, r['name'])}"] = sd
    c = max((cp for cp in opens if cp in seeds), key=lambda cp: b.surfaces[cp]["area"], default=None)
    others = [k for k in seeds if k != c]
    if c is None or not others:
        return sp
    dc = dijkstra(grid, seeds[c])[0]
    say(f"Check paths, Voxel: {r['name']}, pockets")
    pot = _line_potential(grid, msh, [], np.vstack([seeds[k] for k in others]), seeds[c])
    corr = _flowing(grid, pot)                           # the air the flow through the chamber passes
    S_mean = max(V ** (2 / 3), 1e-6)
    sp.pockets = _pockets(r["name"], grid, corr, dc, V, f_limit, S_mean / 4, seeds, drivers, [], ends=tuple(seeds),
                          route=_marks(grid, list(seeds.values())))
    _propose_pockets(sp)
    if sp.pockets:
        sp.reason += f"; {len(sp.pockets)} pocket(s)"
    return sp


def _smooth(P, k=3):
    if len(P) < 2 * k + 1:
        return P
    Q = P.copy()
    for i in range(k, len(P) - k):
        Q[i] = P[i - k:i + k + 1].mean(0)
    return Q


# ---- the whole definition ----------------------------------------------------------------------------------------
def _buildable(step_path, spaces, shifts_mm=(0, 3, -3, 6, -6, 9, -9, 12, -12), closes=None):
    """The proposed interfaces as the CAD builds them: a cut the voxels place in a gap finer than their grid (the large model's
    slivers beside the brace) can miss the model's air; it is moved along its axis to the nearest plane that
    builds (a few mm), else left out with a note in the space's reason. closes(cut, proposal): the plane must also
    close its space off (B-307: a branch cut 1 mm past the end of a panel)."""
    from .definition import _make_surface
    from .geometry import StepModel
    todo = [(s, p) for s in spaces.values() for p in s.proposals if p["cut"].get("method") == "section"]
    if not todo:
        return
    found = []                                           # each proposal's planes that build, nearest first
    with StepModel(step_path) as m:
        m.make_air(m.default_margin())
        for i, (s, p) in enumerate(todo):
            c, ok = p["cut"], []
            for dmm in (shifts_mm if c.get("axis") is not None else (0,)):
                c2 = dict(c, value=c["value"] + dmm * 1e-3) if dmm else c
                if dmm and "point" in c2:                # (its points on the moved plane: section_cap's pick)
                    k = c2["axis"]
                    c2["point"] = [v + dmm * 1e-3 if j == k else v for j, v in enumerate(c2["point"])]
                    if c2.get("points"):
                        c2["points"] = [[v + dmm * 1e-3 if j == k else v for j, v in enumerate(q)] for q in c2["points"]]
                try:
                    _make_surface(m, f"_check_{i}_{dmm}", c2)
                except Exception:                        # noqa: BLE001 - the plane misses the air there
                    continue
                ok.append(c2)
                if closes is None:
                    break
            found.append(ok)
    for (s, p), ok in zip(todo, found):                  # (closes builds the model: Gmsh holds one, so after)
        c = p["cut"]
        use = next((c2 for c2 in ok if closes is None or closes(c2, p)), None)
        if use is None:
            s.proposals.remove(p)
            why = (f"it does not close the space off within {max(map(abs, shifts_mm))} mm" if ok else
                   "its plane misses the model's air")
            s.reason += f". The interface at ({', '.join(f'{x * 1e3:.0f}' for x in c['point'])}) mm is left out, as {why}"
            if hasattr(s, "left_out"):                   # (paths.driver_branch_cuts: a Log line each)
                s.left_out.append((c, why))
        elif use is not c:
            p["cut"] = use


def check_paths_voxel(step_path, definition, progress=None, braces: str = "ignore", f_limit: float = 500.0):
    """paths.check_paths with the voxel method (see the module docstring)."""
    from .assistant import Check
    from .definition import braces_filled, build
    from .paths import Paths, Space, _mirrors, _routes, braces_text, folded_port, no_space_reason, planned_kinds
    from .paths import REMEDY_CHAMBER, ROUTES_STOPPED, T2_REASON, _and, cuts_text, tier2_fork_check, tier2_reason
    from .tier1 import kind_reason
    say = progress or (lambda t: None)
    t0 = time.time()
    n_def = len(definition.of_kind("brace"))
    say("Check paths, Voxel: building the air spaces")
    kept = []
    if braces == "ignore":                               # filled for the quick solve; never opening a space
        d, b, kept = braces_filled(definition, step_path, lambda d_: build(step_path, d_, display=True),
                                   progress=lambda i, n: say("Check paths: "
                                                             + (f"brace plate {i} of {n}" if i else "braces as defined")))
    else:
        d, b = definition, build(step_path, definition, display=True)
    t_build = time.time() - t0
    if b.errors:
        raise ValueError("The definition has errors.\n" + "\n".join(f"{k}: {v}" for k, v in b.errors.items()))
    d, kinds, t2, refused = planned_kinds(b, b, d)       # Tier 2 spaces as their Tier 1 kind (B-037)
    roles = d.surface_roles()
    spaces = {}
    for r in b.regions:
        if r["exterior"] or r["volume"] < 1e-5:
            continue
        name, kind = r["name"], kinds.get(r["name"], "chamber")
        reason = (tier2_reason if name in t2 else kind_reason)(b, d, r, kind, lambda: b)
        if name in refused:
            reason += f". Not run as Tier 2: {refused[name]}"
        if kind != "line":
            sp = Space(name, kind, reason, r["volume"], list(np.mean(np.reshape(r["bbox"], (2, 3)), axis=0)),
                       ends={cp: list(b.surfaces[cp]["centre"]) for cp in terminal_caps(b, r) if cp in b.surfaces})
            try:
                spaces[name] = _chamber(d, b, r, sp, f_limit, say)
            except Exception:                            # noqa: BLE001 - a chamber's pockets are advisory
                spaces[name] = sp
            continue
        is_port = all(roles.get(cp) == "port end" for cp in r["caps"]) and len(r["caps"]) == 2
        if is_port and not folded_port(b, r):            # a straight port: the line between its ends
            pa, pb = (np.asarray(b.surfaces[cp]["centre"], float) for cp in r["caps"])
            sp = Space(name, "port", (T2_REASON if name in t2 else "") + "port between its two ends",
                       r["volume"], list((pa + pb) / 2),
                       ends={cp: list(b.surfaces[cp]["centre"]) for cp in r["caps"]})
            sp.polylines, sp.branch, sp.a, sp.b = [np.vstack([pa, pb])], [False], r["caps"][0], r["caps"][1]
            sp.length = float(np.linalg.norm(pb - pa))
            spaces[name] = sp
            continue
        try:
            spaces[name] = _space(step_path, d, b, r, kind, reason, f_limit, say)
            if is_port:                                  # a bent port: its centreline solved as a line's
                spaces[name].kind, spaces[name].reason = "port", (T2_REASON if name in t2 else "") + (
                    "port between its two ends, bent")
        except Exception as ex:                          # noqa: BLE001 - one space failing does not stop the check
            sp = Space(name, kind, reason + f". Not solved: {ex}", r["volume"],
                       list(np.mean(np.reshape(r["bbox"], (2, 3)), axis=0)))
            spaces[name] = sp
    for r in b.regions:                                  # the bounding surfaces: a run's spaces match by these
        if r["name"] in spaces:
            spaces[r["name"]].caps = list(r["caps"])
    for n in t2:                                         # a Tier 2 space: no cut offered (it splits the space and
        if n in spaces:                                  # its Tier 2 entry is lost)
            spaces[n].tier2, spaces[n].proposals = True, []
            for f in spaces[n].forks:
                f.cuts = []
    say("Check paths, Voxel: testing the proposed interfaces in the model")
    _buildable(step_path, spaces)
    paths = Paths(spaces, method="voxel")
    paths.braces, paths.kept = braces_text(braces, n_def, d, kept), kept
    if not spaces:
        paths.reason = no_space_reason(b, d)
    _mirrors(paths)
    _routes(paths, b, d)
    paths.dropped = [x for s in paths.spaces.values() for x in getattr(s, "dropped", [])] + \
        [x for x in (paths.dropped or []) if x.startswith(ROUTES_STOPPED)]
    for s in paths.spaces.values():
        err = [f for f in s.forks if f.error]
        if err and s.tier2:
            paths.checks.append(tier2_fork_check(s, err))
        elif err:
            f = err[0]
            lens = f", {_and(f'{x:.2f}' for x in f.lengths)} m," if f.lengths else ""
            paths.checks.append(Check("error", s.name, f"flow splits into {f.paths} parallel paths of different length"
                                      f"{lens} over {f.share:.0%} of the line. One "
                                      f"area profile cannot hold them. Check paths offers "
                                      f"{cuts_text(sum(len(x.cuts) for x in err))}.{REMEDY_CHAMBER}", s.name))
        elif s.forks:
            paths.checks.append(Check("info", s.name, f"{s.nature}. No cut needed.", s.name))
        meas = [p for p in s.pockets if p["measurable"]]
        what = ("pocket or branch changes" if len(meas) == 1 else "pockets or branches change")
        dips = _and([f"{p['f_quarter']:.0f}" for p in meas]) if meas else ""
        if meas and s.tier2:
            paths.checks.append(Check("info", s.name, f"{len(meas)} {what} the results, with quarter-wave dips near "
                                      f"{dips} Hz. Tier 2 solves them in its range.", s.name))
        elif meas:
            paths.checks.append(Check("info", s.name, f"{len(meas)} {what} the results, with quarter-wave dips near "
                                      f"{dips} Hz. Check paths offers an interface across each opening, which makes it a "
                                      "closed line. Pockets without drivers are unticked, as they are usually "
                                      "fibre-filled.",
                                      s.name))
    paths.seconds = time.time() - t0
    paths.timing = dict(build=round(t_build, 2), **{s.name: getattr(s, "timing", {}) for s in paths.spaces.values() if getattr(s, "timing", None)})
    return paths
