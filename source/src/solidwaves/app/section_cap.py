"""The section view's cap: the cut faces of the model filled (B-223, VM 27.11 images 01 and 02).

VTK's contour triangulator filled the cut loops of a whole section at once and, on some planes, left a panel's face
empty or drew long triangles across the air beside it. Each outer loop is now filled with only its own holes, and each
fill is checked against its area (the shoelace sum of its loops): a fill that misses it by more than AREA_TOL is made
again by ear clipping, holes joined to their outer loop by a bridge."""
from __future__ import annotations

import numpy as np
from vtkmodules.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray, vtk_to_numpy
from vtkmodules.vtkCommonCore import vtkPoints
from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkPolyData

AREA_TOL = 1e-3                          # a fill whose area is off by more than this share is made again
MIN_AREA = 1e-6                          # mm²: loops smaller than this are dropped (slivers of round-off)


def _loops(cut_pd) -> list[np.ndarray]:
    """The closed loops of the cut as point index arrays (the last point not repeated)."""
    if cut_pd.GetNumberOfLines() == 0:
        return []
    conn = vtk_to_numpy(cut_pd.GetLines().GetConnectivityArray())
    off = vtk_to_numpy(cut_pd.GetLines().GetOffsetsArray())
    out = []
    for i in range(len(off) - 1):
        ids = conn[off[i]:off[i + 1]]
        if len(ids) > 3 and ids[0] == ids[-1]:
            ids = ids[:-1]
        if len(ids) >= 3:
            out.append(np.asarray(ids, np.int64))
    return out


def _area2(p) -> float:
    """Signed area of a 2D polygon (counter-clockwise positive)."""
    x, y = p[:, 0], p[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y))


def _inside(poly, q) -> bool:
    """Even-odd test of the point q in the 2D polygon poly."""
    a, b = poly, np.roll(poly, -1, axis=0)
    cond = (a[:, 1] > q[1]) != (b[:, 1] > q[1])
    if not cond.any():
        return False
    a, b = a[cond], b[cond]
    xi = a[:, 0] + (q[1] - a[:, 1]) * (b[:, 0] - a[:, 0]) / (b[:, 1] - a[:, 1])
    return bool(np.count_nonzero(q[0] < xi) % 2)


def _probe(poly) -> np.ndarray:
    """A point just inside a counter-clockwise loop: the middle of its longest edge, moved inward a little."""
    a, b = poly, np.roll(poly, -1, axis=0)
    k = int(np.argmax(np.linalg.norm(b - a, axis=1)))
    d = b[k] - a[k]
    L = float(np.linalg.norm(d)) or 1.0
    n = np.array([-d[1], d[0]]) / L                       # left of the edge: the inside of a counter-clockwise loop
    return 0.5 * (a[k] + b[k]) + n * min(1e-3 * L, 1e-3)


def _bridge(outer: list, hole: list, P) -> list:
    """The hole joined to the outer ring by a bridge from its right-most vertex to a vertex of the ring it sees
    (as in earcut): one ring that runs out along the bridge, round the hole and back."""
    hm = max(range(len(hole)), key=lambda i: (P[hole[i]][0], -P[hole[i]][1]))
    m = P[hole[hm]]
    best, bx = None, np.inf
    n = len(outer)
    for i in range(n):
        a, b = P[outer[i]], P[outer[(i + 1) % n]]
        if a[1] == b[1] or not (min(a[1], b[1]) <= m[1] <= max(a[1], b[1])):
            continue                                       # (an edge along the ray: its ends are on the next edges)
        x = a[0] + (m[1] - a[1]) * (b[0] - a[0]) / (b[1] - a[1])
        if m[0] <= x < bx:
            bx = x
            best = (i if a[1] == m[1] else (i + 1) % n if b[1] == m[1]   # a vertex on the ray: that one
                    else i if a[0] > b[0] else (i + 1) % n)
    if best is None:
        best = min(range(n), key=lambda i: float(np.linalg.norm(P[outer[i]] - m)))
    else:                                                  # a ring vertex inside the triangle m, hit, candidate that
        cand, hit = P[outer[best]], np.array([bx, m[1]])   # makes the smallest angle with the ray sees m better
        tri = np.array([m, hit, cand])
        for i in range(n):
            q = P[outer[i]]
            if i != best and q[0] >= m[0] and _in_tri(q, tri) and _ang(q - m) < _ang(cand - m):
                best, cand = i, q
    k = best
    return outer[:k + 1] + hole[hm:] + hole[:hm + 1] + [outer[k]] + outer[k + 1:]


def _same_box(a, b) -> bool:
    """Two loops with the same bounding box, to 1 µm."""
    return bool(np.all(np.abs(a.min(0) - b.min(0)) < 1e-3) and np.all(np.abs(a.max(0) - b.max(0)) < 1e-3))


def _ang(v) -> float:
    return abs(float(np.arctan2(v[1], v[0])))


def _in_tri(q, t) -> bool:
    (ax, ay), (bx, by), (cx, cy) = t
    d = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
    if abs(d) < 1e-18:
        return False
    l1 = ((by - cy) * (q[0] - cx) + (cx - bx) * (q[1] - cy)) / d
    l2 = ((cy - ay) * (q[0] - cx) + (ax - cx) * (q[1] - cy)) / d
    return l1 > 1e-12 and l2 > 1e-12 and l1 + l2 < 1 - 1e-12


def _in_tri_any(Q, t) -> bool:
    """Any of the points Q (k, 2) strictly inside the triangle t, as _in_tri for each."""
    (ax, ay), (bx, by), (cx, cy) = t
    d = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
    if abs(d) < 1e-18 or not len(Q):
        return False
    l1 = ((by - cy) * (Q[:, 0] - cx) + (cx - bx) * (Q[:, 1] - cy)) / d
    l2 = ((cy - ay) * (Q[:, 0] - cx) + (ax - cx) * (Q[:, 1] - cy)) / d
    return bool(np.any((l1 > 1e-12) & (l2 > 1e-12) & (l1 + l2 < 1 - 1e-12)))


def _earclip(ring: list, P) -> list:
    """Triangles of a simple counter-clockwise ring (bridges allowed: repeated points) by ear clipping. B-240: the
    test of an ear against the ring's other points runs on all of them at once. Point by point, a ring of 1280 points
    on C2E plan 42.1 took 14.6 s, and the section view froze that long."""
    idx = list(ring)
    out = []
    guard = 0
    while len(idx) > 3 and guard < 4 * len(ring) * len(ring):
        n = len(idx)
        clipped = False
        I = np.asarray(idx)
        Q = P[I]
        for i in range(n):
            a, b, c = idx[(i - 1) % n], idx[i], idx[(i + 1) % n]
            pa, pb, pc = P[a], P[b], P[c]
            cross = (pb[0] - pa[0]) * (pc[1] - pa[1]) - (pb[1] - pa[1]) * (pc[0] - pa[0])
            if cross <= 1e-14:
                guard += 1
                continue
            other = (I != a) & (I != b) & (I != c) & ~np.all(Q == pa, axis=1) & ~np.all(Q == pb, axis=1) \
                & ~np.all(Q == pc, axis=1)                 # (a bridge repeats points: those are no obstacle)
            if _in_tri_any(Q[other], (pa, pb, pc)):
                guard += 1
                continue
            out.append((a, b, c))
            del idx[i]
            clipped = True
            break
        if not clipped:                                    # nothing convex left (round-off): the rest as a fan
            break
    if len(idx) >= 3:
        out += [(idx[0], idx[k], idx[k + 1]) for k in range(1, len(idx) - 1)
                if (P[idx[k]][0] - P[idx[0]][0]) * (P[idx[k + 1]][1] - P[idx[0]][1])
                - (P[idx[k]][1] - P[idx[0]][1]) * (P[idx[k + 1]][0] - P[idx[0]][0]) > 0]
    return out


def _tri_area(P, tris) -> float:
    if not len(tris):
        return 0.0
    t = np.asarray(tris)
    a, b, c = P[t[:, 0]], P[t[:, 1]], P[t[:, 2]]
    return float(0.5 * np.abs((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])).sum())


def _in_many(poly, Q) -> np.ndarray:
    """Even-odd test of the points Q (k, 2) in the polygon poly (n, 2)."""
    a, b = poly, np.roll(poly, -1, axis=0)
    out = np.zeros(len(Q), bool)
    for (ax, ay), (bx, by) in zip(a, b):
        if ay == by:
            continue
        c = (ay > Q[:, 1]) != (by > Q[:, 1])
        x = ax + (Q[:, 1] - ay) * (bx - ax) / (by - ay)
        out ^= c & (Q[:, 0] < x)
    return out


def _off(P, tris, rings, want) -> float:
    """How far a fill is from the region of these loops (even-odd): its area's error plus twice the area of its
    triangles whose centre lies outside the region (a hole filled while some solid is left empty: the areas alone
    can agree)."""
    if not len(tris):
        return want
    T = np.asarray(tris)
    a, b, c = P[T[:, 0]], P[T[:, 1]], P[T[:, 2]]
    A = 0.5 * np.abs((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0]))
    C = (a + b + c) / 3
    par = np.zeros(len(C), bool)
    for r in rings:
        par ^= _in_many(P[r], C)
    return abs(float(A.sum()) - want) + 2 * float(A[~par].sum())


def _vtk_fill(P3, loops) -> list:
    """VTK's contour triangulator on one outer loop and its holes: triangles as point index triples."""
    from vtkmodules.vtkFiltersGeneral import vtkContourTriangulator
    pd = vtkPolyData()
    pts = vtkPoints()
    pts.SetData(numpy_to_vtk(np.ascontiguousarray(P3, float), deep=True))
    pd.SetPoints(pts)
    ca = vtkCellArray()
    for lp in loops:
        ca.InsertNextCell(len(lp) + 1)
        for i in list(lp) + [lp[0]]:
            ca.InsertCellPoint(int(i))
    pd.SetLines(ca)
    tri = vtkContourTriangulator()
    tri.SetInputData(pd)
    tri.Update()
    o = tri.GetOutput()
    if o.GetNumberOfPolys() == 0:
        return []
    C = vtk_to_numpy(o.GetPolys().GetConnectivityArray()).reshape(-1, 3)
    return [tuple(int(x) for x in t) for t in C]


def fill(P3, loops, normal, notes=None) -> np.ndarray:
    """Triangles (k, 3) filling the cut loops of one plane: P3 the cut's points (n, 3), loops index arrays, normal the
    plane's normal. notes: a list that gets one line per filled loop (for a check)."""
    n = np.asarray(normal, float)
    n = n / (np.linalg.norm(n) or 1.0)
    u = np.cross(n, [1.0, 0.0, 0.0] if abs(n[0]) < 0.9 else [0.0, 1.0, 0.0])
    u /= np.linalg.norm(u)
    w = np.cross(n, u)
    P = np.c_[P3 @ u, P3 @ w]
    rings, areas, cut = [], [], []
    for lp in loops:
        a = _area2(P[lp])
        if abs(a) < MIN_AREA:
            continue
        rings.append(list(lp) if a > 0 else list(lp[::-1]))   # each loop counter-clockwise here
        areas.append(abs(a))
        cut.append(list(lp))                                   # ... and as the cut ran
    keep = list(range(len(rings)))                         # two loops on top of each other (a face twice in the
    for i in range(len(rings)):                            # STEP) cancel, as in the even-odd rule of the cut
        if i not in keep:
            continue
        for j in keep:
            if j > i and abs(areas[j] - areas[i]) <= 1e-6 * areas[i] and _same_box(P[rings[i]], P[rings[j]]):
                keep.remove(i)
                keep.remove(j)
                break
    rings, areas, cut = [rings[k] for k in keep], [areas[k] for k in keep], [cut[k] for k in keep]
    if not rings:
        return np.zeros((0, 3), np.int64)
    probes = [_probe(P[r]) for r in rings]
    contains = [[j for j in range(len(rings)) if j != i and areas[j] > areas[i] and _inside(P[rings[j]], probes[i])]
                for i in range(len(rings))]
    depth = [len(c) for c in contains]
    if notes is not None:
        notes += [f"ring {i}: area {areas[i]:.1f}, in {contains[i]}" for i in range(len(rings))]
    groups = []
    for i in range(len(rings)):
        if depth[i] % 2 == 0:                              # an outer loop and its holes
            holes = [j for j in range(len(rings)) if depth[j] == depth[i] + 1 and i in contains[j]]
            groups.append((i, holes, areas[i] - sum(areas[j] for j in holes)))
    total = sum(g[2] for g in groups)
    tris = _vtk_fill(P3, cut)                              # VTK on the whole cut: right on most planes, and fast
    if _off(P, tris, rings, total) <= AREA_TOL * max(total, MIN_AREA):
        out = tris
    else:                                                  # B-223: each outer loop with its own holes
        out = []
        for i, holes, want in groups:
            mine = [rings[i]] + [rings[j] for j in holes]
            tries = ([cut[i]] + [cut[j] for j in holes],
                     [rings[i]] + [rings[j][::-1] for j in holes],
                     [rings[i][::-1]] + [rings[j] for j in holes])
            best = None
            for ls in tries:
                t = _vtk_fill(P3, ls)
                err = _off(P, t, mine, want)
                if best is None or err < best[0]:
                    best = (err, t)
                if err <= AREA_TOL * max(want, MIN_AREA):
                    break
            if best[0] > AREA_TOL * max(want, MIN_AREA):  # ear clipping, the holes bridged to the outer loop
                ring = rings[i]
                for j in sorted(holes, key=lambda j: -max(P[k][0] for k in rings[j])):
                    ring = _bridge(ring, rings[j][::-1], P)
                t = _earclip(ring, P)
                err = _off(P, t, mine, want)
                if err < best[0]:
                    best = (err, t)
            out += best[1]
            if notes is not None:
                notes.append(f"loop {i}: {len(holes)} holes, area {want:.1f}, off {best[0]:.3g}")
    T = np.asarray(out, np.int64).reshape(-1, 3)
    if len(T):                                             # every triangle facing the same way
        a, b, c = P[T[:, 0]], P[T[:, 1]], P[T[:, 2]]
        neg = ((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])) < 0
        T[neg] = T[neg][:, [0, 2, 1]]
    return T


def section_cap(closed, plane) -> vtkPolyData:
    """The cap of the model `closed` (a closed triangle surface) cut by the vtkPlane `plane`."""
    from vtkmodules.vtkFiltersCore import vtkCutter, vtkStripper
    cut = vtkCutter()
    cut.SetCutFunction(plane)
    cut.SetInputData(closed)
    st = vtkStripper()
    st.SetInputConnection(cut.GetOutputPort())
    st.JoinContiguousSegmentsOn()
    st.Update()
    pd = st.GetOutput()
    cap = vtkPolyData()
    if pd.GetNumberOfPoints() == 0:
        return cap
    P3 = vtk_to_numpy(pd.GetPoints().GetData()).astype(float)
    T = fill(P3, _loops(pd), plane.GetNormal())
    pts = vtkPoints()
    pts.SetData(numpy_to_vtk(np.ascontiguousarray(P3), deep=True))
    cap.SetPoints(pts)
    if len(T):
        cells = np.hstack([np.full((len(T), 1), 3), T]).astype(np.int64).ravel()
        ca = vtkCellArray()
        ca.ImportLegacyFormat(numpy_to_vtkIdTypeArray(cells, deep=True))
        cap.SetPolys(ca)
    return cap
