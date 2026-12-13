"""Faceted surfaces: a curved or traced panel exported from a 2D drawing (DXF polylines, a vectorised plan) arrives as
hundreds of thin flat strips. Every mesh then resolves each strip: Check paths' quick mesh took 209-324 s on
TH4, Tier 2's popup mesh did not end on TH5 and BANDPASS2 (B-208, B-209). simplify() merges the strips of each such
panel into fewer flat faces within a stated tolerance; the STEP itself is left untouched.

What is merged. A strip is a flat face bounded by two straight edges parallel to one direction d (the drawing's
extrusion direction) and two straight edges between them. Projected along d, the strips of a panel are a polyline in
the plane of the drawing. Each polyline between fixed points is reduced by Douglas-Peucker: a point is dropped when the
reduced polyline stays within `tol` of it. Fixed are: points where more than two strips meet, points on an edge to a
curved face or a face not parallel to d, the ends of strips that are not plain quadrilaterals. A dropped point takes
its edges parallel to d with it; the strips on either side become one flat face (two parallel edges are coplanar) and
the faces at the strips' ends (the panel's top and bottom) lose the point from their outline, which keeps them flat.
So every surface moves by at most `tol`, the solid stays closed, and only flat faces change.

A point whose dropping would leave a face not flat, or a vertex with other edges than the two outline edges, is fixed
and the polyline reduced again. The new solid is sewn from the unchanged faces and the new ones; its volume and face
count are checked against the original.

Lengths in mm, as Gmsh reads a STEP. find() lists what simplify() would do (no geometry written). Both run in their
own Gmsh model and leave the session as they found it.
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
import time
from collections import defaultdict
from pathlib import Path

import gmsh
import numpy as np

SCHEMA = 2
TOL_DEFAULT = 1.0            # mm: the default largest move of a surface (the user, 28.11: "a slightly looser tolerance")
MIN_FACES = 20               # strips merged before simplify is offered (fewer: not worth a new geometry)
PAR = 1e-6                   # |cos| below which two directions are taken as perpendicular
KEY = 1e-3                   # mm: two projected points closer than this are one point
FLAT = 1e-3                  # mm: a merged face's points off its plane by more than this: not flat
STRIP_MAX = 5.0              # mm: a face narrower than this across its extrusion direction is a strip


def _session(name: str):
    from .healing import _session as s
    return s(name)


# ---- the model's faces and edges ---------------------------------------------------------------------------------
class _Model:
    """The topology of the current Gmsh model: faces (planar normal or None), curves (type, ends, direction), points."""

    def __init__(self):
        m = gmsh.model
        self.vols = [t for _, t in m.getEntities(3)]
        self.faces = [t for _, t in m.getEntities(2)]
        self.normal = {}
        for f in self.faces:
            self.normal[f] = _plane_normal(f)
        self.ctype, self.ends, self.cfaces, self.cdir = {}, {}, {}, {}
        self.pfaces = defaultdict(set)
        self.pcurves = defaultdict(set)
        for _, c in m.getEntities(1):
            self.ctype[c] = m.getType(1, c)
            up, down = m.getAdjacencies(1, c)
            self.ends[c] = tuple(int(p) for p in down)
            self.cfaces[c] = [int(f) for f in up]
            for p in down:
                self.pcurves[int(p)].add(c)
            self.cdir[c] = _line_dir(c, down)
        self.xyz = {int(p): np.array(m.getValue(0, p, [])) for _, p in m.getEntities(0)}
        self.fcurves = {}
        self.floops = {}
        for f in self.faces:
            _, loops = gmsh.model.occ.getCurveLoops(f)
            self.floops[f] = [[abs(int(c)) for c in lp] for lp in loops]
            self.fcurves[f] = [c for lp in self.floops[f] for c in lp]
            for c in self.fcurves[f]:
                for p in self.ends.get(c, ()):
                    self.pfaces[p].add(f)

    def straight(self, c) -> bool:
        return self.cdir.get(c) is not None

    def parallel(self, c, d) -> bool:
        return self.straight(c) and abs(abs(float(self.cdir[c] @ d)) - 1.0) < PAR

    def across(self, f, d) -> bool:
        """A flat face parallel to d (its normal at right angles to d)."""
        n = self.normal.get(f)
        return n is not None and abs(float(n @ d)) < PAR


def _plane_normal(f: int):
    """The unit normal of a flat face (a plane, or a trimmed or spline surface that lies in one), else None."""
    m = gmsh.model
    kind = m.getType(2, f)
    if kind in ("Cylinder", "Cone", "Sphere", "Torus"):
        return None
    lo, hi = m.getParametrizationBounds(2, f)
    n = np.array(m.getNormal(f, [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2]))
    if not np.all(np.isfinite(n)) or np.linalg.norm(n) == 0:
        return None
    n = n / np.linalg.norm(n)
    if kind == "Plane":
        return n
    uv = [x for a in (0.1, 0.5, 0.9) for b in (0.1, 0.5, 0.9)
          for x in (lo[0] + a * (hi[0] - lo[0]), lo[1] + b * (hi[1] - lo[1]))]
    X = np.array(m.getValue(2, f, uv)).reshape(-1, 3)
    return n if np.abs((X - X[4]) @ n).max() < FLAT else None


def _line_dir(c: int, ends):
    """The unit direction of a straight curve (a line, or a trimmed or spline curve that is straight), else None."""
    if len(ends) != 2:
        return None
    m = gmsh.model
    a, b = (np.array(m.getValue(0, int(p), [])) for p in ends)
    v = b - a
    L = float(np.linalg.norm(v))
    if L <= 0:
        return None
    if m.getType(1, c) != "Line":
        lo, hi = m.getParametrizationBounds(1, c)
        X = np.array(m.getValue(1, c, [lo[0] + t * (hi[0] - lo[0]) for t in (0.25, 0.5, 0.75)])).reshape(-1, 3)
        off = np.linalg.norm(np.cross(X - a, v / L), axis=1)
        if off.max() > 1e-6 * max(L, 1.0):
            return None
    return v / L


def _axes(M: _Model) -> list[np.ndarray]:
    """The directions of edges between two flat faces both parallel to the edge: the drawing's extrusion directions,
    most edges first."""
    dirs = []
    for c, fs in M.cfaces.items():
        if len(fs) != 2 or not M.straight(c):
            continue
        d = M.cdir[c]
        if all(M.across(f, d) for f in fs):
            d = d if (d[np.argmax(np.abs(d))] > 0) else -d
            for row in dirs:
                if abs(float(row[0] @ d)) > 1 - PAR:
                    row[1] += 1
                    break
            else:
                dirs.append([d, 1])
    dirs.sort(key=lambda r: -r[1])
    return [d for d, n in dirs if n >= 4]


def _basis(d):
    a = np.eye(3)[int(np.argmin(np.abs(d)))]
    u = np.cross(d, a)
    u /= np.linalg.norm(u)
    return u, np.cross(d, u)


def _dp(P, tol) -> list[int]:
    """Douglas-Peucker on the open polyline P (n x 2): the indices kept, both ends always."""
    n = len(P)
    if n < 3:
        return list(range(n))
    keep = np.zeros(n, bool)
    keep[0] = keep[-1] = True
    stack = [(0, n - 1)]
    while stack:
        i, j = stack.pop()
        if j <= i + 1:
            continue
        a, b = P[i], P[j]
        ab = b - a
        L = np.linalg.norm(ab)
        Q = P[i + 1:j] - a
        if L < 1e-12:
            dist = np.linalg.norm(Q, axis=1)
        else:
            dist = np.abs(ab[0] * Q[:, 1] - ab[1] * Q[:, 0]) / L
        k = int(np.argmax(dist))
        if dist[k] > tol:
            m = i + 1 + k
            keep[m] = True
            stack += [(i, m), (m, j)]
    return [int(i) for i in np.flatnonzero(keep)]


class _Axis:
    """The strips parallel to one direction d, projected along d: nodes (points of the drawing), the strips between
    them, and the reduction of each polyline."""

    def __init__(self, M: _Model, d):
        self.M, self.d = M, d
        self.u, self.v = _basis(d)
        self.node_of_curve = {}          # edge parallel to d -> node
        self.nodes = []                  # 2D points
        self._grid = {}
        self.fixed = set()
        self.strips = {}                 # face -> (node a, node b)
        self.ext = set()                 # edges between two strips (or strip-like faces) parallel to d
        self._build()

    def _node(self, p3):
        q = np.array([p3 @ self.u, p3 @ self.v])
        k = tuple(np.floor(q / KEY).astype(int))
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for i in self._grid.get((k[0] + dx, k[1] + dy), ()):
                    if np.linalg.norm(self.nodes[i] - q) < KEY:
                        return i
        i = len(self.nodes)
        self.nodes.append(q)
        self._grid.setdefault(k, []).append(i)
        return i

    def _build(self):
        M, d = self.M, self.d
        for c, fs in M.cfaces.items():
            if not M.parallel(c, d):
                continue
            a = M.xyz[M.ends[c][0]]
            n = self._node(a)
            self.node_of_curve[c] = n
            if len(fs) == 2 and all(M.across(f, d) for f in fs):
                self.ext.add(c)
            else:
                self.fixed.add(n)                    # an edge to a curved face or a face not parallel to d
        for f in M.faces:
            if not M.across(f, d):
                continue
            cs = M.fcurves[f]
            par = [c for c in cs if c in self.node_of_curve]
            other = [c for c in cs if c not in self.node_of_curve]
            quad = (len(M.floops[f]) == 1 and len(cs) == 4 and len(par) == 2 and all(M.straight(c) for c in other)
                    and self.node_of_curve[par[0]] != self.node_of_curve[par[1]])
            if quad:
                self.strips[f] = (self.node_of_curve[par[0]], self.node_of_curve[par[1]])
            else:
                for c in par:
                    self.fixed.add(self.node_of_curve[c])

    def reduce(self, tol) -> set:
        """The nodes dropped: each polyline of strips between fixed nodes (or each closed one) by Douglas-Peucker."""
        adj = defaultdict(set)
        for a, b in self.strips.values():
            adj[a].add(b)
            adj[b].add(a)
        fixed = set(self.fixed) | {n for n, s in adj.items() if len(s) != 2}
        P = np.array(self.nodes) if self.nodes else np.zeros((0, 2))
        seen, drop = set(), set()

        def walk(start, nxt):
            path = [start, nxt]
            while path[-1] not in fixed and path[-1] != start:
                a, b = path[-2], path[-1]
                c = [x for x in adj[b] if x != a]
                if not c:
                    break
                path.append(c[0])
            return path

        for s in sorted(fixed):
            for n in sorted(adj.get(s, ())):
                if (s, n) in seen:
                    continue
                path = walk(s, n)
                for i in range(len(path) - 1):
                    seen.add((path[i], path[i + 1]))
                    seen.add((path[i + 1], path[i]))
                keep = set(path[i] for i in _dp(P[path], tol))
                drop |= {x for x in path if x not in keep and x not in fixed}
        for s in sorted(adj):                         # closed polylines with no fixed node
            if s in fixed or any((s, n) in seen for n in adj[s]):
                continue
            n = sorted(adj[s])[0]
            path = walk(s, n)                             # back to s
            for i in range(len(path) - 1):
                seen.add((path[i], path[i + 1]))
                seen.add((path[i + 1], path[i]))
            ring = path[:-1]
            if len(ring) < 4:
                continue
            far = int(np.argmax(np.linalg.norm(P[ring] - P[ring[0]], axis=1)))
            halves = [ring[:far + 1], ring[far:] + [ring[0]]]
            keep = set()
            for h in halves:
                keep |= {h[i] for i in _dp(P[h], tol)}
            drop |= {x for x in ring if x not in keep}
        return drop


# ---- the plan -----------------------------------------------------------------------------------------------------
def _plan(M: _Model, tol: float, rounds: int = 12):
    """Which edges and vertices go: (removed curves, removed points, groups of faces merged into one, report rows).
    Fixed points are added until every merged face is flat and every dropped vertex has two outline edges."""
    axes = [_Axis(M, d) for d in _axes(M)]
    for _ in range(rounds):
        rm_c, rm_p = set(), set()
        for ax in axes:
            drop = ax.reduce(tol)
            for c in ax.ext:
                if ax.node_of_curve[c] in drop and all(f in ax.strips for f in M.cfaces[c]):
                    rm_c.add(c)
        for c in rm_c:
            rm_p.update(M.ends[c])
        bad_nodes = []                                     # (axis, node) to fix
        ok_p = set()
        for p in rm_p:
            cs = M.pcurves[p]
            other = [c for c in cs if c not in rm_c]
            gone = [c for c in cs if c in rm_c]
            flat_faces = all(M.normal.get(f) is not None for f in M.pfaces[p])
            # every other edge at the vertex must be straight and not parallel to the removed edge; two of them
            if len(other) == 2 and all(M.straight(c) for c in other) and flat_faces and \
                    not any(M.parallel(c, M.cdir[gone[0]]) for c in other):
                ok_p.add(p)
            else:
                for c in gone:
                    bad_nodes.append(c)
        groups = _groups(M, rm_c)
        for g in groups:                                   # a merged face must be flat
            if len(g) < 2:
                continue
            pts = _group_points(M, g, rm_c, ok_p)
            if len(pts) < 3:
                continue
            X = np.array([M.xyz[p] for p in pts])
            c0 = X.mean(0)
            n = np.linalg.svd(X - c0)[2][-1]
            off = np.abs((X - c0) @ n)
            if off.max() > FLAT:
                worst = pts[int(np.argmax(off))]
                hit = [c for c in M.pcurves[worst] if c in rm_c] or \
                      [c for f in g for c in M.fcurves[f] if c in rm_c][:1]
                bad_nodes += hit
        if not bad_nodes:
            return rm_c, ok_p, groups, axes
        for c in bad_nodes:
            for ax in axes:
                if c in ax.node_of_curve:
                    ax.fixed.add(ax.node_of_curve[c])
    raise RuntimeError("the faceted faces could not be merged flat")


def _groups(M: _Model, rm_c) -> list[list[int]]:
    parent = {}

    def find(x):
        while parent.get(x, x) != x:
            parent[x] = parent.get(parent[x], parent[x])
            x = parent[x]
        return x

    for c in rm_c:
        a, b = M.cfaces[c]
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
    out = defaultdict(list)
    for f in M.faces:
        out[find(f)].append(f)
    return [sorted(g) for g in out.values()]


def _group_points(M: _Model, g, rm_c, ok_p) -> list[int]:
    pts = set()
    for f in g:
        for c in M.fcurves[f]:
            if c in rm_c:
                continue
            pts.update(p for p in M.ends[c] if p not in ok_p)
    return sorted(pts)


# ---- the rebuild --------------------------------------------------------------------------------------------------
def _chain(M: _Model, curves) -> list[list[tuple[int, int, int]]]:
    """Curves into closed loops of (curve, from point, to point)."""
    at = defaultdict(list)
    for c in curves:
        e = M.ends[c]
        if len(e) == 2:
            at[e[0]].append(c)
            at[e[1]].append(c)
        else:
            at[e[0] if e else -c].append(c)
    left = list(curves)
    used = set()
    loops = []
    for c0 in left:
        if c0 in used:
            continue
        e = M.ends[c0]
        if len(e) != 2:
            used.add(c0)
            loops.append([(c0, e[0] if e else None, e[0] if e else None)])
            continue
        loop = [(c0, e[0], e[1])]
        used.add(c0)
        cur = e[1]
        while cur != e[0]:
            nxt = [c for c in at[cur] if c not in used]
            if not nxt:
                raise RuntimeError("an open outline")
            c = nxt[0]
            used.add(c)
            a, b = M.ends[c]
            nb = b if a == cur else a
            loop.append((c, cur, nb))
            cur = nb
        loops.append(loop)
    return loops


class _Builder:
    def __init__(self, M: _Model):
        self.M = M
        self.lines = {}
        for c, e in M.ends.items():
            if M.straight(c) and len(e) == 2:
                self.lines.setdefault(frozenset(e), c)

    def line(self, a, b) -> int:
        k = frozenset((a, b))
        if k not in self.lines:
            self.lines[k] = gmsh.model.occ.addLine(a, b)
        return self.lines[k]

    def loop(self, steps, rm_p) -> list[int]:
        """A loop's curves with the removed points skipped: the curves between two kept points become one line."""
        if all(a not in rm_p for _, a, _ in steps):
            return [c for c, _, _ in steps]
        k0 = next(i for i, (_, a, _) in enumerate(steps) if a not in rm_p)
        steps = steps[k0:] + steps[:k0]
        out, start, run = [], None, []
        for c, a, b in steps:
            if start is None:
                start, run = a, [c]
            else:
                run.append(c)
            if b not in rm_p:
                out.append(run[0] if len(run) == 1 else self.line(start, b))
                start, run = None, []
        return out


def _outer_first(M: _Model, loops, n):
    """The outer loop first: the one spanning most in the face's plane."""
    if len(loops) < 2:
        return loops
    u, v = _basis(n)

    def span(lp):
        X = np.array([M.xyz[a] for _, a, _ in lp if a is not None] or [[0, 0, 0]])
        return np.ptp(X @ u) * np.ptp(X @ v)
    return sorted(loops, key=lambda lp: -span(lp))


def _rebuild(M: _Model, rm_c, rm_p, groups) -> dict:
    """The new faces: {old face: its face in the new solid} (the faces of a merged group all map to one)."""
    occ = gmsh.model.occ
    B = _Builder(M)
    in_group = {f: g for g in groups for f in g if len(g) > 1}
    new = {}
    for f in M.faces:
        if f in new:
            continue
        g = in_group.get(f, [f])
        touched = len(g) > 1 or any(p in rm_p for c in M.fcurves[f] for p in M.ends[c])
        if not touched:
            new[f] = f
            continue
        count = defaultdict(int)
        for h in g:
            for c in M.fcurves[h]:
                count[c] += 1
        curves = [c for c in dict.fromkeys(c for h in g for c in M.fcurves[h]) if count[c] == 1 and c not in rm_c]
        loops = _outer_first(M, _chain(M, curves), M.normal[f])
        wires = [occ.addCurveLoop(B.loop(lp, rm_p)) for lp in loops]
        t = occ.addPlaneSurface(wires)
        for h in g:
            new[h] = t
    return new


def _solid(M: _Model, new: dict) -> int:
    """The new solid: each shell of the old one (the outer skin, each sealed cavity) sewn from its new faces."""
    occ = gmsh.model.occ
    _, shells = occ.getSurfaceLoops(M.vols[0])
    loops = []
    for sh in shells:
        faces = list(dict.fromkeys(new[abs(int(f))] for f in sh))
        loops.append(occ.addSurfaceLoop(faces, sewing=True))
    return occ.addVolume(loops)


# ---- round cut-outs through faceted panels -------------------------------------------------------------------------
def _width(M: _Model, f, d) -> float:
    n = M.normal[f]
    w = np.cross(n, d)
    X = np.array([M.xyz[p] for c in M.fcurves[f] for p in M.ends[c]])
    return float(np.ptp(X @ w)) if len(X) else 0.0


def _cutouts(M: _Model, axes) -> list[dict]:
    """Round faces (a driver's cut-out) crossing at least three narrow strips: filled before the strips are merged
    and cut again after, so the strips they cross can merge. Each with its axis, radius and depth."""
    from .healing import _round_face
    out = []
    for f in M.faces:
        if M.normal[f] is not None or gmsh.model.getType(2, f) != "Cylinder":
            continue
        nb = {g for c in M.fcurves[f] for g in M.cfaces[c] if g != f}
        ds = [d for d in axes if sum(1 for g in nb if M.across(g, d) and _width(M, g, d) < STRIP_MAX) >= 3]
        if not ds:
            continue
        rf = _round_face(f)
        if rf is None:
            continue
        lo, hi = gmsh.model.getParametrizationBounds(2, f)
        us = np.linspace(lo[0], hi[0], 9)
        vs = np.linspace(lo[1], hi[1], 5)
        P = np.array(gmsh.model.getValue(2, f, [x for u in us for v in vs for x in (u, v)])).reshape(-1, 3)
        t = (P - rf["centre"]) @ rf["axis"]
        out.append(dict(face=f, centre=rf["centre"], axis=rf["axis"], r=rf["r"], t=(float(t.min()), float(t.max())),
                        full=rf["span"] > 2 * np.pi - 1e-3, d=ds[0]))
    return out


def _fill(M: _Model, cut: list[dict]) -> bool:
    """Fill the round cut-outs by rebuilding the faces round them (OCC defeaturing took 87 s on 236 rim edges): a flat
    face with the cut-out as an inner loop loses that loop; the strips it crosses become whole strips again, one per
    pair of strip edges, their corners the ends of those edges. The model is then the filled solid alone. False when a
    face round a cut-out is neither (the cut-outs then stay and the strips they cross are not merged)."""
    occ = gmsh.model.occ
    B = _Builder(M)
    rim_p, new, gone = set(), {}, set()
    strips = defaultdict(list)                           # (axis, node a, node b) -> faces of one whole strip
    axes = {}
    for c in cut:
        f0 = c["face"]
        gone.add(f0)
        rim = {k for k in M.fcurves[f0] if any(g != f0 for g in M.cfaces[k])}
        rim_p |= {p for k in rim for p in M.ends[k]}
        d = c["d"]
        ax = axes.setdefault(id(d), _Axis(M, d))
        for f in {g for k in rim for g in M.cfaces[k] if g != f0}:
            if f in new:
                continue
            loops = [lp for lp in M.floops[f] if not set(lp) <= rim]
            if not any(set(lp) & rim for lp in loops):
                new[f] = ("drop", loops)                 # the cut-out was an inner loop of this face
                continue
            if not M.across(f, d) or len(M.floops[f]) != 1:
                return False
            X = np.array([M.xyz[p] for k in M.fcurves[f] for p in M.ends[k]])
            q = np.c_[X @ ax.u, X @ ax.v]
            w = q[np.argmax(np.linalg.norm(q - q[0], axis=1))] - q[0]
            t = (q - q[0]) @ w
            ia, ib = ax._node(X[int(np.argmin(t))]), ax._node(X[int(np.argmax(t))])
            strips[(id(d), min(ia, ib), max(ia, ib))].append(f)
            new[f] = ("strip", (id(d), min(ia, ib), max(ia, ib)))
    made = {}
    for key, fs in strips.items():
        ax = axes[key[0]]
        ends = {}
        for n in key[1:]:
            pts = [p for f in fs for k in M.fcurves[f] for p in M.ends[k]
                   if np.linalg.norm(np.array([M.xyz[p] @ ax.u, M.xyz[p] @ ax.v]) - ax.nodes[n]) < KEY]
            pts = sorted(set(pts), key=lambda p: float(M.xyz[p] @ ax.d))
            if len(pts) < 2:
                return False
            ends[n] = (pts[0], pts[-1])
        (a0, a1), (b0, b1) = ends[key[1]], ends[key[2]]
        cs = {k for f in fs for k in M.fcurves[f]}
        bot = [k for k in cs if set(M.ends[k]) == {a0, b0}]
        top = [k for k in cs if set(M.ends[k]) == {a1, b1}]
        if not bot or not top or {a0, a1, b0, b1} & rim_p:
            return False
        made[key] = occ.addPlaneSurface([occ.addCurveLoop([bot[0], B.line(b0, b1), top[0], B.line(a1, a0)])])
    faces = {}
    for f in M.faces:
        if f in gone:
            continue
        kind, val = new.get(f, (None, None))
        if kind == "strip":
            faces[f] = made[val]
            continue
        loops = [_chain(M, lp)[0] for lp in (val if kind == "drop" else M.floops[f])]
        if kind is None and not any(a in rim_p for lp in loops for _, a, _ in lp):
            faces[f] = f
            continue
        if M.normal[f] is None:
            return False
        wires = [occ.addCurveLoop(B.loop(lp, rim_p)) for lp in _outer_first(M, loops, M.normal[f])]
        faces[f] = occ.addPlaneSurface(wires)
    _, shells = occ.getSurfaceLoops(M.vols[0])
    sl = [occ.addSurfaceLoop(list(dict.fromkeys(faces[abs(int(f))] for f in sh if abs(int(f)) not in gone)),
                             sewing=True) for sh in shells]
    vol = occ.addVolume(sl)
    occ.synchronize()
    return _keep_only(vol)


def _keep_only(vol: int) -> bool:
    """The model made the volume `vol` alone (written and read back): False when it is not one closed solid."""
    fd, tmp = tempfile.mkstemp(suffix=".brep")
    os.close(fd)
    try:
        gmsh.option.setNumber("Geometry.OCCExportOnlyVisible", 1)
        try:
            gmsh.model.setVisibility(gmsh.model.getEntities(), 0)
            gmsh.model.setVisibility([(3, vol)], 1, recursive=True)
            gmsh.write(tmp)
        finally:
            gmsh.option.setNumber("Geometry.OCCExportOnlyVisible", 0)
        name = gmsh.model.getCurrent()
        gmsh.model.remove()
        gmsh.model.add(name)
        _load(tmp)
        return len(gmsh.model.getEntities(3)) == 1
    finally:
        try:
            os.remove(tmp)
        except OSError:
            pass


def _recut(vol: int, cut: list[dict], tol: float) -> int:
    """The round cut-outs cut again, each over its depth and tol + 0.1 mm beyond (the panel moved by up to tol)."""
    occ = gmsh.model.occ
    for c in cut:
        e = tol + 0.1
        t0, t1 = c["t"][0] - e, c["t"][1] + e
        base = c["centre"] + t0 * c["axis"]
        cyl = occ.addCylinder(*base, *((t1 - t0) * c["axis"]), c["r"])
        res, _ = occ.cut([(3, vol)], [(3, cyl)])
        occ.synchronize()
        vs = [t for d, t in res if d == 3]
        if len(vs) != 1:
            raise RuntimeError("a round cut-out could not be cut again")
        vol = vs[0]
    return vol


# ---- find / simplify -------------------------------------------------------------------------------------------
def _load(step_path):
    """The STEP read as the import reads it: separate bodies joined into one solid (geometry.StepModel), so a clean
    model of several bodies is simplified and counted as the solid the build uses (B-270)."""
    from .geometry import join_bodies
    occ = gmsh.model.occ
    occ.importShapes(str(step_path))
    occ.synchronize()
    join_bodies([t for _, t in gmsh.model.getEntities(3)])


def _prepared(step_path):
    """The model read, with the round cut-outs through faceted panels filled: (model, cut-outs filled)."""
    _load(step_path)
    M = _Model()
    M.n_read = len(M.faces)
    if len(M.vols) != 1:
        return M, []
    cut = [c for c in _cutouts(M, _axes(M)) if c["full"]]
    try:
        filled = bool(cut) and _fill(M, cut)
    except Exception:                                    # noqa: BLE001 - merged without them
        filled = False
    if filled:
        n = M.n_read
        M = _Model()
        M.n_read = n
        return M, cut
    if cut:                                              # not filled: the model read again as it was
        name = gmsh.model.getCurrent()
        gmsh.model.remove()
        gmsh.model.add(name)
        _load(step_path)
        M = _Model()
        M.n_read = len(M.faces)
    return M, []


def _report(M: _Model, rm_c, groups, tol) -> dict:
    merged = [g for g in groups if len(g) > 1]
    return dict(schema=SCHEMA, tol=float(tol), faces=getattr(M, "n_read", len(M.faces)),
                faces_merged=sum(len(g) for g in merged),
                faces_new=len(merged), faces_after=len(M.faces) - sum(len(g) - 1 for g in merged),
                edges_removed=len(rm_c), panels=len(merged))


TOLS = (0.25, 0.5, 1.0, 2.0)  # mm: the tolerances the window offers


def find(step_path, tol: float = TOL_DEFAULT) -> dict:
    """What simplify() would merge, without building it: faces before and after, strips merged, panels."""
    return find_many(step_path, (tol,))[float(tol)]


def find_many(step_path, tols=TOLS) -> dict:
    """find() for several tolerances on one reading: {tol: report}. Memoised by the file's content."""
    from .memo import persistent
    tols = tuple(float(t) for t in tols)
    return persistent(_find_kind(tols), step_path, lambda: _find_many(step_path, tols))


def _find_kind(tols) -> str:
    return f"facets-find-v{SCHEMA}-{'-'.join(f'{float(t):g}' for t in tols)}"


def cached_find(step_path, tols=TOLS) -> dict | None:
    """find_many()'s reports when they are known already (the cache folder), else None: no Gmsh work."""
    from .memo import peek
    return peek(_find_kind(tols), step_path)


def _find_many(step_path, tols) -> dict:
    t0 = time.time()
    out = {}
    with _session("solidwaves-facets-find"):
        M, cut = _prepared(step_path)
        for tol in tols:
            if len(M.vols) != 1:
                out[tol] = dict(schema=SCHEMA, tol=tol, faces=M.n_read, faces_merged=0, faces_new=0,
                                faces_after=M.n_read, edges_removed=0, panels=0, solids=len(M.vols), cutouts=0)
                continue
            rm_c, _, groups, _ = _plan(M, tol)
            rep = _report(M, rm_c, groups, tol)
            rep.update(solids=1, cutouts=len(cut))
            out[tol] = rep
    for rep in out.values():
        rep["seconds"] = round(time.time() - t0, 2)
    return out


def worth(rep: dict | None) -> bool:
    """Faceted surfaces worth simplifying: at least MIN_FACES strips merged."""
    return bool(rep) and rep.get("faces_merged", 0) >= MIN_FACES


def simplified_path(step_path, tol: float) -> Path:
    from .extract_jobs import step_digest
    from .memo import cache_dir
    key = hashlib.sha1(json.dumps(dict(v=SCHEMA, step=step_digest(step_path), tol=round(float(tol), 4)),
                                  sort_keys=True).encode()).hexdigest()
    root = cache_dir("simplified") or Path(tempfile.gettempdir()) / "solidwaves-simplified"
    root.mkdir(parents=True, exist_ok=True)
    return root / f"{Path(step_path).stem}-{key[:16]}.step"


def simplify(step_path, tol: float = TOL_DEFAULT, dst=None, progress=None) -> tuple[str, dict]:
    """The solid with its faceted panels merged within `tol` mm: (path of the new STEP, report). The report gives faces
    and volume before and after. Kept in the cache by file content and tolerance."""
    say = progress or (lambda t: None)
    out = Path(dst) if dst else simplified_path(step_path, tol)
    rep_path = out.with_suffix(".json")
    if dst is None and out.exists() and rep_path.exists():
        try:
            rep = json.loads(rep_path.read_text(encoding="utf-8"))
            if rep.get("schema") == SCHEMA:
                rep["cached"] = True
                return str(out), rep
        except Exception:                                # noqa: BLE001 - made again
            pass
    t0 = time.time()
    with _session("solidwaves-facets"):
        say("Simplifying faceted surfaces: reading")
        _load(step_path)
        v0 = sum(gmsh.model.occ.getMass(3, t) for _, t in gmsh.model.getEntities(3))
        gmsh.model.remove()
        gmsh.model.add("solidwaves-facets")
        M, cut = _prepared(step_path)
        if len(M.vols) != 1:
            raise RuntimeError(f"{len(M.vols)} solids. Faceted surfaces are simplified on a model of one solid")
        say("Simplifying faceted surfaces: merging strips")
        rm_c, rm_p, groups, _ = _plan(M, tol)
        rep = _report(M, rm_c, groups, tol)
        a_moved = sum(gmsh.model.occ.getMass(2, f) for g in groups if len(g) > 1 for f in g)
        bound = tol * a_moved + sum(2 * np.pi * c["r"] ** 2 * (tol + 0.1) for c in cut) + 1.0
        new = _rebuild(M, rm_c, rm_p, groups)
        say("Simplifying faceted surfaces: sewing the solid")
        occ = gmsh.model.occ
        vol = _solid(M, new)
        occ.synchronize()
        if cut:
            say("Simplifying faceted surfaces: cutting the round cut-outs again")
            vol = _recut(vol, cut, tol)
        v1 = occ.getMass(3, vol)
        rep["cutouts"] = len(cut)
        n_new = len(gmsh.model.getBoundary([(3, vol)], oriented=False))
        gmsh.option.setNumber("Geometry.OCCExportOnlyVisible", 1)
        try:
            gmsh.model.setVisibility(gmsh.model.getEntities(), 0)
            gmsh.model.setVisibility([(3, vol)], 1, recursive=True)
            out.parent.mkdir(parents=True, exist_ok=True)
            tmp = out.with_name(out.stem + f".{os.getpid()}.tmp.step")
            gmsh.write(str(tmp))
        finally:
            gmsh.option.setNumber("Geometry.OCCExportOnlyVisible", 0)
    # checked as read back: one solid, the volume within the tolerance's reach
    with _session("solidwaves-facets-check"):
        _load(tmp)
        vols = [t for _, t in gmsh.model.getEntities(3)]
        v2 = sum(gmsh.model.occ.getMass(3, t) for t in vols)
        n2 = len(gmsh.model.getEntities(2))
    rep.update(volume_before=round(v0 / 1e6, 4), volume_after=round(v2 / 1e6, 4),
               volume_change=round((v2 - v0) / 1e6, 5), faces_after=n2, solids=len(vols),
               seconds=round(time.time() - t0, 2))
    rep["volume_bound"] = round(bound / 1e6, 5)
    if len(vols) != 1 or abs(v2 - v1) > 1e-6 * abs(v1) + 1.0 or n_new != n2 or abs(v2 - v0) > bound:
        os.remove(tmp)
        raise RuntimeError("the simplified solid did not close" if len(vols) != 1 or n_new != n2 else
                           f"the simplified solid's volume moved by {(v2 - v0) / 1e3:.1f} cm³, more than the tolerance "
                           f"allows ({bound / 1e3:.1f} cm³)")
    os.replace(tmp, out)
    if dst is None:
        try:
            rep_path.write_text(json.dumps(rep, indent=1), encoding="utf-8")
        except OSError:
            pass
    return str(out), rep


def find_worker(q, step_path, tols=TOLS):
    from .healing import _error_text
    try:
        q.put(("done", find_many(step_path, tols)))
    except Exception as ex:                              # noqa: BLE001 - reported in the window
        q.put(("error", _error_text(ex)))


def simplify_worker(q, step_path, tol):
    from .healing import _error_text
    try:
        q.put(("done", simplify(step_path, tol, progress=lambda t: q.put(("progress", t)))))
    except Exception as ex:                              # noqa: BLE001 - reported in the window
        q.put(("error", _error_text(ex)))


__all__ = ["MIN_FACES", "TOLS", "TOL_DEFAULT", "find", "find_many", "find_worker", "simplified_path", "simplify", "simplify_worker", "worth"]
