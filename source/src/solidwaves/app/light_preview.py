"""The light preview of an edge pick (P18b): the closed loop through the clicked edge, taken from the document's
B-rep edges, and its two sides from the current build's air spaces, at once; the full trial build follows in a
worker and replaces it (main_window.trial_build_async).

The loop is found as the engine's cap_from_edge finds it, on the solid instead of the air: an inner wire of a flat
face holding the edge (a cut-out, a port end), else the edges on the edge's circle (a rim split into arcs). Other
loops (an opening's outline on the envelope) have no light preview: the tool waits for the build."""
from __future__ import annotations

import numpy as np

TOL = 2e-5                                       # endpoints of one wire meet within this (m)


def _polys(doc) -> dict[int, np.ndarray]:
    d = getattr(doc, "display", None) or {}
    cache = getattr(doc, "_light_polys", None)
    if cache is None:
        cache = {int(t): np.asarray(p, float) for t, p in d.get("edges", [])}
        try:
            doc._light_polys = cache
        except AttributeError:
            pass
    return cache


def _seg_dist(P: np.ndarray, p: np.ndarray) -> float:
    """Distance from p to the polyline P (m)."""
    if len(P) == 1:
        return float(np.linalg.norm(P[0] - p))
    a, b = P[:-1], P[1:]
    ab = b - a
    t = np.clip(np.einsum("ij,ij->i", p - a, ab) / np.maximum(np.einsum("ij,ij->i", ab, ab), 1e-30), 0, 1)
    return float(np.min(np.linalg.norm(a + ab * t[:, None] - p, axis=1)))


def nearest_curve(doc, point, max_distance: float = 0.010) -> int | None:
    p = np.asarray(point, float)
    best = None
    for t, P in _polys(doc).items():
        lo, hi = P.min(0) - max_distance, P.max(0) + max_distance
        if np.any(p < lo) or np.any(p > hi):
            continue
        d = _seg_dist(P, p)
        if best is None or d < best[0]:
            best = (d, t)
    return best[1] if best and best[0] <= max_distance else None


def _wires(curves: list[int], polys: dict) -> list[list[int]]:
    """The curves of a face grouped into wires: connected by shared end points."""
    ends = {c: (polys[c][0], polys[c][-1]) for c in curves if c in polys}
    left, out = set(ends), []
    while left:
        c0 = left.pop()
        wire, todo = [c0], [c0]
        while todo:
            c = todo.pop()
            for o in list(left):
                if min(np.linalg.norm(a - b) for a in ends[c] for b in ends[o]) < TOL:
                    left.discard(o)
                    wire.append(o)
                    todo.append(o)
        out.append(wire)
    return out


def _closed(wire, polys) -> bool:
    """Every end point of the wire meets another (or the curve closes on itself)."""
    pts = [p for c in wire for p in (polys[c][0], polys[c][-1])]
    for i, p in enumerate(pts):
        if not any(np.linalg.norm(p - q) < TOL for j, q in enumerate(pts) if j != i):
            return False
    return True


def _fit_plane(P):
    c = P.mean(axis=0)
    _, s, vt = np.linalg.svd(P - c, full_matrices=False)
    return c, vt[2], s


def _circle_mates(doc, c: int, polys) -> list[int] | None:
    """The edges on the clicked edge's circle (same centre, radius and plane, 0.1 mm), when they close it."""
    P = polys[c]
    if len(P) < 4:
        return None
    ctr, n, s = _fit_plane(P)
    if s[2] > 1e-4 or s[1] < 1e-3:                       # not flat, or straight
        return None
    u = P[0] - ctr
    u -= (u @ n) * n
    u /= np.linalg.norm(u)
    v = np.cross(n, u)
    q = np.c_[(P - ctr) @ u, (P - ctr) @ v]               # a circle through the points (least squares)
    A = np.c_[2 * q, np.ones(len(q))]
    sol = np.linalg.lstsq(A, (q ** 2).sum(1), rcond=None)[0]
    centre = ctr + sol[0] * u + sol[1] * v
    r = float(np.sqrt(sol[2] + sol[0] ** 2 + sol[1] ** 2))
    if np.ptp(np.linalg.norm(P - centre, axis=1)) > 1e-4:
        return None
    mates = []
    for t, Q in polys.items():
        if np.all(np.abs((Q - centre) @ n) < 1e-4) and np.all(np.abs(np.linalg.norm(Q - centre, axis=1) - r) < 1e-4):
            mates.append(t)
    return mates if c in mates and _closed(mates, polys) else None


def edge_loop(doc, point) -> dict | None:
    """The closed loop through the edge nearest `point` (m): dict(curves, points (m), centre, normal, area,
    diameter or 0), or None when no inner wire or circle holds it."""
    polys = _polys(doc)
    c = nearest_curve(doc, point)
    if c is None:
        return None
    fe = (getattr(doc, "display", None) or {}).get("face_edges", {})
    loop = None
    for f, curves in fe.items():
        face = doc.faces.get(int(f))
        if face is None or face.type != "Plane" or c not in curves:
            continue
        wires = [w for w in _wires(list(curves), polys) if _closed(w, polys)]
        if len(wires) < 2:
            continue
        ext = [np.ptp(np.vstack([polys[x] for x in w]), axis=0).max() for w in wires]
        outer = int(np.argmax(ext))
        hit = [w for i, w in enumerate(wires) if i != outer and c in w]
        if hit:
            loop = hit[0]
            break
    if loop is None:
        loop = _circle_mates(doc, c, polys)
    if not loop:
        return None
    P = np.vstack([polys[x] for x in loop])
    ctr, n, _ = _fit_plane(P)
    n = n * (1.0 if n[int(np.argmax(np.abs(n)))] > 0 else -1.0)   # the build's rule: dominant component positive
    u = np.cross(n, [1.0, 0, 0] if abs(n[0]) < 0.9 else [0, 1.0, 0])
    u /= np.linalg.norm(u)
    v = np.cross(n, u)
    q = np.c_[(P - ctr) @ u, (P - ctr) @ v]
    order = np.argsort(np.arctan2(q[:, 1], q[:, 0]))      # convex rims: in angular order round the centre
    q, P = q[order], P[order]
    area = 0.5 * abs(float(np.dot(q[:, 0], np.roll(q[:, 1], -1)) - np.dot(q[:, 1], np.roll(q[:, 0], -1))))
    r = np.linalg.norm(q - (q.min(0) + q.max(0)) / 2, axis=1)
    k = int(np.argmax(np.abs(n)))
    if abs(n[k]) > 0.999:                                 # an axis-aligned loop: the normal exactly on the axis
        n = np.eye(3)[k] * np.sign(n[k])
    return dict(curves=loop, points=P, centre=ctr, normal=n, area=area,
                diameter=2 * float(r.mean()) if np.ptp(r) < 0.04 * r.mean() else 0.0)


def _inside(mesh, p) -> bool:
    """p inside the closed triangle surface `mesh` (engine.definition.point_in_mesh)."""
    from ..engine.definition import point_in_mesh
    return point_in_mesh(mesh, p)


def in_solid(doc, p) -> bool:
    """p (m) inside the document's solid (its display surface, closed)."""
    d = getattr(doc, "display", None) or {}
    return bool(d.get("triangles") is not None and len(d.get("triangles", [])) and _inside(d, np.asarray(p, float)))


def side_of(build, p) -> str | None:
    """The current build's air space at p: an inside space's name, "Exterior" outside the cabinet, None in the
    solid or unknown."""
    if build is None:
        return None
    ext = None
    for r in build.regions:
        if r.get("exterior"):
            ext = r
            continue
        if _inside(r.get("mesh_closed") or r.get("mesh"), p):
            return r["name"]
    if ext is not None and _inside(ext.get("mesh_closed") or ext.get("mesh"), p):
        return ext["name"]
    return "Exterior" if ext is None or not (ext.get("mesh_closed") or ext.get("mesh")) else None


def same_normal(build, centre, n, size: float = 0.01):
    """The normal the build gives the loop at `centre`: a surface of the current build on the same loop (re-opened
    tool) keeps its normal, any other loop has its dominant component positive (geometry._cap_from_curves). A preview
    never shows the other side of a plane than the build that follows it (VM 11.11 R7). An edge loop on an envelope
    opening is no exception: the build takes it as an inner wire of an air face, dominant component positive, not the
    opening's outward normal (B-108: the arrow flipped when the build arrived on a cut-out in a -X panel)."""
    n = np.asarray(n, float)
    if build is None:
        return n
    tol = max(1e-3, 0.02 * size)
    for c in list((getattr(build, "surfaces", None) or {}).values()):
        cn, cc = c.get("normal"), c.get("centre")
        if cn is None or cc is None or np.asarray(cc, float).shape != (3,):
            continue
        cn = np.asarray(cn, float)
        if abs(float(np.dot(cn, n))) > 0.99 and float(np.linalg.norm(np.asarray(cc, float) - centre)) < tol:
            return n if float(np.dot(cn, n)) > 0 else -n
    return n


def outward_sign(doc, centre, n, probe: float = 0.003) -> int | None:
    """+1 or -1: the side of a surface at `centre` (normal n, m) whose straight line leaves the cabinet without
    meeting the solid, while the other side's meets it. None when both or neither do (an inner divider, free air)."""
    from ..engine.definition import segment_blocked
    d = getattr(doc, "display", None) or {}
    if d.get("triangles") is None or not len(d.get("triangles", [])):
        return None
    T = np.asarray(d["points"], float)[np.asarray(d["triangles"])]
    c, n = np.asarray(centre, float), np.asarray(n, float) / max(float(np.linalg.norm(n)), 1e-12)
    far = 2.0 * float(np.linalg.norm(T.reshape(-1, 3).max(0) - T.reshape(-1, 3).min(0))) + 1.0
    out = [not segment_blocked(T, c + s * n * probe, c + s * n * far, end_gap=0.0) for s in (1, -1)]
    return (1 if out[0] else -1) if out[0] != out[1] else None


def nearest_front(doc, centre, n) -> tuple[int | None, float, float]:
    """B-229: (sign, d+, d-) of engine.definition.nearest_wall_front on the document's solid. (None, inf, inf) without
    a solid."""
    from ..engine.definition import nearest_wall_front
    d = getattr(doc, "display", None) or {}
    if d.get("triangles") is None or not len(d.get("triangles", [])):
        return None, float("inf"), float("inf")
    T = np.asarray(d["points"], float)[np.asarray(d["triangles"])]
    return nearest_wall_front(T, centre, n)


def default_front(doc, centre, n, area=None, motor: dict | None = None) -> dict:
    """B-229: engine.driver_front.driver_front on the document's solid, its mirror planes kept on the document.
    motor: dict(diameter, length, offset) in m, or None. Without a solid: no answer."""
    from ..engine.driver_front import driver_front, skin_mirror_planes
    d = getattr(doc, "display", None) or {}
    if d.get("triangles") is None or not len(d.get("triangles", [])):
        return driver_front(None, centre, n)
    T = np.asarray(d["points"], float)[np.asarray(d["triangles"])]
    key = (len(T), tuple(np.round(T.reshape(-1, 3).min(0), 6)), tuple(np.round(T.reshape(-1, 3).max(0), 6)))
    kept = getattr(doc, "_mirror_planes", None)
    if kept is None or kept[0] != key:
        kept = (key, skin_mirror_planes(T))
        try:
            doc._mirror_planes = kept
        except AttributeError:
            pass
    return driver_front(T, centre, n, area, motor, kept[1])


def light_cap(window, point, probe: float = 0.003) -> dict | None:
    """A cap dict like the build's (area, centre, normal, plus, minus, method, mesh, separates), marked light, for the
    edge loop through `point` (m); None when the loop is not known without the build."""
    doc, b = getattr(window, "doc", None), getattr(window, "build", None)
    if doc is None:
        return None
    lp = edge_loop(doc, point)
    if lp is None:
        return None
    c, n = lp["centre"], same_normal(b, lp["centre"], lp["normal"], np.sqrt(lp["area"]))
    plus, minus = side_of(b, c + n * probe), side_of(b, c - n * probe)
    P = lp["points"]
    pts = np.vstack([c[None, :], P])                     # a fan from the centre: the cap drawn at once
    m = len(P)
    tris = np.array([[0, 1 + i, 1 + (i + 1) % m] for i in range(m)])
    return dict(light=True, method="edge", area=lp["area"], centre=c, normal=n, plus=plus or "?", minus=minus or "?",
                separates=bool(plus and minus and plus != minus), mesh=dict(points=pts, triangles=tris),
                diameter=lp["diameter"], curves=lp["curves"])
