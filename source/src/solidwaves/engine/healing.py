"""Assembly healing: a manufacturing STEP (panels cut with joint clearances, screw holes, parts that are not to be
simulated) made into the one closed solid a simulation needs. The STEP itself is left untouched.

check(step) lists what an assembly holds:
  * its bodies, each with a geometry fingerprint (volume, box centre) that survives a re-export with renumbered parts;
  * the open joints between different bodies: two faces of different bodies facing each other a little apart (a
    clearance cut for assembly, "faces"), or a panel's square-cut edge running just off a sloping panel ("edge");
  * the small round holes and slots: diameter, and whether each is a dead end or runs through, joining the air on
    its two sides. A hole running on into a hole of the next body is followed through it. A through-hole next to a
    driver cut-out (a round cut-out at least 50 mm across in the same body, the hole within its radius + 25 mm of
    its centre, outside it, level with it along its axis) is a frame screw hole: the driver's frame seals it, so it is
    filled like a dead end. A through-hole with an end in the outside air ("outside": the end outside the model's
    box, or every ray of a 45° cone round the hole's axis leaving the box without meeting a body) is a leak, filled
    too (the user, 2026-11-08); only holes between two inner spaces stay open unless fill_through.

heal(step, settings) writes the healed solid to the cache and returns its path with a report:
  1. bodies left out (matched by fingerprint);
  2. dead-end holes, frame screw holes and holes to the outside air up to hole_max filled (OpenCASCADE defeaturing;
     a through-hole between two inner spaces is left open unless fill_through), and on an assembly the corner
     reliefs of milled rebates (concave part-cylinders) squared off;
  3. joints up to glue_max glued, only between different bodies: a slab across each clearance between parallel
     faces, a square bead along each edge running at an angle to another body's face (clipped to the two parts'
     box), then the channels left where two clearances meet at a corner;
  4. slits running out of an outer face plugged, sealed pockets under 1 cm³ absorbed;
  5. sewn into one closed shell; when sewing loses the solid, the unsewn solid is kept.
A fuse that leaves the solid unsound (OCC's fuzzy booleans are brittle at one tolerance: "Broken Heaking", VM
2026-11-08, broke up at 0.01 mm and fused at 0.005) is undone and tried again at the other FUSE_TOLS.
Joints above glue_max are listed as left open. Each joint row carries where to draw it: a face joint the corners of
the overlap half way across (outline), an edge joint the ends of its run (ends).

Lengths in mm, volumes in mm³, as Gmsh reads a STEP. Proven on the user's COMPOUND5 (31 bodies: 168 clearances of
0.25-1.25 mm between parallel faces, square-cut edges off the sloping panels, 93 screw holes, 40 corner reliefs); the
prototype was validation/prototypes/geometry_prep/prepare_assembly.py.
Both functions run in their own Gmsh model and leave the session as they found it; app.jobs runs them in a worker.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import os
import tempfile
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

import gmsh
import numpy as np

SCHEMA = 6                  # bump when a report or the healed geometry changes meaning (old cache entries are ignored)
GAP_LIST_MAX = 3.0          # mm: joints wider than this are not joints (check lists up to here)
HOLE_LIST_MAX = 30.0        # mm: round holes up to this diameter are listed
CUTOUT_MIN = 50.0           # mm: a round cut-out at least this across is a driver's: through-holes round it are its
FRAME_REACH = 25.0          # frame's screw holes, up to this far (mm) outside the cut-out's edge
FRAME_LEVEL = 1.0           # mm: and level with it, their depth overlapping its depth along the axis (the same wall)
RELIEF_SPAN = 80.0          # degrees: a corner relief is a rounded inside corner at least this far round
FILL_STALL = 180.0          # s: one body's holes are given up when filling them takes longer (a stall guard)
FILL_START = 300.0          # s: the filling worker reads the assembly within this, else the filling runs in-process
POCKET_MAX = 1000.0         # mm³: sealed pockets below this are absorbed into the solid
TOL_BOOL = 0.01             # mm: fuzzy booleans, so fillers meet the panels within the CAD's own precision
FUSE_TOLS = (TOL_BOOL, 0.005, 0.001, 0.0, 0.02)   # mm: an unsound fuse is tried again at these, in this order
OUTSIDE_CONE = 45.0         # degrees: a hole's end is in the outside air when every ray of this cone escapes
SKIN = 0.2                  # mm: a boolean may move a solid's volume by its free-form faces' area times this. OCC's
                            # volume of a body with spline faces changes when a boolean splits them (B-379: the
                            # Portable 1 end cap, 87 000 mm² of spline faces, -8 to +7 cm³ per fuse)
PARALLEL_COS = np.cos(np.radians(0.5))
_CHECKS: dict = {}


@dataclass
class HealSettings:
    glue_max: float = 1.0           # mm: joints up to this are glued
    hole_max: float = 15.0          # mm: dead-end and frame screw holes up to this diameter are filled
    leave_out: list = field(default_factory=list)   # body fingerprints: dict(volume=mm³, centre=[mm])
    fill_through: bool = False      # through-holes between inner spaces filled too (frame screw holes and holes to
                                    # the outside air always are)

    def to_dict(self) -> dict:
        return dict(glue_max=float(self.glue_max), hole_max=float(self.hole_max),
                    leave_out=[fingerprint(f["volume"], f["centre"]) for f in self.leave_out],
                    fill_through=bool(self.fill_through))

    @classmethod
    def from_dict(cls, d: dict | None) -> HealSettings:
        d = dict(d or {})
        return cls(float(d.get("glue_max", 1.0)), float(d.get("hole_max", 15.0)), list(d.get("leave_out") or []),
                   bool(d.get("fill_through", False)))


def fingerprint(volume, centre) -> dict:
    """A body's identity by geometry: volume (mm³) and box centre (mm)."""
    return dict(volume=round(float(volume), 1), centre=[round(float(x), 2) for x in centre])


def same_body(fp: dict, body: dict, rel: float = 5e-3, dist: float = 1.0) -> bool:
    """Is `body` (a check report row) the body with fingerprint `fp`? Volume within 0.5 %, box centre within 1 mm."""
    v0, v1 = float(fp["volume"]), float(body["volume"])
    return abs(v1 - v0) <= rel * max(abs(v0), 1.0) and float(np.linalg.norm(np.subtract(fp["centre"], body["centre"]))) <= dist


# ---- the Gmsh session -----------------------------------------------------------------------------------------
@contextmanager
def _session(name: str):
    """A Gmsh model of our own: initialised and finalised here, or added to a running session and removed again
    (the options this module sets restored)."""
    own = not gmsh.isInitialized()
    if own:
        gmsh.initialize(readConfigFiles=False)
    prev = None if own else gmsh.model.getCurrent()
    keep = {k: gmsh.option.getNumber(k) for k in ("General.Terminal", "Geometry.ToleranceBoolean")}
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.model.add(name)
    try:
        yield gmsh.model.occ
    finally:
        if own:
            gmsh.finalize()
        else:
            try:
                gmsh.model.remove()
            except Exception:                            # noqa: BLE001 - the model may already be gone
                pass
            for k, v in keep.items():
                gmsh.option.setNumber(k, v)
            if prev:
                try:
                    gmsh.model.setCurrent(prev)
                except Exception:                        # noqa: BLE001
                    pass


def _import(occ, step_path) -> list[int]:
    occ.importShapes(str(step_path))
    occ.synchronize()
    return [t for _, t in gmsh.model.getEntities(3)]


def _bodies(occ, tags) -> list[dict]:
    out = []
    for t in tags:
        b = np.array(gmsh.model.getBoundingBox(3, t))
        v = occ.getMass(3, t)
        out.append(dict(body=int(t), volume=round(float(v), 1), centre=[round(float(x), 2) for x in (b[:3] + b[3:]) / 2],
                        size=[round(float(x), 2) for x in b[3:] - b[:3]], bbox=b))
    return out


def _public(rows: list[dict]) -> list[dict]:
    return [{k: v for k, v in r.items() if not k.startswith("_") and k != "bbox"} for r in rows]


def _inside(p, tags, boxes) -> bool:
    """Is point p (mm) inside one of the volumes `tags` (boxes: their bounding boxes, to skip the far ones)?"""
    p = [float(x) for x in p]
    for t in tags:
        b = boxes[t]
        if all(b[i] - 1e-6 <= p[i] <= b[i + 3] + 1e-6 for i in range(3)) and gmsh.model.isInside(3, t, p) > 0:
            return True
    return False


def _boxes(tags) -> dict:
    return {t: np.array(gmsh.model.getBoundingBox(3, t)) for t in tags}


# ---- planar faces and the joints between bodies -----------------------------------------------------------------
def _curve_points(c: int) -> np.ndarray:
    lo, hi = gmsh.model.getParametrizationBounds(1, c)
    return np.array(gmsh.model.getValue(1, c, [lo[0], (lo[0] + hi[0]) / 2, hi[0]])).reshape(-1, 3)


def _basis(n) -> np.ndarray:
    k = int(np.argmin(np.abs(n)))
    e = np.zeros(3)
    e[k] = 1.0
    e1 = np.cross(n, e)
    e1 /= np.linalg.norm(e1)
    return np.array([e1, np.cross(n, e1)])


def _planes(occ, bodies, owner=None) -> list[dict]:
    """The planar faces of the volumes `bodies`: unit normal (sign made canonical: largest component positive),
    plane offset, box, area and points along the boundary (curve ends and middles). `owner`: tag -> body number."""
    out, pts = [], {}
    for s in bodies:
        for _, f in gmsh.model.getBoundary([(3, s)], oriented=False):
            f = abs(f)
            if gmsh.model.getType(2, f) != "Plane":
                continue
            lo, hi = gmsh.model.getParametrizationBounds(2, f)
            uv = [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2]
            n = np.array(gmsh.model.getNormal(f, uv), float)
            n /= np.linalg.norm(n)
            if n[int(np.argmax(np.abs(n)))] < 0:
                n = -n
            p = np.array(gmsh.model.getValue(2, f, uv), float)
            P = []
            for _, c in gmsh.model.getBoundary([(2, f)], oriented=False):
                c = abs(c)
                if c not in pts:
                    pts[c] = _curve_points(c)
                P.append(pts[c])
            out.append(dict(body=(owner or {}).get(s, s), vol=s, face=f, n=n, c=float(n @ p),
                            bbox=np.array(gmsh.model.getBoundingBox(2, f)), area=occ.getMass(2, f),
                            pts=np.vstack(P) if P else p[None, :]))
    return out


def _overlap(a: dict, b: dict):
    """The overlap of two parallel faces seen along a's normal: (lo, hi) in a's plane basis, or None."""
    E = _basis(a["n"])
    A2, B2 = a["pts"] @ E.T, b["pts"] @ E.T
    lo = np.maximum(A2.min(axis=0), B2.min(axis=0))
    hi = np.minimum(A2.max(axis=0), B2.max(axis=0))
    return E, lo, hi


def _gap_at(a: dict, b: dict, E, q2):
    """Point on a's plane at q2 (a's basis), its distance t along a's normal to b's plane, the point on b's."""
    qa = E.T @ q2 + a["n"] * a["c"]
    den = float(b["n"] @ a["n"])
    t = (b["c"] - float(b["n"] @ qa)) / den
    return qa, t, qa + t * a["n"]


def _face_joints(recs: list[dict], dmax: float, solid_tags, boxes, min_overlap: float = 0.5, between_bodies: bool = True,
                 skip=None) -> list[dict]:
    """Pairs of parallel faces 1 um to dmax apart, overlapping by more than min_overlap mm both ways, with air
    between them where both faces are; of different bodies unless between_bodies is False. skip(a, b): pairs not to
    report. One row per pair."""
    if len(recs) < 2:
        return []
    N = np.array([r["n"] for r in recs])
    C = np.array([r["c"] for r in recs])
    B = np.array([r["bbox"] for r in recs])
    body = np.array([r["body"] for r in recs])
    I, J = np.triu_indices(len(recs), 1)
    ok = (np.einsum("ij,ij->i", N[I], N[J]) >= PARALLEL_COS) & (np.abs(C[I] - C[J]) < dmax + 1.0)
    if between_bodies:
        ok &= body[I] != body[J]
    I, J = I[ok], J[ok]
    ok = np.all(B[I, :3] - dmax <= B[J, 3:], axis=1) & np.all(B[J, :3] - dmax <= B[I, 3:], axis=1)
    I, J = I[ok], J[ok]
    out = []
    for i, j in zip(I, J):
        a, b = recs[i], recs[j]
        if skip is not None and skip(a, b):
            continue
        E, lo, hi = _overlap(a, b)
        if np.any(hi - lo <= min_overlap):
            continue
        mid, half = (lo + hi) / 2, (hi - lo) / 2
        found = None
        for f1, f2 in ((0, 0), (0.6, 0), (-0.6, 0), (0, 0.6), (0, -0.6), (0.6, 0.6), (-0.6, -0.6), (0.6, -0.6), (-0.6, 0.6)):
            qa, t, qb = _gap_at(a, b, E, mid + half * np.array([f1, f2]))
            if not (1e-3 < abs(t) < dmax):
                break
            if gmsh.model.isInside(2, a["face"], list(qa)) > 0 and gmsh.model.isInside(2, b["face"], list(qb)) > 0:
                found = (qa, t, qb)
                break
        sm, lg = (a, b) if a["area"] <= b["area"] else (b, a)
        if found is None:                                # a narrow strip the grid misses (B-379: the Portable 1 end
            found = _strip_probe(a, b, sm, dmax)         # cap's rim, 2.6 mm wide, 0.5 mm off the back panel)
        if found is None:
            continue
        qa, t, qb = found
        if _inside((qa + qb) / 2, solid_tags, boxes):     # material between them: two faces of one thin wall
            continue
        T = (lg["c"] - sm["pts"] @ lg["n"]) / float(lg["n"] @ sm["n"])     # each point of the smaller face to the
        reach = float(T[np.argmax(np.abs(T))])                              # larger face's plane
        outline = _outline(a, b, sm, E, float(t))
        out.append(dict(kind="faces", bodies=sorted({int(a["body"]), int(b["body"])}), gap=round(abs(float(t)), 3),
                        area=round(float(min(np.prod(hi - lo), sm["area"])), 1),
                        centre=[round(float(x), 2) for x in (qa + qb) / 2],
                        normal=[round(float(x), 4) for x in a["n"]], outline=outline, _small=sm["face"],
                        _vec=(reach * sm["n"]).tolist()))
    return out


def _strip_probe(a: dict, b: dict, sm: dict, dmax: float, n: int = 7):
    """Points of the smaller face itself (an n x n grid of its parameters, those on the face) carried across to the
    other face's plane: (point on a, distance a to b along a's normal, point on b) for the first one on both faces."""
    o = b if sm is a else a
    lo, hi = gmsh.model.getParametrizationBounds(2, sm["face"])
    den = float(o["n"] @ sm["n"])
    for fu in np.linspace(0.05, 0.95, n):
        for fv in np.linspace(0.05, 0.95, n):
            p = np.array(gmsh.model.getValue(2, sm["face"], [lo[0] + fu * (hi[0] - lo[0]), lo[1] + fv * (hi[1] - lo[1])]))
            if gmsh.model.isInside(2, sm["face"], list(p)) <= 0:
                continue
            t = (o["c"] - float(o["n"] @ p)) / den
            q = p + t * sm["n"]
            if 1e-3 < abs(t) < dmax and gmsh.model.isInside(2, o["face"], list(q)) > 0:
                return (p, t, q) if sm is a else (q, -t * float(a["n"] @ sm["n"]), p)
    return None


def _cylinders(bodies, owner=None, rmax: float = 500.0) -> list[dict]:
    """The cylinder faces of the volumes `bodies` up to rmax mm: axis point, axis, radius, axial range, box."""
    out = []
    for s in bodies:
        for _, f in gmsh.model.getBoundary([(3, s)], oriented=False):
            f = abs(f)
            if gmsh.model.getType(2, f) != "Cylinder":
                continue
            g = _round_face(f)
            if g is None or g["r"] > rmax:
                continue
            out.append(dict(body=(owner or {}).get(s, s), vol=s, face=f, c0=g["centre"], ax=g["axis"], r=float(g["r"]),
                            t=_axial_range(f, g["centre"], g["axis"]), mid=g["mid"],
                            bbox=np.array(gmsh.model.getBoundingBox(2, f))))
    return out


def _round_joints(cyls: list[dict], dmax: float, solid_tags, boxes) -> list[dict]:
    """Pairs of coaxial cylinder faces of different bodies 1 um to dmax apart in radius, overlapping along the axis,
    with air between them (a round notch round a round part, B-379: the Portable 1 back panel's notch, 0.2 mm round
    the end cap). One row per pair; _shell: what fills the gap (axis point, axis, inner and outer radius, axial range,
    the two faces' common box)."""
    out = []
    for a, b in itertools.combinations(cyls, 2):
        if a["body"] == b["body"] or abs(abs(float(a["ax"] @ b["ax"])) - 1) > 1e-4:
            continue
        gap = abs(a["r"] - b["r"])
        if not (1e-3 < gap < dmax):
            continue
        d = b["c0"] - a["c0"]
        if np.linalg.norm(d - float(d @ a["ax"]) * a["ax"]) > 0.05:
            continue
        if not (np.all(a["bbox"][:3] - dmax <= b["bbox"][3:]) and np.all(b["bbox"][:3] - dmax <= a["bbox"][3:])):
            continue
        tb = sorted(float((b["c0"] + x * b["ax"] - a["c0"]) @ a["ax"]) for x in b["t"])
        t0, t1 = max(a["t"][0], tb[0]), min(a["t"][1], tb[1])
        if t1 - t0 <= 0.5:
            continue
        sm, o = (a, b) if a["r"] <= b["r"] else (b, a)
        rad = sm["mid"] - sm["c0"] - float((sm["mid"] - sm["c0"]) @ sm["ax"]) * sm["ax"]
        rad /= max(np.linalg.norm(rad), 1e-12)
        axial = sm["c0"] + float((sm["mid"] - sm["c0"]) @ sm["ax"]) * sm["ax"]
        q = axial + o["r"] * rad
        if gmsh.model.isInside(2, o["face"], list(q)) <= 0:
            continue
        mid = axial + 0.5 * (sm["r"] + o["r"]) * rad
        if _inside(mid, solid_tags, boxes):
            continue
        box = np.r_[np.maximum(a["bbox"][:3], b["bbox"][:3]) - gap - 0.01, np.minimum(a["bbox"][3:], b["bbox"][3:]) + gap + 0.01]
        p0, p1 = a["c0"] + t0 * a["ax"], a["c0"] + t1 * a["ax"]
        r_mid = 0.5 * (sm["r"] + o["r"])
        out.append(dict(kind="round", bodies=sorted({int(a["body"]), int(b["body"])}), gap=round(gap, 3),
                        length=round(t1 - t0, 1), centre=[round(float(x), 2) for x in mid],
                        ends=[[round(float(x), 2) for x in p + r_mid * rad] for p in (p0, p1)],
                        _shell=(a["c0"], a["ax"], sm["r"], o["r"], (t0, t1), box)))
    return out


def _shell_pieces(occ, joints: list[dict]) -> list:
    """The pieces that fill round joints: the ring between the two radii over their common length, kept inside the
    two faces' common box."""
    made = []
    for j in joints:
        c0, ax, r0, r1, (t0, t1), box = j["_shell"]
        p = c0 + t0 * ax
        v = (t1 - t0) * ax
        outer = occ.addCylinder(*p, *v, r1)
        inner = occ.addCylinder(*p, *v, r0)
        ring, _ = occ.cut([(3, outer)], [(3, inner)])
        bx = occ.addBox(*box[:3], *(box[3:] - box[:3]))
        ring, _ = occ.intersect(ring, [(3, bx)])
        made += [x for x in ring if x[0] == 3]
    return made


def _least_rect_dir(P) -> np.ndarray:
    """The 2D direction of the smallest rectangle round the points P (n x 2): one of their convex hull's sides."""
    pts = sorted({(round(float(x), 6), round(float(y), 6)) for x, y in P})
    if len(pts) < 3:
        return np.array([1.0, 0.0])

    def half(seq):
        h = []
        for q in seq:
            while len(h) >= 2 and (h[-1][0] - h[-2][0]) * (q[1] - h[-2][1]) - (h[-1][1] - h[-2][1]) * (q[0] - h[-2][0]) <= 0:
                h.pop()
            h.append(q)
        return h
    hull = np.array(half(pts)[:-1] + half(pts[::-1])[:-1])
    best, out = None, np.array([1.0, 0.0])
    for i in range(len(hull)):
        e = hull[(i + 1) % len(hull)] - hull[i]
        n = np.linalg.norm(e)
        if n < 1e-9:
            continue
        u = e / n
        v = np.array([-u[1], u[0]])
        area = float(np.ptp(hull @ u) * np.ptp(hull @ v))
        if best is None or area < best:
            best, out = area, u
    return out


def _outline(a: dict, b: dict, sm: dict, E, t: float) -> list:
    """Where to draw a joint: the corners (mm) of the two faces' overlap, half way across, in the frame of the smaller
    face's least rectangle (a slanted strip stays a strip, not its bounding box)."""
    S2 = sm["pts"] @ E.T
    O2 = (b if sm is a else a)["pts"] @ E.T
    u = _least_rect_dir(S2)
    R = np.array([u, [-u[1], u[0]]])
    s2, o2 = S2 @ R.T, O2 @ R.T
    lo, hi = np.maximum(s2.min(axis=0), o2.min(axis=0)), np.minimum(s2.max(axis=0), o2.max(axis=0))
    if np.any(hi <= lo):
        lo, hi = s2.min(axis=0), s2.max(axis=0)
    off = a["n"] * (a["c"] + t / 2)
    return [[round(float(x), 2) for x in E.T @ (R.T @ np.array(q)) + off]
            for q in ((lo[0], lo[1]), (hi[0], lo[1]), (hi[0], hi[1]), (lo[0], hi[1]))]


def _edge_joints(occ, bodies, recs, dmax: float, step: float = 20.0) -> list[dict]:
    """Straight edges of one body running within dmax of a planar face of another body at an angle (a square-cut
    panel edge off a sloping panel: a wedge-shaped clearance). Edges whose own face is parallel to that face are
    left to the face joints. Per edge: samples every `step` mm with, per sample, the (distance, body) of each face
    near it."""
    by_body: dict = {}
    for r in recs:
        by_body.setdefault(r["vol"], []).append(r)
    normal = {r["face"]: r["n"] for r in recs}
    bb = {s: np.array(gmsh.model.getBoundingBox(3, s)) for s in bodies}

    def near(a, b, m):
        return all(a[i] - m <= b[i + 3] and b[i] - m <= a[i + 3] for i in range(3))
    out = []
    for sa in bodies:
        others = [sb for sb in bodies if sb != sa and near(bb[sa], bb[sb], dmax)]
        if not others:
            continue
        done = set()
        for _, e in gmsh.model.getBoundary(gmsh.model.getBoundary([(3, sa)], oriented=False), combined=False,
                                           oriented=False):
            e = abs(e)
            if e in done or gmsh.model.getType(1, e) != "Line":
                continue
            done.add(e)
            lo, hi = gmsh.model.getParametrizationBounds(1, e)
            a = np.array(gmsh.model.getValue(1, e, [lo[0]]))
            b = np.array(gmsh.model.getValue(1, e, [hi[0]]))
            L = float(np.linalg.norm(b - a))
            if L < 1e-6:
                continue
            u = (b - a) / L
            eb = np.r_[np.minimum(a, b), np.maximum(a, b)]
            own = [normal[g] for g in gmsh.model.getAdjacencies(1, e)[0] if g in normal]
            k = max(2, int(np.ceil(L / step)) + 1)
            ts = np.linspace(0, 1, k)
            P = a[None, :] + ts[:, None] * (b - a)[None, :]
            hits = [[] for _ in range(k)]
            d1 = None
            for sb in others:
                if not near(eb, bb[sb], dmax):
                    continue
                for r in by_body.get(sb, []):
                    n = r["n"]
                    if not near(eb, r["bbox"], dmax) or abs(float(n @ u)) > 0.2:
                        continue                          # the edge must run along the face
                    if any(abs(abs(float(n @ m)) - 1) < 1e-6 for m in own):
                        continue                          # parallel to one of the edge's own faces: a face joint
                    pl = np.abs(P @ n - r["c"])
                    if pl.min() >= dmax:
                        continue
                    if occ.getDistance(1, e, 2, r["face"])[0] >= dmax:
                        continue
                    for i in np.nonzero(pl < dmax)[0]:
                        q = occ.addPoint(*P[i])
                        di = occ.getDistance(0, q, 2, r["face"])[0]
                        occ.remove([(0, q)])
                        if 1e-3 < di < dmax:
                            hits[i].append((float(di), int(sb), r["face"]))
                            if d1 is None:
                                d1 = n - float(n @ u) * u
            if d1 is not None:
                d1 = d1 / np.linalg.norm(d1)
                out.append(dict(body=int(sa), edge=e, a=a, b=b, ts=ts, hits=hits, d1=d1, d2=np.cross(u, d1)))
    return out


def _edge_runs(edges, gmax: float, bb: dict, owner: dict, margin: float = 0.3) -> list[dict]:
    """Runs of an edge's samples within gmax of another body: one square prism (bead) each, half width the largest
    distance along the run + margin, clipped to the box of the parts it joins."""
    out = []
    for ed in edges:
        k = len(ed["ts"])
        need = np.array([max((d for d, _, _ in h if d < gmax), default=-1.0) for h in ed["hits"]])
        i = 0
        while i < k:
            if need[i] < 0:
                i += 1
                continue
            j = i
            while j + 1 < k and need[j + 1] >= 0:
                j += 1
            used = {ed["body"]} | {sb for h in ed["hits"][i:j + 1] for d, sb, _ in h if d < gmax}
            t0, t1 = max(0.0, ed["ts"][i] - 0.5 / (k - 1)), min(1.0, ed["ts"][j] + 0.5 / (k - 1))
            r = float(need[i:j + 1].max()) + margin
            a, b = ed["a"], ed["b"]
            box = np.r_[np.min([bb[x][:3] for x in used], axis=0), np.max([bb[x][3:] for x in used], axis=0)]
            others = sorted({owner.get(x, x) for x in used} - {owner.get(ed["body"], ed["body"])})
            out.append(dict(kind="edge", bodies=sorted({owner.get(ed["body"], ed["body"]), *others}),
                            gap=round(float(need[i:j + 1].max()), 3), length=round(float((t1 - t0) * np.linalg.norm(b - a)), 1),
                            centre=[round(float(x), 2) for x in a + (t0 + t1) / 2 * (b - a)],
                            ends=[[round(float(x), 2) for x in a + tt * (b - a)] for tt in (t0, t1)],
                            _prism=(a + t0 * (b - a) - r * ed["d1"] - r * ed["d2"], (t1 - t0) * (b - a), 2 * r * ed["d1"],
                                    2 * r * ed["d2"], box)))
            i = j + 1
    return out


# ---- holes ------------------------------------------------------------------------------------------------------
def _circle(P):
    a, b, c = P
    A, B = b - a, c - a
    cr = np.cross(A, B)
    if np.linalg.norm(cr) < 1e-12:
        return None, None
    ctr = a + (np.dot(B, B) * np.cross(cr, A) + np.dot(A, A) * np.cross(B, cr)) / (2 * np.dot(cr, cr))
    return ctr, float(np.linalg.norm(a - ctr))


def _round_face(f: int):
    """Axis point, unit axis, radius (the larger end's for a cone) and angular span of a cylinder or cone face."""
    lo, hi = gmsh.model.getParametrizationBounds(2, f)
    span = hi[0] - lo[0]
    us = lo[0] + np.array([0.1, 0.5, 0.9]) * span
    cs, rs = [], []
    for v in (lo[1] + 0.25 * (hi[1] - lo[1]), lo[1] + 0.75 * (hi[1] - lo[1])):
        P = np.array(gmsh.model.getValue(2, f, [x for u in us for x in (u, v)])).reshape(-1, 3)
        c, r = _circle(P)
        if c is None:
            return None
        cs.append(c)
        rs.append(r)
    ax = cs[1] - cs[0]
    if np.linalg.norm(ax) < 1e-9:
        return None
    ax /= np.linalg.norm(ax)
    if gmsh.model.getType(2, f) == "Cone":       # the radii at the face's two ends
        r_end = []
        for v in (lo[1], hi[1]):
            P = np.array(gmsh.model.getValue(2, f, [x for u in us for x in (u, v)])).reshape(-1, 3)
            c, r = _circle(P)
            r_end.append(r if r is not None else 0.0)
        r = max(r_end)
    else:
        r = float(np.mean(rs))
    mid = np.array(gmsh.model.getValue(2, f, [us[1], (lo[1] + hi[1]) / 2]))
    return dict(centre=cs[0], axis=ax, r=r, span=span, mid=mid)


def _holes(occ, bodies, list_max: float, boxes: dict) -> tuple[list[dict], list[dict]]:
    """Round holes and slots up to list_max mm across, per body, and the corner reliefs (concave part-cylinders that
    are neither: a milled rebate's dog-bones, a notch's round end).
    A hole: coaxial concave cylinders and cones (a counterbore, the hole, a drill point) whose ring is complete at
    one radius. A slot: two concave half-cylinders, parallel and level, joined by a straight wall on each side.
    Each keeps its round faces and its flat faces (a counterbore's step, a flat bottom, a slot's walls)."""
    holes, reliefs = [], []
    for s in bodies:
        conc = {}
        for _, f in gmsh.model.getBoundary([(3, s)], oriented=False):
            f = abs(f)
            if gmsh.model.getType(2, f) not in ("Cylinder", "Cone"):
                continue
            fb = np.array(gmsh.model.getBoundingBox(2, f))
            if sorted(fb[3:] - fb[:3])[1] > list_max + 1e-6:
                continue
            g = _round_face(f)
            if g is None or 2 * g["r"] > list_max + 1e-6:
                continue
            c = g["centre"] + float((g["mid"] - g["centre"]) @ g["axis"]) * g["axis"]
            q = g["mid"] + min(0.2, 0.5 * g["r"]) * (c - g["mid"]) / max(np.linalg.norm(c - g["mid"]), 1e-12)
            if gmsh.model.isInside(3, s, [float(x) for x in q]) > 0:
                continue                                  # convex: a boss, a rounded edge
            g["bbox"] = fb
            g["t"] = _axial_range(f, g["centre"], g["axis"])
            g["cone"] = gmsh.model.getType(2, f) == "Cone"
            conc[f] = g
        if not conc:
            continue
        # coaxial faces, touching along the axis: one group
        fs = list(conc)
        parent = {f: f for f in fs}

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x
        for f1, f2 in itertools.combinations(fs, 2):
            a, b = conc[f1], conc[f2]
            if abs(abs(float(a["axis"] @ b["axis"])) - 1) > 1e-4:
                continue
            d = b["centre"] - a["centre"]
            if np.linalg.norm(d - float(d @ a["axis"]) * a["axis"]) > 0.05:
                continue
            ta = a["t"]
            tb = tuple(sorted(float((x - a["centre"]) @ a["axis"]) for x in (b["centre"] + b["t"][0] * b["axis"],
                                                                              b["centre"] + b["t"][1] * b["axis"])))
            if tb[0] <= ta[1] + 0.1 and ta[0] <= tb[1] + 0.1:
                parent[find(f2)] = find(f1)
        groups: dict = {}
        for f in fs:
            groups.setdefault(find(f), []).append(f)
        full, part = [], []
        for g in groups.values():
            spans: dict = {}
            for f in g:
                key = (conc[f]["cone"], round(conc[f]["r"], 2))
                spans[key] = spans.get(key, 0.0) + conc[f]["span"]
            (full if max(spans.values()) > 2 * np.pi - 0.05 else part).append(g)
        for g in full:
            holes.append(_hole_row(s, g, conc, [conc[g[0]]["centre"]], "hole"))
        # slots: two half-cylinders, parallel, level, the same radius, a straight wall on each side between them
        used = set()
        halves = [g for g in part if len(g) == 1 and not conc[g[0]]["cone"] and abs(conc[g[0]]["span"] - np.pi) < 0.05]
        for g1, g2 in itertools.combinations(halves, 2):
            f1, f2 = g1[0], g2[0]
            if f1 in used or f2 in used:
                continue
            a, b = conc[f1], conc[f2]
            if abs(a["r"] - b["r"]) > 0.01 or abs(abs(float(a["axis"] @ b["axis"])) - 1) > 1e-4:
                continue
            d = b["centre"] - a["centre"]
            along = float(d @ a["axis"])
            ta = a["t"]
            tb = (b["t"][0] + along, b["t"][1] + along) if float(a["axis"] @ b["axis"]) > 0 else (along - b["t"][1], along - b["t"][0])
            if abs(ta[0] - tb[0]) > 0.1 or abs(ta[1] - tb[1]) > 0.1:
                continue
            w = np.cross(a["axis"], d)
            if np.linalg.norm(w) < 1e-6:
                continue
            w /= np.linalg.norm(w)
            walls = _adjacent_planes(f1) & _adjacent_planes(f2)
            if sum(1 for p in walls if abs(float(_plane_normal(p) @ w)) > 0.999) < 2:
                continue
            used |= {f1, f2}
            cs = [a["centre"], b["centre"] - along * a["axis"]]
            holes.append(_hole_row(s, [f1, f2], conc, cs, "slot", walls=walls))
        others = [t for t in boxes if t != s]
        for g in part:
            rest = [f for f in g if f not in used and _relief(conc[f], others, boxes)]
            if rest:
                reliefs.append(dict(body=int(s), faces=rest))
    return holes, reliefs


def _relief(g: dict, others, boxes) -> bool:
    """Is this concave part-cylinder a corner relief: a rounded inside corner at least RELIEF_SPAN round, with
    another body in the corner (the part fitted into the cut-out: its axis inside that body half way along)? A
    rounded corner with air in it is the design's own shape, a brace window or a blend, and stays (B-379: the
    Portable 1 front's 8 and 15 mm blends were squared off, and OCC's defeaturing of them never ended)."""
    if g["cone"] or g["span"] < np.radians(RELIEF_SPAN):
        return False
    p = g["centre"] + 0.5 * (g["t"][0] + g["t"][1]) * g["axis"]
    return _inside(p, others, boxes)


def _axial_range(f: int, c0, ax) -> tuple:
    lo, hi = gmsh.model.getParametrizationBounds(2, f)
    t = [float((np.array(gmsh.model.getValue(2, f, [u, v])) - c0) @ ax)
         for u in (lo[0], (lo[0] + hi[0]) / 2) for v in (lo[1], hi[1])]
    return (min(t), max(t))


def _adjacent_planes(f: int) -> set:
    out = set()
    for _, e in gmsh.model.getBoundary([(2, f)], oriented=False):
        for g in gmsh.model.getAdjacencies(1, abs(e))[0]:
            if int(g) != f and gmsh.model.getType(2, int(g)) == "Plane":
                out.add(int(g))
    return out


def _hole_row(s: int, fs: list, conc: dict, lines: list, kind: str, walls=()) -> dict:
    """A hole's report row with what the probes and the filling need: axis point _c0, axis _ax, depth range _t, radius
    _r, axis lines _lines, round faces _round and all its faces _faces (round, flat bottom and steps, slot walls)."""
    ax = conc[fs[0]]["axis"]
    cs = np.array(lines, float)
    c0 = cs.mean(axis=0)
    rmax = max(conc[f]["r"] for f in fs)
    rb = np.r_[np.min([conc[f]["bbox"][:3] for f in fs], axis=0), np.max([conc[f]["bbox"][3:] for f in fs], axis=0)]
    flat = set(walls)
    for f in fs:
        for p in _adjacent_planes(f):
            pb = np.array(gmsh.model.getBoundingBox(2, p))
            if abs(float(_plane_normal(p) @ ax)) > 0.999 and np.all(pb[:3] >= rb[:3] - 1e-2) and np.all(pb[3:] <= rb[3:] + 1e-2):
                flat.add(p)
    tt = []
    for f in fs:
        g = conc[f]
        off = float((g["centre"] - c0) @ ax)
        tt += [g["t"][0] + off, g["t"][1] + off]
    for p in flat:
        tt += [float((v - c0) @ ax) for v in _face_vertices(p)]
    t0, t1 = min(tt), max(tt)
    width = float(np.linalg.norm(cs[0] - cs[-1])) if len(cs) > 1 else 0.0
    return dict(body=int(s), kind=kind, diameter=round(2 * rmax, 2), length=round(2 * rmax + width, 2),
                depth=round(t1 - t0, 2), centre=[round(float(x), 2) for x in c0 + (t0 + t1) / 2 * ax],
                axis=[round(float(x), 4) for x in ax], _c0=c0, _ax=ax, _t=(t0, t1), _r=rmax, _lines=cs,
                _round=list(fs), _faces=list(fs) + sorted(flat))


def _plane_normal(f: int) -> np.ndarray:
    lo, hi = gmsh.model.getParametrizationBounds(2, f)
    n = np.array(gmsh.model.getNormal(f, [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2]), float)
    return n / np.linalg.norm(n)


def _face_vertices(f: int) -> list:
    out = []
    for _, p in gmsh.model.getBoundary([(2, f)], combined=False, oriented=False, recursive=True):
        out.append(np.array(gmsh.model.getValue(0, abs(p), [])))
    return out


def _in_hole(p, h) -> bool:
    d = p - h["_c0"]
    t = float(d @ h["_ax"])
    if not (h["_t"][0] - 1e-6 <= t <= h["_t"][1] + 1e-6):
        return False
    rad = d - t * h["_ax"]
    # distance to the hole's axis segment (a slot: between its two axis lines)
    L = h["_lines"]
    if len(L) == 2:
        a, b = L[0] - h["_c0"], L[1] - h["_c0"]
        a, b = a - (a @ h["_ax"]) * h["_ax"], b - (b @ h["_ax"]) * h["_ax"]
        ab = b - a
        s = float(np.clip((rad - a) @ ab / max(ab @ ab, 1e-12), 0, 1))
        return float(np.linalg.norm(rad - (a + s * ab))) < h["_r"]
    return float(np.linalg.norm(rad)) < h["_r"]


def _cutouts(bodies, min_d: float = CUTOUT_MIN) -> list[dict]:
    """The round cut-outs at least min_d mm across (a driver's), per body: concave cylinders or cones on one axis
    whose ring is complete at one radius (one face, or several at the same level: OCC splits a full cylinder in
    halves). Rows: body, centre (a point on the axis), axis, r (mm), t (its depth range along the axis from centre)."""
    out = []
    for s in bodies:
        ring: list[dict] = []
        for _, f in gmsh.model.getBoundary([(3, s)], oriented=False):
            f = abs(f)
            if gmsh.model.getType(2, f) not in ("Cylinder", "Cone"):
                continue
            fb = np.array(gmsh.model.getBoundingBox(2, f))
            if max(fb[3:] - fb[:3]) < 0.5 * min_d:
                continue
            g = _round_face(f)
            if g is None or 2 * g["r"] < min_d - 1e-6:
                continue
            c = g["centre"] + float((g["mid"] - g["centre"]) @ g["axis"]) * g["axis"]
            q = g["mid"] + min(0.2, 0.5 * g["r"]) * (c - g["mid"]) / max(np.linalg.norm(c - g["mid"]), 1e-12)
            if gmsh.model.isInside(3, s, [float(x) for x in q]) > 0:
                continue                                  # convex: a round panel, a boss
            for r in ring:
                d = g["centre"] - r["centre"]
                if (abs(abs(float(g["axis"] @ r["axis"])) - 1) < 1e-4 and abs(g["r"] - r["r"]) < 0.05
                        and np.linalg.norm(d - float(d @ r["axis"]) * r["axis"]) < 0.05):
                    t = _axial_range(f, r["centre"], r["axis"])
                    if t[0] <= r["t"][1] + 0.1 and r["t"][0] <= t[1] + 0.1:   # not a cut-out further along the axis
                        r["span"] += g["span"]
                        r["t"] = (min(r["t"][0], t[0]), max(r["t"][1], t[1]))
                        break
            else:
                ring.append(dict(body=int(s), centre=g["centre"], axis=g["axis"], r=float(g["r"]), span=g["span"],
                                 t=_axial_range(f, g["centre"], g["axis"])))
        out += [r for r in ring if r["span"] > 2 * np.pi - 0.05]
    return out


def _frame_hole(h: dict, cutouts) -> bool:
    """Is this hole a driver's frame screw hole: in a body with a round cut-out, parallel to its axis, within the
    cut-out's radius + FRAME_REACH of its centre and outside it, level with it (its depth along the axis overlapping
    the cut-out's: a hole in another wall of the body, behind the driver, is not one)?"""
    for c in cutouts:
        if c["body"] != h["body"] or abs(float(h["_ax"] @ c["axis"])) < 0.99:
            continue
        lo, hi = sorted(float((h["_c0"] + t * h["_ax"] - c["centre"]) @ c["axis"]) for t in h["_t"])
        if lo > c["t"][1] + FRAME_LEVEL or hi < c["t"][0] - FRAME_LEVEL:
            continue
        d = h["_c0"] - c["centre"]
        rad = float(np.linalg.norm(d - float(d @ c["axis"]) * c["axis"]))
        if c["r"] < rad <= c["r"] + FRAME_REACH:
            return True
    return False


def _classify(holes: list[dict], solid_tags, boxes, glue_max: float, hole_max: float, cutouts=()) -> None:
    """Dead end or through: probe the hole's axis just past each end (past a glued clearance). An end is closed by a
    body, or by a hole of another body that will be filled (a screw hole running on into a pilot hole). A
    through-hole round a driver cut-out (`cutouts`) is a frame screw hole ("frame"), filled like a dead end; one with
    an end in the outside air ("outside") is a leak, filled too."""
    reach = glue_max + 0.5
    bb = np.array([boxes[t] for t in solid_tags if t in boxes])
    env = np.r_[bb[:, :3].min(axis=0), bb[:, 3:].max(axis=0)] if len(bb) else None
    for h in holes:
        h["_ends"] = [h["_c0"] + (h["_t"][0] - reach) * h["_ax"], h["_c0"] + (h["_t"][1] + reach) * h["_ax"]]
        h["_solid"] = [_inside(p, solid_tags, boxes) for p in h["_ends"]]
        h["_near_cutout"] = _frame_hole(h, cutouts)
        h["_out"] = bool(env is not None and not any(h["_solid"]) and not h["_near_cutout"]
                         and any(_to_outside(p, sg * h["_ax"], solid_tags, boxes, env)
                                 for p, sg in zip(h["_ends"], (-1.0, 1.0))))
    for _ in range(4):
        changed = False
        filled = [g for g in holes if (g.get("through") is False or g.get("frame") or g.get("outside"))
                  and g["diameter"] <= hole_max + 1e-6]
        for h in holes:
            closed = [h["_solid"][i] or any(g is not h and g["body"] != h["body"] and _in_hole(p, g) for g in filled)
                      for i, p in enumerate(h["_ends"])]
            through = not any(closed)
            frame = through and h["_near_cutout"]
            outside = through and not frame and h["_out"]
            if h.get("through") != through or h.get("frame") != frame or h.get("outside") != outside:
                h["through"], h["frame"], h["outside"] = through, frame, outside
                changed = True
        if not changed:
            break


def _cone(d, half_deg: float, n: int = 8) -> list:
    """The axis d and n rays at half_deg round it (unit vectors)."""
    d = np.asarray(d, float) / np.linalg.norm(d)
    a = np.cross(d, [1.0, 0, 0] if abs(d[0]) < 0.9 else [0, 1.0, 0])
    a /= np.linalg.norm(a)
    b = np.cross(d, a)
    c, s = np.cos(np.radians(half_deg)), np.sin(np.radians(half_deg))
    return [d] + [c * d + s * (np.cos(k * 2 * np.pi / n) * a + np.sin(k * 2 * np.pi / n) * b) for k in range(n)]


def _seg_box(p, q, box, pad: float = 0.5) -> bool:
    """Does the segment p-q cross the box (grown by pad)?"""
    lo, hi = box[:3] - pad, box[3:] + pad
    d = q - p
    t0, t1 = 0.0, 1.0
    for k in range(3):
        if abs(d[k]) < 1e-12:
            if p[k] < lo[k] or p[k] > hi[k]:
                return False
            continue
        a, b = sorted(((lo[k] - p[k]) / d[k], (hi[k] - p[k]) / d[k]))
        t0, t1 = max(t0, a), min(t1, b)
        if t0 > t1:
            return False
    return True


def _to_outside(p, d, solid_tags, boxes, env) -> bool:
    """Is the air at p (a hole's end, the hole running on along d) the outside air: p outside the model's box, or each
    ray of a cone round d leaving the box without meeting a body (a hole between two inner spaces sees a wall)?
    The rays are OCC lines tested by distance and removed again; the Gmsh model is not touched."""
    p = np.asarray(p, float)
    if np.any(p < env[:3] - 1e-6) or np.any(p > env[3:] + 1e-6):
        return True
    occ = gmsh.model.occ
    L = float(np.linalg.norm(env[3:] - env[:3])) + 10.0
    for u in _cone(d, OUTSIDE_CONE):
        q = p + L * u
        near = [t for t in solid_tags if t in boxes and _seg_box(p, q, boxes[t])]
        if not near:
            continue
        a, b = occ.addPoint(*p), occ.addPoint(*q)
        ln = occ.addLine(a, b)
        try:
            hit = any(0 <= occ.getDistance(1, ln, 3, t)[0] < 1e-6 for t in near)
        finally:
            occ.remove([(1, ln)], recursive=True)
        if hit:
            return False
    return True


# ---- check ------------------------------------------------------------------------------------------------------
def check(step_path, progress=None) -> dict:
    """What an assembly holds: bodies, open joints between different bodies, small holes (see the module docstring).
    Memoised by the file's content (in this process and in the cache folder)."""
    from .extract_jobs import step_digest
    from .memo import persistent
    key = step_digest(step_path)
    if key not in _CHECKS:
        _CHECKS[key] = persistent(f"heal-check-v{SCHEMA}", step_path, lambda: _check(step_path, progress))
    return _CHECKS[key]


def cached_check(step_path) -> dict | None:
    """check()'s report when it is known already (this process, or the cache folder), else None: no Gmsh work."""
    from .extract_jobs import step_digest
    from .memo import peek
    key = step_digest(step_path)
    if key not in _CHECKS:
        rep = peek(f"heal-check-v{SCHEMA}", step_path)
        if rep is None:
            return None
        _CHECKS[key] = rep
    return _CHECKS[key]


def _check(step_path, progress=None) -> dict:
    say = progress or (lambda t: None)
    t0 = time.time()
    with _session("solidwaves-heal-check") as occ:
        say("Checking the assembly: bodies")
        tags = _import(occ, step_path)
        bodies = _bodies(occ, tags)
        boxes = _boxes(tags)
        joints = []
        if len(tags) > 1:
            say(f"Checking the assembly: joints between {len(tags)} bodies")
            recs = _planes(occ, tags)
            joints = _face_joints(recs, GAP_LIST_MAX, tags, boxes)
            joints += _edge_runs(_edge_joints(occ, tags, recs, GAP_LIST_MAX), GAP_LIST_MAX, boxes, {})
            joints += _round_joints(_cylinders(tags), GAP_LIST_MAX, tags, boxes)
        say("Checking the assembly: holes")
        holes, reliefs = _holes(occ, tags, HOLE_LIST_MAX, boxes)
        d = HealSettings()
        _classify(holes, tags, boxes, d.glue_max, d.hole_max, _cutouts(tags))
    rep = dict(schema=SCHEMA, bodies=_public(bodies), joints=_public(_sort_joints(joints)), holes=_public(holes),
               reliefs=len(reliefs), seconds=round(time.time() - t0, 2))
    rep["summary"] = summary(rep)
    return rep


def _sort_joints(js):
    return sorted(js, key=lambda j: (j["bodies"], j["kind"], j["gap"]))


def summary(rep: dict) -> str:
    """Two sentences at most: '31 bodies, 300 open joints of 0.25-1.25 mm. 117 holes: 93 dead ends, 16 frame screw
    holes, 6 to the outside, 2 through-holes.' (through-holes: the others, between two inner spaces); a kind with
    none is left out."""
    out = f"{len(rep['bodies'])} bod{'y' if len(rep['bodies']) == 1 else 'ies'}, "
    js = rep.get("joints", [])
    if js:
        g = [j["gap"] for j in js]
        rng = f"{min(g):g} mm" if min(g) == max(g) else f"{min(g):g}-{max(g):g} mm"
        out += f"{len(js)} open joint{'s' if len(js) != 1 else ''} of {rng}."
    else:
        out += "no open joints."
    hs = rep.get("holes", [])
    if hs:
        fr = sum(1 for h in hs if h.get("frame"))
        ou = sum(1 for h in hs if h.get("outside"))
        th = sum(1 for h in hs if h.get("through")) - fr - ou
        de = len(hs) - th - fr - ou
        kinds = [(de, "dead end", "dead ends"), (fr, "frame screw hole", "frame screw holes"),
                 (ou, "to the outside", "to the outside"), (th, "through-hole", "through-holes")]
        out += (f" {len(hs)} hole{'s' if len(hs) != 1 else ''}: "
                + ", ".join(f"{n} {one if n == 1 else many}" for n, one, many in kinds if n) + ".")
    return out


def fills(h: dict, s: HealSettings) -> bool:
    """Does healing with settings s fill this hole (a check or heal report row)? Dead ends, frame screw holes and
    holes to the outside air up to hole_max; through-holes between two inner spaces too with fill_through."""
    return ((s.fill_through or not h.get("through") or bool(h.get("frame")) or bool(h.get("outside")))
            and float(h["diameter"]) <= s.hole_max + 1e-6)


def needs_healing(rep: dict) -> bool:
    """An assembly to heal: open joints between its bodies (holes alone are no reason to ask)."""
    return bool(rep.get("joints"))


# ---- heal -------------------------------------------------------------------------------------------------------
def healed_path(step_path, settings: HealSettings | None = None) -> Path:
    """Where heal() keeps the healed STEP of this file with these settings (the cache folder, else a temp folder)."""
    from .extract_jobs import step_digest
    from .memo import cache_dir
    s = settings or HealSettings()
    key = hashlib.sha1(json.dumps(dict(v=SCHEMA, step=step_digest(step_path), s=s.to_dict()), sort_keys=True).encode()).hexdigest()
    root = cache_dir("healed") or Path(tempfile.gettempdir()) / "solidwaves-healed"
    root.mkdir(parents=True, exist_ok=True)
    return root / f"{Path(step_path).stem}-{key[:16]}.step"


def heal(step_path, settings: HealSettings | dict | None = None, progress=None, dst=None) -> tuple[str, dict]:
    """The healed solid of an assembly STEP: (path of the healed STEP, report). Kept in the cache by file content
    and settings; a second call returns the cached file. `dst`: write there instead (not cached)."""
    s = settings if isinstance(settings, HealSettings) else HealSettings.from_dict(settings)
    out = Path(dst) if dst else healed_path(step_path, s)
    rep_path = out.with_suffix(".json")
    if dst is None and out.exists() and rep_path.exists():
        try:
            rep = json.loads(rep_path.read_text(encoding="utf-8"))
            if rep.get("schema") == SCHEMA:
                rep["cached"] = True
                return str(out), rep
        except Exception:                                # noqa: BLE001 - a damaged entry is healed again
            pass
    rep = _heal(step_path, s, out, progress)
    try:
        tmp = rep_path.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps(rep, indent=1), encoding="utf-8")
        os.replace(tmp, rep_path)
    except OSError:
        pass
    return str(out), rep


def _fuse_all(occ, extra=()):
    vols = [x for x in gmsh.model.getEntities(3)]
    tools = vols[1:] + list(extra)
    if tools:
        occ.fuse(vols[:1], tools)
        occ.synchronize()
    occ.removeAllDuplicates()
    occ.synchronize()
    _drop_degenerate(occ)


def _drop_degenerate(occ, eps: float = 1e-2) -> None:
    """Volumes of no size left by a boolean (two beads meeting at an edge: a 0.1 mm sliver of zero volume)."""
    bad = [(3, t) for _, t in gmsh.model.getEntities(3) if abs(occ.getMass(3, t)) < eps]
    if bad:
        occ.remove(bad, recursive=True)
        occ.synchronize()


def _free_form_area() -> float:
    """The area (mm²) of the model's free-form faces, those OCC's volume integral is least exact on."""
    occ = gmsh.model.occ
    return float(sum(occ.getMass(2, f) for _, f in gmsh.model.getEntities(2)
                     if gmsh.model.getType(2, f) not in ("Plane", "Cylinder", "Cone", "Sphere", "Torus")))


def _state(occ):
    v = [occ.getMass(3, t) for _, t in gmsh.model.getEntities(3)]
    return len(v), float(sum(v)), (min(v) if v else 0.0)


class _Guard:
    """A checkpoint of the model (a BREP file): a step that leaves the solid unsound (more volumes, a negative
    volume, volume lost or more added than its pieces hold) is undone by reading the checkpoint back."""

    def __init__(self):
        fd, self.path = tempfile.mkstemp(suffix=".brep")
        os.close(fd)

    def save(self, occ):
        gmsh.write(self.path)
        self.n, self.v, _ = _state(occ)
        self.skin = SKIN * _free_form_area()

    def sound(self, occ, added: float) -> bool:
        """After a fuse: no negative volume, no more volumes than before (pieces left apart, at most what was added
        and each tiny next to the solid, are dropped), the volume within its bounds: a union holds no more than its
        parts, give or take a sealed pocket it closes, faces the fuzzy booleans move by up to TOL_BOOL and OCC's volume of
        free-form faces (SKIN)."""
        _drop_degenerate(occ)
        vols = sorted(((occ.getMass(3, t), t) for _, t in gmsh.model.getEntities(3)), reverse=True)
        if not vols or vols[-1][0] <= 0:
            return False
        keep = max(self.n, 1)
        if len(vols) > keep:
            extra = vols[keep:]
            if sum(v for v, _ in extra) > max(added, 1.0) or any(v > 1e-3 * vols[0][0] for v, _ in extra):
                return False
            occ.remove([(3, t) for _, t in extra], recursive=True)
            occ.synchronize()
            vols = vols[:keep]
        v = sum(x for x, _ in vols)
        return (self.v - max(1.0, 1e-4 * self.v) - self.skin <= v
                <= self.v + added + POCKET_MAX + max(1.0, 1e-5 * self.v) + self.skin)

    def restore(self):
        name = gmsh.model.getCurrent()
        gmsh.model.remove()
        gmsh.model.add(name)
        gmsh.model.occ.importShapes(self.path)
        gmsh.model.occ.synchronize()

    def close(self):
        try:
            os.remove(self.path)
        except OSError:
            pass


def _set_tol(tol: float) -> None:
    gmsh.option.setNumber("Geometry.ToleranceBoolean", float(tol))


def _fuse_retried(occ, guard: _Guard, attempt, tols=FUSE_TOLS):
    """attempt() fuses into the solid saved in the guard and returns the volume it adds; an unsound result is undone
    and attempt() run again at the next boolean tolerance of `tols`. Returns the tolerance that worked, or None (the
    model as the guard saved it). The tolerance is TOL_BOOL again afterwards."""
    try:
        for tol in tols:
            _set_tol(tol)
            try:
                added = attempt()
                if guard.sound(occ, added):
                    return tol
            except Exception:                            # noqa: BLE001 - undone below
                pass
            guard.restore()
        return None
    finally:
        _set_tol(TOL_BOOL)


def _guarded(occ, guard: _Guard, build, items: list, bisect: bool = True, tols=FUSE_TOLS) -> list:
    """Fuse the pieces build(items) makes into the solid under the guard; when that leaves it unsound at every
    tolerance of `tols`, undo and try the halves (bisect, at TOL_BOOL), down to single pieces (every tolerance
    again). Returns the items that could not be fused."""
    if not items:
        return []
    guard.save(occ)

    def attempt():
        pieces = build(items)
        occ.synchronize()
        added = sum(abs(occ.getMass(3, t)) for _, t in pieces)
        _fuse_all(occ, pieces)
        return added
    if _fuse_retried(occ, guard, attempt, tols) is not None:
        return []
    if not bisect or len(items) == 1:
        return list(items)
    h = len(items) // 2
    return sum((_guarded(occ, guard, build, part, tols=FUSE_TOLS if len(part) == 1 else (TOL_BOOL,))
                for part in (items[:h], items[h:])), [])


def _bead_pieces(occ, beads: list) -> list:
    made = []
    for j in beads:
        p0, v, w1, w2, box = j["_prism"]
        q = occ.addPoint(*p0)
        ln = [x for x in occ.extrude([(0, q)], *v) if x[0] == 1]
        s2 = [x for x in occ.extrude(ln, *w1) if x[0] == 2]
        v3 = [x for x in occ.extrude(s2, *w2) if x[0] == 3]
        # kept inside the box of the parts it joins: a bead along an edge in an outer face would stand out of that
        # face (COMPOUND5: 0.5 mm above the mouth's rim, the mouth no longer flat)
        corners = np.array([p0 + a * v + b * w1 + c * w2 for a in (0, 1) for b in (0, 1) for c in (0, 1)])
        if np.any(corners < box[:3] - 1e-6) or np.any(corners > box[3:] + 1e-6):
            bx = occ.addBox(*box[:3], *(box[3:] - box[:3]))
            v3, _ = occ.intersect(v3, [(3, bx)])
        made += [x for x in v3 if x[0] == 3]
    return made


def _heal(step_path, s: HealSettings, out: Path, progress=None) -> dict:
    say = progress or (lambda t: None)
    t_start = time.time()
    g = float(s.glue_max)
    rep = dict(schema=SCHEMA, source=str(step_path), settings=s.to_dict(), notes=[])
    guard = _Guard()
    try:
        _heal_in(step_path, s, out, say, g, rep, guard)
    finally:
        guard.close()
    rep["path"] = str(out)
    rep["seconds"] = round(time.time() - t_start, 1)
    return rep


def _heal_in(step_path, s: HealSettings, out: Path, say, g: float, rep: dict, guard) -> None:
    with _session("solidwaves-heal") as occ:
        gmsh.option.setNumber("Geometry.ToleranceBoolean", TOL_BOOL)
        say("Healing: reading the assembly")
        tags = _import(occ, step_path)
        bodies = _bodies(occ, tags)
        rep["bodies"] = len(bodies)
        # 1 bodies left out
        out_tags, found = [], []
        for fp in s.leave_out:
            hit = next((b for b in bodies if same_body(fp, b) and b["body"] not in out_tags), None)
            if hit is not None:
                out_tags.append(hit["body"])
            found.append(dict(fingerprint=fingerprint(fp["volume"], fp["centre"]), body=None if hit is None else hit["body"]))
        rep["left_out"] = found
        if out_tags:
            occ.remove([(3, t) for t in out_tags], recursive=True)
            occ.synchronize()
        tags = [t for t in tags if t not in out_tags]
        if not tags:
            raise ValueError("every body is left out")
        owner = {t: t for t in tags}                     # volume tag -> the body number it came from
        multi = len(tags) > 1
        # 2 holes: dead ends and frame screw holes filled, other through-holes left open (unless fill_through);
        #   corner reliefs squared on an assembly
        boxes = _boxes(tags)
        holes, reliefs = _holes(occ, tags, max(HOLE_LIST_MAX, s.hole_max), boxes)
        _classify(holes, tags, boxes, g, s.hole_max, _cutouts(tags))
        fill = [h for h in holes if fills(h, s)]
        opened = [dict(h, reason="above the diameter limit" if h["diameter"] > s.hole_max + 1e-6 else "through")
                  for h in holes if not fills(h, s)]
        rel = [r for r in reliefs if multi]
        if fill or rel:
            say(f"Healing: filling {len(fill)} hole{'s' if len(fill) != 1 else ''}")
        failed, done_rel, late = _fill_bounded(step_path, out_tags, owner, fill, rel, say)
        rep["holes_filled"] = _public([h for i, h in enumerate(fill) if i not in failed and i not in late])
        rep["holes_open"] = _public(opened + [dict(h, reason="could not be filled") for i, h in enumerate(fill) if i in failed]
                                    + [dict(h, reason="filling took too long") for i, h in enumerate(fill) if i in late])
        for b in sorted({fill[i]["body"] for i in late}):
            n = sum(1 for i in late if fill[i]["body"] == b)
            rep["notes"].append(f"{n} hole{'s' if n != 1 else ''} in body {b} left open. Filling stopped after "
                                f"{FILL_STALL:g} s.")
        rep["reliefs"] = done_rel
        tags = [t for _, t in gmsh.model.getEntities(3)]
        boxes = _boxes(tags)
        glued, left = [], []
        if multi:
            # 3 joints between different bodies
            say("Healing: finding the joints")
            recs = _planes(occ, tags, owner)
            fj = _face_joints(recs, max(GAP_LIST_MAX, g), tags, boxes)
            edges = _edge_joints(occ, tags, recs, max(GAP_LIST_MAX, g))
            bb = {t: boxes[t] for t in tags}
            ej = _edge_runs(edges, max(GAP_LIST_MAX, g), bb, owner)
            beads = _edge_runs(edges, g, bb, owner)
            rj = _round_joints(_cylinders(tags, owner), max(GAP_LIST_MAX, g), tags, boxes)
            glued = [j for j in fj if j["gap"] <= g] + [j for j in rj if j["gap"] <= g] + beads
            left = [j for j in fj if j["gap"] > g] + [j for j in rj if j["gap"] > g]
            left += [j for j in ej if j["gap"] > g]          # an edge wider than glue_max somewhere along it
            say(f"Healing: gluing {len(glued)} joint{'s' if len(glued) != 1 else ''}")
            slabs = []
            for j in fj:
                if j["gap"] <= g:
                    cp = occ.copy([(2, j["_small"])])
                    slabs += [x for x in occ.extrude(cp, *j["_vec"]) if x[0] == 3]
            slabs += _shell_pieces(occ, [j for j in rj if j["gap"] <= g])
            occ.synchronize()
            own_planes = recs
            guard.save(occ)
            added = sum(abs(occ.getMass(3, t)) for _, t in slabs)
            first = [True]

            def attempt():                               # the slabs are in the checkpoint: after an undo, fuse all
                pieces, first[0] = (slabs if first[0] else []), False
                _fuse_all(occ, pieces)
                return added
            tol = _fuse_retried(occ, guard, attempt)
            if tol is None:
                raise RuntimeError("the joints could not be glued. The solid broke up at every tolerance tried.")
            rep["fuse_tolerance"] = tol
            if tol != TOL_BOOL:
                rep["notes"].append(f"joints glued with a tolerance of {tol:g} mm instead of {TOL_BOOL:g} mm")
            # the channels left where two clearances meet at a corner: walls of the joined solid facing each other
            # across less than glue_max, not both of one body
            say("Healing: corner channels")
            channels = 0
            for _ in range(3):
                sol = [t for _, t in gmsh.model.getEntities(3)]
                found = _face_joints(_planes(occ, sol), g, sol, _boxes(sol), min_overlap=0.05, between_bodies=False,
                                     skip=lambda a, b: _one_body(a, own_planes) & _one_body(b, own_planes))
                if not found:
                    break
                bad = _guarded(occ, guard, lambda js: [x for j in js for x in occ.extrude(occ.copy([(2, j["_small"])]),
                                                                                           *j["_vec"]) if x[0] == 3],
                               found, bisect=False)
                if bad:
                    rep["notes"].append(f"{len(found)} corner channels could not be filled")
                    break
                channels += len(found)
            rep["corner_channels"] = channels
            if beads:
                say(f"Healing: {len(beads)} edge bead{'s' if len(beads) != 1 else ''}")
                bad = _guarded(occ, guard, lambda js: _bead_pieces(occ, js), beads)
                if bad:
                    ids = {id(b) for b in bad}
                    glued = [j for j in glued if id(j) not in ids]
                    left += [dict(j, reason="could not be glued") for j in bad]
            # 4 slits running out of an outer face, then sealed pockets
            say("Healing: slits and pockets")
            rep["slits_plugged"] = _plug_slits(occ, guard, g, {owner[t]: boxes[t] for t in tags})
            rep["pockets_absorbed"] = _absorb_pockets(occ, guard)
        else:
            rep["corner_channels"] = rep["slits_plugged"] = rep["pockets_absorbed"] = 0
        rep["glued"] = _public(_sort_joints(glued))
        rep["open"] = _public(_sort_joints(left))
        # 5 one closed shell
        say("Healing: sewing the solid")
        rep["sewn"] = _sew(occ)
        vols = gmsh.model.getEntities(3)
        if len(vols) > 1:
            _fuse_all(occ)
            vols = gmsh.model.getEntities(3)
        rep["solids"] = len(vols)
        rep["volume"] = round(float(sum(occ.getMass(3, t) for _, t in vols)), 1)
        say("Healing: writing the healed STEP")
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_name(f"{out.stem}.{os.getpid()}.tmp.step")
        gmsh.write(str(tmp))
        os.replace(tmp, out)


def _one_body(face: dict, recs: list[dict]) -> set:
    """The original bodies whose planar face holds this face of the joined solid (empty for a filler's face)."""
    n, c = face["n"], face["c"]
    out = set()
    for r in recs:
        if abs(float(r["n"] @ n)) < 1 - 1e-6 or abs(r["c"] - c) > 1e-3:
            continue
        if np.all(face["bbox"][:3] >= r["bbox"][:3] - 1e-2) and np.all(face["bbox"][3:] <= r["bbox"][3:] + 1e-2):
            out.add(r["body"])
    return out if len(out) == 1 else set()


def _defeature(occ, tags, owner, fill, reliefs):
    """Fill holes and square corner reliefs, per body: OCC defeaturing of all their faces at once (a hole's round and
    flat faces, a relief's round face); a hole still open after it (its middle not solid) is retried alone, then
    plugged (a cylinder per axis line over the hole's depth, a slot's middle as a prism, fused). Returns the ids of
    the holes that could not be filled and the number of reliefs squared."""
    failed, n_rel = set(), 0
    per = {}
    for h in fill:
        per.setdefault(h["body"], []).append(("hole", h))
    for r in reliefs:
        per.setdefault(r["body"], []).append(("relief", r))
    for body, items in per.items():
        cur = next((t for t, b in owner.items() if b == body), None)
        if cur is None:
            continue
        faces = sorted({f for k, it in items for f in (it["_faces"] if k == "hole" else it["faces"])})
        try:
            cur = _apply(occ, owner, cur, lambda v: occ.defeature([v], faces))
            n_rel += sum(1 for k, _ in items if k == "relief")
        except Exception:                                # noqa: BLE001 - hole by hole below
            pass
        for k, h in items:
            if k != "hole" or _filled(cur, h):
                continue
            now = _current_faces(occ, cur, h)
            for make in ((lambda v: occ.defeature([v], now[1])) if now else None,
                         (lambda v: occ.defeature([v], now[0])) if now else None,
                         lambda v: _plug(occ, v, h)):
                if make is None:
                    continue
                try:
                    cur = _apply(occ, owner, cur, make)
                except Exception:                        # noqa: BLE001 - the next way
                    continue
                if _filled(cur, h):
                    break
            else:
                failed.add(id(h))
    return failed, n_rel


def _fill_bounded(step_path, out_tags, owner, fill, rel, say) -> tuple[set, int, set]:
    """_defeature in a worker process, body by body, so that a body OCC never finishes (B-379: the defeaturing of a
    curved end cap ran for hours) is given up after FILL_STALL s: its holes stay open, the other bodies are filled.
    The worker reads the assembly as _heal_in did (the same tags) and the model here is replaced by its result.
    Returns the indices into `fill` that could not be filled, the reliefs squared and the indices given up on.
    Without a worker process (none can be started) the filling runs here, without a bound."""
    if not fill and not rel:
        return set(), 0, set()
    bodies = sorted({h["body"] for h in fill} | {r["body"] for r in rel})
    late_bodies: set = set()
    n = len(fill)
    while True:
        todo = [b for b in bodies if b not in late_bodies]
        late = {i for i, h in enumerate(fill) if h["body"] in late_bodies}
        if not todo:
            return set(), 0, late
        res = _fill_in_worker(step_path, out_tags, todo, fill, rel, say, n)
        if res is None:                                  # no worker: here, unbounded
            ids = {id(h): i for i, h in enumerate(fill)}
            keep = [h for h in fill if h["body"] in todo]
            failed, n_rel = _defeature(gmsh.model.occ, list(owner), owner, keep, [r for r in rel if r["body"] in todo])
            return {ids[x] for x in failed}, n_rel, late
        if res[0] == "late":
            late_bodies.add(res[1])
            continue
        _, brep, vols, failed, n_rel = res
        _replace_model(brep, vols, owner)
        return set(failed), n_rel, late


def _fill_in_worker(step_path, out_tags, todo, fill, rel, say, n):
    """Run _fill_worker on the bodies `todo`; ("done", brep, vols, failed, reliefs), ("late", body) when a body took
    longer than FILL_STALL s, or None when no worker could be started."""
    import multiprocessing as mp
    import queue as _queue
    fd, brep = tempfile.mkstemp(suffix=".brep")
    os.close(fd)
    try:
        ctx = mp.get_context("spawn")
        q = ctx.Queue()
        items = [dict(h, _i=i) for i, h in enumerate(fill) if h["body"] in todo]
        proc = ctx.Process(target=_fill_worker, args=(q, str(step_path), list(out_tags), list(todo), items,
                                                      [r for r in rel if r["body"] in todo], brep), daemon=True)
        proc.start()
    except Exception:                                    # noqa: BLE001 - filled here instead
        os.remove(brep)
        return None
    body, wait = None, FILL_START
    try:
        while True:
            try:
                msg = q.get(timeout=wait)
            except _queue.Empty:
                if body is None:                         # the worker never started on a body
                    return None
                return ("late", body)
            if msg[0] == "body":
                body, wait = msg[1], FILL_STALL
                say(f"Healing: filling {n} hole{'s' if n != 1 else ''}, {msg[2]} done")
            elif msg[0] == "done":
                return ("done", brep, msg[1], msg[2], msg[3])
            else:                                        # the worker failed: filled here instead
                return None
    finally:
        if proc.is_alive():
            proc.kill()
        proc.join(5)


def _replace_model(brep: str, vols: list, owner: dict) -> None:
    """Read the filling worker's model in place of this one; owner follows each volume by its centre of mass."""
    name = gmsh.model.getCurrent()
    gmsh.model.remove()
    gmsh.model.add(name)
    gmsh.model.occ.importShapes(brep)
    gmsh.model.occ.synchronize()
    try:
        os.remove(brep)
    except OSError:
        pass
    owner.clear()
    cs = np.array([c for _, c in vols], float).reshape(-1, 3)
    for _, t in gmsh.model.getEntities(3):
        c = np.array(gmsh.model.occ.getCenterOfMass(3, t))
        owner[t] = int(vols[int(np.argmin(np.linalg.norm(cs - c, axis=1)))][0]) if len(cs) else t


def _fill_worker(q, step_path, out_tags, todo, fill, rel, brep):
    """The filling in a worker process: ("body", body, holes done) before each body, then ("done", [(body, centre of
    mass)] per volume, the failed holes' _i, reliefs squared) with the model written to `brep`, or ("error", text).
    It ends when the process that started it ends."""
    import multiprocessing as mp
    import threading
    parent = mp.parent_process()
    if parent is not None:
        def watch():
            from multiprocessing.connection import wait
            wait([parent.sentinel])
            os._exit(1)
        threading.Thread(target=watch, daemon=True).start()
    try:
        stall = os.environ.get("SOLIDWAVES_TEST_FILL_STALL_BODY")   # tests: this body never finishes
        with _session("solidwaves-heal-fill") as occ:
            gmsh.option.setNumber("Geometry.ToleranceBoolean", TOL_BOOL)
            tags = _import(occ, step_path)
            if out_tags:
                occ.remove([(3, t) for t in out_tags], recursive=True)
                occ.synchronize()
            owner = {t: t for t in tags if t not in out_tags}
            failed, n_rel, done = [], 0, 0
            for b in todo:
                q.put(("body", b, done))
                if stall and int(stall) == b:
                    time.sleep(1e6)
                hs = [h for h in fill if h["body"] == b]
                bad, k = _defeature(occ, list(owner), owner, hs, [r for r in rel if r["body"] == b])
                failed += [h["_i"] for h in hs if id(h) in bad]
                n_rel += k
                done += len(hs)
            vols = [(owner.get(t, t), list(occ.getCenterOfMass(3, t))) for _, t in gmsh.model.getEntities(3)]
            gmsh.write(brep)
        q.put(("done", vols, failed, n_rel))
    except Exception as ex:                              # noqa: BLE001 - the caller fills in its own process
        q.put(("error", _error_text(ex)))


def _apply(occ, owner, cur: int, op) -> int:
    """Run a boolean on volume `cur`; returns the volume's new tag (owner follows it)."""
    res = op(cur)
    occ.synchronize()
    new = [t for d, t in res if d == 3]
    if not new:
        raise RuntimeError("the body was lost")
    _retag(owner, cur, res)
    return new[0]


def _filled(vol: int, h: dict) -> bool:
    p = h["_c0"] + (h["_t"][0] + h["_t"][1]) / 2 * h["_ax"]
    return gmsh.model.isInside(3, vol, [float(x) for x in p]) > 0


def _current_faces(occ, vol: int, h: dict):
    """The hole's (round, all) faces on the volume as it is now (tags change when a body is rebuilt)."""
    hs, _ = _holes(occ, [vol], 2 * h["_r"] + 1.0, _boxes([vol]))
    for g in hs:
        if float(np.linalg.norm(g["_c0"] - h["_c0"] - ((g["_c0"] - h["_c0"]) @ h["_ax"]) * h["_ax"])) < 0.05 \
                and abs(abs(float(g["_ax"] @ h["_ax"])) - 1) < 1e-4:
            return g["_round"], g["_faces"]
    return None


def _plug(occ, vol: int, h: dict):
    """Fuse a plug into the hole: a cylinder per axis line over the hole's depth (a slot: and the prism between)."""
    t0, t1 = h["_t"]
    ax, r = h["_ax"], h["_r"]
    parts = []
    for c in h["_lines"]:
        c = c - float((c - h["_c0"]) @ ax) * ax + t0 * ax
        parts.append((3, occ.addCylinder(*c, *((t1 - t0) * ax), r)))
    if len(h["_lines"]) == 2:
        a, b = (h["_lines"][i] - float((h["_lines"][i] - h["_c0"]) @ ax) * ax + t0 * ax for i in (0, 1))
        w = np.cross(ax, b - a)
        w = r * w / np.linalg.norm(w)
        q = occ.addPoint(*(a - w))
        ln = [x for x in occ.extrude([(0, q)], *(b - a)) if x[0] == 1]
        sf = [x for x in occ.extrude(ln, *(2 * w)) if x[0] == 2]
        parts += [x for x in occ.extrude(sf, *((t1 - t0) * ax)) if x[0] == 3]
    return occ.fuse([(3, vol)], parts)[0]


def _retag(owner: dict, old: int, res) -> None:
    new = [t for d, t in res if d == 3]
    if new and new[0] != old:
        owner[new[0]] = owner.pop(old, old)


def _outside_air(occ, margin: float):
    """The air in the model's box grown by margin: (pieces, box), the solid kept."""
    sol = [t for _, t in gmsh.model.getEntities(3)]
    b = np.array(gmsh.model.getBoundingBox(-1, -1))
    env = occ.addBox(*(b[:3] - margin), *(b[3:] - b[:3] + 2 * margin))
    air, _ = occ.cut([(3, env)], [(3, t) for t in sol], removeObject=True, removeTool=False)
    occ.synchronize()
    return [t for d, t in air if d == 3], b


def _plug_slits(occ, guard: _Guard, g: float, body_boxes: dict) -> int:
    """Slits narrower than g running out of an outer face of the model's box between two bodies: a plug 20 mm deep
    at the outer face."""
    guard.save(occ)
    air, b = _outside_air(occ, 0.0)
    boxes = []
    for t in air:
        for _, f in gmsh.model.getBoundary([(3, t)], oriented=False):
            fb = np.array(gmsh.model.getBoundingBox(2, abs(f)))
            for k in range(3):
                for side, val in ((-1, b[k]), (1, b[k + 3])):
                    if abs(fb[k] - val) < 0.05 and abs(fb[k + 3] - val) < 0.05:
                        ext = [fb[i + 3] - fb[i] for i in range(3) if i != k]
                        if max(ext) >= g:
                            continue
                        near = sum(1 for bx in body_boxes.values()
                                   if np.all(bx[:3] - g <= fb[3:]) and np.all(fb[:3] <= bx[3:] + g))
                        if near < 2:                          # a slit in one body: its own feature
                            continue
                        lo, hi = fb[:3] - 0.1, fb[3:] + 0.1
                        if side < 0:
                            lo[k], hi[k] = val, val + 20.0
                        else:
                            lo[k], hi[k] = val - 20.0, val
                        boxes.append((lo, hi))
    occ.remove([(3, t) for t in air], recursive=True)
    occ.synchronize()
    if not guard.sound(occ, 0.0):
        guard.restore()
    bad = _guarded(occ, guard, lambda bs: [(3, occ.addBox(*lo, *(hi - lo))) for lo, hi in bs], boxes, bisect=False)
    return len(boxes) - len(bad)


def _absorb_pockets(occ, guard: _Guard) -> int:
    """Sealed pockets under POCKET_MAX (trapped clearance) become solid."""
    guard.save(occ)
    m = 5.0
    air, b = _outside_air(occ, m)
    pockets, rest = [], []
    for t in air:
        bb = np.array(gmsh.model.getBoundingBox(3, t))
        outer = np.allclose(bb[:3], b[:3] - m, atol=0.5) and np.allclose(bb[3:], b[3:] + m, atol=0.5)
        (pockets if (not outer and occ.getMass(3, t) < POCKET_MAX) else rest).append(t)
    if rest:
        occ.remove([(3, t) for t in rest], recursive=True)
        occ.synchronize()
    if not pockets:
        if not guard.sound(occ, 0.0):
            guard.restore()
        return 0
    added = sum(occ.getMass(3, t) for t in pockets)
    try:
        _fuse_all(occ)
        if guard.sound(occ, added):
            return len(pockets)
    except Exception:                                    # noqa: BLE001 - undone below
        pass
    guard.restore()
    return 0


def _sew(occ) -> bool:
    """Sew the solid's faces into one closed shell (the pieces added can leave an edge split on one side and whole on
    the other: the air's surface mesh is then open there). When sewing loses the solid or part of it (COMPOUND5 with its
    beads), the unsewn solid is read back."""
    before = [t for _, t in gmsh.model.getEntities(3)]
    v0 = sum(occ.getMass(3, t) for t in before)
    fd, keep = tempfile.mkstemp(suffix=".brep")
    os.close(fd)
    try:
        gmsh.write(keep)
        try:
            occ.healShapes(gmsh.model.getEntities(3), tolerance=1e-3, fixDegenerated=True, fixSmallEdges=True,
                           fixSmallFaces=True, sewFaces=True, makeSolids=True)
            occ.synchronize()
            after = [t for _, t in gmsh.model.getEntities(3)]
            v1 = sum(occ.getMass(3, t) for t in after)
            ok = bool(after) and len(after) <= len(before) and abs(v1 - v0) <= 1e-3 * abs(v0)
        except Exception:                                # noqa: BLE001 - read back below
            ok = False
        if not ok:
            name = gmsh.model.getCurrent()
            gmsh.model.remove()
            gmsh.model.add(name)
            gmsh.model.occ.importShapes(keep)
            gmsh.model.occ.synchronize()
        return ok
    finally:
        try:
            os.remove(keep)
        except OSError:
            pass


# ---- worker processes -------------------------------------------------------------------------------------------
def _error_text(ex: Exception) -> str:
    """The text a worker reports: healing's own RuntimeError as its message, anything else with its class name."""
    return str(ex) if type(ex) is RuntimeError and str(ex) else f"{type(ex).__name__}: {ex}"


def check_worker(q, step_path):
    """check() in a worker process: ("progress", text) ... ("done", report) or ("error", text) on queue q."""
    try:
        q.put(("done", check(step_path, progress=lambda t: q.put(("progress", t)))))
    except Exception as ex:                              # noqa: BLE001 - reported in the window
        q.put(("error", _error_text(ex)))


def heal_worker(q, step_path, settings_dict):
    """heal() in a worker process: ("progress", text) ... ("done", (path, report)) or ("error", text)."""
    try:
        q.put(("done", heal(step_path, HealSettings.from_dict(settings_dict), progress=lambda t: q.put(("progress", t)))))
    except Exception as ex:                              # noqa: BLE001 - reported in the window
        q.put(("error", _error_text(ex)))


__all__ = ["HealSettings", "cached_check", "check", "check_worker", "fills", "fingerprint", "heal", "heal_worker", "healed_path",
           "needs_healing", "same_body", "summary"]
