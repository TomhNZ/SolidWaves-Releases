"""The default front of a driver with inside air on both sides (B-229, the user 2.12), in one priority order.

The Driver tool asks this for a new driver only. A stored front is never changed, and Flip driver overrides the
default. The order, first answer wins:

1. Exterior. A side that faces the outside is the front. The tool decides this before it calls here: this module is
   only asked when both sides are inside air.
2. Motor fit. The motor proxy sits behind the rear side. A side where it does not fit cannot be the rear, so when the
   proxy fits on one side only, the other side is the front. "Does not fit": the cylinder meets a wall (a port, a
   panel), meets the design's mirror plane (the other driver's motor is there, step 3), or leaves the model's box.
   Sampled with rays: the axis, 16 radial rays at three depths, 16 rays along the rim. A wall that cuts less than
   2 % of the radius can pass between them. Skipped without a proxy, with a sealed rear, or when it fits on both
   sides or on neither.
3. Nearest wall. From the surface's centre along its normal, both ways: the side whose wall is nearer is the front.
   A mirror plane of the design counts as a wall where the ray crosses it first (the user, 2.12, Skhorn): the air
   beyond it is the mirror image, the other driver's. The plane counts only where the skin round the driver has its
   mirror image, a twin cut-out, and not for a driver that is its own mirror image, one whose cut-out the plane runs
   through.
4. No answer. No wall on either side, or a tie: the tool's older rules decide (the last driver's sides, the + side).
   A tie is a difference the driver's own panel can turn. The surface may lie on either face of the cut-out or
   between them. Moving it by s through the panel changes the difference d+ - d- by 2 s, so when some position
   in the panel gives the other answer, the rule gives none. The panel's depth is measured at the cut-out's rim.
   Bandpass_box's middle divider, 282 mm both ways, is a tie.

Distances are in m, along the surface's normal from its centre. `tris` is the solid's skin, (n, 3, 3) in m: the
document's display triangles in the tool.
"""
from __future__ import annotations

import numpy as np

from .definition import wall_distance

MIRROR_SHARE = 0.9          # share of test lines a mirror plane must map onto themselves, as paths.mirror_planes
MIRROR_GRID = 14            # test lines per side of the box, along each axis
MOTOR_RAYS = 16             # rays round the motor proxy


def _edge_side(p, q, i, j, y, z):
    """Which side of the edges p-q (projected on axes i, j) the point (y, z) lies: the sign of the cross product."""
    return (q[:, i] - p[:, i]) * (z - p[:, j]) - (q[:, j] - p[:, j]) * (y - p[:, i])


def skin_mirror_planes(tris, grid: int = MIRROR_GRID, share: float = MIRROR_SHARE) -> list[tuple[int, float, float]]:
    """Mirror planes x[k] = c of the solid: [(k, c, matched share)]. A mirror plane passes through the box's centre.
    Lines along axis k on a grid across the box cross the skin, and the crossings of a symmetric solid mirror onto
    each other within 2 mm + 0.2 % of the model's size. The plane holds when that is so on `share` of the lines that
    meet the solid."""
    tris = np.asarray(tris, float)
    if tris is None or not len(tris):
        return []
    P = tris.reshape(-1, 3)
    lo, hi = P.min(0), P.max(0)
    span = hi - lo
    tol = 0.002 + 0.002 * float(span.max())
    A, B, C = tris[:, 0], tris[:, 1], tris[:, 2]
    nrm = np.cross(B - A, C - A)
    out = []
    for k in range(3):
        if span[k] < 1e-6:
            continue
        i, j = [x for x in range(3) if x != k]
        c = 0.5 * float(lo[k] + hi[k])
        lo_i, hi_i, lo_j, hi_j = tris[:, :, i].min(1), tris[:, :, i].max(1), tris[:, :, j].min(1), tris[:, :, j].max(1)
        usable = np.abs(nrm[:, k]) > 1e-15
        lines = matched = 0
        for a in range(grid):
            y = lo[i] + span[i] * (a + 0.5731) / grid          # off the grid of round numbers: no edge grazed
            for b in range(grid):
                z = lo[j] + span[j] * (b + 0.4483) / grid
                m = usable & (lo_i <= y) & (hi_i >= y) & (lo_j <= z) & (hi_j >= z)
                if not m.any():
                    continue
                a2, b2, c2, n2 = A[m], B[m], C[m], nrm[m]
                w1, w2, w3 = (_edge_side(a2, b2, i, j, y, z), _edge_side(b2, c2, i, j, y, z),
                              _edge_side(c2, a2, i, j, y, z))
                inside = ((w1 >= 0) & (w2 >= 0) & (w3 >= 0)) | ((w1 <= 0) & (w2 <= 0) & (w3 <= 0))
                if not inside.any():
                    continue
                nn, pa = n2[inside], a2[inside]
                x = np.sort(pa[:, k] - (nn[:, i] * (y - pa[:, i]) + nn[:, j] * (z - pa[:, j])) / nn[:, k])
                x = x[np.r_[True, np.diff(x) > 1e-7]]
                lines += 1
                if np.max(np.abs(np.sort(2 * c - x) - x)) <= tol:
                    matched += 1
        if lines and matched / lines >= share:
            out.append((k, c, matched / lines))
    return out


def _basis(a):
    a = np.asarray(a, float)
    t = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = np.cross(a, t)
    u /= np.linalg.norm(u)
    return u, np.cross(a, u)


def panel_depth(tris, centre, normal, area: float | None) -> tuple[float, float]:
    """(t+, t-): how far the driver's own panel reaches from the surface's plane on its + and - side, m. Rays in the
    surface's plane, 1 mm to either side of it, find the cut-out's bore within 1.5 times the radius of the surface's
    area. 1 mm behind the bore, in the material, rays along the normal meet the panel's two faces. The median of 16
    probes. (0, 0) where no panel is found, and material deeper than the radius is no baffle (a duct's side wall).
    Only the skin near the cut-out is searched: every distance used is within 2.5 radii of the centre."""
    c, n = np.asarray(centre, float), np.asarray(normal, float) / max(float(np.linalg.norm(normal)), 1e-12)
    rho0 = np.sqrt(max(float(area or 0.0), 0.0) / np.pi)
    if rho0 <= 0:
        return 0.0, 0.0
    u, v = _basis(n)
    T = np.asarray(tris, float)
    lo, hi = c - 2.5 * rho0 - 0.01, c + 2.5 * rho0 + 0.01
    T = T[np.all(T.max(1) >= lo, axis=1) & np.all(T.min(1) <= hi, axis=1)]
    if not len(T):
        return 0.0, 0.0
    got = []
    for s in (0.001, -0.001):
        o = c + s * n
        for th in np.linspace(0.0, 2 * np.pi, 8, endpoint=False):
            d = np.cos(th) * u + np.sin(th) * v
            rho = wall_distance(T, o, d)
            if not np.isfinite(rho) or rho > 1.5 * rho0:
                continue                                 # over the panel's face, not into the bore
            q = o + (rho + 0.001) * d                    # just behind the bore, in the panel's material
            tp, tm = wall_distance(T, q, n) + s, wall_distance(T, q, -n) - s
            if np.isfinite(tp) and np.isfinite(tm) and tp + tm <= rho0:
                got.append((max(tp, 0.0), max(tm, 0.0)))
    if not got:
        return 0.0, 0.0
    tp, tm = np.median(np.asarray(got), axis=0)
    return float(tp), float(tm)


def own_image(centre, normal, area, plane, depth) -> bool:
    """The plane maps the driver onto itself: it runs through the driver's own cut-out (within the cut-out's radius
    sideways and within its panel along the normal)."""
    k, cv = plane[0], plane[1]
    c, n = np.asarray(centre, float), np.asarray(normal, float) / max(float(np.linalg.norm(normal)), 1e-12)
    dlt = np.zeros(3)
    dlt[k] = 2.0 * (cv - c[k])                           # from the centre to its mirror image
    along = float(dlt @ n)
    side = float(np.linalg.norm(dlt - along * n))
    rho = np.sqrt(max(float(area or 0.0), 0.0) / np.pi)
    return side <= max(rho, 0.002) and -depth[1] - 0.002 <= along <= depth[0] + 0.002


def mirrored_here(tris, centre, normal, plane) -> bool:
    """The skin round the driver has its mirror image across the plane: 18 rays from the surface's centre (both ways
    along the normal, 8 sideways 3.7 mm to either side of its plane) meet the skin where the mirrored rays from the
    mirrored centre do, within the plane's tolerance. A skin symmetric as a whole but not at this driver (its baffle, a port beside it) gives the
    driver no twin, and the plane does not count for it."""
    k, cv = plane[0], plane[1]
    T = np.asarray(tris, float)
    P = T.reshape(-1, 3)
    tol = 0.002 + 0.002 * float(np.ptp(P, axis=0).max())
    c, n = np.asarray(centre, float), np.asarray(normal, float) / max(float(np.linalg.norm(normal)), 1e-12)
    m = np.ones(3)
    m[k] = -1.0
    cm = c.copy()
    cm[k] = 2.0 * cv - c[k]
    u, v = _basis(n)
    ring = [np.cos(t) * u + np.sin(t) * v for t in np.linspace(0.0, 2 * np.pi, 8, endpoint=False)]
    rays = [(0.0, n), (0.0, -n)] + [(s, d) for s in (0.0037, -0.0037) for d in ring]   # sideways: off the face's plane
    for s, d in rays:
        a, b = wall_distance(T, c + s * n, d), wall_distance(T, cm + s * n * m, d * m)
        if np.isfinite(a) != np.isfinite(b) or (np.isfinite(a) and abs(a - b) > tol):
            return False
    return True


def _plane_at(c, d, planes) -> float:
    """Distance along the ray (c, d) to the first of `planes` it crosses; inf when none."""
    best = float("inf")
    for k, cv, *_ in planes:
        if abs(d[k]) > 1e-9:
            t = (cv - c[k]) / d[k]
            if 0.0 < t < best:
                best = t
    return best


def motor_fit(tris, centre, rear, motor: dict, planes=(), box=None) -> tuple[bool, str, float]:
    """Does the motor proxy (dict diameter, length, offset, m; as stored) fit behind the surface on the side `rear`
    (unit vector into the rear air)? Returns (fits, what it meets: "wall", "mirror plane", "outside" or "", the
    distance from the surface's centre where it meets it, m)."""
    c = np.asarray(centre, float)
    a = np.asarray(rear, float) / max(float(np.linalg.norm(rear)), 1e-12)
    o = max(float(motor.get("offset", 0.0) or 0.0), 5e-4)
    L, r = float(motor.get("length", 0.0) or 0.0), 0.5 * float(motor.get("diameter", 0.0) or 0.0)
    if L <= 0 or r <= 0:
        return True, "", float("inf")
    u, v = _basis(a)
    ring = [np.cos(t) * u + np.sin(t) * v for t in np.linspace(0.0, 2 * np.pi, MOTOR_RAYS, endpoint=False)]
    far = [c + (o + L) * a + r * w for w in ring]
    near = [c + o * a + r * w for w in ring]
    pts = np.array([c, c + (o + L) * a] + far + near)
    lo, hi = pts.min(0) - 0.002, pts.max(0) + 0.002
    T = np.asarray(tris, float)
    if box is None and len(T):
        box = (T.reshape(-1, 3).min(0), T.reshape(-1, 3).max(0))
    sel = T[np.all(T.max(1) >= lo, axis=1) & np.all(T.min(1) <= hi, axis=1)] if len(T) else T
    checks = [(c, a, o + L, 0.0)]                        # the axis from the surface to the far face
    checks += [(c + z * a, w, r, z) for z in (o, o + 0.5 * L, o + L) for w in ring]   # sideways from the axis
    checks += [(p, a, L, o) for p in near]               # along the rim
    for p, d, reach, at in checks:
        hit = wall_distance(sel, p, d) if len(sel) else float("inf")
        mir = _plane_at(p, d, planes)
        if min(hit, mir) < reach:
            return False, ("mirror plane" if mir < hit else "wall"), at + (min(hit, mir) if d is a else 0.0)
    if box is not None and not all(np.all(p >= box[0] - 1e-3) and np.all(p <= box[1] + 1e-3) for p in far):
        return False, "outside", o + L                   # through an opening: out of the model's box
    return True, "", float("inf")


def driver_front(tris, centre, normal, area: float | None = None, motor: dict | None = None,
                 planes=None) -> dict:
    """The default front by steps 2 to 4 of the module's order. Returns dict(sign: +1 the normal's side, -1 the
    other, None no answer; step: "motor", "mirror plane", "wall", "tie" or "no wall"; d_plus, d_minus: the distance
    to the wall or mirror plane on each side; what_plus, what_minus: "wall" or "mirror plane"; wall_plus, wall_minus:
    the walls alone; depth: the panel's (t+, t-); fit_plus, fit_minus: the motor fits behind the + or - side, None
    without a proxy; planes: the mirror planes used)."""
    T = np.asarray(tris, float) if tris is not None else np.zeros((0, 3, 3))
    c = np.asarray(centre, float)
    n = np.asarray(normal, float) / max(float(np.linalg.norm(normal)), 1e-12)
    out = dict(sign=None, step="no wall", d_plus=float("inf"), d_minus=float("inf"), what_plus="wall",
               what_minus="wall", wall_plus=float("inf"), wall_minus=float("inf"), depth=(0.0, 0.0),
               fit_plus=None, fit_minus=None, planes=[])
    if not len(T):
        return out
    depth = panel_depth(T, c, n, area)
    planes = skin_mirror_planes(T) if planes is None else planes
    twins = [p for p in planes if not own_image(c, n, area, p, depth) and mirrored_here(T, c, n, p)]
    out.update(depth=depth, planes=twins)
    for key, s in (("plus", 1.0), ("minus", -1.0)):
        w = wall_distance(T, c, s * n)
        m = _plane_at(c, s * n, twins)
        out[f"wall_{key}"] = w
        out[f"d_{key}"], out[f"what_{key}"] = (m, "mirror plane") if m < w else (w, "wall")
    if motor and motor.get("enabled", True):
        P = T.reshape(-1, 3)
        box = (P.min(0), P.max(0))
        fp = motor_fit(T, c, -n, motor, twins, box)      # the front on the + side: the motor behind, on the - side
        fm = motor_fit(T, c, n, motor, twins, box)
        out.update(fit_plus=fp, fit_minus=fm)
        if fp[0] != fm[0]:
            out.update(sign=1 if fp[0] else -1, step="motor")
            return out
    dp, dm = out["d_plus"], out["d_minus"]
    if not np.isfinite(min(dp, dm)):
        return out
    diff = dp - dm                                        # the surface moved by s along n: diff - 2 s
    lo, hi = diff - 2.0 * depth[0], diff + 2.0 * depth[1]
    if lo <= 1e-6 and hi >= -1e-6:
        out["step"] = "tie"
        return out
    sign = 1 if dp < dm else -1
    out.update(sign=sign, step=out["what_plus" if sign > 0 else "what_minus"])
    return out
