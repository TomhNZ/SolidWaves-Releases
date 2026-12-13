"""The path network's lines cut into one piece per air space: where a line crosses an interface (or a throat) it
passes into the space on that side of the surface (the build's plus / minus). The view colours each piece in its
space's colour, and the pressure / velocity along the paths is drawn on these smooth pieces: one shape in Lines,
Pressure and Velocity, and as many coloured pieces as the air spaces the lists and plots count.
"""
from __future__ import annotations

import numpy as np

SKIP_ROLES = ("driver", "passive", "radiator")


def _inside(X, s, tol):
    c = np.asarray(s["centre"], float)
    n = np.asarray(s["normal"], float)
    n = n / max(np.linalg.norm(n), 1e-12)
    d = X - c
    sh = s.get("shape")
    if sh:
        u = np.asarray(sh["long_axis"], float)
        v = np.cross(n, u)
        return abs(d @ u) <= sh["long"] / 2 + tol and abs(d @ v) <= sh["short"] / 2 + tol
    w = float(s.get("width") or 2 * np.sqrt(max(s.get("area", 0.0), 1e-9) / np.pi))
    return float(np.linalg.norm(d - (d @ n) * n)) <= w / 2 + tol


def crossings(P, surfaces):
    """[(arc position m, segment index, point, surface, the space after)] where the polyline P (m) passes through a
    surface that separates two spaces, in order along P; a surface crossed and crossed back within 3 cm cancels."""
    P = np.asarray(P, float)
    seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
    arc = np.r_[0, np.cumsum(seg)]
    out = []
    for name, s in surfaces.items():
        if not s.get("separates") or s.get("role") in SKIP_ROLES or s.get("plus") == s.get("minus"):
            continue
        n = np.asarray(s["normal"], float)
        n = n / max(np.linalg.norm(n), 1e-12)
        sd = (P - np.asarray(s["centre"], float)) @ n
        sh = s.get("shape") or {}
        tol = max(0.02, 0.15 * float(sh.get("short") or s.get("width") or 0.05))
        hits = []
        for i in np.nonzero(np.sign(sd[:-1]) * np.sign(sd[1:]) < 0)[0]:
            t = sd[i] / (sd[i] - sd[i + 1])
            X = P[i] + t * (P[i + 1] - P[i])
            if _inside(X, s, tol):
                hits.append((float(arc[i] + t * seg[i]), int(i), X, name, s["plus"] if sd[i] < 0 else s["minus"]))
        k = 0                                            # across and back within 3 cm: no crossing
        while k < len(hits) - 1:
            if hits[k + 1][0] - hits[k][0] < 0.03:
                del hits[k:k + 2]
            else:
                k += 1
        out.extend(hits)
    return sorted(out, key=lambda h: h[0])


def pieces(network, surfaces, start_space=None, nearest_space=None) -> list[list[dict]]:
    """Per network line: [dict(space, points (k, 3) m, a, b, line)] from its start to its end; a / b: the surface at
    the piece's ends (None: the line's start or end). start_space(line) -> the space a line starts in when it crosses
    nothing (its driver side), nearest_space(point) -> the space nearest a point (the last resort). The pieces in the
    exterior (past the mouth) are left out."""
    out = []
    for li, ln in enumerate((network or {}).get("lines") or []):
        P = np.asarray(ln["points"], float)
        cr = crossings(P, surfaces)
        first = None
        if cr:
            s0 = surfaces[cr[0][3]]
            first = s0["minus"] if cr[0][4] == s0["plus"] else s0["plus"]
        if first is None and start_space is not None:
            first = start_space(ln)
        if first is None and nearest_space is not None:
            first = nearest_space(P[len(P) // 2])
        res, cur, a, i0, x0 = [], first, None, 0, P[0]
        for arc_, i, X, name, after in cr:
            pts = np.vstack([x0[None], P[i0 + 1:i + 1], X[None]]) if i >= i0 else np.vstack([x0[None], X[None]])
            res.append(dict(space=cur, points=pts, a=a, b=name, line=li))
            cur, a, i0, x0 = after, name, i, X
        res.append(dict(space=cur, points=np.vstack([x0[None], P[i0 + 1:]]), a=a, b=None, line=li))
        out.append([p for p in res if p["space"] not in (None, "Exterior", "solid", "?") and len(p["points"]) >= 2
                    and float(np.linalg.norm(np.diff(p["points"], axis=0), axis=1).sum()) > 1e-4])
    return out


def for_paths(paths, build):
    """pieces() for a Check paths result (its network) and the build it was made with; kept on the result."""
    net = getattr(paths, "network", None)
    if not net or not net.get("lines") or build is None:
        return None
    memo_ = getattr(paths, "_pieces", None)
    if memo_ is not None and memo_[0] == id(build):
        return memo_[1]
    taps = [(t["label"], np.asarray(t["point"], float)) for t in net.get("taps", [])]

    def start_space(ln):
        if ln.get("start_kind") != "driver" or not taps:
            return None
        lab, _ = min(taps, key=lambda t: float(np.linalg.norm(t[1] - np.asarray(ln["points"][0], float))))
        dn, side = lab.rsplit(" ", 1)
        return (build.drivers.get(dn) or {}).get(side)

    def nearest_space(q):
        best = None
        for s in paths.spaces.values():
            pts = [np.asarray(p, float) for p in s.polylines] or [np.atleast_2d(np.asarray(s.centroid, float))]
            dmin = min(float(np.min(np.linalg.norm(p - q, axis=1))) for p in pts)
            if best is None or dmin < best[0]:
                best = (dmin, s.name)
        return best[1] if best else None
    out = pieces(net, build.surfaces, start_space, nearest_space)
    try:
        paths._pieces = (id(build), out)
    except Exception:                                    # noqa: BLE001 - a frozen result: no memo
        pass
    return out


def plane_change_proposals(paths, build, face_planes=None, min_run=0.05) -> list[dict]:
    """Interfaces Check paths proposes where the passages' mirror plane changes: a line that runs on one mirror plane
    (two passages either side of the other plane, as over and under a divider) and then on another (two passages
    either side of the first, as left and right of a T) passes a stretch on both planes (a slot) between them; an
    interface across the line there lets Tier 1 take each part with its own symmetry (the Multi axis horn: without it
    the folded part and the T read as one space and its length 0.44 m instead of 0.41 + 0.20 m). Skipped where a
    surface already separates the air within 5 cm. face_planes {axis: [coordinate m]}: the model's flat faces
    square to an axis; the cut goes on the next one ahead within 12 cm (the slot's panel). Added to the space's
    proposals (ticked); returns them."""
    net = getattr(paths, "network", None)
    if not net or not net.get("lines") or build is None or net.get("extruded") is not None:
        return []
    planes = [(int(a), float(v)) for a, v in (net.get("planes") or [])]
    if len(planes) < 2:
        return []
    pcs = for_paths(paths, build) or []
    seps = [np.asarray(s["centre"], float) for s in build.surfaces.values()
            if s.get("separates") and s.get("role") not in SKIP_ROLES]
    seps_n = [(np.asarray(s["centre"], float), np.asarray(s["normal"], float) / max(np.linalg.norm(s["normal"]), 1e-12))
              for s in build.surfaces.values() if s.get("separates") and s.get("role") not in SKIP_ROLES]
    out = []
    for li, ln in enumerate(net["lines"]):
        if ln.get("dotted"):
            continue
        P = np.asarray(ln["points"], float)
        seg = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
        tol = 0.012
        on = np.array([[abs(p[a] - v) < tol for a, v in planes] for p in P])
        code = [frozenset(np.nonzero(r)[0]) for r in on]
        runs, k = [], 0                                  # stretches of one code: (code, i0, i1)
        while k < len(P):
            j = k
            while j + 1 < len(P) and code[j + 1] == code[k]:
                j += 1
            runs.append((code[k], k, j))
            k = j + 1
        single = [(c, i0, i1) for c, i0, i1 in runs if len(c) == 1 and seg[i1] - seg[i0] >= min_run]
        for (c0, a0, a1), (c1, d0, d1) in zip(single, single[1:]):
            if c0 != c1 and seg[d0] - seg[a1] < 0.08:   # on one plane, then (a short step) on another
                i = int(np.argmin(np.abs(seg - 0.5 * (seg[a1] + seg[d0]))))
                q = P[i]
                if any(float(np.linalg.norm(q - s)) < 0.05 for s in seps):
                    continue
                a0_, a1_ = planes[next(iter(c0))], planes[next(iter(c1))]
                ax = 3 - a0_[0] - a1_[0]                 # the cut across both planes: its normal the third axis
                d_ = np.sign(P[min(i + 4, len(P) - 1)][ax] - P[max(i - 4, 0)][ax]) or 1.0
                val = float(q[ax])
                ahead = [float(c) for c in (face_planes or {}).get(ax, [])   # the panel the flow passes next (its
                         if 0.0 <= d_ * (c - q[ax]) <= 0.12]                  # slot): the cut on its face, as a user
                if ahead:                                                     # places it: the panel's far face
                    near = min(ahead, key=lambda c: abs(c - q[ax]))           # (the slot's exit, as the user's
                    panel = [c for c in ahead if 0.0 <= d_ * (c - near) <= 0.03]   # Interface 3), the slot with
                    val = max(panel, key=lambda c: d_ * c)                    # the part before it
                    k_ = int(np.argmin(np.abs(P[:, ax] - val) + 1e3 * (np.arange(len(P)) < a1)))
                    q = P[k_].copy()
                    q[ax] = val + d_ * 0.001                 # 1 mm past it: in the air beyond the slot
                if any(abs(abs(float(n_[ax])) - 1) < 1e-3 and abs(float(c_[ax]) - val) < 0.005 for c_, n_ in seps_n):
                    continue                                 # a surface on that plane already (added before)
                cut = dict(method="section", axis=int(ax), value=float(val), point=[float(x) for x in q],
                           points=[[float(x) for x in q]], role="interface")
                space = next((pc["space"] for pc in (pcs[li] if li < len(pcs) else [])
                              if np.min(np.linalg.norm(np.asarray(pc["points"], float) - q, axis=1)) < 1e-6 + 0.01), None)
                sp = paths.spaces.get(space) if space else None
                if sp is None or getattr(sp, "tier2", False):   # (a Tier 2 space: no cut, it would split it)
                    continue
                names = "xyz"
                pr = dict(kind="plane", cut=cut, ticked=True,
                          text=f"the passages' mirror plane changes here ({names[a0_[0]]} = {a0_[1] * 1e3:.0f} mm to "
                               f"{names[a1_[0]]} = {a1_[1] * 1e3:.0f} mm): an interface lets Tier 1 measure each part "
                               "with its own symmetry")
                if not any(p_.get("kind") == "plane" and np.linalg.norm(np.asarray(p_["cut"]["point"]) - q) < 0.05
                           for p_ in sp.proposals):
                    sp.proposals.append(pr)
                    out.append(dict(pr, space=space))
    return out


# ---- acoustic-line colours: one colour per acoustic line, through its junctions --------------------------------------
TIE_DEG = 15.0                                           # bends closer than this: the network's order decides


def _arc(P):
    return np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]


def _at(P, arc, s):
    return np.array([np.interp(s, arc, P[:, j]) for j in range(P.shape[1])])


def _dir(P, s, sign, w=0.10):
    """Unit direction of travel along P (start -> end) over w m from arc s, ahead (sign +1) or behind (-1)."""
    arc = _arc(P)
    s0, s1 = (s, min(s + w, arc[-1])) if sign > 0 else (max(s - w, 0.0), s)
    v = _at(P, arc, s1) - _at(P, arc, s0)
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-9 else None


def _bend(a, b):
    """Degrees between two directions of travel (0: straight on)."""
    if a is None or b is None:
        return 180.0
    return float(np.degrees(np.arccos(np.clip(float(a @ b), -1.0, 1.0))))


def _host(lines, i, q, tol=0.03, skip=()):
    """The line (not i, not a mirror image, not in skip) a point lies on, and its arc position there; None if none
    within tol."""
    best = None
    for k, ln in enumerate(lines):
        if k == i or ln.get("dotted") or k in skip:
            continue
        P = np.asarray(ln["points"], float)
        d = np.linalg.norm(P - q, axis=1)
        j = int(np.argmin(d))
        if d[j] <= tol and (best is None or d[j] < best[0]):
            best = (float(d[j]), k, float(_arc(P)[j]))
    return None if best is None else best[1:]


def line_colours(network, w=0.10, tie=TIE_DEG) -> dict:
    """The colour of each acoustic line along the path network (2026-11-05, the user: "each individual acoustic line
    has its own colour"): every line its own colour index; at a junction the branch that carries on in the same
    direction keeps the colour through it, a branch that joins from the side (or leaves to the side) keeps its own up to
    the junction and the colour after it is the main line's; bends within `tie` degrees: the network's order (the
    deeper line, drawn first) carries on. A mirror image takes its line's colours, drawn dashed. So does a mirror arm
    (path_network._mirror_arm, "arm_of": its line, B-349), its colours matched from the two lines' ends.
    Returns dict(segments={line: [(s0 m, s1 m, colour)]}, dashed={line: bool}, junctions=[dict(point, kind, host,
    other, bend_host, bend_other, main)])."""
    lines = (network or {}).get("lines") or []
    arms = {k: int(ln["arm_of"]) for k, ln in enumerate(lines) if not ln.get("dotted")
            and ln.get("arm_of") is not None and 0 <= int(ln["arm_of"]) < len(lines) and int(ln["arm_of"]) != k
            and not lines[int(ln["arm_of"])].get("dotted")}
    base = [k for k, ln in enumerate(lines) if not ln.get("dotted") and k not in arms]
    cid = {k: n for n, k in enumerate(base)}             # each acoustic line its own colour (the palette's order)
    events = {k: [] for k in base}
    junctions = []
    for i in base:
        ln = lines[i]
        P = np.asarray(ln["points"], float)
        for kind, q in (("merge", ln.get("join")), ("split", ln.get("split"))):
            if q is None:
                continue
            h = _host(lines, i, np.asarray(q, float), skip=arms)
            if h is None:                                # (onto a mirror image: its source decides)
                junctions.append(dict(point=np.asarray(q, float), kind=kind, host=None, other=i, main="?"))
                continue
            k, s = h
            Pk = np.asarray(lines[k]["points"], float)
            in_k, out_k = _dir(Pk, s, -1, w), _dir(Pk, s, +1, w)
            if kind == "merge":                          # i arrives: straight on into k's outgoing stretch?
                in_i = _dir(P, _arc(P)[-1], -1, w)
                b_host, b_other = _bend(in_k, out_k), _bend(in_i, out_k)
            else:                                        # i leaves k: straight on from k's incoming stretch?
                out_i = _dir(P, 0.0, +1, w)
                b_host, b_other = _bend(in_k, out_k), _bend(in_k, out_i)
            main = "other" if b_other + tie < b_host else "host"
            events[k].append((s, kind, i, main))
            junctions.append(dict(point=np.asarray(q, float), kind=kind, host=k, other=i, bend_host=round(b_host, 1),
                                  bend_other=round(b_other, 1), main=main))
    start = dict(cid)                                    # the colour each line starts with
    for _ in range(len(base) + 1):                       # (a split line inherits its host's colour there: settle)
        seg = {}
        for k in base:
            P = np.asarray(lines[k]["points"], float)
            L = float(_arc(P)[-1])
            cur, s0, out = start[k], 0.0, []
            for s, kind, i, main in sorted(events[k]):
                if main != "other":
                    continue
                out.append((s0, s, cur))
                cur, s0 = (start[i] if kind == "merge" else cid[i]), s
            out.append((s0, L, cur))
            seg[k] = [x for x in out if x[1] - x[0] > 1e-6]
        changed = False
        for k in base:                                   # a split that carries on takes the host's colour there
            for s, kind, i, main in events[k]:
                if kind == "split" and main == "other":
                    c = next((c_ for a_, b_, c_ in seg[k] if a_ <= s - 1e-6 < b_ or a_ <= s <= b_), start[k])
                    c = next((c_ for a_, b_, c_ in reversed(seg[k]) if a_ < s), c)
                    if start[i] != c:
                        start[i], changed = c, True
        if not changed:
            break
    dashed = {}
    for k, ln in enumerate(lines):
        if ln.get("dotted") and ln.get("mirror_of") in seg:
            seg[k] = list(seg[ln["mirror_of"]])
            dashed[k] = True
        elif k in arms and arms[k] in seg:               # an arm: its line from where the arm leaves it, matched
            L = float(_arc(np.asarray(ln["points"], float))[-1])   # from the ends (the arm ends at the image of
            off = float(_arc(np.asarray(lines[arms[k]]["points"], float))[-1]) - L   # its line's end)
            seg[k] = [(max(a - off, 0.0), b - off, c) for a, b, c in seg[arms[k]] if b - off > 1e-6] or \
                [(0.0, L, seg[arms[k]][-1][2] if seg[arms[k]] else cid[arms[k]])]
            dashed[k] = True
        else:
            dashed[k] = False
    return dict(segments=seg, dashed=dashed, junctions=junctions)


def space_colour_ids(network, pieces_, colours=None) -> dict:
    """Air space -> the colour index of the acoustic line that runs through most of it (pieces from for_paths)."""
    colours = colours or line_colours(network)
    lines = (network or {}).get("lines") or []
    tally = {}
    for li, pl in enumerate(pieces_ or []):
        if li >= len(lines) or lines[li].get("dotted"):
            continue
        P = np.asarray(lines[li]["points"], float)
        arc = _arc(P)
        for pc in pl:
            Q = np.asarray(pc["points"], float)
            mid = Q[len(Q) // 2]
            s = float(arc[int(np.argmin(np.linalg.norm(P - mid, axis=1)))])
            c = next((c_ for a_, b_, c_ in colours["segments"].get(li, []) if a_ <= s <= b_), None)
            if c is None:
                continue
            L = float(_arc(Q)[-1])
            tally.setdefault(pc["space"], {}).setdefault(c, 0.0)
            tally[pc["space"]][c] += L
    return {sp: max(t, key=t.get) for sp, t in tally.items()}
