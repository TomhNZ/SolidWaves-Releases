"""Setup checks for Tier 1 and a draft assistant that splits a multi-path air space into Tier 1 pieces.

Checks (messages: the quantity, the cause, the action):
  T1 error    a driver's front and rear lie in one space that Tier 1 lumps as a chamber (short-circuited)
  T2 info     a lumped chamber larger than the accuracy range: c / (4 L) below the Tier 1 accuracy limit, L the
              largest distance between its boundaries
  T3 error    a line whose extraction found parallel paths (iso-levels in several pieces over 10 % or more of it;
              from an assembled Tier 1 model); a shorter split around an obstacle is a note
  T4 info     a chamber with two or more openings (why it is lumped; Model as Line when the flow passes through)
  T5 error    a fork found by Check paths before a run (engine.paths)
  T6 error    a driver whose library entry is incomplete or does not agree with itself (driver_check)
  T7 warning  an interface ticked Joins as a branch whose two sides both reach an opening: no closed side, no effect
  T8 warning  a driver whose front and rear both face the Exterior: open holes (handles, a terminal) join the box air
              to the outside and Tier 1 runs the driver in free air (B-092)
  T9 info     drivers whose coil is a plain Le, no L2 and R2: impedance minima can read high (B-007), one line for all
Tapped horns and transmission lines closed by a termination are lines, so T1 does not fire for them.

Assistant (`propose_split`): a coarse 3D mesh of the space, the distance through the air from its opening
(Dijkstra on the mesh edges; a diaphragm inside the space is a wall), and the graph of that distance in slabs:
the connected pieces of air in each slab are the nodes, pieces touching in neighbouring slabs are joined. Going
away from the opening, a node with several continuing children is a junction (the paths split), a node reached
from several parents is where paths meet again (a loop: a multi-path design), a node with no child is a dead end.
Proposals: an interface on each branch just past a junction and just before a meeting; a termination on the end
wall of each duct-like dead end that holds no driver. One path with a dead end (a tapped horn or TL) gets the
termination only. Draft: it is checked on TH_box and a large compound horn.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .medium import AIR, Air


@dataclass
class Check:
    level: str                         # "error" | "warning" | "info"
    subject: str                       # element or region the message is about
    text: str
    region: str | None = None          # the air space [Split...] works on
    detail: str = ""                   # what the short text counts, by name (the tooltip; "9 drivers" -> the names)
    subjects: list = field(default_factory=list)   # one check for several elements (subject "Driver 1-9"): the
    #                                                 elements whose tree rows carry it
    log: bool = True                   # False: the tree and the Workflow tab only, not the Log (B-127: "No driver
    #                                    defined" on a new import is no news)


NO_DRIVER = "No driver defined. Tier 0 and Tier 1 need one: Elements > Driver."


def setup_checks(build, definition, model=None, air: Air = AIR, paths_checks=None) -> list[Check]:
    from .polar import accuracy_limit
    from .tier1 import region_kinds
    from .tier2 import without_refused
    try:                                                 # a refused Tier 2 group runs as plain Tier 1: judged as such
        kinds = region_kinds(build, without_refused(build, definition)[0])
    except Exception:                                    # noqa: BLE001 - (a partial build) the stored kinds
        kinds = region_kinds(build, definition)
    out, free = [], []
    if not definition.of_kind("driver"):
        out.append(Check("info", "Drivers", NO_DRIVER, log=False))
    from .driver_check import entry_problems, refusal
    for d in definition.of_kind("driver"):
        if entry_problems(d.params.get("driver")):        # (no entry yet: the definition's own 'incomplete' status)
            out.append(Check("error", d.name, refusal(d.params.get("driver"))))
        bd = build.drivers.get(d.name)
        if bd and bd["front"] == bd["rear"] and kinds.get(bd["front"]) == "chamber":
            out.append(Check("error", d.name, f"front and rear both open into the chamber {bd['front']}. Tier 1 is not "
                             "valid. Add interfaces with Split, or check the driver surface.",
                             bd["front"]))
        elif bd and bd["front"] == bd["rear"] and kinds.get(bd["front"]) == "tier2":
            out.append(Check("info", d.name, f"front and rear both open into {bd['front']}, a Tier 2 space. The FEM keeps "
                             "the two sides apart. Outside the Tier 2 range, Tier 1 applies.",
                             bd["front"]))           # (Tier 2 step 2: no longer an error)
        elif bd and bd["front"] == "Exterior" and bd["rear"] in ("Exterior", None) and not bd.get("sealed_rear"):
            free.append(d.name)
    from .measured import COIL_LE_ONLY, coil_le_only     # B-007: one note for every driver with a plain Le
    plain = [d.name for d in definition.of_kind("driver") if coil_le_only(d.params)
             and not entry_problems(d.params.get("driver"))]
    if plain:
        from .definition import names_text
        out.append(Check("info", names_text(plain), COIL_LE_ONLY, subjects=list(plain)))
    if len(free) == 1:
        from .definition import FREE_AIR
        out.append(Check("warning", free[0], FREE_AIR + " Tier 1 runs it unboxed."))
    elif free:                                           # B-127: one line for all of them (6x6.5 before its mouth:
        from .definition import FREE_AIR_MANY, names_text   # nine identical lines in the Log)
        out.append(Check("warning", names_text(free), FREE_AIR_MANY + " Tier 1 runs them unboxed.",
                         subjects=list(free)))
    from .definition import setting_text, unmatched_settings
    un = [e for e in unmatched_settings(definition, build) if e.get("losses")]   # B-255: stuffing no run uses is an
    if un:                                               # error until the user answers. B-259: a model setting that
        #                                                  matches no space never blocks a run: the window drops it
        fix = "Right-click Air domains > Place unused stuffing to move or drop {}."
        if len(un) == 1:
            out.append(Check("error", "Air domains", f"A stuffing setting matches no space. {setting_text(un[0], definition)}. "
                             + fix.format("it")))
        else:
            out.append(Check("error", "Air domains", f"{len(un)} settings match no space. " + fix.format("them"),
                             detail="\n".join(setting_text(e, definition) for e in un)))
    roles = definition.surface_roles()
    for e in definition.of_kind("boundary"):             # B4: an interface between the air and the outside radiates,
        srf = build.surfaces.get(e.name)                  # but the listening point and the labels expect a mouth
        if srf is not None and roles.get(e.name) == "interface" and "Exterior" in (srf.get("plus"), srf.get("minus")):
            out.append(Check("warning", e.name, "Set its role to mouth or port end. Reason: the interface opens to the "
                             "outside."))
    from .tier1 import branch_choice
    for e in definition.of_kind("boundary"):             # V8: the branch is the closed side; with none, no branch
        ch = branch_choice(build, definition, e.name) if e.params.get("pocket") else None
        if ch is not None and ch[2] == "both open":
            out.append(Check("warning", e.name, "both sides reach an opening. Joins as a branch has no effect."))
    out += interface_checks(build, definition)
    fl = accuracy_limit(build, definition, None, air).get("f")
    if fl:
        for r in build.regions:
            if r["exterior"] or kinds.get(r["name"]) != "chamber":
                continue
            from .definition import terminal_caps
            pts = [np.asarray(build.surfaces[c]["centre"]) for c in terminal_caps(build, r) if c in build.surfaces]
            pts += [np.asarray(build.surfaces[dn]["centre"]) for dn, bd in build.drivers.items()
                    if r["name"] in (bd["front"], bd["rear"]) and dn in build.surfaces]
            if len(pts) < 2:
                continue
            L = max(np.linalg.norm(a - b) for i, a in enumerate(pts) for b in pts[i + 1:])
            if L < 1e-6:                                 # all its boundaries at one place: no length to judge
                continue
            f_lump = air.c / (4 * L)
            if f_lump < fl:
                out.append(Check("info", r["name"], f"boundaries {L:.2f} m apart. As a chamber it is valid below "
                                 f"{f_lump:.0f} Hz.", r["name"]))
    drivers = {d.name for d in definition.driver_like()}
    roles = definition.surface_roles()
    for r in build.regions:                              # a chamber with several openings: say it is lumped
        if r["exterior"] or kinds.get(r["name"]) != "chamber":
            continue
        opens = [c for c in r["caps"] if c not in drivers and roles.get(c) != "termination"]
        if len(opens) >= 2:
            out.append(Check("info", r["name"], f"chamber with {len(opens)} openings. If the flow passes through it, "
                             "right-click > Model > Line.", r["name"]))
    from .tier1 import length_notes
    for note in length_notes(build):                     # a length the kind rule could not measure
        out.append(Check("warning", note.split(":")[0], note.split(": ", 1)[-1] + ".", note.split(":")[0]))
    if model is None:                                    # set to 1D line where no line can be planned: said before
        from .tier1 import line_refusal_of               # the run (the run falls back to a chamber)
        for r in build.regions:                          # (by region_key: a sliver takes none, B-121)
            if definition.model_of(r) == "line":
                why, names = line_refusal_of(build, definition, r, detail=True)
                if why:
                    out.append(Check("warning", r["name"], f"runs as a chamber, a 1D line is not possible. Reason: {why}.",
                                     r["name"], detail=names))
    if model is not None:
        for r in model.regions.values():                 # a line that could not be built: the kind used and why
            if r.info.get("fallback"):
                out.append(Check("warning", r.name, r.info["fallback"] + ".", r.name,
                                 detail=r.info.get("fallback_detail", "")))
        for ln in model.lines:
            share, n = branch_share(model.regions[ln].info)
            nat = model.regions[ln].info.get("parallel", "")
            if share >= BRANCH_SHARE and nat in ("divided duct", "mirror pair", "dead ends"):
                out.append(Check("info", ln, f"{nat} in {n} pieces over {share:.0%} of the line, summed in one area "
                                 "profile.", ln))
            elif share >= BRANCH_SHARE and nat != "single path" and model.regions[ln].info.get("tier2"):
                out.append(Check("warning", ln, f"flow splits into {n} paths over {share:.0%} of the line. Tier 2 "
                                 "solves them in its range. Outside it, Tier 1 sums them in one area profile.",
                                 ln))                    # (set to Tier 2 for this: no setup error, the run goes on)
            elif share >= BRANCH_SHARE and nat != "single path":
                from .paths import REMEDY_CHAMBER
                out.append(Check("error", ln, f"flow splits into {n} paths over {share:.0%} of the line. One area profile "
                                 "cannot hold parallel paths, so Tier 1 is not valid. Check paths shows where to cut."
                                 f"{REMEDY_CHAMBER} Analysis > Tier 2 solves the space as it is.", ln))   # (B-243)
            elif n > 1:
                out.append(Check("info", ln, f"flow divides around an obstacle over {share:.0%} of the line. The pieces "
                                 "are summed in the area profile.", ln))
    for c in paths_checks or []:
        out.append(c)
    return out


BRANCH_SHARE = 0.10                  # a line whose iso-levels are in several pieces over this share: parallel paths


def branch_share(info: dict) -> tuple[float, int]:
    """(share of the line's potential levels cut into several pieces, the most pieces) from a line's extraction."""
    br = np.asarray(info.get("branch_levels") or info.get("branches") or [1])
    if br.size == 0:
        return 0.0, 1
    if "branch_levels" not in info:                     # only the distinct counts are known (older records)
        return (1.0 if br.max() > 1 else 0.0), int(br.max())
    return float(np.mean(br > 1)), int(br.max())


@dataclass
class Proposal:
    kind: str                          # "interface" | "termination"
    name: str
    params: dict                       # boundary element params
    note: str = ""
    accepted: bool = True


@dataclass
class SplitPlan:
    region: str
    topology: str                      # "tapped horn / TL", "multi-path", "single path", ...
    proposals: list = field(default_factory=list)
    summary: str = ""
    stats: dict = field(default_factory=dict)


def _axis_snap(n, deg: float = 20.0):
    n = np.asarray(n, float) / np.linalg.norm(n)
    k = int(np.argmax(np.abs(n)))
    if abs(n[k]) >= np.cos(np.radians(deg)):
        e = np.zeros(3)
        e[k] = 1.0
        return k, e
    return None, n


def propose_split(step_path, definition, region: str, h: float | None = None, progress=None) -> SplitPlan:
    """Coarse flow probe of one air space and the boundaries that would split it into Tier 1 pieces."""
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components, dijkstra

    from .meshing import mesh_regions
    from .tier1 import _open
    say = progress or (lambda t: None)
    m, b, _ = _open(step_path, definition)
    try:
        r = b.region(region)
        if r is None:
            raise ValueError(f"no air space {region!r}")
        caps = [c for c in r["caps"]]
        inside = [dn for dn, bd in b.drivers.items() if bd["front"] == bd["rear"] == region]
        drivers_on = [dn for dn, bd in b.drivers.items() if region in (bd["front"], bd["rear"]) and dn in m.caps]
        out_caps = [c for c in caps if c not in b.drivers and any(
            x == "Exterior" for x in (b.surfaces[c].get("plus"), b.surfaces[c].get("minus")))]
        src_caps = out_caps or sorted((c for c in caps if c not in b.drivers), key=lambda c: -b.surfaces[c]["area"])[:1]
        if not src_caps:
            raise ValueError(f"{region} has no boundary to measure from. Add its mouth or an interface.")
        V = r["volume"]
        h = h or float(np.clip(V ** (1 / 3) / 30, 0.006, 0.03))
        faces = []                                       # walls of the space with their normal into its air
        rtag = m.regions[region].tag
        for t in m.boundary_faces(rtag):
            f = m.face(t)
            if f.type == "Plane":
                v, nair = m.air_side(t)
                if v == rtag:
                    faces.append((f, np.asarray(nair, float) / np.linalg.norm(nair)))
        bbox = np.asarray(m.bbox_mm, float) * 1e-3
        say(f"Split assistant: coarse mesh of {region} ({V * 1e3:.0f} L, h {h * 1e3:.0f} mm)")
        md = mesh_regions(m, [region], h, caps=list(set(src_caps + drivers_on)), walls=inside)
    finally:
        m.__exit__(None, None, None)
    mesh = md.mesh
    P, T = mesh.p, mesh.t
    nv = P.shape[1]
    drop = np.zeros(nv, bool)                            # diaphragm vertices: a wall between its two sides
    for dn in inside:
        if dn in md.facets and len(md.facets[dn]):
            drop[np.unique(mesh.facets[:, md.facets[dn]])] = True
    pairs = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
    E = np.hstack([T[[i, j]] for i, j in pairs])
    E = np.unique(np.sort(E, axis=0), axis=1)
    E = E[:, ~(drop[E[0]] | drop[E[1]])]
    w = np.linalg.norm(P[:, E[0]] - P[:, E[1]], axis=0)
    G = sp.coo_matrix((np.r_[w, w], (np.r_[E[0], E[1]], np.r_[E[1], E[0]])), shape=(nv, nv)).tocsr()
    src = np.unique(np.concatenate([mesh.facets[:, md.facets[c]].ravel() for c in src_caps if c in md.facets]))
    say("Split assistant: distances through the air")
    d = dijkstra(G, indices=src, min_only=True)
    ok = np.isfinite(d) & ~drop
    dmax = float(d[ok].max())
    bw = max(2.5 * h, dmax / 60)
    bins = np.full(nv, -1)
    bins[ok] = np.floor(d[ok] / bw).astype(int)
    # nodal volume (a quarter of each tetrahedron) for piece sizes
    X = P[:, T]
    vol = np.abs(np.einsum("ij,ij->j", X[:, 1] - X[:, 0], np.cross(X[:, 2] - X[:, 0], X[:, 3] - X[:, 0], axis=0))) / 6
    vv = np.zeros(nv)
    np.add.at(vv, T.ravel(), np.repeat(vol[None, :] / 4, 4, axis=0).ravel())
    same = bins[E[0]] == bins[E[1]]
    Es = E[:, same & (bins[E[0]] >= 0)]
    Gs = sp.coo_matrix((np.ones(Es.shape[1]), (Es[0], Es[1])), shape=(nv, nv))
    ncomp, lab = connected_components(Gs, directed=False)
    node = np.where(ok, lab, -1)                         # node id per vertex (a piece of a slab)
    nodes = np.unique(node[node >= 0])
    nbin = {n: int(bins[node == n][0]) for n in nodes}
    nvol = {n: float(vv[node == n].sum()) for n in nodes}
    cross = (bins[E[0]] >= 0) & (bins[E[1]] >= 0) & (bins[E[0]] != bins[E[1]])
    links = set()
    for a, c in zip(node[E[0, cross]], node[E[1, cross]]):
        if nbin[a] + 1 == nbin[c]:
            links.add((a, c))
        elif nbin[c] + 1 == nbin[a]:
            links.add((c, a))
    small = max(0.0002 * V, 2 * h ** 3)                # smaller pieces are mesh noise
    children = {n: [c for a, c in links if a == n and nvol[c] > small] for n in nodes}
    parents = {n: [a for a, c in links if c == n and nvol[a] > small] for n in nodes}
    drv_side = {}
    for dn in drivers_on:                                # nodes next to each driver (where its sides open)
        if dn in md.facets and len(md.facets[dn]):
            vtx = np.unique(mesh.facets[:, md.facets[dn]])
            nb = np.unique(np.concatenate([E[1][np.isin(E[0], vtx)], E[0][np.isin(E[1], vtx)]]))
            drv_side[dn] = set(node[nb][node[nb] >= 0].tolist())

    def depth(n, seen=None):                         # how far a branch continues away from the opening (bins)
        seen = seen or set()
        if n in seen:
            return 0
        seen.add(n)
        return 1 + max([depth(c, seen) for c in children[n]] or [0])

    def walk(n, steps, up):                          # follow a branch `steps` slabs on (or back)
        for _ in range(steps):
            nxt = (parents if up else children)[n]
            if len(nxt) != 1:
                break
            n = nxt[0]
        return n

    centroid_t = X.mean(axis=1)                          # tetrahedron centres (interior points for section picks)
    t_node = node[T[0]]

    def interface_at(ns, name):
        """One cut across the flow through the given slab pieces (several pieces of one passage: one cut)."""
        ns = list(ns)
        sel = np.where(np.isin(node, ns))[0]
        if len(sel) < 4:
            return None
        A = np.c_[P[:, sel].T, np.ones(len(sel))]
        g = np.linalg.lstsq(A, d[sel], rcond=None)[0][:3]  # direction of increasing distance (the flow axis)
        if np.linalg.norm(g) < 1e-9:
            return None
        ctr = P[:, sel].mean(axis=1)
        k, nrm = _axis_snap(g, 55.0)                     # panel cabinets: always the nearest axis plane
        pick = []
        for n in ns:                                     # interior points close to the plane, a few per piece
            tets = np.where(t_node == n)[0]
            cand = centroid_t[:, tets].T
            for band in (0.5 * h, bw * 0.6):
                near = cand[np.abs((cand - ctr) @ nrm) < band]
                if len(near) >= 3:
                    break
            if len(near) == 0:
                continue
            near = near - np.outer((near - ctr) @ nrm, nrm)
            c0 = near.mean(axis=0)
            pick += list(near[np.argsort(np.linalg.norm(near - c0, axis=1))[:: max(1, len(near) // 4)]][:4])
        if not pick:
            return None
        pts = [[float(x) for x in p] for p in pick]
        if k is not None:
            prm = dict(method="section", axis=k, value=float(ctr[k]), point=pts[0], points=pts, role="interface")
        else:
            prm = dict(method="section", origin=[float(x) for x in ctr], normal=[float(x) for x in nrm], offset=0.0,
                       point=pts[0], points=pts, role="interface")
        return Proposal("interface", name, prm, f"across the flow at {nbin[ns[0]] * bw:.2f} m from {src_caps[0]}"
                        + (f"; {len(ns)} pieces (braces)" if len(ns) > 1 else ""))

    drv_disc = [(np.asarray(b.surfaces[dn]["centre"], float), float(np.sqrt(b.surfaces[dn]["area"] / np.pi)))
                for dn in drivers_on if dn in b.surfaces]

    def clear_of_drivers(pr):
        """A cut must not pass through a driver's surface (or its motor next to it)."""
        pts = np.asarray(pr.params["points"], float)
        for c, rad in drv_disc:
            if np.min(np.linalg.norm(pts - c, axis=1)) < rad + bw:
                return False
        return True

    def shifted(pr, toward):
        """The cut moved along its axis plane, towards the junction (`toward` = -1 or +1 along the axis), until it
        clears every driver; None when it is not an axis plane."""
        k = pr.params.get("axis")
        if k is None:
            return None
        pts = np.asarray(pr.params["points"], float)
        v = pr.params["value"]
        for c, rad in drv_disc:
            if np.min(np.linalg.norm(pts - c, axis=1)) < rad + bw:
                v = min(v, c[k] - rad - 0.5 * bw) if toward < 0 else max(v, c[k] + rad + 0.5 * bw)
        q = dict(pr.params, value=float(v))
        pts[:, k] = v
        q["points"] = pts.tolist()
        q["point"] = pts[0].tolist()
        return Proposal(pr.kind, pr.name, q, pr.note + ", moved off the driver")

    def place(g, up, name):
        """A cut across the branch g, 1 slab from where it leaves. When that would cut a driver: the plane moved
        towards the junction until it clears it, else further along the branch."""
        pr = interface_at([walk(c, 1, up) for c in g], name)
        if pr is None or clear_of_drivers(pr):
            return pr
        sel = np.where(np.isin(node, [walk(c, 1, up) for c in g]))[0]
        k = pr.params.get("axis")
        if k is not None and len(sel) >= 4:
            A = np.c_[P[:, sel].T, np.ones(len(sel))]
            gk = np.linalg.lstsq(A, d[sel], rcond=None)[0][k]   # distance from the opening grows along +gk
            alt = shifted(pr, -1 if (gk > 0) != up else 1)
            if alt is not None and clear_of_drivers(alt):
                return alt
        for steps in (2, 3, 4, 6, 8):
            q = interface_at([walk(c, steps, up) for c in g], name)
            if q is not None and clear_of_drivers(q):
                return q
        return pr

    K = max(4, int(np.ceil(0.6 / bw)))                   # branches must stay apart this many slabs to count

    def reach(n, steps, up):
        seen, front = {n}, [n]
        for _ in range(steps):
            front = [x for f in front for x in (parents if up else children)[f] if x not in seen]
            seen.update(front)
        return seen

    def groups(n, nxt, up):
        """Branches leaving n (children, or parents going back) grouped when they come together again within K
        slabs: pieces of one passage around an obstacle, not separate paths."""
        sets = [(c, reach(c, K, up)) for c in nxt]
        out = []
        for c, rc in sets:
            for g in out:
                if any(rc & r2 for _, r2 in g):
                    g.append((c, rc))
                    break
            else:
                out.append([(c, rc)])
        return [[c for c, _ in g] for g in out if max(depth(c) if not up else len(reach(c, K, True)) for c, _ in g) >= 3]

    def termination_at(n, name):
        sel = np.where(node == n)[0]
        A = np.c_[P[:, sel].T, np.ones(len(sel))]
        g = np.linalg.lstsq(A, d[sel], rcond=None)[0][:3]
        if np.linalg.norm(g) < 1e-9:
            return None
        g = g / np.linalg.norm(g)
        pick = []
        V3 = P[:, sel].T
        for f, nair in faces:                            # the end wall: faces back into the dead end and carries
            if nair @ g > -0.7:                          # mesh points of it (not a wall of the next passage)
                continue
            on = np.abs((V3 - f.centre) @ nair) < 1e-3
            on &= np.all((V3 >= f.bbox[:3] - 1e-3) & (V3 <= f.bbox[3:] + 1e-3), axis=1)
            if on.sum() >= 3:
                pick.append(dict(centre=[float(x) for x in f.centre], area=float(f.area)))
        if not pick:
            return None
        return Proposal("termination", name, dict(method="faces", role="termination", faces=pick),
                        f"closed end of a dead end {depth(walk(n, 99, True)) * bw:.2f} m long")

    props, junctions, meets = [], 0, 0
    ends = [n for n in nodes if not children[n] and nvol[n] > small]
    # dead ends: duct-like (long against their width) and without a driver -> terminations
    terms, stub_leaves = [], set()
    for n in ends:
        if any(n in s for s in drv_side.values()):
            continue
        chain, k = [n], n
        while len(parents[k]) == 1 and len(children[parents[k][0]]) == 1:
            k = parents[k][0]
            chain.append(k)
        L = len(chain) * bw
        S = np.mean([nvol[c] for c in chain]) / bw
        if len(chain) >= 3 and L / np.sqrt(max(S, 1e-9)) > 2.0:
            pr = termination_at(n, "End")
            if pr:
                terms.append(pr)
                stub_leaves.add(n)

    def subtree(n):
        seen, front = {n}, [n]
        while front:
            front = [x for f in front for x in children[f] if x not in seen]
            seen.update(front)
        return seen

    def pure_stub(g):                                    # only duct-like dead ends without a driver
        st = set().union(*[subtree(c) for c in g])
        leaves = {x for x in st if not children[x]}
        return leaves <= stub_leaves and not any(st & sd for sd in drv_side.values())

    # closed ends need no termination since the closed-line extraction (block A): a dead-end stub without a driver
    # stays in its path (the path's closed line then runs from the stub's end); other branches get a cut
    for n in nodes:
        gs = [g for g in groups(n, children[n], False) if not pure_stub(g)]
        if len(gs) >= 2:                                 # the paths split here
            junctions += 1
            for g in gs:
                pr = place(g, False, f"Cut {len(props) + 1}")
                if pr:
                    props.append(pr)
        gp = groups(n, [p for p in parents[n] if nvol[p] > small], True)
        if len(gp) >= 2:                                 # paths meet again: a loop
            meets += 1
            for g in gp:
                pr = place([walk(p, 0, True) for p in g], True, f"Cut {len(props) + 1}")
                if pr:
                    props.append(pr)
    # merge cuts: the same cut proposed twice, and pieces of one plane (a passage that braces divide) into one
    out = []
    for pr in props:
        if pr.kind != "interface":
            out.append(pr)
            continue
        same = None
        for q in out:
            if q.kind != "interface":
                continue
            a, c = q.params, pr.params
            if np.linalg.norm(np.asarray(a["point"]) - np.asarray(c["point"])) < 2 * bw and a.get("axis") == c.get("axis"):
                same = ("dup", q)
                break
            if a.get("axis") is not None and a.get("axis") == c.get("axis") and abs(a["value"] - c["value"]) < bw / 2:
                k = a["axis"]
                ia = [i for i in range(3) if i != k]
                pa, pc = np.asarray(a["points"]), np.asarray(c["points"])
                # stacked pieces: side by side across the passage (close in-plane), not two far-apart branches
                if np.min(np.linalg.norm(pa[:, None, ia] - pc[None, :, ia], axis=2)) < 0.35:
                    same = ("piece", q)
                    break
        if same is None:
            out.append(pr)
        elif same[0] == "piece":
            q = same[1]
            q.params["points"] = q.params["points"] + pr.params["points"]
            q.note += ", several pieces around braces"
    _mirror_snap(out, bbox, bw)
    for i, pr in enumerate(x for x in out if x.kind == "interface"):
        pr.name = f"Cut {i + 1}"
    if meets:
        topo = "multi-path, the paths split and meet again"
    elif terms and inside and not junctions:
        topo = "one path with a dead end, a tapped horn or TL"
    elif terms and not junctions:
        topo = "one path with a dead end"
    elif junctions:
        topo = "branching paths"
    else:
        topo = "single path"
    def count(n, what):
        return f"{n} {what}{'' if n == 1 else 's'}"
    summary = (f"{region}: {topo}. {count(junctions, 'junction')}, {count(meets, 'meeting point')}, "
               f"{count(len(terms), 'dead end')}. {count(sum(p.kind == 'interface' for p in out), 'interface')} proposed.")
    return SplitPlan(region, topo, out, summary, dict(h=h, slab=bw, vertices=nv, length=dmax))


def _mirror_snap(props: list, bbox, tol: float) -> None:
    """Cuts that are near mirror images of each other across a mid-plane of the model are made exact mirror
    images, so the spaces between them come out equal and Tier 1 extracts one of each pair (the model itself is
    not checked for symmetry here: a cut that then misses the air is reported by the build as usual)."""
    ctr = (bbox[:3] + bbox[3:]) / 2
    cuts = [p for p in props if p.kind == "interface"]
    for k in range(3):
        def mir(x, k=k):
            y = np.array(x, float)
            y[k] = 2 * ctr[k] - y[k]
            return y
        done = set()
        for i, a in enumerate(cuts):
            if i in done:
                continue
            pa = np.asarray(a.params["points"], float).mean(axis=0)
            if abs(pa[k] - ctr[k]) < tol:                # on the mid-plane: its own image
                continue
            for j, b in enumerate(cuts):
                if j == i or j in done:
                    continue
                if np.linalg.norm(mir(pa) - np.asarray(b.params["points"], float).mean(axis=0)) > max(3 * tol, 0.15):
                    continue
                q = dict(a.params)
                q["point"] = mir(a.params["point"]).tolist()
                q["points"] = [mir(x).tolist() for x in a.params["points"]]
                if q.get("axis") is not None:
                    q["value"] = float(2 * ctr[k] - a.params["value"]) if q["axis"] == k else a.params["value"]
                else:
                    q["origin"] = mir(a.params["origin"]).tolist()
                    nn = np.array(a.params["normal"], float)
                    nn[k] = -nn[k]
                    q["normal"] = nn.tolist()
                b.params = q
                b.note += f", mirror image of the cut across {'xyz'[k]} = {ctr[k] * 1e3:.0f} mm"
                done.update((i, j))
                break


def apply_plan(definition, plan: SplitPlan, step=None):
    """A copy of the definition with the accepted proposals added as boundary elements. With the STEP: a cut where a
    chamber meets a line becomes a throat (tier1.throat_cuts, B-122)."""
    from .definition import Element, build
    d = definition.copy()
    added = []
    for pr in plan.proposals:
        if pr.accepted:
            e = Element("boundary", d.unique_name(pr.name), dict(pr.params))
            d.add(e)
            added.append(e.name)
    if step is not None and added:
        from .tier1 import throat_cuts
        for n in throat_cuts(build(step, d, display=False), d, added):
            d.get(n).params["role"] = "throat"
    return d


CHAMBER_SHARE = 0.75                 # a driver's part, a chamber alone, holding this share of a line's volume or more:
#                                      a chamber with a short duct joined at the interface (a throat), not a line cut
ALONG_SHARE = 1.5                    # an interface this many times the line's mean section (volume / longest box edge)
#                                      or larger runs along the line, not across it


def interface_checks(build, definition) -> list[Check]:
    """B-122 (the user, 19.11): the parts of a space cut by plain interfaces take the kind of the whole. Two cases the
    user should hear about. A driver's part that alone would be a chamber has become part of a line: if a chamber
    meets a line there, the boundary is a throat (BANDPASS1, a guide definition's Cut 1). An interface along a line, not
    across it: Tier 1 models the parts as lines side by side (TH_box cut lengthwise: first Ze peak 31.9 -> 15.7 Hz)."""
    from .tier1 import _region, _rule_kind, pocket_sides, whole_kinds, whole_region
    try:
        wk = whole_kinds(build, definition)
    except Exception:                                    # noqa: BLE001 - a partial build: nothing to say
        return []
    drivers = {d.name for d in definition.driver_like()}
    roles = definition.surface_roles()
    ps = pocket_sides(build, definition)
    out, seen = [], set()
    for n, v in wk.items():
        if n.startswith("__") or not isinstance(v, tuple):
            continue
        kind, ms, inner = v
        if len(ms) < 2 or ms in seen or kind != "line":
            continue
        seen.add(ms)
        parts = " + ".join(ms)
        for m in ms:
            r = _region(build, m)
            if r is None or definition.model_of(r) or not any(c in drivers for c in r["caps"]):
                continue
            if _rule_kind(build, definition, r, drivers, roles, ps)[0] != "chamber":
                continue
            total = sum(float((_region(build, x) or {}).get("volume", 0.0)) for x in ms)
            if total <= 0 or float(r["volume"]) < CHAMBER_SHARE * total:   # most of the "line" is this chamber, a short
                continue                                 # duct joined to it (the BANDPASS1's 22 L and its 1 L slot); not
            for i in [c for c in r["caps"] if c in inner]:   # a line cut across (TL_box: its driver end a third)
                out.append(Check("info", definition.owner(i) or i, f"{m} is part of the line {parts}. If a chamber meets "
                                 f"a line at {i}, set its role to throat.", m))
    from .tier1 import region_kinds
    kinds = region_kinds(build, definition)
    regs = {r["name"]: r for r in build.regions if not r["exterior"]}
    for i, c in (build.surfaces or {}).items():          # an interface along a line, plain or joining as a branch
        a, b_ = c.get("plus"), c.get("minus")
        if roles.get(i) != "interface" or a == b_ or a not in regs or b_ not in regs \
                or "line" not in (kinds.get(a), kinds.get(b_)):
            continue
        w = whole_region(build, [a, b_], [i])
        bb = w.get("bbox")
        if bb is None or not w.get("volume"):
            continue
        L = float(max(bb[3 + k] - bb[k] for k in range(3)))
        sec = float(w["volume"]) / L if L > 0 else 0.0
        if sec > 0 and float(c.get("area", 0.0)) > ALONG_SHARE * sec:
            out.append(Check("warning", definition.owner(i) or i, f"Cut the line across, not along. Reason: {i} runs "
                             f"along the line {a} + {b_}. Tier 1 models its parts as lines side by side.", a))
    return out
