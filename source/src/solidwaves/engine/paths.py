"""Check paths: the air spaces as Tier 1 will model them, with the centreline of every line, the forks where a line's
flow still splits into parallel paths (with a cut offered at each), the routes from each driver side to the
openings, and mirror-image paths.

Each line gets a quick potential solve on a coarse linear mesh - the same field Tier 1's area-profile extraction
solves, between the same ends (or the closed-pipe flow of a closed line) - and the air is cut into slabs of equal
potential. The connected pieces of air in each slab are the nodes of the line's skeleton (the slab's centre of
volume is a point of its centreline); where a slab holds two or more pieces of real size the flow runs in parallel
paths there (Tier 1's branch check counts the same pieces). Over BRANCH_SHARE of the line or more that is a fork: a
1D area profile cannot hold it, and an interface just past the split on each path separates them.

After a Tier 1 run the lengths, taps and centrelines come from the extraction itself (`with_model`).
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field

import numpy as np

from .assistant import BRANCH_SHARE, Check, _axis_snap
from .definition import DRIVERS_COUNTED, drivers_counted, natural_key  # noqa: F401 - (the rule lives with names_text)
from .geometry import MM
from .extraction import CONSERVE
from .medium import AIR

N_SLABS = 40                         # slabs of equal potential along a line


@dataclass
class Fork:
    space: str
    point: list                      # m, where the flow splits (or meets again)
    kind: str                        # "split" | "meet"
    paths: int                       # pieces after the split
    share: float                     # share of the line in parallel paths
    cuts: list = field(default_factory=list)     # boundary params of an interface on each path (role interface)
    nature: str = "parallel"         # "parallel" (paths of different length: a setup error), "mirror pair" (mirror
                                     # images: summed exactly in one area profile), "divided duct" (equal passages
                                     # side by side, e.g. a duct split by dividers: summed), "dead ends" (a closed
                                     # line with two dead ends of about equal depth, e.g. 6x6.5's T channel: summed)
    lengths: list = field(default_factory=list)  # m, along each path from the split to where they join again

    @property
    def error(self) -> bool:
        return self.nature == "parallel"


@dataclass
class Space:
    name: str
    kind: str                        # "line" | "chamber" | "port"
    reason: str
    volume: float                    # m^3
    centroid: list                   # m
    polylines: list = field(default_factory=list)     # [(n, 3) m] the centreline; several with forks
    branch: list = field(default_factory=list)        # per polyline: True where it runs in a parallel path
    length: float = 0.0              # m, along the centreline (Tier 1's length after a run)
    exact: bool = False              # lengths from Tier 1 (else from the quick solve)
    ends: dict = field(default_factory=dict)          # surface -> centre (m)
    taps: dict = field(default_factory=dict)          # driver side / joining surface -> (point m, distance from a m)
    stubs: dict = field(default_factory=dict)         # joining surface -> its distance from the line along the air (m)
    a: str | None = None             # the surface the length is measured from (None: the closed end)
    b: str | None = None
    closed_end: list | None = None   # m
    area_range: tuple | None = None  # (S min, S max) m^2 along the line: Tier 1's area profile (5-95 % by length,
                                     # held to volume / length), every parallel piece of a slab summed (the panel's
                                     # "cm²"; B-051, section_range)
    passage_range: tuple | None = None   # (S min, S max) m^2 of one passage: the main chain's slab pieces (the cut
                                         # size and on-side rules; Check paths only)
    mirror: str = ""                 # "mirror of Air 2, x = 0 mm, centreline 0.4 mm" or a near-miss note (display)
    mirror_of: str = ""              # the space this one is a mirror image of: its partner's name (B-304)
    forks: list = field(default_factory=list)
    stub_lines: list = field(default_factory=list)    # closed stubs beyond the openings the line ends in (B-290)
    view_lines: list = field(default_factory=list)    # the centreline for the view: points inside the air (a slab
                                                      # piece's centroid lies in the wall in a fold)
    main: int = 0                    # index of the main polyline (the others: side pieces, shown with Details)
    pockets: list = field(default_factory=list)       # dead-end side volumes: dict(volume m3, depth m, point m,
                                                      # f_quarter Hz, cut boundary params or None, impact text)
    mirror_plane: tuple | None = None                 # (axis, value m, overlap) of a symmetry inside the space
    nature: str = ""                 # "single path", "mirror pair", "divided duct", "parallel paths", ...
    proposals: list = field(default_factory=list)     # dict(kind, text, cut, ticked): interfaces Check paths offers
    caps: list = field(default_factory=list)          # the surfaces bounding it (a Tier 1 run's space is matched by
                                                      # these, not by name: with_model)
    tier2: bool = False              # set to Tier 2 (FEM): planned as its Tier 1 kind; its forks a warning, no cuts
                                     # offered (a cut splits the space and drops its Tier 2 entry)


@dataclass
class Paths:
    spaces: dict                     # name -> Space, in the tree's order
    routes: list = field(default_factory=list)        # dict(side, to, length, via) per route
    notes: list = field(default_factory=list)         # route comparisons (parallel routes, front / rear) at a
                                                      # frequency inside `band`
    route_notes: list = field(default_factory=list)   # (text, f Hz) every route comparison, whatever its frequency
    band: tuple | None = None        # (f lo, f hi) Hz the notes are for: the run's range below the Tier 1 accuracy
                                     # limit (set_note_band, with_model); None: every comparison is a note
    checks: list = field(default_factory=list)        # Check (error per fork)
    seconds: float = 0.0
    key: str = ""                    # geometry key of the definition it was made for
    braces: str = ""                 # how the braces were treated for the quick solve
    method: str = "mesh"             # "mesh" (tetrahedral potential solve) or "voxel" (paths_voxel)
    network: dict | None = None      # path_network.middle_paths: the lines the view draws (lines, taps, mouths)
    kept: list = field(default_factory=list)          # log lines: plates kept as walls (definition.braces_filled)
    dropped: list = field(default_factory=list)       # log lines: fork cuts left out (R2)
    reason: str = ""                 # why there is no enclosed air space (no spaces)
    extrusion_axis: int | None = None    # the model's 2.5D extrusion axis (StepModel.extrusion_any), None: not one

    @property
    def forks(self):
        """The forks that are setup errors (parallel paths of different length; in a Tier 2 space a warning)."""
        return [f for s in self.spaces.values() if not s.tier2 for f in s.forks if f.error]

    @property
    def all_forks(self):
        return [f for s in self.spaces.values() for f in s.forks]

    @property
    def proposals(self):
        return [dict(p, space=s.name) for s in self.spaces.values() for p in s.proposals]


# ---- the plan of a line (the same ends as Tier 1) ---------------------------------------------------------
def _plan(b, definition, region: dict, display=None, stubs: dict | None = None):
    """(a, c, taps, both, side_taps) of a line region, as Tier 1 plans it. display: a callable giving the display
    build (region and surface meshes) when `b` has none, for the route lengths of a junction. stubs: filled with
    the side openings' distances from the line (tier1.junction_plan)."""
    from .tier1 import junction_plan, pocket_sides
    drivers = {d.name for d in definition.driver_like()}
    roles = definition.surface_roles()
    name = region["name"]
    joins = [x for x in region["caps"] if pocket_sides(b, definition).get(x, ("", ""))[1] == name]
    ends = [x for x in region["caps"] if x not in drivers and x not in joins and roles.get(x) != "cap"]
    inside = [dn for dn, bd in b.drivers.items() if name in (bd["front"], bd["rear"])]
    both = [dn for dn in inside if b.drivers[dn]["front"] == b.drivers[dn]["rear"] == name]
    side_taps = list(joins)                              # pockets cut off at an interface: they join on the way
    from . import tier1 as _t1

    def jb():                                            # the display build (meshes) for the route lengths
        return b if region.get("mesh") is not None else (display() if display is not None else None)
    if inside and not both:                              # block N: mouths at one end of the space, one end
        ends = _t1.mouths_end(jb, b, name, ends, inside)
    if len(ends) == 1 and roles.get(ends[0]) != "termination":
        fed = _t1.driver_fed_plan(jb, b, definition, region) if inside and not both else None
        if fed is not None:                              # auto T-junctions on a space fed from its far wall
            grp, mouth, joining = fed
            return grp, mouth, [x for x in inside if x != grp], both, joining
        return None, ends[0], [x for x in inside], both, side_taps
    sp = _t1.split_ends(b, definition, region) if not both and len(ends) >= 2 else None
    if sp is not None and sp[0] is not None and {sp[0], sp[1]} <= set(ends):   # a part of a split horn fed
        return sp[0], sp[1], list(inside), both, side_taps + [x for x in ends if x not in sp[:2]]   # through sp[0]
    if inside and not both and len(ends) >= 2:
        fed = _t1.driver_fed_plan(jb, b, definition, region)
        if fed is not None:                              # drivers on the far wall from the mouth: a line from the
            grp, mouth, joining = fed                    # drivers (one end, tier1.GROUP: "Driver 1 + Driver 2",
            return grp, mouth, [x for x in inside if x != grp], both, joining   # one driver: its name) to the mouth
        if sp is not None and sp[1] in ends:             # a split horn's driver part, its drivers off the far wall:
            return None, sp[1], list(inside), both, side_taps + [x for x in ends if x != sp[1]]   # a closed line
    if len(ends) >= 3 and not any(roles.get(x) == "termination" for x in ends):
        bb, reg = b, region
        if region.get("mesh") is None and display is not None:
            bb = display() or b
            reg = next((x for x in bb.regions if x["name"] == name), None) if bb is not b else None
        a, c, side, st = junction_plan(bb, name, ends, reg, driver=bool(inside))
        if stubs is not None:
            stubs.update(st)
        return a, c, [dn for dn in inside if dn not in (a, c)], both, side_taps + side
    if len(ends) == 2:
        a, c = ends
        if roles.get(c) == "termination":
            a, c = c, a
        return a, c, [dn for dn in inside if dn not in (a, c)], both, side_taps
    if len(ends) == 1 and len(inside) >= 1:            # a termination and a driver end: from the termination
        dn = next(x for x in region["caps"] if x in drivers)
        return ends[0], dn, [x for x in inside if x != dn], both, side_taps
    if not ends and inside and not both:               # sealed: a closed line from the far closed end to a diaphragm,
        dn = _t1.sealed_end(b, name, inside)             # the others tapped, as Tier 1 plans it (VM 11.11 R10, B-012)
        return None, dn, [x for x in inside if x != dn], both, side_taps
    return None, None, inside, both, side_taps


def _side(b, dn, region):
    bd = b.drivers.get(dn, {})
    return "front" if bd.get("front") == region else "rear"


# ---- the quick solve -------------------------------------------------------------------------------------------
class OpenModel:
    """One build of a definition kept open for the quick solves of all its line spaces (B-174: Check paths built the
    model again for each line space, the large model 11 times with its 14 braces filled). Each mesh puts the model back
    (meshing.kept). gmsh holds one model at a time: another build in between (the display build, a plan's) closes
    it, and it is opened again on the next use. get() -> (StepModel, BuildResult); close() at the end. opens: how many
    times it was built."""

    def __init__(self, step_path, definition):
        self.step_path, self.definition, self.m, self.b, self.opens = step_path, definition, None, None, 0
        self._token = None

    def _alive(self) -> bool:
        import gmsh
        return (self.m is not None and not getattr(self.m, "changed", False) and gmsh.isInitialized()
                and gmsh.option.getString("General.DefaultFileName") == self._token)

    def get(self):
        if not self._alive():
            import gmsh

            from .tier1 import _open
            self.close()
            self.m, self.b, _ = _open(self.step_path, self.definition)
            self.opens += 1
            self._token = f"solidwaves-paths-{id(self)}-{self.opens}"
            gmsh.option.setString("General.DefaultFileName", self._token)   # (a later build resets it: ours is gone)
        return self.m, self.b

    def adopt(self, m, b, token):
        """A build already open (the last one Check paths made, gmsh's DefaultFileName set to `token`): used while
        gmsh still holds it."""
        import gmsh
        if gmsh.isInitialized() and gmsh.option.getString("General.DefaultFileName") == token:
            self.m, self.b, self._token = m, b, token

    def close(self):
        if self._alive():
            self.m.__exit__(None, None, None)
        self.m, self.b, self._token = None, None, None


def _solve_line(step_path, definition, region: dict, a, c, both, h, tier1=None, model: OpenModel | None = None):
    """Coarse P1 potential of one line: phi 0 at a, 1 at c (a = None: the closed-pipe flow from the dead end).
    tier1: a dict that gets Tier 1's own measure of the line where Tier 1 takes it on the 2.5D section
    (tier1_section_measure; keys "taps" in, "length" and "taps_x" out). B-151. model: the build kept open for every
    line space (OpenModel); without it the model is built for this line alone."""
    from skfem import Basis, BilinearForm, ElementTetP1, LinearForm, asm, condense
    from skfem.helpers import dot, grad

    from .extraction import DEAD_END_SHARE, crack, dead_end_ratio, solve_spd
    from .meshing import mesh_regions
    from .tier1 import GROUP, _open, _section_plan
    m, b = model.get() if model is not None else _open(step_path, definition)[:2]
    try:
        caps = [x for x in (a, c) if x is not None]
        parts = [y for x in caps for y in x.split(GROUP)]
        how = None
        if tier1 is not None:
            try:                                         # (read only: before the 3D mesh takes the other volumes)
                how = _section_plan(m, region["name"], parts, sorted(tier1.get("exempt", [])), list(both))
            except Exception:                            # noqa: BLE001 - the quick solve's own measure stays
                how = None
        md = mesh_regions(m, [region["name"]], h, caps=parts, walls=list(both), keep_model=model is not None)
        if how is not None and how.get("ok"):
            try:
                tier1.update(tier1_section_measure(m, b, region["name"], a, c, both, how, tier1.get("points", {}),
                                                   keep=model is not None))
            except Exception:                            # noqa: BLE001 - the quick solve's own measure stays
                pass
    finally:
        if model is None:
            m.__exit__(None, None, None)
    md = close_seams(md, h)
    for x in caps:                                       # a group end (the drivers of a driver-fed line): one facet set
        if GROUP in x:
            md.facets[x] = np.unique(np.concatenate([md.facets[y] for y in x.split(GROUP) if y in md.facets]))
    if both:
        md = crack(md, {dn: (np.asarray(b.surfaces[dn]["centre"], float), np.asarray(b.surfaces[dn]["normal"], float))
                        for dn in both})
    mesh = md.mesh
    ib = Basis(mesh, ElementTetP1())
    A = asm(BilinearForm(lambda u, v, w: dot(grad(u), grad(v))), ib)
    zero = np.nonzero(np.abs(A.diagonal()) < 1e-300)[0]
    x0 = 0.0
    if a is None:                                        # closed line: Tier 1's two steps (extraction.closed_extraction)
        rhs = asm(LinearForm(lambda v, w: v), ib)        # 1. uniform compression, the exit at c: the dead end
        D1 = ib.get_dofs(md.facets[c]).all()
        D = np.unique(np.r_[D1, zero])
        I = ib.complement_dofs(D)
        Ai, bi = condense(A, rhs, D=D)[:2]
        u = np.zeros(ib.N)
        u[I] = solve_spd(Ai.tocsr(), bi, 3, maxiter=300, what="path")[0]
        t = np.sqrt(np.clip(1 - dead_end_ratio(A, u, 2.0 if both else DEAD_END_SHARE), 0.0, 1.0))   # 0 at each dead end
        D0 = np.nonzero(t <= T0)[0]                      # 2. phi = 0 on the air about 2 % in, 1 at c
        x = np.zeros(ib.N)
        x[D1] = 1.0
        I = ib.complement_dofs(np.unique(np.r_[D0, D1, zero]))
        Ai, bi = condense(A, np.zeros(ib.N), x=x, I=I)[:2]
        x[I] = solve_spd(Ai.tocsr(), bi, 3, maxiter=300, what="path")[0]
        phi = x
        from .extraction import iso_measure       # the air behind that level adds its length: V0 / S(t0)
        vol, _ = _cells(mesh)
        V0 = float(vol[t[mesh.t].mean(axis=0) <= T0].sum())
        x0 = V0 / max(float(iso_measure(mesh.p, mesh.t, t, T0)), 1e-12)
    else:
        D0, D1 = ib.get_dofs(md.facets[a]).all(), ib.get_dofs(md.facets[c]).all()
        x = np.zeros(ib.N)
        x[D1] = 1.0
        I = ib.complement_dofs(np.unique(np.r_[D0, D1, zero]))
        Ai, bi = condense(A, np.zeros(ib.N), x=x, I=I)[:2]
        x[I] = solve_spd(Ai.tocsr(), bi, 3, maxiter=300, what="path")[0]
        phi = x
    return mesh, phi, b, x0


T0 = 0.02                            # the closed line's phi = 0 level (as extraction.closed_extraction)
SEAM = 0.0015                        # m: a cell with every corner on the walls and thinner than this lies in a CAD seam


def close_seams(md, h: float):
    """The mesh without the cells of CAD seams: a cell whose four corners all lie on the walls and whose height
    is under SEAM (and a tenth of the cell size). A seam between two panels is air in the model, too thin for a cell
    inside it: its cells span it from wall to wall and the quick solve's flow passed through. TH4, B-207:
    a seam under 0.5 mm between the front baffle and the closed end channel's floor, the full width, joined the closed
    end to the mouth. The flow then split into "2 parallel paths" and Tier 1 refused the line. Facet groups are kept."""
    from skfem import MeshTet
    m = md.mesh
    if m.dim() != 3 or m.nelements == 0:
        return md
    bnd = np.zeros(m.nvertices, bool)
    bnd[m.facets[:, m.boundary_facets()].ravel()] = True
    allb = bnd[m.t].all(axis=0)
    if not allb.any():
        return md
    X = m.p[:, m.t]                                      # (3, 4, n)
    vol = np.abs(np.einsum("ij,ij->j", X[:, 1] - X[:, 0], np.cross(X[:, 2] - X[:, 0], X[:, 3] - X[:, 0], axis=0))) / 6
    area = np.max([0.5 * np.linalg.norm(np.cross(X[:, b] - X[:, a], X[:, c] - X[:, a], axis=0), axis=0)
                   for a, b, c in ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3))], axis=0)
    drop = allb & (3 * vol / np.maximum(area, 1e-30) < min(SEAM, 0.1 * h))
    if not drop.any():
        return md
    keep = np.flatnonzero(~drop)
    t = m.t[:, keep]
    used = np.unique(t)
    rm = -np.ones(m.nvertices, int)
    rm[used] = np.arange(len(used))
    new = MeshTet(m.p[:, used], rm[t])
    look = {tuple(c): i for i, c in enumerate(np.sort(new.facets, axis=0).T)}
    facets = {}
    for k, idx in md.facets.items():
        tri = np.sort(rm[m.facets[:, idx]], axis=0)
        facets[k] = np.array(sorted(look[tuple(c)] for c in tri.T if c.min() >= 0 and tuple(c) in look), int)
    elements = {k: np.flatnonzero(np.isin(keep, v)) for k, v in md.elements.items()}
    return type(md)(new, elements, facets, dict(md.stats, seam_cells=int(drop.sum())))


def _tier1_tap_points(b, definition, name, taps, both, side_taps) -> dict:
    """The tap points Tier 1 places on a line (tier1.assemble's plan), under Check paths' keys: a diaphragm inside
    the line 5 mm in front of and behind it ("Driver 1 front", "Driver 1 rear"), a driver with one side on it at
    its surface (a faces driver's rear at its rear faces), a path joining on the way at its surface's centre."""
    out = {}
    for srf in side_taps:
        out[srf] = np.asarray(b.surfaces[srf]["centre"], float)
    for dn in [x for x in taps if x not in side_taps and x in b.surfaces]:
        sd = b.surfaces[dn]
        if dn in both:
            e = definition.get(dn)
            sgn = 1 if sd.get("method") == "faces" else float((e.params if e else {}).get("front_sign", 1) or 1)
            n = np.asarray(sd["normal"], float) * sgn
            out[f"{dn} front"] = np.asarray(sd["centre"], float) + 0.005 * n
            out[f"{dn} rear"] = np.asarray(sd.get("rear_centre", sd["centre"]), float) - 0.005 * n
            continue
        front = (b.drivers.get(dn) or {}).get("front")
        centre = sd.get("rear_centre", sd["centre"]) if (sd.get("method") == "faces" and front != name) else sd["centre"]
        out[f"{dn} {_side(b, dn, name)}"] = np.asarray(centre, float)
    return out


def tier1_section_measure(m, b, line, a, c, both, how, points, keep: bool = False) -> dict:
    """B-151: a line that Tier 1 measures on its 2.5D section (tier1._line_profile: the extrusion's middle plane,
    quadratic elements) measured the same way here, on the model the quick solve opened, at Tier 1's coarse mesh: its
    length and the taps at `points` ({key: point m}) as Tier 1 places them (a tap at its segment of the profile). The
    quick solve's 3D P1 field on its coarse cells read COMPOUND2 v2 1x21's short channel 0.634 m with the driver rear at 0.351 m,
    Tier 1 0.612 and 0.322 m: the coarse cells (8 mm cells: 0.623 / 0.337 m) and the 3D air against the section.
    Returns dict(length, taps_x={key: m}, section=True)."""
    from .extraction import path_x
    from .tier1 import Tier1Settings, _extract, _grouped, _line_ends, _phi_at, _section_mesh
    s = Tier1Settings().resolved()
    walls = {dn: (np.asarray(b.surfaces[dn]["centre"], float), np.asarray(b.surfaces[dn]["normal"], float))
             for dn in both} or None
    ends, parts = _line_ends(a, c)
    md = _section_mesh(m, line, how, parts, s, walls, keep=keep)
    res = _extract(_grouped(md, ends), a, c, s, walls, how["height"])
    taps = {key: float(path_x(res, _phi_at(res, np.asarray(p, float)))) for key, p in points.items()}   # as drawn
    return dict(length=float(path_x(res, 1.0)), taps_x=taps, section=True)


def _cells(mesh):
    """Volume (area in 2D) and |grad phi| factor matrices per element of a P1 simplex mesh: (vol, E) with E the
    edge vectors from vertex 0 ((ne, d, d), rows = edges)."""
    P, T = mesh.p, mesh.t
    d = P.shape[0]
    X = P[:, T]                                          # (d, d + 1, ne)
    E = np.transpose(X[:, 1:, :] - X[:, :1, :], (2, 1, 0))   # (ne, d, d): rows edges
    vol = np.abs(np.linalg.det(E)) / (2.0 if d == 2 else 6.0)
    return vol, E


def _grad_norm(mesh, phi):
    """(element volumes, |grad phi| per element) of a P1 potential."""
    vol, E = _cells(mesh)
    dphi = (phi[mesh.t[1:]] - phi[mesh.t[0]]).T          # (ne, d)
    ok = vol > 1e-18
    g = np.zeros_like(dphi)
    g[ok] = np.linalg.solve(E[ok], dphi[ok][..., None])[..., 0]
    return vol, np.linalg.norm(g, axis=1)


def _flux_below(mesh, phi):
    """(levels, G, Q): G(level) = the flux int |grad phi| dV of the cells below a potential level, each cell's flux
    spread evenly over its phi range (piecewise linear in the level, exact at the breakpoints); Q = int |grad phi|^2
    dV. Tier 1's distance of a level from phi = 0 is G / Q (coarea)."""
    vol, gn = _grad_norm(mesh, phi)
    pv = phi[mesh.t]
    p0, p1 = pv.min(axis=0), pv.max(axis=0)
    w, span = vol * gn, p1 - p0
    ok = (span > 1e-15) & (w > 0)                        # (a cell at one potential carries no flux)
    lv = np.r_[p0[ok], p1[ok]]
    sl = np.r_[w[ok] / span[ok], -w[ok] / span[ok]]      # the slope of G changes at each cell's ends
    o = np.argsort(lv, kind="stable")
    lv, sl = lv[o], sl[o]
    G = np.r_[0.0, np.cumsum(np.cumsum(sl)[:-1] * np.diff(lv))] if len(lv) else np.zeros(0)
    return lv, G, float((vol * gn * gn).sum())


def coarea_sections(mesh, phi, nb: int = N_SLABS) -> np.ndarray:
    """The section S (m^2) of nb slabs of equal LENGTH along Tier 1's line (x(phi) = int S dphi / Q, coarea), every
    piece of a slab summed: S = slab length / its potential step x Q (the co-area formula: int over a slab of S dphi =
    int over its cells of |grad phi| dV). Tier 1's area profile is the same S(x) (to_profile; its range: section_range
    with the segment lengths). B-051: the large model's Air 2 read 23-240 cm², one of four pockets, for 118 L over 0.97 m; summed
    356-2150 cm². B-051 follow-up: slabs of equal potential (the first version) put 36 of 40 slabs into the first
    3 cm of PHstandard's Air 3 (a wedge 0.38 m long: the potential drops 90 % in its narrow tip), so the range read
    0-27 cm² for a mean of 104; by length 2-169 cm². Block M: Tier 1's profile holds the line's air (coarea), so a
    slab's section is its air over its length on that profile."""
    if CONSERVE:
        from .extraction import volume_below
        vol, gn = _grad_norm(mesh, phi)
        Q = max(float((vol * gn * gn).sum()), 1e-30)
        v = np.asarray(phi, float)[:mesh.p.shape[1]]
        lo, hi = float(v.min()), float(v.max())
        if hi - lo <= 1e-12:
            return np.zeros(0)
        edges = np.linspace(lo, hi, 301)
        cum = np.r_[0.0, volume_below(mesh.p, mesh.t, v, edges[1:-1]), float(vol.sum())]
        xs = np.r_[0.0, np.cumsum(np.sqrt(np.maximum(np.diff(cum), 0.0) * np.diff(edges) / Q))]
        if xs[-1] <= 0:
            return np.zeros(0)
        xe = np.linspace(0.0, xs[-1], nb + 1)
        return np.diff(np.interp(xe, xs, cum)) / np.diff(xe)
    lv, G, Q = _flux_below(mesh, phi)
    if len(lv) < 2 or G[-1] <= 0 or lv[-1] - lv[0] <= 1e-12:
        return np.zeros(0)
    keep = np.r_[True, np.diff(G) > 0]                   # G strictly increasing for the inverse (levels without cells
    gx, lx = G[keep], lv[keep]                           # in between: one step)
    pe = np.interp(np.linspace(0.0, G[-1], nb + 1), gx, lx)
    dp = np.diff(pe)
    return np.where(dp > 0, (G[-1] / nb) / np.maximum(dp, 1e-300), 0.0)


TAPER, TAPER_REACH = 0.9, 0.4    # B-051: a closed end's taper, below 0.9 of the median section within one width
#                                  of the end, left out of the range (at most 40 % of the line's length)


def end_taper(S, w, closed=(False, False)) -> tuple[int, int]:
    """(i0, i1): the pieces S[i0:i1] of a profile in order along the line without the taper at its closed ends
    (closed: (start, end)). Tier 1's line starts at a point of the closed end, so its iso-surfaces fan out over about
    one width of the passage: COMPOUND1's Air 2, a box of 2000-3650 cm² slices, starts at 35 cm² and reaches 2000 cm²
    after 0.25 m (B-051); TL_box, 676 cm² throughout, read 447-680 cm². From each closed end the pieces below TAPER
    times the length-weighted median are left out, within the width sqrt(median) and TAPER_REACH of the length. An
    open end is kept: a horn's throat is its geometry."""
    n = len(S)
    if n < 5 or not any(closed):
        return 0, n
    o = np.argsort(S)
    c = (np.cumsum(w[o]) - 0.5 * w[o]) / w.sum()
    med = float(np.interp(0.5, c, S[o]))
    floor = TAPER * med
    reach = min(TAPER_REACH * w.sum(), float(np.sqrt(med)))
    i0, i1 = 0, n
    if closed[0]:
        while i0 < n - 1 and S[i0] < floor and w[:i0 + 1].sum() <= reach:
            i0 += 1
    if closed[1]:
        while i1 > i0 + 1 and S[i1 - 1] < floor and w[i1 - 1:].sum() <= reach:
            i1 -= 1
    return i0, i1


def section_range(S, dx=None, mean: float | None = None, q=(0.05, 0.95), closed=(False, False),
                  length: float | None = None) -> tuple | None:
    """The panel's section range of a line (m^2): the 5-95 % of S by length, S per piece and dx its length along the
    line (None: equal pieces), widened to the line's mean section (mean: volume / length, the row's own numbers).
    By length: Tier 1's profile has pieces of equal potential, so a narrow closed end that holds most of the
    potential drop in a few cm (a wedge tip, a corner the dead end is pinned in) counted as most of the line (B-051
    follow-up: PHstandard's Air 3 read 0-27 cm² for a mean of 104). closed (start, end): S in order along the line,
    the taper at a closed end left out (end_taper). The mean: the air beside the line's section (the outer corners
    of a fold, pockets: Tier 1's extra volume) lifts volume / length above S (6x6.5's Air 2: S 295-411 cm², 416 by
    volume). None without a section."""
    S = np.asarray(S, float).ravel()
    w = (np.full(S.shape, (length or 1.0) / max(len(S), 1)) if dx is None else np.asarray(dx, float).ravel())
    k = (S > 0) & (w > 0) & np.isfinite(S)
    if k.all() and any(closed):
        i0, i1 = end_taper(S, w, closed)
        S, w = S[i0:i1], w[i0:i1]
        k = k[i0:i1]
    if not k.any():
        return None
    o = np.argsort(S[k])
    s, ww = S[k][o], w[k][o]
    c = (np.cumsum(ww) - 0.5 * ww) / ww.sum()           # each piece's middle on the length scale
    lo, hi = (float(np.interp(x, c, s)) for x in q)
    if mean is not None and np.isfinite(mean) and mean > 0:
        lo, hi = min(lo, float(mean)), max(hi, float(mean))
    return lo, hi


def coarea(mesh, phi, nb: int = 300, drawn: bool = False):
    """Tier 1's length of a line from its potential, by Tier 1's own rule (extraction.to_profile, block M): each of
    nb bins of equal potential step is the uniform duct with the bin's air v and its inertance share dphi / Q, so
    its length is sqrt(v dphi / Q). Q = int |grad phi|^2 dV. Returns (L, x_at) with x_at(value) the distance of a
    potential level from the lowest one. Before block M: the co-area length int |grad phi| dV / Q, the iso-surface
    profile's, which left the air beside the flow out (B-264). drawn: that co-area length, the passage as drawn: Check
    paths shows it (the user 30.11, B-269)."""
    from .extraction import volume_below
    vol, gn = _grad_norm(mesh, phi)
    Q = max(float((vol * gn * gn).sum()), 1e-30)
    if drawn or not CONSERVE:                            # the drawn length, or SOLIDWAVES_T1_CONSERVE=0
        pe = phi[mesh.t].mean(axis=0)
        order = np.argsort(pe)
        cw = np.cumsum((vol * gn)[order]) / Q
        return float(cw[-1]) if len(cw) else 0.0, \
            lambda value: float(np.interp(value, pe[order], cw, left=0.0, right=float(cw[-1]) if len(cw) else 0.0))
    v = np.asarray(phi, float)[:mesh.p.shape[1]]
    lo, hi = float(v.min()), float(v.max())
    if hi - lo <= 1e-12:
        return 0.0, lambda value: 0.0
    edges = np.linspace(lo, hi, nb + 1)
    cum = np.r_[0.0, volume_below(mesh.p, mesh.t, v, edges[1:-1]), float(vol.sum())]
    xs = np.r_[0.0, np.cumsum(np.sqrt(np.maximum(np.diff(cum), 0.0) * np.diff(edges) / Q))]

    def x_at(value):
        return float(np.interp(value, edges, xs))
    return float(xs[-1]), x_at


def _skeleton(mesh, phi, nb=N_SLABS, min_share=0.06):
    """Slab pieces of a potential on a tetrahedral mesh: nodes (bin, centroid, volume), the links between pieces
    of neighbouring slabs, and the significant pieces per slab."""
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components
    P, T = mesh.p, mesh.t
    X = P[:, T]
    vol, _ = _cells(mesh)
    cen = X.mean(axis=1)
    pe = phi[T].mean(axis=0)
    lo, hi = float(pe.min()), float(pe.max())
    k = np.clip(((pe - lo) / max(hi - lo, 1e-12) * nb).astype(int), 0, nb - 1)
    f2t = mesh.f2t
    inner = f2t[1] >= 0
    e0, e1 = f2t[0][inner], f2t[1][inner]
    same = k[e0] == k[e1]
    G = sp.coo_matrix((np.ones(int(same.sum())), (e0[same], e1[same])), shape=(mesh.nelements,) * 2)
    _, lab = connected_components(G, directed=False)
    nodes = np.unique(lab)
    nvol = np.bincount(lab, weights=vol)
    ncen = np.vstack([np.bincount(lab, weights=vol * cen[i]) for i in range(cen.shape[0])]) / np.maximum(nvol, 1e-30)
    nbin = np.zeros(lab.max() + 1, int)
    nbin[lab] = k
    binvol = np.bincount(k, weights=vol, minlength=nb)
    sig = {n for n in nodes if nvol[n] >= min_share * binvol[nbin[n]] and nvol[n] >= 2e-4 * vol.sum()}
    cross = (k[e0] != k[e1])
    links = set()
    for x, y in zip(lab[e0[cross]], lab[e1[cross]]):
        if x != y:
            links.add((min(x, y), max(x, y)))
    per_bin = {i: [n for n in sig if nbin[n] == i] for i in range(nb)}
    nin = ncen.T.copy()                                  # per piece: its element nearest the centroid (in the air)
    order = np.argsort(lab, kind="stable")
    starts = np.searchsorted(lab[order], np.arange(lab.max() + 1))
    ends_ = np.r_[starts[1:], len(order)]
    for n in nodes:
        el = order[starts[n]:ends_[n]]
        q = cen[:, el].T
        nin[n] = q[int(np.argmin(np.linalg.norm(q - ncen.T[n], axis=1)))]
    return dict(lab=lab, k=k, vol=vol, cen=cen, nvol=nvol, ncen=ncen.T, nbin=nbin, sig=sig, links=links,
                per_bin=per_bin, nb=nb, nin=nin)


def _chains(sk):
    """The skeleton's significant pieces as chains (polylines of slab centroids) between forks and ends."""
    sig, links = sk["sig"], sk["links"]
    adj = {n: set() for n in sig}
    for x, y in links:
        if x in sig and y in sig:
            adj[x].add(y)
            adj[y].add(x)
    seen_e, out = set(), []
    order = sorted(sig, key=lambda n: sk["nbin"][n])
    starts = [n for n in order if len(adj[n]) != 2] or order[:1]
    for s0 in starts:
        for nxt in sorted(adj[s0], key=lambda n: sk["nbin"][n]):
            if (min(s0, nxt), max(s0, nxt)) in seen_e:
                continue
            chain = [s0, nxt]
            seen_e.add((min(s0, nxt), max(s0, nxt)))
            while len(adj[chain[-1]]) == 2:
                cand = [n for n in adj[chain[-1]] if (min(n, chain[-1]), max(n, chain[-1])) not in seen_e]
                if not cand:
                    break
                seen_e.add((min(cand[0], chain[-1]), max(cand[0], chain[-1])))
                chain.append(cand[0])
            if sk["nbin"][chain[0]] > sk["nbin"][chain[-1]]:
                chain = chain[::-1]
            out.append(chain)
    if not out and sig:
        out = [order]
    return out



def _voxel_sides(region: dict, surfaces: dict, definition, drivers: list):
    """A space's air on a voxel grid with each driver's diaphragm made a wall (a disc two cells wider than the cone:
    no leak round its rim): (grid, {driver: (front voxels, rear voxels)}), the front by the definition's front_dir /
    front_sign. (None, {}) without a boundary mesh. region / surfaces: a display build's."""
    from .paths_voxel import voxelise, wall
    msh = region.get("mesh_closed") or region.get("mesh")
    if msh is None or not len(msh["triangles"]):
        return None, {}
    V = float(region["volume"])
    g = max(float(np.clip(V ** (1 / 3) / 70, 0.005, 0.012)), (V / 2.5e6) ** (1 / 3))
    grid = voxelise(np.asarray(msh["points"], float), np.asarray(msh["triangles"]), g)
    sides = {}
    for dn in drivers:
        sd = surfaces.get(dn)
        if sd is None or "mesh" not in sd:
            continue
        e = definition.get(dn)
        nrm = np.asarray(sd["normal"], float)
        fd = e.params.get("front_dir") if e is not None else None
        if fd is not None:
            nrm = nrm * (1.0 if nrm @ np.asarray(fd, float) >= 0 else -1.0)
        elif sd.get("method") != "faces" and e is not None:
            nrm = nrm * float(e.params.get("front_sign", 1) or 1)
        P, T = np.asarray(sd["mesh"]["points"], float), np.asarray(sd["mesh"]["triangles"])
        c0 = P.mean(0)
        rr = np.linalg.norm(P - c0, axis=1).max()
        sides[dn] = wall(grid, c0 + (P - c0) * (rr + 2.0 * grid.g) / max(rr, 1e-6), T, front=nrm)
    return grid, sides


def _closed(grid, cuts):
    """The grid's air with each cut's piece of plane closed (the piece of the axis slice through the cut's point,
    inside its clip box when it has one), labelled by 26-connected pieces; None when a cut misses the air."""
    from scipy import ndimage
    occ = grid.occ.copy()
    for c in cuts:
        k = c.get("axis")
        if k is None:
            return None
        i0 = int(np.floor((c["value"] - grid.lo[k]) / grid.g))
        if not 0 <= i0 < occ.shape[k]:
            return None
        sl = [slice(None)] * 3
        sl[k] = i0
        view = occ[tuple(sl)]
        if c.get("clip") is not None:                    # the CAD face stops at the clip box
            lo_, hi_ = np.asarray(c["clip"][:3], float), np.asarray(c["clip"][3:], float)
            J = np.argwhere(np.ones(view.shape, bool))
            I3 = np.insert(J, k, i0, axis=1)
            X = grid.xyz(I3)
            inside = np.all((X >= lo_) & (X <= hi_), axis=1).reshape(view.shape)
            view = view & inside
        lab2, _ = ndimage.label(view, np.ones((3, 3)))
        I, ok = grid.index(np.asarray(c["point"], float))
        if not ok:
            return None
        I2 = tuple(int(x) for j, x in enumerate(I) if j != k)
        if lab2[I2] == 0:
            return None
        cur = occ[tuple(sl)]
        cur[lab2 == lab2[I2]] = False
        occ[tuple(sl)] = cur
    lab, _ = ndimage.label(occ, np.ones((3, 3, 3)))
    return lab


def _pieces(lab, side, share=0.0) -> set:
    """The pieces of air (lab: _closed's labels) holding more than `share` of a driver side's voxels."""
    v, n = np.unique(lab[tuple(side.T)], return_counts=True)
    keep = n > share * max(int(n[v != 0].sum()), 1)
    return set(v[keep & (v != 0)].tolist())


def _joined(lab, sides, share=0.0) -> set:
    """The drivers whose front and rear still share a piece of air (lab: _closed's labels); share: a side's voxels
    in a piece below this share do not count (the side's disc is drawn two cells wider than the cone)."""
    out = set()
    for dn, (front, rear) in sides.items():
        if _pieces(lab, front, share) & _pieces(lab, rear, share):
            out.add(dn)
    return out


def driver_split_cuts(region: dict, surfaces: dict, definition, drivers: list, mouth: str) -> list:
    """Interfaces that give each side of a driver its own path, for a space that holds both sides of its drivers
    and a mouth (a compound horn drawn as one air space: the rear paths run round into the front space through the
    windows). Per driver: the route from the face with the longer way out to the mouth, cut just before it enters
    the other face's own air (the voxels on a route from that face to the mouth no longer than its route + 10 % +
    two cells): there the longer path joins (the window). Both faces are tried, so which one the definition calls
    front does not matter. Only where it joins away from the cone (a quarter of the shorter way out or more): a
    tapped horn's rear path reaches the front tap at the cone itself, one line. The plane is the nearest axis plane
    across the route.
    region / surfaces: a display build's (region and surface meshes)."""
    from .paths_voxel import dijkstra, seeds_on, trace
    if mouth not in surfaces or "mesh" not in surfaces[mouth]:
        return []
    grid, sides = _voxel_sides(region, surfaces, definition, drivers)
    if grid is None:
        return []
    g = grid.g
    ms = seeds_on(grid, np.asarray(surfaces[mouth]["mesh"]["points"], float),
                  np.asarray(surfaces[mouth]["mesh"]["triangles"]))
    if not len(ms) or not sides:
        return []
    Dm, pred = dijkstra(grid, ms)
    from scipy import ndimage

    def join(front, rear):
        """The point and axis where the route from `rear` to the mouth joins `front`'s way out, or None."""
        Df, _ = dijkstra(grid, front)
        Lf = float(np.min(Df[tuple(ms.T)]))
        if not np.isfinite(Lf):
            return None
        frontish = np.isfinite(Df) & (Df + Dm <= 1.10 * Lf + 2 * g)
        r0 = rear[int(np.argmin(Dm[tuple(rear.T)]))]
        if not np.isfinite(Dm[tuple(r0)]):
            return None
        path = trace(pred, grid.occ.shape, r0)[::-1]          # rear face -> mouth
        on = frontish[tuple(path.T)]
        j = int(np.argmax(on)) if on.any() else -1
        if j < 4 or float(Dm[tuple(path[0])]) < 1.5 * Lf:     # the rear joins at once, or no longer way round:
            return None                                       # no rear path of its own (a chamber)
        if float(Df[tuple(path[j])]) < max(4 * g, 0.25 * Lf):  # it joins at the cone itself: a tapped horn's one
            return None                                       # line with both taps, nothing to split
        for k0 in range(max(1, j - 2), max(0, j - 60), -1):   # back along the rear route until the plane's piece of
            q = grid.xyz(path[k0])                            # air holds the rear path only (at the window itself
            tg = grid.xyz(path[min(len(path) - 1, k0 + 4)]) - grid.xyz(path[max(0, k0 - 4)])   # the plane would cut
            if np.linalg.norm(tg) < 1e-9:                     # the front space too)
                continue
            k, _ = _axis_snap(tg, 55.0)
            if k is None:
                continue
            sl = [slice(None)] * 3
            sl[k] = int(path[k0][k])
            lab2, _ = ndimage.label(grid.occ[tuple(sl)], np.ones((3, 3)))
            I2 = tuple(int(x) for jj, x in enumerate(path[k0]) if jj != k)
            if lab2[I2] == 0:
                continue
            piece = lab2 == lab2[I2]
            if not (piece & frontish[tuple(sl)]).any():
                return k, q
        return None
    cuts = []
    for dn, (front, rear) in sides.items():
        if not len(front) or not len(rear):
            continue
        best = join(front, rear) or join(rear, front)    # both faces: at most one has the longer way round
        if best is None:                                 # (1.5 x the other's)
            continue
        k, q = best
        pt = [float(x) for x in q]
        same = next((c for c in cuts if c["axis"] == k and abs(c["value"] - q[k]) < 2 * g
                     and np.linalg.norm(np.asarray(c["point"]) - q) < 4 * g), None)
        if same is None:
            cuts.append(dict(method="section", axis=int(k), value=float(q[k]), point=pt, points=[pt], role="interface",
                             driver=dn))
    if not cuts:                                         # the cuts must part each driver's sides: with every cut's
        return []                                        # piece of plane closed, its front and rear lie in different
    lab = _closed(grid, cuts)                            # pieces of air (Compound_Horn: the way the rear route
    if lab is None or _joined(lab, sides):               # joins lies past its front tap, a cut there parts nothing)
        return []
    return cuts


SIDE_SPILL = 0.02                    # a driver side's voxels past a branch cut below this share: its widened rim
                                     # (COMPOUND2 v2 1x24: 8 of 1957 rear voxels, the cut-out ends 17 mm before the short channel joins)


def driver_branch_cuts(step_path, definition, b, region: dict, drivers: list, f_limit: float = 500.0) -> list:
    """For a space holding both sides of its drivers: the Voxel method's branch finder (paths_voxel._space) on it. A
    dead-end branch holding one side of a driver, cut off at its outlet, is proposed as a branch (pocket=True: a
    closed line joining the rest as a T) when the cut parts the driver's sides and the branch's air reaches well
    past the driver (from the outlet, its far end lies at least a quarter of the branch's depth beyond the driver's
    face: Compound_Horn drawn as one space, the chamber behind the cone tees into the exit just before the mouth; a
    COMPOUND2 / COMPOUND1 short channel). A channel whose closed end is the driver itself (a compound horn's rear channel or front cavity)
    is that side's own way out: the window split (driver_split_cuts) separates it; such a dead end comes back with
    own=True, its outlet the split when the window split finds none (COMPOUND1 v3: the short channel closes at the driver, the
    brace pockets open at both ends, the long channel divided in three so no single window plane parts the sides).
    b, region: a display build's. Returns [{cut, drivers, text, own?}]."""
    from .paths_voxel import Grid, _space, dijkstra
    from scipy import ndimage
    sp = _space(step_path, definition, b, region, "line", "", f_limit, lambda t: None)
    props = [p for p in sp.proposals if p["kind"] == "branch" and p.get("ticked") and p["cut"].get("axis") is not None]
    if not props:
        return []
    grid, sides = _voxel_sides(region, b.surfaces, definition, drivers)
    if grid is None or not sides:
        return []
    from .paths_voxel import seeds_on
    caps = [seeds_on(grid, np.asarray(b.surfaces[cp]["mesh"]["points"], float),
                     np.asarray(b.surfaces[cp]["mesh"]["triangles"]))
            for cp in region["caps"] if "mesh" in b.surfaces.get(cp, {})]
    out = []
    for p in props:
        cut = p["cut"]
        lab = _closed(grid, [cut])
        if lab is None:
            continue
        at_ends = set().union(*(set(lab[tuple(sd.T)].tolist()) for sd in caps if len(sd))) - {0} if caps else set()
        k = cut["axis"]
        plane = np.zeros(grid.occ.shape, bool)           # the closed piece: where the branch opens
        sl = [slice(None)] * 3
        sl[k] = int(np.floor((cut["value"] - grid.lo[k]) / grid.g))
        plane[tuple(sl)] = grid.occ[tuple(sl)] & (lab[tuple(sl)] == 0)
        near = ndimage.binary_dilation(plane, np.ones((3, 3, 3)))
        held, own, own_side = [], [], {}
        for dn in sorted(set(sides) - _joined(lab, sides, SIDE_SPILL)):
            for side in sides[dn]:                       # the side in the dead end (no opening of the space in it)
                ls = _pieces(lab, side, SIDE_SPILL)
                if not ls or ls & at_ends:
                    continue
                br = np.isin(lab, list(ls))
                src = np.argwhere(near & br)
                if not len(src):
                    continue
                d = dijkstra(Grid(br, grid.lo, grid.g), src)[0]
                depth = float(np.max(d[br & np.isfinite(d)]))
                ds = d[tuple(side.T)]
                ds = ds[np.isfinite(ds)]
                if len(ds) and depth - float(np.median(ds)) >= max(4 * grid.g, 0.25 * depth):
                    held.append(dn)
                elif len(ds):                            # the dead end closes at the driver: that side's own way
                    own.append(dn)                       # out, cut where it joins (COMPOUND1 v3's short channel exit)
                    own_side[dn] = side
        if held:
            out.append(dict(cut=cut, drivers=held, text=p["text"], detail=p.get("detail", "")))
        elif own:
            ent, note = None, ""
            if len(own) == 1:                            # the outlet runs on to the mouth: cut the other path where
                try:                                     # it enters instead (COMPOUND1 v3: the user's Interface 1)
                    ent = entry_cut(grid, sides[own[0]], own_side[own[0]], cut, b, definition, region)
                except Exception as ex:                  # noqa: BLE001 - the outlet cut stays the proposal, said
                    ent, note = None, f"Reason: {ex}. The outlet cut is proposed instead."
            if ent is not None:
                out.append(dict(cut=ent, drivers=own, text=p["text"], own=True, entry=True))
            else:
                out.append(dict(cut=cut, drivers=own, text=p["text"], own=True, **({"note": note} if note else {})))
    if out:                                              # as the CAD builds it (paths_voxel._buildable), a branch
        from types import SimpleNamespace               # cut where it closes the branch off (B-307)
        from .paths_voxel import _buildable
        ns = SimpleNamespace(proposals=[dict(cut=o["cut"], o=o) for o in out], reason="", left_out=[])
        _buildable(step_path, {region["name"]: ns},
                   closes=lambda c_, pr: pr["o"].get("own") or closes_space(step_path, definition, c_))
        out = [dict(pr["o"], cut=pr["cut"]) for pr in ns.proposals] + \
            [dict(left_out=f"at ({', '.join(f'{x * 1e3:.0f}' for x in c_['point'])}) mm left out. Reason: {why}")
             for c_, why in ns.left_out]
    return out


def closes_space(step_path, definition, cut) -> bool:
    """Whether a pocket cut (an interface that cuts a branch off) separates the air as the definition builds it with
    the cut added: the status Add ticked interfaces asks for (B-307: Type C v2 1x18's branch cut at X 821 mm, 1 mm
    past the end of the panel under the HTR, left the HTR open below its clip box)."""
    from .definition import Definition, Element, build
    d = Definition.from_dict(definition.to_dict())
    nm = d.unique_name("Cut")
    d.add(Element("boundary", nm, dict(cut, pocket=True)))
    try:
        return build(step_path, d, display=False).status(nm)[0] == "ok"
    except Exception:                                    # noqa: BLE001 - a cut that does not build closes nothing
        return False


def entry_cut(grid, sides, own, outlet, b, definition, region, walk: int = 24):
    """Where a driver side's dead end opens straight on to the mouth with the larger section (COMPOUND1 v3: the short channel's
    outlet, 0.32 m2 against the long channel's 0.10 m2, its normal along the mouth's), the cut belongs on the other side's
    path where it enters that way out, not across the outlet: the driver -> mouth path stays whole (a driver-fed
    line) and the other path becomes a closed line joining it (the user's Interface 1 at z 584 mm).
    sides: the driver's (front, rear) voxels; own: the dead end's side; outlet: the outlet cut (axis plane).
    The plane: across the other path's air next to the dead end's way out, walked from the other side towards it;
    the narrowest piece that parts the two sides. Returns the cut (boundary params) or None."""
    from scipy import ndimage
    from .paths_voxel import dijkstra, seeds_on
    roles = definition.surface_roles()
    mouths = [cp for cp in region["caps"] if roles.get(cp) == "mouth" and "mesh" in b.surfaces.get(cp, {})]
    if len(mouths) != 1 or outlet.get("axis") is None:
        return None
    sm = b.surfaces[mouths[0]]
    if int(np.argmax(np.abs(np.asarray(sm["normal"], float)))) != int(outlet["axis"]):
        return None                                      # the outlet does not run on towards the mouth
    g, occ = grid.g, grid.occ
    ms = seeds_on(grid, np.asarray(sm["mesh"]["points"], float), np.asarray(sm["mesh"]["triangles"]))
    other = sides[1] if own is sides[0] else sides[0]
    if not len(ms) or not len(other):
        return None
    Dm, _ = dijkstra(grid, ms)
    Do, _ = dijkstra(grid, own)
    Lo = float(np.min(Do[tuple(ms.T)]))
    if not np.isfinite(Lo):
        return None
    way = np.isfinite(Do) & (Do + Dm <= 1.10 * Lo + 2 * g)   # the dead end's way out to the mouth
    meet = occ & ~way & ndimage.binary_dilation(way, np.ones((3, 3, 3)))
    lab, n = ndimage.label(meet, np.ones((3, 3, 3)))
    keep = np.zeros(occ.shape, bool)
    for i in range(1, n + 1):                            # where the other path enters near the mouth (not the
        m_ = lab == i                                    # tolerance fringes of side pockets further in)
        if m_.sum() >= 8 and float(np.median(Dm[m_])) <= 0.5 * Lo:
            keep |= m_
    if not keep.any():
        return None
    Im = np.argwhere(keep)
    into = np.argwhere(way & ndimage.binary_dilation(keep, np.ones((3, 3, 3))))
    k, nrm = _axis_snap(into.mean(0) - Im.mean(0), 55.0)
    if k is None:
        return None
    sgn = 1 if nrm[k] > 0 else -1                        # from the other path towards the way out
    lo_b, hi_b = Im.min(0) - 2, Im.max(0) + 2            # the entry's extent across the plane
    start = int(Im[:, k].min() if sgn > 0 else Im[:, k].max()) - sgn   # one cell into the other path
    best = None
    for st in range(walk):
        i = start + sgn * st
        if not 0 <= i < occ.shape[k]:
            break
        sl = [slice(None)] * 3
        sl[k] = i
        view = occ[tuple(sl)].copy()
        o2 = [j for j in range(3) if j != k]
        box = np.zeros(view.shape, bool)
        box[max(lo_b[o2[0]], 0):hi_b[o2[0]] + 1, max(lo_b[o2[1]], 0):hi_b[o2[1]] + 1] = True
        view &= box
        if not view.any():
            continue
        occ2 = occ.copy()
        cur = occ2[tuple(sl)]
        cur[view] = False
        occ2[tuple(sl)] = cur
        lab3, _ = ndimage.label(occ2, np.ones((3, 3, 3)))
        lf = set(lab3[tuple(own.T)].tolist()) - {0}
        lr = set(lab3[tuple(other.T)].tolist()) - {0}
        if not lf or not lr or lf & lr:                  # not parted: past the junction (or not reached it yet)
            if best is not None:
                break
            continue
        area = int(view.sum())
        if best is None or area <= best[0]:              # the narrowest parting plane, the one nearest the way out
            best = (area, i, view)
        elif area > 1.5 * best[0]:
            break
    if best is None:
        return None
    area, i, view = best
    ko = int(outlet["axis"])                             # the outlet's section: its plane's air in its clip box
    io = int(np.floor((outlet["value"] - grid.lo[ko]) / g))
    if not 0 <= io < occ.shape[ko]:
        return None
    so = [slice(None)] * 3
    so[ko] = io
    vo = occ[tuple(so)]
    if outlet.get("clip") is not None:
        cb = np.asarray(outlet["clip"], float)
        I2 = np.argwhere(vo)
        Xo = grid.xyz(np.insert(I2, ko, io, axis=1))
        vo = np.zeros(vo.shape, bool)
        inb = np.all((Xo >= cb[:3]) & (Xo <= cb[3:]), axis=1)
        vo[tuple(I2[inb].T)] = True
    if int(vo.sum()) <= area:                            # the way out is not the larger section: keep the outlet
        return None
    pl, npl = ndimage.label(view, np.ones((3, 3)))
    pts = []
    for j in range(1, npl + 1):                          # one interior point per piece (the CAD takes each piece)
        J = np.argwhere(pl == j)
        c = J.mean(0)
        q = J[int(np.argmin(np.linalg.norm(J - c, axis=1)))]
        pts.append([float(x) for x in grid.xyz(np.insert(q, k, i))])
    J = np.argwhere(view)
    X = grid.xyz(np.insert(J, k, i, axis=1))
    value = float(grid.lo[k] + (i + 0.5) * g)
    clip = [float(x) for x in np.r_[X.min(0) - g, X.max(0) + g]]
    clip[k], clip[k + 3] = value - g, value + g
    return dict(method="section", axis=int(k), value=value, point=pts[0], points=pts, role="interface", clip=clip,
                area=float(area * g * g))


def _cut_through(sk, piece, nxt, h):
    """An interface across one path at a slab piece: the plane through its centre normal to the local flow
    (snapped to the nearest axis plane), with interior points of the piece on it (boundary params)."""
    c = sk["ncen"][piece]
    g = sk["ncen"][nxt] - c if nxt is not None else None
    if g is None or np.linalg.norm(g) < 1e-9:
        return None
    k, nrm = _axis_snap(g, 55.0)
    el = np.where(sk["lab"] == piece)[0]
    pts = sk["cen"][:, el].T
    if len(nrm) != pts.shape[1]:                 # a 2.5D section mesh is 2D (Tier 1's own extraction): VM6, the
        nrm = np.asarray(nrm, float)[:pts.shape[1]]   # ported horn's closed lines read as invalid parallel paths
        nrm = nrm / max(np.linalg.norm(nrm), 1e-12)
        c = np.asarray(c, float)[:pts.shape[1]]
    near = pts[np.abs((pts - c) @ nrm) < max(h, 0.5 * np.linalg.norm(g))]
    if len(near) == 0:
        near = pts
    near = near - np.outer((near - c) @ nrm, nrm)
    pick = near[np.argsort(np.linalg.norm(near - near.mean(0), axis=1))[:4]]
    pts = [[float(x) for x in p] for p in pick]
    if k is not None:
        return dict(method="section", axis=int(k), value=float(c[k]), point=pts[0], points=pts, role="interface")
    return dict(method="section", origin=[float(x) for x in c], normal=[float(x) for x in nrm], offset=0.0,
                point=pts[0], points=pts, role="interface")


def _passages(sk, adj, pieces, d, depth=10, plates=()):
    """Pieces of one slab grouped into passages: pieces whose continuations (depth slabs on, direction d) touch,
    or that a sensed brace plate (lightening holes) separates, are one passage divided by an obstacle, not separate
    paths (a coarse mesh may close the holes)."""
    reach = {}
    for p0 in pieces:
        seen, front = {p0}, [p0]
        for _ in range(depth):
            front = list(dict.fromkeys(y for x in front for y in adj.get(x, ())      # each piece once: with many
                                       if y not in seen and sk["nbin"][y] == sk["nbin"][x] + d))   # pieces per slab
            seen.update(front)                           # the front grew with every duplicate (a wide space: hours)
        reach[p0] = seen
    def beside(a, b):                                    # one passage that a sensed brace plate divides
        ca, cb = sk["ncen"][a], sk["ncen"][b]
        for pl in plates:
            k = int(np.argmax(np.abs(pl["normal"])))
            c = np.asarray(pl["centre"], float)
            if (ca[k] - c[k]) * (cb[k] - c[k]) >= 0:
                continue
            mid, bb = (ca + cb) / 2, np.asarray(pl["bbox"], float)
            if all(bb[j] - 0.02 <= mid[j] <= bb[j + 3] + 0.02 for j in range(3) if j != k):
                return True
        return False
    groups = []
    for p0 in pieces:
        hit = [g for g in groups if any(reach[p0] & reach[q] or beside(p0, q) for q in g)]
        merged = [p0] + [q for g in hit for q in g]
        groups = [g for g in groups if g not in hit] + [merged]
    return groups


def _group_path(sk, adj, group, d):
    """Length (m) along one path of a fork, from the split until the slabs are one piece again (None: it ends on
    its own), following all the pieces of the path (a divided passage counts as one path), and the centres."""
    sig, nbin, per = sk["sig"], sk["nbin"], sk["per_bin"]
    front = [n for n in group if n in sig] or list(group)
    cen = lambda ns: np.average(sk["ncen"][ns], axis=0, weights=np.maximum(sk["nvol"][ns], 1e-30))  # noqa: E731
    prev = cen(front)
    pts, L = [prev], 0.0
    for _ in range(sk["nb"]):
        nxt = list(dict.fromkeys(y for x in front for y in adj.get(x, ()) if y in sig and nbin[y] == nbin[x] + d))
        if not nxt:
            return None, pts
        if len(per[nbin[nxt[0]]]) == 1:              # joined again: the step into the joined piece is the same
            return L, pts                            # for every path except its sideways part (not counted)
        c = cen(nxt)
        L += float(np.linalg.norm(c - prev))
        pts.append(c)
        prev, front = c, nxt
    return None, pts


def mirror_planes(sk, h, tol_share=0.9):
    """Planes x[k] = c that mirror the space onto itself (its significant slab pieces pair up with pieces of the
    same slab and volume across it): [(k, c, matched share)], best first."""
    sig = sorted(sk["sig"])
    if len(sig) < 2:
        return []
    C, V, B = sk["ncen"][sig], sk["nvol"][sig], sk["nbin"][sig]
    span = np.ptp(C, axis=0)
    out = []
    for k in range(C.shape[1]):
        if span[k] < 4 * h:
            continue
        c = float(np.average(C[:, k], weights=V))
        tol = 2 * h + 0.02 * float(np.max(span))
        Q = C.copy()
        Q[:, k] = 2 * c - Q[:, k]
        ok = 0.0
        for i in range(len(sig)):
            same = np.nonzero(B == B[i])[0]
            dist = np.linalg.norm(C[same] - Q[i], axis=1)
            j = same[int(np.argmin(dist))]
            if dist.min() <= tol and abs(V[j] - V[i]) <= 0.2 * max(V[i], V[j]):
                ok += V[i]
        share = ok / V.sum()
        if share >= tol_share:
            out.append((k, c, float(share)))
    return sorted(out, key=lambda t: -t[2])


def _fork_nature(sk, groups, lens, pts, h, planes, dead_planes=(), fed=()):
    """Why the flow is in several pieces: "divided duct" (equal passages side by side, e.g. a duct split by
    dividers), "mirror pair" (equal paths that mirror each other across a plane of symmetry of the space) or
    "parallel" (paths of their own length, or apart without symmetry: modelled one by one); "dead ends" (paths that
    end on their own and mirror each other across a plane of symmetry of the space, e.g. 6x6.5's two front wings:
    closed stubs side by side, summed; rule R1, VM 09.11). R1 needs drivers in the dead ends, as many in each
    (fed: per path, the drivers along it; 6x6.5: three fronts in each wing), and dead_planes: the planes that map no
    diaphragm onto its own other side. The large model's front cavity halves, with no driver in them, stay two routes."""
    if (all(x is None for x in lens) and len(groups) >= 2 and len(fed) == len(groups) and min(fed) >= 1
            and min(fed) == max(fed) and _mirror_paired(sk, groups, pts, h, dead_planes)):
        return "dead ends"
    if any(x is None for x in lens) or max(lens) > 1.1 * min(lens):
        return "parallel"
    cs = [np.asarray(p[len(p) // 2]) for p in pts]               # half way along: at the split they are close
    vols = [float(sk["nvol"][list(g)].sum()) for g in groups]
    dl = max(min(lens), h) / max(len(pts[0]) - 1, 1)              # length of one slab along the path
    r = [np.sqrt(v / max(dl, 1e-6) / np.pi) for v in vols]       # equivalent radius of each passage
    n = len(cs)
    near = [[i != j and float(np.linalg.norm(cs[i] - cs[j])) <= 2.5 * (r[i] + r[j]) for j in range(n)] for i in range(n)]
    seen, todo = {0}, [0]                                        # side by side: a chain of neighbouring passages
    while todo:
        i = todo.pop()
        for j in range(n):
            if near[i][j] and j not in seen:
                seen.add(j)
                todo.append(j)
    if len(seen) == n:
        return "divided duct"
    for k, c, _ in planes or []:
        tol = 2 * h + 0.05 * max(float(np.linalg.norm(a - b)) for i, a in enumerate(cs) for b in cs[i + 1:])
        def paired(i):
            q = cs[i].copy()
            q[k] = 2 * c - q[k]
            return abs(cs[i][k] - c) <= tol or any(np.linalg.norm(q - cs[j]) <= tol for j in range(len(cs)) if j != i)
        if all(paired(i) for i in range(len(cs))) and any(abs(x[k] - c) > tol for x in cs):
            return "mirror pair"
    return "parallel"


def _mirror_paired(sk, groups, pts, h, planes) -> bool:
    """Dead-end paths of a fork that are mirror images: about the same volume and depth (in slabs), and each one's
    half-way and last points mirrored onto another's across one of the space's planes of symmetry."""
    vols = [float(sk["nvol"][list(g)].sum()) for g in groups]
    deep = [len(p) for p in pts]
    if min(vols) < 0.8 * max(vols) or min(deep) < 0.75 * max(deep) or min(deep) < 2:
        return False
    for k, c, _ in planes or []:
        for at in (lambda p: np.asarray(p[len(p) // 2], float), lambda p: np.asarray(p[-1], float)):
            cs = [at(p) for p in pts]
            tol = 2 * h + 0.05 * max(float(np.linalg.norm(a - b)) for i, a in enumerate(cs) for b in cs[i + 1:])
            mirrored = []
            for i in range(len(cs)):
                q = cs[i].copy()
                q[k] = 2 * c - q[k]
                mirrored.append(any(np.linalg.norm(q - cs[j]) <= tol for j in range(len(cs)) if j != i))
            if not all(mirrored) or not any(abs(x[k] - c) > tol for x in cs):
                break
        else:
            return True
    return False


STUB_STILL = 0.1                     # B-290: air whose potential gradient is below this x the median carries no flux
STUB_MIN = 1.0                       # ... a closed stub when it reaches more than this many widths past the opening
SMOOTH_SHARE = 0.5                   # a drawn centreline's smoothing length: this x the line's mean section width


def zigzags(P, angle: float = 60.0) -> int:
    """Vertices of a polyline (n, 3) where two consecutive turns of more than `angle` degrees bend opposite ways (a
    zigzag; B-040)."""
    P = np.asarray(P, float)
    if len(P) < 4:
        return 0
    d = np.diff(P, axis=0)
    d = d[np.linalg.norm(d, axis=1) > 1e-12]
    if len(d) < 3:
        return 0
    t = d / np.linalg.norm(d, axis=1, keepdims=True)
    ang = np.degrees(np.arccos(np.clip(np.einsum("ij,ij->i", t[:-1], t[1:]), -1.0, 1.0)))
    bn = np.cross(t[:-1], t[1:])
    return int(np.sum((ang[:-1] > angle) & (ang[1:] > angle) & (np.einsum("ij,ij->i", bn[:-1], bn[1:]) < 0)))


def _smooth_pass(Q, m: int, inside, held):
    """m binomial steps [1/4, 1/2, 1/4] on the inner points of Q; a step taking a held point out of the air is not
    taken; a point not held (in a wall) moves freely and is held once it is in the air."""
    Q = Q.copy()
    for _ in range(m):
        R = Q.copy()
        R[1:-1] = 0.25 * Q[:-2] + 0.5 * Q[1:-1] + 0.25 * Q[2:]
        if held is not None:
            try:
                now = np.asarray(inside(R), bool)
            except Exception:                            # noqa: BLE001 - this step as it is
                now = held.copy()
            back = held & ~now
            R[back] = Q[back]
            held = held | now
        Q = R
    return Q


def _in_front(b, srf, space: str, dist: float):
    """A point in front of the surface srf's centre, on the side of the air space `space`: `dist` m, at most 1.5 radii
    of the opening. None without a normal or that side."""
    sd = b.surfaces.get(srf) if srf is not None else None
    if not sd or sd.get("normal") is None or space not in (sd.get("plus"), sd.get("minus")):
        return None
    n = np.asarray(sd["normal"], float)
    dist = min(dist, 1.5 * float(np.sqrt(float(sd.get("area") or 0.0) / np.pi))) or dist
    return np.asarray(sd["centre"], float) + dist * (n if sd.get("plus") == space else -n)


def end_hooks(P, width: float, ends=(True, True), inside=None, approach=(None, None)) -> np.ndarray:
    """A drawn centreline without the hook at an opening it ends in (B-290): near an end surface the slabs also hold
    the dead air beyond the opening, at the same potential, and their centroids pull the line past it and back. From
    the first point within 2 widths of the end, and 3 along the line, each point is kept only when nearer the end
    than every point before it, and in front of the opening. ends: (start, last) - which ends are surfaces (a closed end has no air beyond it).
    inside(X) -> bool mask of points in the air: points whose shortcut would leave the air stay (a line round the end
    of a wall to its opening keeps its bend). approach: per end, a point in the air in front of the opening; the last
    shortcut runs through it when the straight one leaves the air (a port tube reaching into the line: the line
    comes to its open end from the front, not past its side)."""
    P = np.asarray(P, float)
    if len(P) < 4:
        return P
    for k, on in enumerate(ends):
        if not on:
            continue
        Q = P if k == 1 else P[::-1]
        d = np.linalg.norm(Q - Q[-1], axis=1)
        arc = np.r_[np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1)[::-1])[::-1], 0.0]   # along it to the end
        near = np.nonzero((d[:-1] < 2.0 * width) & (arc[:-1] < 3.0 * width))[0]
        if not len(near):
            continue
        keep = np.ones(len(Q), bool)
        best = d[near[0]]
        A = approach[k]
        for i in range(near[0] + 1, len(Q) - 1):
            if A is not None and float((Q[i] - Q[-1]) @ (np.asarray(A, float) - Q[-1])) < 0:
                keep[i] = False                          # behind the opening's plane: past its side
            elif d[i] < best:
                best = d[i]
            else:
                keep[i] = False
        via = None
        if inside is not None:                           # a run of dropped points whose shortcut leaves the air stays
            def in_air(p0, p1):
                t = np.linspace(0.0, 1.0, 12)[1:-1, None]
                try:
                    return bool(np.asarray(inside(p0 + t * (p1 - p0)), bool).all())
                except Exception:                        # noqa: BLE001 - no check: the shortcut stays
                    return True
            kept = np.nonzero(keep)[0]
            for i0, i1 in zip(kept[:-1], kept[1:]):
                if i1 - i0 > 1 and not in_air(Q[i0], Q[i1]):
                    j = None                             # the end from its front: from the last kept point whose
                    if i1 == len(Q) - 1 and A is not None and in_air(A, Q[i1]):   # way to the front is in the air
                        j = next((j_ for j_ in kept[kept <= i0][::-1] if j_ >= near[0] and in_air(Q[j_], A)), None)
                    if j is not None:
                        via = np.asarray(A, float)
                        keep[j + 1:i1] = False
                    else:
                        keep[i0 + 1:i1] = True
        Q = Q[keep]
        if via is not None:
            Q = np.vstack([Q[:-1], via, Q[-1:]])
        P = Q if k == 1 else Q[::-1]
    return P


def _touching(mesh, m, X, c, reach: float) -> np.ndarray:
    """The elements of the mask m in the pieces of it (joined by shared vertices) that come within reach of c."""
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components
    t = mesh.t[:, m]
    k, ne = t.shape
    nv = X.shape[0]
    rows = np.repeat(np.arange(ne), k)
    A = sp.coo_matrix((np.ones(ne * k), (rows, t.T.ravel())), shape=(ne, nv)).tocsr()
    _, lab = connected_components(A @ A.T, directed=False)
    d = np.linalg.norm(X[t].mean(axis=0) - c, axis=1)
    near = np.unique(lab[d <= reach])
    out = np.zeros(len(m), bool)
    out[np.nonzero(m)[0][np.isin(lab, near)]] = True
    return out


def dead_stubs(mesh, phi, ends: dict, width: float, still: float = STUB_STILL) -> list:
    """The closed stubs beyond the openings a line ends in (B-290: TL6's leg past the port's inner end):
    air that carries no flux - |grad phi| below `still` x the median - on the end's half of the potential, reaching
    more than STUB_MIN widths from the opening. Per stub, its centreline (n, 3) m from the opening's centre to its far
    end: the centroids of its air by distance. ends: {0.0 or 1.0: the opening's centre at that potential}."""
    vol, gn = _grad_norm(mesh, phi)
    ok = vol > 0
    if not ok.any():
        return []
    g0 = float(np.median(gn[ok]))
    X = np.asarray(mesh.p, float).T
    C = X[mesh.t].mean(axis=0)                           # element centres
    pc = phi[mesh.t].mean(axis=0)
    out = []
    for v, c in ends.items():
        if c is None:
            continue
        c = np.asarray(c, float)
        m = ok & (gn < still * g0) & ((pc > 0.5) if v > 0.5 else (pc < 0.5))
        if not m.any():
            continue
        m &= _touching(mesh, m, X, c, width)             # the still air next to the opening (not a far corner)
        if not m.any():
            continue
        r = np.linalg.norm(C[m] - c, axis=1)
        if r.max() < STUB_MIN * width:
            continue
        edges = np.linspace(0.0, r.max(), 9)
        pts = [c]
        for lo, hi in zip(edges[1:-1], edges[2:]):
            sel = (r >= lo) & (r <= hi)
            if sel.any():
                pts.append(np.average(C[m][sel], axis=0, weights=vol[m][sel]))
        if len(pts) >= 3:
            out.append(np.vstack(pts))
    return out


def smooth_line(P, width: float, length: float | None = None, inside=None, nearest=None,
                share: float = SMOOTH_SHARE):
    """A drawn centreline (n, 3) m without the side-to-side jitter of slab centroids (B-040: a slab thinner than the
    mesh cells or a flat potential puts consecutive centroids on alternate sides): binomial smoothing with both ends
    held, as far as a Gaussian of share x width along the line (lateral detail below the section's width is not in a
    1D model). inside(X) -> bool mask of points in the air: a step that would take a point out of the air is not
    taken (a fold's corner or a motor is not cut through). nearest(X) -> the nearest air points: an inner point
    still in a wall afterwards (the centroid of the air round a motor lies in the motor) is moved there and the line
    smoothed once more, held in the air (it bends round the motor). length: the line's length (m; else the
    polyline's)."""
    P = np.asarray(P, float)
    n = len(P)
    if n < 4 or not width > 0:
        return P.copy()
    L = length if length and length > 0 else float(np.linalg.norm(np.diff(P, axis=0), axis=1).sum())
    sig = min(share * width / max(L / (n - 1), 1e-9), (n - 1) / 8)    # Gaussian sigma in points (at most n / 8:
    m = int(np.ceil(2 * sig * sig))                                     # the line's shape stays); variance m / 2
    if not m:
        return P.copy()
    held = None
    if inside is not None:
        try:
            held = np.asarray(inside(P), bool)
        except Exception:                                # noqa: BLE001 - smoothed without the check
            held = None
    Q = _smooth_pass(P, m, inside, held)
    if held is not None and nearest is not None:
        try:
            out = ~np.asarray(inside(Q), bool)
            out[[0, -1]] = False                         # (the ends: surface centres, on the air's boundary)
            if out.any():
                Q[out] = np.asarray(nearest(Q[out]), float)
                Q = _smooth_pass(Q, m, inside, np.asarray(inside(Q), bool))
        except Exception:                                # noqa: BLE001 - the first pass stays
            pass
    return Q


def _locator(mesh, k: int = 16):
    """locate(q) -> the tetrahedron of the mesh containing the point q (m), or -1: among the k elements nearest q
    (by their centres). skfem's element_finder retries a point it does not find against every element at once,
    which on a large mesh and many points takes tens of GB."""
    from scipy.spatial import cKDTree
    P, T = mesh.p.T, mesh.t.T
    tree = cKDTree(P[T].mean(axis=1))
    k = min(k, len(T))

    def locate(q):
        q = np.asarray(q, float)
        _, ix = tree.query(q, k)
        ix = np.atleast_1d(ix)
        V = P[T[ix]]                                     # (k, 4, 3)
        M = np.transpose(V[:, 1:] - V[:, :1], (0, 2, 1))   # columns: edges from vertex 0
        ok = np.abs(np.linalg.det(M)) > 1e-30
        if not ok.any():
            return -1
        lam = np.full((len(ix), 3), -1.0)
        lam[ok] = np.linalg.solve(M[ok], (q - V[ok, 0])[..., None])[..., 0]
        inside = (lam >= -1e-9).all(1) & (lam.sum(1) <= 1 + 1e-9)
        return int(ix[np.argmax(inside)]) if inside.any() else -1
    return locate


CUT_SIZE = 2.0                                           # a fork cut larger than this x the line's section is not
                                                         # across one path (R2)


def _cut_where(c) -> str:
    if c.get("axis") is not None:
        return f"at {'xyz'[c['axis']]} = {c['value'] * 1e3:.0f} mm"
    return "at (" + ", ".join(f"{x * 1e3:.0f}" for x in c.get("point", [0, 0, 0])) + ") mm"


def cut_area(mesh, c) -> float:
    """Area (m2) of the cut's plane inside the space's mesh, within its clip box (the piece the CAD would make)."""
    if c.get("axis") is not None:
        o, n = np.eye(3)[c["axis"]] * c["value"], np.eye(3)[c["axis"]]
    else:
        n = np.asarray(c["normal"], float) / np.linalg.norm(c["normal"])
        o = np.asarray(c["origin"], float) + n * c.get("offset", 0.0)
    P, T = mesh.p.T, mesh.t.T
    sgn = (P - o) @ n
    st = np.where((sgn[T].min(1) < 0) & (sgn[T].max(1) > 0))[0]
    if c.get("clip") is not None:
        cb = np.asarray(c["clip"], float)
        cen = P[T[st]].mean(1)
        st = st[np.all((cen >= cb[:3]) & (cen <= cb[3:]), axis=1)]
    area = 0.0
    edges = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
    for e in st:                                         # each tetrahedron's section: a triangle or a quadrilateral
        v, d = P[T[e]], sgn[T[e]]
        q = [v[i] + (v[j] - v[i]) * (d[i] / (d[i] - d[j])) for i, j in edges if d[i] * d[j] < 0]
        if len(q) < 3:
            continue
        q = np.asarray(q)
        c0 = q.mean(0)
        u = q[0] - c0
        u /= max(np.linalg.norm(u), 1e-15)
        w = np.cross(n, u)
        q = q[np.argsort(np.arctan2((q - c0) @ w, (q - c0) @ u))]
        area += 0.5 * sum(float(np.linalg.norm(np.cross(q[i] - c0, q[(i + 1) % len(q)] - c0))) for i in range(len(q)))
    return area


def _cut_misfit(mesh, c, area_range, ext_axis) -> str:
    """Why a fork cut is not a cut across one path (R2): normal to the model's extrusion axis (it would slice the
    cabinet into layers: 6x6.5 at z = 304 mm), or CUT_SIZE x the line's largest section or more. "" when it fits."""
    if ext_axis is not None and c.get("axis") == ext_axis:
        return f"normal to the extrusion axis {'xyz'[ext_axis]}"
    if area_range:
        A = cut_area(mesh, c)
        if A > CUT_SIZE * float(area_range[1]):
            return f"{A * 1e4:.0f} cm² against a {area_range[1] * 1e4:.0f} cm² line section"
    return ""


def _cuts_inside(mesh, cuts):
    """A cut keeps only its points inside the space it divides: a slab piece's centroid moved onto the cut plane can
    fall in a wall, another passage or outside the cabinet, and the cut would then take those pieces of the plane
    too (the large model: 4 cuts gave 40 spaces). A cut with no point left is dropped."""
    find = _locator(mesh)
    inside = lambda q: find(q) >= 0                      # noqa: E731
    out = []
    for c in cuts:
        pts = [q for q in c.get("points") or [c["point"]] if inside(q)]
        if pts:
            c = dict(c, point=pts[0], points=pts)
            clip = _cut_clip(mesh, c, find)
            out.append(dict(c, clip=clip) if clip is not None else c)
    return out


def _cut_clip(mesh, c, find, pad=0.002):
    """The box (m, [x0, y0, z0, x1, y1, z1]) around the space's own cross-section on the cut plane at the cut's
    points: the elements of its mesh that the plane crosses, the connected ones the points lie in. The boundary is
    clipped to it, so the cut cannot run on through air the plane meets outside this space."""
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components
    if c.get("axis") is not None:
        o, n = np.eye(3)[c["axis"]] * c["value"], np.eye(3)[c["axis"]]
    else:
        n = np.asarray(c["normal"], float) / np.linalg.norm(c["normal"])
        o = np.asarray(c["origin"], float) + n * c.get("offset", 0.0)
    P, T = mesh.p.T, mesh.t.T
    sgn = (P - o) @ n
    st = np.where((sgn[T].min(1) <= 0) & (sgn[T].max(1) >= 0))[0]
    if not len(st):
        return None
    inc = sp.csr_matrix((np.ones(4 * len(st)), (np.repeat(np.arange(len(st)), 4), T[st].ravel())),
                        shape=(len(st), len(P)))
    ncomp, lab = connected_components(inc @ inc.T, directed=False)
    pos = {int(e): i for i, e in enumerate(st)}
    comps = set()
    for q in c["points"]:
        e = find(q)
        if e in pos:
            comps.add(int(lab[pos[e]]))
        else:                                            # the nearest crossing element
            cen = P[T[st]].mean(1)
            comps.add(int(lab[int(np.argmin(np.linalg.norm(cen - np.asarray(q), axis=1)))]))
    if not comps:
        return None
    Q = P[np.unique(T[st[np.isin(lab, list(comps))]].ravel())]
    return [float(x) for x in np.r_[Q.min(0) - pad, Q.max(0) + pad]]


def _forks(name, sk, h, drv_discs, plates=(), planes=(), dead_planes=(), raw=None):
    """Forks of one line: where the slabs go from one piece to several (split) and back (meet), with a cut on each
    path just past the split and just before the meeting; the share of the line in parallel paths. Each fork says
    what it is (Fork.nature): only paths of different length are a setup error; a mirror pair or a divided duct is
    summed exactly by one area profile (its cuts are offered unticked, a divided duct gets none). raw: a list that
    gets each fork's fork point, passages and paths (parallel_info: the R1 test with drivers is made later)."""
    nb, per = sk["nb"], sk["per_bin"]
    multi = [len(per[i]) >= 2 for i in range(nb)]
    share = float(np.mean(multi))
    out = []
    if share < BRANCH_SHARE:
        return out, share
    adj = {}
    for x, y in sk["links"]:
        adj.setdefault(x, set()).add(y)
        adj.setdefault(y, set()).add(x)

    def step(n, d):                                      # the significant piece next to n, one slab on (d = +-1)
        nx = [y for y in adj.get(n, ()) if y in sk["sig"] and sk["nbin"][y] == sk["nbin"][n] + d]
        return nx[0] if nx else None

    def clear(prm):
        q = np.asarray(prm["points"], float)
        return all(np.min(np.linalg.norm(q - cc, axis=1)) > rad + h for cc, rad in drv_discs)
    for i in range(1, nb):
        for kind, before, after, d in (("split", i - 1, i, 1), ("meet", i, i - 1, -1)):
            if not (len(per[before]) == 1 and len(per[after]) >= 2):
                continue
            pt = sk["ncen"][per[before][0]].tolist()
            groups = _passages(sk, adj, per[after], d, plates=plates)
            if len(groups) < 2:                          # pieces of one passage (a brace between them)
                continue
            gp = [_group_path(sk, adj, g, d) for g in groups]
            lens = [x[0] for x in gp]
            if raw is not None:
                raw.append(dict(pt=pt, groups=groups, pts=[x[1] for x in gp], lens=lens, before=per[before][0]))
            fed = []                                     # drivers along each path (not those at the fork)
            for _, pp in gp:
                P_ = np.asarray(pp, float)
                fed.append(sum(1 for cc, rad in drv_discs if np.linalg.norm(cc - np.asarray(pt)) > rad + 2 * h
                               and len(P_) and float(np.min(np.linalg.norm(P_ - cc, axis=1))) <= rad + 2 * h))
            nature = _fork_nature(sk, groups, lens, [x[1] for x in gp], h, planes, dead_planes, fed)
            cuts = []
            if nature in ("divided duct", "dead ends"):  # equal passages side by side / mirrored stubs: no cut
                out.append(Fork(name, pt, kind, len(groups), share, [], nature, [float(x) for x in lens if x is not None]))
                continue
            for g in groups:
                piece = max(g, key=lambda n: sk["nvol"][n])
                prm, p0 = None, piece
                for _ in range(4):                       # along the path until the cut clears the drivers (the
                    p1 = step(p0, d)                     # last one found when the path ends first)
                    q_ = _cut_through(sk, p0, p1, h)
                    if q_ is None:
                        break
                    prm = q_
                    if clear(prm) or p1 is None:
                        break
                    p0 = p1
                if prm is not None:
                    if len(g) > 1:                       # the other pieces of the passage on the same plane
                        k_ = prm.get("axis")
                        for n in g:
                            if n != piece and k_ is not None:
                                q = sk["ncen"][n].copy()
                                q[k_] = prm["value"]
                                prm["points"].append([float(x) for x in q])
                    same = next((q for q in cuts if q.get("axis") is not None and q.get("axis") == prm.get("axis")
                                 and abs(q["value"] - prm["value"]) < 2 * h), None)
                    if same is not None:                 # one plane: one cut through its pieces (two cuts on one
                        same["points"] += prm["points"]  # plane would leave a zero-thickness space between them)
                    else:
                        cuts.append(prm)
            out.append(Fork(name, pt, kind, len(groups), share, cuts, nature, [float(x) for x in lens if x is not None]))
    return out, share


SUMMED = ("divided duct", "mirror pair", "dead ends")   # natures one area profile sums (no setup error)
BRANCH_LEVELS = np.linspace(0.01, 0.99, 50)              # the iso-levels Tier 1's extraction counts pieces on


def tier1_branch_gate(mesh, phi, forks, share):
    """The forks of a line kept only where Tier 1's own branch check on the same potential would see parallel paths
    (B-080): its extraction counts the pieces of 50 iso-levels (extraction.branch_counts), looks at the slabs only
    where a level is in pieces (extract_jobs._parallel) and refuses the line when the levels in pieces are
    BRANCH_SHARE of them or more (tier1.assemble). The slab pieces alone saw a fork where every level is one piece:
    BANDPASS3's Air 2, the air round the protruding port tube, 2 slab pieces over 12.5 % of the line, Tier 1 one
    path. Returns (forks, share): unchanged, or ([], the levels' share in pieces)."""
    from .extraction import branch_counts
    try:
        bc = np.asarray(branch_counts(mesh, np.asarray(phi, float), BRANCH_LEVELS))
    except Exception:                                    # noqa: BLE001 - the slab forks then stand
        return forks, share
    iso = float(np.mean(bc > 1)) if bc.size else 0.0
    if bc.size and (bc.max() <= 1 or iso < BRANCH_SHARE):
        return [], iso
    return forks, share


def dead_end_zones(mesh, phi, tol: float = 1e-9) -> int:
    """How many separate pieces of air a line's potential holds at phi = 0: a closed line with two dead ends of
    about equal depth (extraction.dead_end_ratio) has one per arm."""
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components
    pv = np.asarray(phi)[: mesh.p.shape[1]]
    z = pv <= tol
    if z.sum() < 2:
        return int(z.sum())
    t = mesh.t
    rows, cols = [], []
    for i in range(t.shape[0]):
        for j in range(i + 1, t.shape[0]):
            rows.append(t[i])
            cols.append(t[j])
    r, c = np.concatenate(rows), np.concatenate(cols)
    keep = z[r] & z[c]
    n = mesh.p.shape[1]
    G = sp.coo_matrix((np.ones(int(keep.sum())), (r[keep], c[keep])), shape=(n, n))
    _, lab = connected_components(G, directed=False)
    return len(np.unique(lab[z]))


def parallel_info(mesh, phi, nb: int = N_SLABS) -> dict:
    """What a line's potential says about parallel flow (Tier 1's extraction uses it, on its own mesh): nature
    "single path" | "divided duct" | "mirror pair" | "parallel"; passages: significant pieces per slab (for the
    wall perimeter of a summed area profile); share of the slabs in several pieces."""
    vol, _ = _cells(mesh)
    d = mesh.p.shape[0]
    h = float(np.median(vol) ** (1 / d)) * (1.5 if d == 3 else 1.2)
    sk = _skeleton(mesh, phi, nb)
    planes = mirror_planes(sk, h)
    raw = []
    fk, share = _forks("line", sk, h, [], (), planes, raw=raw)
    nature = "single path" if not fk else ("dead ends" if dead_end_zones(mesh, phi) >= 2 else
                                           "parallel" if any(f.error for f in fk) else
                                           "mirror pair" if any(f.nature == "mirror pair" for f in fk) else "divided duct")
    adj = {}
    for x, y in sk["links"]:
        adj.setdefault(x, set()).add(y)
        adj.setdefault(y, set()).add(x)
    r1 = []                                              # the forks R1 could sum once the drivers are known:
    for f, rw in zip(fk, raw):                           # dead ends that mirror each other across a plane
        if not f.error:
            continue
        ok = all(x is None for x in rw["lens"]) and len(rw["groups"]) >= 2
        pl = [[int(k), float(c)] for k, c, *_ in planes or []
              if ok and (_mirror_paired(sk, rw["groups"], rw["pts"], h, [(k, c, None)])
                         or _mirror_volumes(sk, rw["groups"], h, k, c))]
        r1.append(dict(pt=[float(x) for x in rw["pt"]], planes=pl,
                       paths=[np.asarray(p_, float).tolist() for p_ in rw["pts"]],
                       nodes=[sk["ncen"][sorted(_wing(adj, g, rw["groups"], rw["before"]))].tolist()
                              for g in rw["groups"]]))
    rule = {}
    if nature == "parallel":                             # block N: passages that join again, by their lengths
        from .extraction import branch_counts, passage_rule
        pv = np.asarray(phi, float)[:mesh.p.shape[1]]
        try:
            rule = passage_rule(mesh, pv, BRANCH_LEVELS, branch_counts(mesh, pv, BRANCH_LEVELS), coarea(mesh, pv)[0])
        except Exception:                                # noqa: BLE001 - the fork's nature then stands
            rule = {}
        if rule.get("divided"):
            nature = "divided duct"
    return dict(nature=nature, share=float(share), passages=[max(1, len(sk["per_bin"][i])) for i in range(nb)],
                r1=r1, h=h, dim=int(d), dL=float(rule.get("dL", 0.0)))


def _wing(adj, g, groups, stop) -> set:
    """The skeleton nodes of one dead end of a fork: reached from its passage without passing the piece before the
    fork (stop) or the other passages."""
    block = {stop} | {n for o in groups if o is not g for n in o}
    seen, todo = set(g), list(g)
    while todo:
        for y in adj.get(todo.pop(), ()):
            if y not in seen and y not in block:
                seen.add(y)
                todo.append(y)
    return seen


def _mirror_volumes(sk, groups, h, k, c) -> bool:
    """Passages of about the same volume whose centres of volume mirror each other across x[k] = c, off the plane
    (the walk along a dead end ends anywhere in it on a fine mesh: its last points need not mirror)."""
    vols = [float(sk["nvol"][list(g)].sum()) for g in groups]
    if min(vols) < 0.8 * max(vols):
        return False
    cs = [np.average(sk["ncen"][list(g)], axis=0, weights=sk["nvol"][list(g)]) for g in groups]
    tol = 2 * h + 0.05 * max(float(np.linalg.norm(a - b)) for i, a in enumerate(cs) for b in cs[i + 1:])
    for i, q in enumerate(cs):
        q = q.copy()
        q[k] = 2 * c - q[k]
        if abs(cs[i][k] - c) <= tol or not any(np.linalg.norm(q - cs[j]) <= tol for j in range(len(cs)) if j != i):
            return False
    return True


def r1_dead_ends(par: dict, drv_discs, flips) -> bool:
    """Rule R1 on parallel_info's record, with the drivers (as Check paths applies it): every fork in error is a
    set of dead ends, mirror images across a plane that maps no diaphragm onto its own other side, with as many
    drivers along each (6x6.5's front wings: three fronts in each). drv_discs: (centre, radius) of every driver;
    flips: (centre, normal) of the drivers with a side in this space. Coordinates as the record's mesh (3D)."""
    r1, h = par.get("r1"), float(par.get("h") or 0.0)
    if not r1 or par.get("dim", 3) != 3 or not h:
        return False
    for f in r1:
        dead = [(k, c) for k, c in f["planes"]
                if not any(abs(c_[k] - c) <= 2 * h and abs(n_[k]) > 0.7 for c_, n_ in flips)]
        if not dead:
            return False
        k, c = dead[0]
        pt = np.asarray(f["pt"], float)
        fed = []                                         # drivers in each dead end: off the plane (one on it is
        for pp, nn in zip(f["paths"], f.get("nodes") or f["paths"]):   # in both halves), not at the fork
            P_ = np.vstack([np.asarray(pp, float).reshape(-1, 3), np.asarray(nn, float).reshape(-1, 3)])
            side = np.sign(float(np.mean(P_[:, k])) - c)
            fed.append(sum(1 for cc, rad in drv_discs
                           if np.sign(cc[k] - c) == side and abs(cc[k] - c) > rad
                           and np.linalg.norm(np.asarray(cc) - pt) > rad + 2 * h
                           and float(np.min(np.linalg.norm(P_ - np.asarray(cc), axis=1))) <= rad + 2 * h))
        if min(fed) < 1 or min(fed) != max(fed):
            return False
    return True


def _nature_text(forks, share) -> str:
    if not forks:
        return "single path"
    if any(f.error for f in forks):
        f = next(f for f in forks if f.error)
        return f"{f.paths} parallel paths of different length over {share:.0%} of it"
    kinds = {f.nature for f in forks}
    if "dead ends" in kinds:
        return (f"closed line with {max(f.paths for f in forks)} dead ends of about equal depth over {share:.0%} of it, "
                "summed as closed stubs side by side")
    if "mirror pair" in kinds:
        return f"mirror pair over {share:.0%} of it, summed exactly"
    n = max(f.paths for f in forks)
    return f"divided duct: {n} equal passages side by side over {share:.0%} of it, summed"


# ---- the whole definition --------------------------------------------------------------------------------------
METHODS = {"mesh": "Mesh: follows the model's surfaces", "voxel": "Voxel: finds pockets and driver branches"}
# the app runs Mesh (its Voxel fallback was removed 28.11); scripts may choose either


_UNSET = object()


def check_paths(step_path, definition, progress=None, h=None, braces: str = "ignore", method: str = "mesh",
                f_limit: float = 500.0, network=_UNSET) -> Paths:
    """The air spaces of a definition with their paths (see the module docstring). braces "ignore" (the default):
    every brace and every sensed plate is filled with air for the quick solve, as Tier 1's "all braces ignored"
    option does - a plate with lightening holes does not change where the air can go, and on a coarse mesh its
    holes would close and split one passage into strips; a plate whose filling opens enclosed air to the outside
    stays a wall (definition.braces_filled, logged in Paths.kept); "defined": the braces as the definition has them.
    No enclosed space: Paths.reason says why. The window passes the Tier 1 run's braces setting (R11: Check paths
    plans what Tier 1 runs). network: the path lines computed by the caller (None: computed, there are none; not
    computed again)."""
    from .memo import memo
    if braces != "ignore":
        braces = "defined"
    if method == "voxel":
        from .paths_voxel import check_paths_voxel
        out = memo("paths-voxel", step_path, (definition.to_json(), braces, f_limit),
                   lambda: check_paths_voxel(step_path, definition, progress, braces, f_limit))
    else:
        out = memo("paths", step_path, (definition.to_json(), h, braces),
                   lambda: _check_paths(step_path, definition, progress, h, braces))
    if network is not _UNSET:                            # (computed first by the caller: the lines drawn early;
        out.network = network                            # None: the design has none, not computed twice)
    elif out.network is None:
        (progress or (lambda t: None))("Check paths: the path network")
        out.network = path_network(step_path, definition)
    mirror_proposals(out)
    plan_mismatch(out)
    return out


MISMATCH_PLACE = "Define more interfaces and re-run Check paths."   # the plan / drawing warning, action first
MISMATCH_ADD = "Define more interfaces or add ticked interfaces and re-run Check paths."   # (the user's
                                                         # wording, B-045) ... with a ticked proposal on such a path
MISMATCH_T2 = "Tier 2 solves these paths in its range:"              # ... in a space set to Tier 2: an info (the FEM holds the path)
MISMATCH = (MISMATCH_PLACE, MISMATCH_ADD, MISMATCH_T2)   # (str.startswith takes the tuple)
MISMATCH_END = 0.2                                       # m: a driver side tapped this close to a closed line's mouth
MISMATCH_RATIO = 3.0                                     # ... while its drawn path is this many times longer


def sides_label(keys) -> str:
    """Driver sides as one name: 'Driver 1 front' / 'Drivers 3, 7, 9 front' / 'Drivers 1-9 rear'; sides of
    different parts joined ('Driver 2 front and Drivers 4, 5 rear')."""
    from .definition import names_text
    parts = {}
    for k in keys:
        dn, _, part = k.rpartition(" ")
        parts.setdefault(part, []).append(dn)
    out = []
    for part, names in parts.items():
        names = sorted(set(names), key=lambda n: (n.rpartition(" ")[0],
                                                   int(n.rpartition(" ")[2]) if n.rpartition(" ")[2].isdigit() else 0))
        if len(names) == 1:
            out.append(f"{names[0]} {part}")
            continue
        t = names_text(names)
        if t.startswith("Driver ") and "," in t:
            t = "Drivers " + ", ".join(n.rpartition(" ")[2] if n.startswith("Driver ") else n for n in names)
        elif t.startswith("Driver ") and "-" in t:
            t = "Drivers " + t[len("Driver "):]
        out.append(f"{t} {part}")
    return " and ".join(out)


def _drawn_sides(lines, taps, g=None) -> tuple[dict, dict]:
    """{driver side: the drawn length from its tap to the end of its line} and {side: that line from the tap on},
    over the lines that start at a driver (not the dotted mirror images). The tap nearest to a line's start, every
    tap at the same place and every tap on the line further on count (B-045: on the 6x6.5, Drivers 4, 5, 6 rear share
    the start of the 0.44 m line and Drivers 2, 8 rear sit on it; before, only the first tap nearest to the start was
    named). The longest wins."""
    tol = max(float(g or 0.0), 0.005)
    T = [np.asarray(t_["point"], float) for t_ in taps]
    drawn, pts = {}, {}
    for ln in lines:
        if ln.get("start_kind") != "driver" or ln.get("dotted"):
            continue
        P = np.asarray(ln["points"], float)
        if not len(P) or not T:
            continue
        seg = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
        tot, L = float(seg[-1]), float(ln["length"])
        first = int(np.argmin([float(np.linalg.norm(q - P[0])) for q in T]))   # the line's own driver side
        for i, (t, q) in enumerate(zip(taps, T)):
            d = np.linalg.norm(P - q, axis=1)
            j = 0 if i == first else int(np.argmin(d))
            if i != first and float(d[j]) > tol:
                continue
            rest = L * (1.0 - float(seg[j]) / tot) if tot > 0 else L
            if rest >= drawn.get(t["label"], 0.0):
                drawn[t["label"]], pts[t["label"]] = rest, P[j:]
    return drawn, pts


def _lost_text(hits, s) -> str:
    """'Driver 4 rear has its own 0.44 m path to Mouth' / 'Drivers 2, 8 rear have their own 0.37 m path to Mouth' /
    'Driver 4 rear (0.44 m) and Driver 2 rear (0.37 m) have their own paths to Mouth'; 3 or more drivers counted
    (the user, 13.11): "9 drivers' rear sides have their own 0.37-0.44 m paths to Mouth" (the names: _lost_detail).
    hits: [(side, drawn m)], longest first."""
    keys = [key for key, _ in hits]
    if drivers_counted(keys):
        n = len({k.rsplit(" ", 1)[0] for k in keys})
        parts = sorted({k.rsplit(" ", 1)[1] for k in keys}, key=lambda x: (x != "front", x))
        ls = sorted(round(L, 2) for _, L in hits)
        span = f"{ls[0]:.2f}" if ls[0] == ls[-1] else f"{ls[0]:.2f}-{ls[-1]:.2f}"
        return f"{n} drivers' {' and '.join(parts)} sides have their own {span} m paths to {s.b}"
    groups = {}
    for key, L in hits:
        groups.setdefault(round(L, 2), []).append(key)
    if len(groups) == 1:
        (L, keys), = groups.items()
        return f"{sides_label(keys)} {'has its' if len(keys) == 1 else 'have their'} own {L:.2f} m path to {s.b}"
    parts = [sides_label(keys) for keys in groups.values()]
    ls = [f"{L:.2f}" for L in groups]
    return (f"{', '.join(parts[:-1])} and {parts[-1]} have their own paths to {s.b}, "
            f"{', '.join(ls[:-1])} and {ls[-1]} m")


def _lost_detail(hits) -> str:
    """The sides _lost_text counts, by name and drawn length (the warning's tooltip): 'Drivers 4-6 rear: 0.44 m', one
    group per line; '' when the text names them itself."""
    if not drivers_counted([key for key, _ in hits]):
        return ""
    groups = {}
    for key, L in hits:
        groups.setdefault(round(L, 2), []).append(key)
    return "\n".join(f"{sides_label(keys)}: {L:.2f} m" for L, keys in groups.items())


def plan_mismatch(paths: Paths) -> list:
    """Warnings where the drawn network and the Tier 1 plan disagree (VM 08.11, P20): a closed line with a driver
    side tapped within MISMATCH_END of the opening it ends at, while the network draws that side's own path to an
    opening or a join MISMATCH_RATIO times longer (and 0.3 m more). One area profile then absorbs that side's own
    path near the opening: its quarter-wave mode is lost (COMPOUND1 v3 without Interface 1: 0.12 m against 0.77 m).
    One warning per space names every side concerned (B-045), action first: "Define more interfaces (or add the
    ticked interfaces) and run Check paths again. Reason: ..."; the ticked part when a ticked proposal of the space
    lies on one of those paths (R3). The checks go to paths.checks (level warning, region = the space; in a space set
    to Tier 2 an info: the FEM holds those paths in its range). The Routes block then takes the same drawn lengths
    (own_path_routes, B-050: both from _own_paths)."""
    paths.checks = [c for c in paths.checks if not c.text.startswith(MISMATCH)]
    own = _own_paths(paths)
    per = {}                                             # space -> [(side, drawn m, drawn points)], in tap order
    for s, key, L, P in own:
        per.setdefault(s.name, (s, []))[1].append((key, L, P))
    out = []
    for s, rows in per.values():
        hits = [(key, L) for key, L, _ in rows]
        named = any(pr.get("ticked") and _on_side(pr, key, P, s) for key, _, P in rows for pr in s.proposals)   # R3
        hits.sort(key=lambda t: -round(t[1], 2))
        many = len(hits) > 1
        if s.tier2:                                      # the FEM holds those paths; the Tier 1 line outside its range
            out.append(Check("info", s.name, f"{MISMATCH_T2} {_lost_text(hits, s)}. Outside the range, {s.name} runs "
                             f"as one closed line without {'them' if many else 'it'}.", s.name, _lost_detail(hits)))
            continue
        how = MISMATCH_ADD if named else MISMATCH_PLACE
        out.append(Check("warning", s.name, f"{how} Reason: {_lost_text(hits, s)}. Without an interface there, "
                         f"{s.name} is one closed line and {'these paths are' if many else 'that path is'} lost.",
                         s.name, _lost_detail(hits)))
    paths.checks.extend(out)
    own_path_routes(paths, own=own)                      # the Routes block says the same lengths (B-050)
    return out


def _own_paths(paths: Paths) -> list:
    """The driver sides plan_mismatch names: [(space, side, drawn length m, drawn points from the tap on)], a side
    tapped within MISMATCH_END of the opening its closed line ends at while its own drawn path (_drawn_sides: every
    side tapped at a driver line's start or on it further on, B-045) is MISMATCH_RATIO times longer and 0.3 m more.
    Shared by the warning (plan_mismatch) and the Routes block (own_path_routes): one set of sides and lengths."""
    net = getattr(paths, "network", None) or {}
    net = net.get("full") or net                         # the whole network (the shown one drops mirror halves and
                                                         # the parts in chambers: B-016)
    lines, taps = net.get("lines") or [], net.get("taps") or []
    if not lines or not taps:
        return []
    drawn, pts = _drawn_sides(lines, taps, net.get("g"))
    out = []
    for s in paths.spaces.values():
        if s.kind != "line" or s.a is not None or s.b is None or not s.length:
            continue
        for key, (_, x) in s.taps.items():
            d = float(s.length - x)
            L = drawn.get(key)
            if L is None or d > MISMATCH_END or L < max(MISMATCH_RATIO * max(d, 0.0), d + 0.3):
                continue
            out.append((s, key, L, pts.get(key)))
    return out


def own_path_routes(paths: Paths, c0: float | None = None, own: list | None = None) -> None:
    """B-050: a driver side tapped on a closed line near its opening while its own drawn path is much longer (the
    plan_mismatch warning, the same sides and lengths: _own_paths): its route out of that space (via that space
    alone, to the opening the line ends at) takes the drawn length, the plan's length kept under "plan"; the route
    notes follow. Before (the large model, driver and mouth only): Routes "Driver 1 rear -> Mouth: ~0.10 m" and "front
    2.51 m and rear 0.10 m ... near 71 Hz" while Line 2 and the warning gave 0.72 m. Idempotent (a memoised Paths is
    checked again). own: _own_paths(paths) when the caller has it."""
    c0 = AIR.c if c0 is None else c0   # the air now (set_air), not at import
    for r in paths.routes:                               # (computed again: from the plan's length)
        if "plan" in r:
            r["length"] = r.pop("plan")
    for s, key, L, _ in (_own_paths(paths) if own is None else own):
        for r in paths.routes:
            if r["side"] == key and r["to"] == s.b and list(r["via"]) == [s.name]:
                r["plan"], r["length"] = r["length"], float(L)
    _route_notes(paths, c0)


def mismatch_possible(build, model) -> bool:
    """plan_mismatch's first condition on a Tier 1 run alone (cheap, before the path lines are drawn): a closed line
    of the run with a driver side tapped within MISMATCH_END of the opening it ends at (B-016)."""
    for ln, d in (getattr(model, "lines", None) or {}).items():
        if d.get("a") is not None or d.get("b") is None or ln not in model.regions:
            continue
        info = model.regions[ln].info
        L = float(info.get("length") or 0.0)
        if L > 0 and any(str(k).split(":")[0] in build.drivers and L - float(x) <= MISMATCH_END
                         for k, x in (info.get("taps") or {}).items()):
            return True
    return False


MIRROR_KINDS = ("fork", "mirror")                        # proposals mirrored across a symmetry plane (B-045); a branch
                                                         # or a driver split names its driver: found per driver anyway
MIRROR_CUT_TOL = 0.02                                    # m: a cut and an image this close are one cut


def _mirror_cut(cut: dict, k: int, c: float) -> dict | None:
    """The image of an axis plane cut across the plane x[k] = c (point, points, value, clip box), or None for a cut
    that is not an axis plane."""
    if cut.get("axis") is None or cut.get("value") is None or not (cut.get("points") or cut.get("point")):
        return None

    def refl(q):
        return [float(2 * c - x) if j == k else float(x) for j, x in enumerate(q)]
    img = dict(cut)
    img["points"] = [refl(q) for q in (cut.get("points") or [cut["point"]])]
    img["point"] = refl(cut["point"]) if cut.get("point") is not None else img["points"][0]
    if int(cut["axis"]) == k:
        img["value"] = float(2 * c - float(cut["value"]))
    if cut.get("clip"):
        lo, hi = [float(x) for x in cut["clip"][:3]], [float(x) for x in cut["clip"][3:]]
        lo[k], hi[k] = 2 * c - hi[k], 2 * c - lo[k]
        img["clip"] = lo + hi
    return img


def _same_cut(a: dict, b: dict, tol: float = MIRROR_CUT_TOL) -> bool:
    """Two axis plane cuts through one piece of air: the same plane (within tol) and a point of `a` inside the
    cross-section box of `b` (its clip box, or near its points)."""
    if a.get("axis") is None or a.get("axis") != b.get("axis") or b.get("value") is None \
            or abs(float(a["value"]) - float(b["value"])) > tol:
        return False
    o = [j for j in range(3) if j != int(a["axis"])]
    qa = np.asarray(a.get("points") or [a["point"]], float)[:, o]
    if b.get("clip"):
        lo, hi = np.asarray(b["clip"][:3], float)[o], np.asarray(b["clip"][3:], float)[o]
        return bool(np.any(np.all((qa >= lo - tol) & (qa <= hi + tol), axis=1)))
    qb = np.asarray(b.get("points") or [b["point"]], float)[:, o]
    return bool(np.min(np.linalg.norm(qa[:, None, :] - qb[None, :, :], axis=2)) <= 4 * tol)


def _fork_of(s, cut: dict, img: dict):
    """The fork of space s that the image of `cut` belongs to: the fork that holds `cut` (or a cut the same as it),
    else the fork of the same nature (a mirror image of it) nearest to the image's point. None without forks."""
    own = next((f for f in s.forks if any(c is cut for c in f.cuts)), None) or \
        next((f for f in s.forks if any(_same_cut(cut, c) for c in f.cuts)), None)
    if own is None:
        return None
    alike = [f for f in s.forks if f.nature == own.nature] or [own]
    q = np.asarray(img.get("point") or img["points"][0], float)
    return min(alike, key=lambda f: float(np.linalg.norm(np.asarray(f.point, float) - q)))


def mirror_proposals(paths: Paths) -> int:
    """B-045 (VM 12.11, 6x6.5 with only the mouth): a proposed cut whose mirror image across a symmetry plane of the
    design lies in the same air space is offered with its image, ticked alike. The fork finder works on a coarse
    mesh that is not exactly symmetric: one side's fork could come out with a cut and the other side's with none, or
    with one along the extrusion axis that R2 leaves out (the user's Windows run; here at 28 mm cells): one
    asymmetric proposal. The planes are the path network's (the voxel air mirrors onto itself, 98 %), not across the
    extrusion axis; the space must be its own image (its centroid on the plane). A cut that is its own image or
    whose image is proposed already adds nothing; of an image pair of one kind, one ticked ticks both. The image
    goes into its fork's cuts too (the model tree's count) and the error check's cut count follows. Returns the cuts
    added."""
    import re
    net = getattr(paths, "network", None) or {}
    ext = net.get("extruded")
    planes = [(int(p_[0]), float(p_[1])) for p_ in (net.get("planes") or []) if ext is None or int(p_[0]) != int(ext)]
    added = 0
    for s in paths.spaces.values():
        if not s.proposals or s.tier2:
            continue
        cen = np.asarray(s.centroid, float)
        n0 = len(s.proposals)
        for k, c in planes:
            if abs(2 * (c - cen[k])) > MIRROR_CUT_TOL:   # the space is not its own image (a pair of spaces)
                continue
            where = f"{'xyz'[k]} = {c * 1e3:.0f} mm"
            for pr in list(s.proposals):
                if pr.get("kind") not in MIRROR_KINDS:
                    continue
                img = _mirror_cut(pr["cut"], k, c)
                if img is None or _same_cut(img, pr["cut"]):
                    continue
                twin = next((q for q in s.proposals if q is not pr and _same_cut(img, q["cut"])), None)
                if twin is None:
                    c_ = pr["cut"]
                    at = f"{'xyz'[int(c_['axis'])]} = {float(c_['value']) * 1e3:.0f} mm"
                    s.proposals.append(dict(pr, cut=img, mirrored=True,
                                            text=f"{pr.get('text', '')}. Mirror image of the cut at {at}, "
                                                 f"symmetric about {where}."))
                    f_ = _fork_of(s, c_, img)
                    if f_ is not None:                   # the fork's own list too: the model tree counts f.cuts
                        f_.cuts.append(img)
                elif twin.get("kind") == pr.get("kind") and bool(pr.get("ticked")) != bool(twin.get("ticked")):
                    pr["ticked"] = twin["ticked"] = True
        n = len(s.proposals) - n0
        if n:
            added += n
            nf = sum(1 for pr in s.proposals if pr.get("kind") == "fork")
            for ch in paths.checks:
                if ch.subject == s.name and ch.level == "error":
                    ch.text = re.sub(r"Check paths offers \d+ cuts?\.", f"Check paths offers {cuts_text(nf)}.", ch.text)
    return added


def _on_side(pr, key, P, s) -> bool:
    """A proposed cut that deals with a driver side's own path (rule R3, VM 09.11: the 6x6.5 warning named a fork cut
    on another path): a driver split or branch of that driver, or a cut lying on the side's drawn line."""
    dn = key.rsplit(" ", 1)[0]
    c = pr.get("cut") or {}
    if pr.get("kind") == "driver split":
        return c.get("driver", dn) == dn                 # (the engine's always name their driver)
    if pr.get("kind") == "branch":                       # the drivers whose side the branch cuts off
        return dn in (pr.get("drivers") or c.get("drivers") or [])
    if P is None or not len(P):
        return False
    q = np.asarray(c.get("points") or [c.get("point")], float) if (c.get("points") or c.get("point")) else None
    if q is None:
        return False
    sec = getattr(s, "passage_range", None) or s.area_range   # one passage's section (a cached Paths: area_range)
    rad = float(np.sqrt(sec[1] / np.pi)) if sec else 0.05
    tol = max(0.05, 1.5 * rad)
    return bool(min(float(np.min(np.linalg.norm(P - x, axis=1))) for x in q) <= tol)


def path_network(step_path, definition) -> dict | None:
    """The lines the view draws (path_network.middle_paths), or None when the design has none (no mouth, a box)."""
    from .memo import memo
    from .path_network import _reduced, middle_paths
    red = _reduced(definition)
    if "mouth" not in red.surface_roles().values() and not red.of_kind("port"):   # a box: no build (middle_paths
        return None                                      # would raise "no inside air with a mouth" after one). A port's
    #                                                      outer end is a mouth of the lines (B-359)

    def run():
        try:
            res = middle_paths(step_path, definition)
        except Exception:                                # noqa: BLE001 - no network: the view draws each space
            return None
        lines = [{k: v for k, v in ln.items() if k != "start"} for ln in res["lines"]]
        for i, ln in enumerate(lines):                   # where each line ends: the mouth or the line it joins
            ln["to"] = "mouth"
            if ln.get("join") is not None:
                j = np.asarray(ln["join"], float)
                d = [(float(np.min(np.linalg.norm(o["points"] - j, axis=1))), k) for k, o in enumerate(lines) if k != i]
                if d:
                    ln["to"] = f"line {min(d)[1] + 1}"
        return dict(lines=lines, taps=res["taps"], mouths=[np.asarray(p, float) for p in res["mouth_pts"]],
                    planes=res["planes"], extruded=res["extruded"], g=res.get("g"), key=network_key(definition),
                    plates=[np.asarray(x, float) for x in res.get("plates", [])])   # (air for the drawn lines too)
    return memo("path-network", step_path, (_reduced(definition).to_json(),), run)


def network_key(definition) -> str:
    """What the path lines depend on: the drivers and the mouths only (not interfaces, braces or Tier 1 models)."""
    import hashlib
    from .path_network import _reduced
    return hashlib.sha1(_reduced(definition).to_json().encode()).hexdigest()[:16]


def folded_port(b, region: dict) -> bool:
    """A port bent on its way (an L or a fold): its volume over its mean end area is clearly longer than the
    straight distance between its ends (Ported_Box: 0.42 m against 0.29 m). Its centreline is then solved as a
    line's; a straight port keeps the line between its ends."""
    ends = [b.surfaces[c] for c in region["caps"] if c in b.surfaces]
    if len(ends) != 2:
        return False
    pa, pb = (np.asarray(e["centre"], float) for e in ends)
    d = float(np.linalg.norm(pb - pa))
    S = 0.5 * (ends[0]["area"] + ends[1]["area"])
    return bool(S > 0 and d > 0 and region["volume"] / S > 1.2 * d)


def braces_text(braces: str, n_def: int, definition, kept) -> str:
    """How the quick solve treated the braces (the Paths panel's tooltip, the log). n_def: the braces the user
    defined; definition: the one solved (the sensed plates added as braces)."""
    n_br = len(definition.of_kind("brace"))
    if braces != "ignore" or not n_br:
        return "Braces as defined." if n_br else "No braces."
    n_fill = sum(1 for e in definition.of_kind("brace") if e.params.get("mode") == "ignore")
    n_sens = n_br - n_def
    return (f"Braces ignored: {n_fill} {'plate' if n_fill == 1 else 'plates'} filled"
            + (f", {n_sens} sensed." if n_sens else ".")
            + (f" {len(kept)} kept as {'a wall' if len(kept) == 1 else 'walls'}." if kept else ""))


def no_space_reason(b, definition) -> str:
    """Why a build has no enclosed air space (Check paths shows it instead of an empty table)."""
    if not definition.surfaces():
        return "No driver, port or boundary is defined. The inside air reaches the outside through every opening."
    inner = [r for r in b.regions if not r["exterior"]]
    if inner:
        return (f"Only {len(inner)} tiny sealed {'gaps' if len(inner) != 1 else 'gap'} below 0.01 L. "
                "Close the gaps between touching faces in the CAD model.")
    ops = list((b.check or {}).get("openings") or [])
    cs = [np.asarray(s["centre"], float) for s in b.surfaces.values()]
    free = [op for op in ops if not any(np.linalg.norm(c - np.asarray(op.centre, float))   # a defined surface on it:
                                        <= max(1.2 * float(np.sqrt(max(op.area, 0.0) / np.pi)), 0.01) for c in cs)]
    if free:
        at = ", ".join(f"({', '.join(f'{x * 1e3:.0f}' for x in op.centre)}) mm" for op in free[:3])
        return (f"The inside air reaches the outside through {len(free)} opening{'s' if len(free) != 1 else ''} "
                f"with no driver, port end or mouth, at {at}" + (" and more." if len(free) > 3 else "."))
    return ("The inside air reaches the outside. An opening or a gap between parts has no driver, port end or "
            "boundary on it.")


def planned_kinds(b, kb, definition):
    """(definition, kinds, tier2, refused) as Tier 1 assembles the spaces (B-037): a refused Tier 2 group back to
    plain Tier 1 (tier2.without_refused; the definition returned is then a copy); a space set to Tier 2 planned as
    its automatic Tier 1 kind, line or chamber (tier2 = {space: that kind}); refused = {space: reason}."""
    from .tier1 import kinds_on
    from .tier2 import TIER2, tier1_kinds, without_refused
    definition, refused = without_refused(b, definition)
    kinds = kinds_on(b, kb, definition)
    t2 = {}
    if TIER2 in kinds.values():
        _, t2 = tier1_kinds(kinds, lambda d: kinds_on(b, kb, d), definition)
        t2 = {n: k if k in ("line", "chamber") else "chamber" for n, k in t2.items()}
        kinds = dict(kinds, **t2)
    return definition, kinds, t2, refused


def tier2_reason(build, definition, region, kind, junction_build=None) -> str:
    """The reason of a space set to Tier 2: "Tier 2 (FEM); Tier 1: <the reason of its Tier 1 kind>": the automatic
    kind's reason when the Tier 1 kind is the automatic one, else the hand choice it had before Tier 2 (B-081: a
    space set to Chamber, then Tier 2, falls back to the chamber; tier2.tier1_choices)."""
    from .tier1 import kind_reason, region_kinds
    from .tier2 import TIER2, tier1_choices
    d0 = definition.copy()
    d0.region_models = [dict(r, model=None) if r.get("model") == TIER2 else r for r in d0.region_models]
    try:
        auto = region_kinds(build, d0).get(region["name"])
    except Exception:                                    # noqa: BLE001 - the hand choice's reason then
        auto = None
    d1 = d0 if auto == kind else tier1_choices(definition)
    return T2_REASON + kind_reason(build, d1, region, kind, junction_build)


T2_REASON = "Tier 2 in its range. Outside it, Tier 1 "   # a space set to Tier 2: its reason starts with this
REMEDY_CHAMBER = (" For a compact box, such as a chamber round a port tube, right-click the space > Model > "
                  "Chamber.")                            # B-080: the remedy named


def cuts_text(n: int) -> str:
    return f"{n} cut{'' if n == 1 else 's'}"


def _and(xs) -> str:
    """'a', 'a and b', 'a, b and c'."""
    xs = list(xs)
    return "" if not xs else xs[0] if len(xs) == 1 else f"{', '.join(xs[:-1])} and {xs[-1]}"


def tier2_fork_check(s, err):
    """The check of parallel paths of different length in a space set to Tier 2 (FEM): a warning, not a setup error
    (the FEM solves them in its range; outside it, and when the FEM fails, Tier 1 runs the line with one area profile);
    no cut offered, as a cut splits the space and its Tier 2 entry is lost."""
    f = max(err, key=lambda f_: f_.paths)
    lens = f" They are {_and(f'{x:.2f}' for x in f.lengths)} m long." if len(f.lengths) == f.paths else ""
    return Check("warning", s.name, f"flow splits into {f.paths} parallel paths of different length over "
                 f"{f.share:.0%} of the line.{lens} Tier 2 solves them in its range. Outside it, Tier 1 sums them in "
                 "one area profile. Cuts are offered only with the space on Tier 1.", s.name)


EXTRUSION_FAILED = "The 2.5D test of the model failed. Cuts are checked by their size only. Error: {}"


def _check_paths(step_path, definition, progress, h, braces) -> Paths:
    from .definition import braces_filled, terminal_caps
    from .tier1 import _open, kind_reason
    say = progress or (lambda t: None)
    t0 = time.time()
    n_def = len(definition.of_kind("brace"))

    _ext, dropped = {}, []

    last = {}

    def opened(d):
        """The build of d and its spaces' centres of mass (m); the model's extrusion axis (2.5D) on the way. The
        model stays open: the last one is the line spaces' build (OpenModel)."""
        import gmsh
        m, b_, _ = _open(step_path, d)
        last.update(d=d, m=m, b=b_, token=f"solidwaves-paths-opened-{time.time()}")
        gmsh.option.setString("General.DefaultFileName", last["token"])   # (a later build resets it)
        try:
            ex = m.extrusion_any()
            _ext["axis"] = ex.get("axis") if ex.get("ok") else None
        except Exception as e:                           # noqa: BLE001 - no extrusion axis: the size rule alone
            _ext["axis"] = None
            line = EXTRUSION_FAILED.format(e)
            if line not in dropped:                      # (the Log)
                dropped.append(line)
        return {r["name"]: list(np.asarray(m.occ.getCenterOfMass(3, m.regions[r["name"]].tag)) * MM)   # mm -> m
                for r in b_.regions if not r["exterior"] and r["name"] in m.regions}, b_
    kept = []
    if braces == "ignore":                               # filled for the quick solve; never opening a space
        say("Check paths: building the model, braces filled")
        definition, (cents, b), kept = braces_filled(
            definition, step_path, opened,
            progress=lambda i, n: say("Check paths: " + (f"brace plate {i} of {n}" if i else "braces as defined")))
    else:
        say("Check paths: building the model")
        cents, b = opened(definition)
    if b.errors:
        raise ValueError("The definition has errors.\n" + "\n".join(f"{k}: {v}" for k, v in b.errors.items()))
    roles = definition.surface_roles()
    plates = [pl for pl in (b.check or {}).get("braces", []) if "bbox" in pl and "normal" in pl]
    drv_discs = [(np.asarray(b.surfaces[dn]["centre"], float), float(np.sqrt(b.surfaces[dn]["area"] / np.pi)))
                 for dn in b.drivers if dn in b.surfaces]
    spaces = {}
    _db = {}

    def display():
        """The display build (region meshes) for a junction's route lengths, made once when needed."""
        if "b" not in _db:
            say("Check paths: meshing the air spaces")
            from .definition import build
            try:
                _db["b"] = build(step_path, definition, display=True)
            except Exception:                            # noqa: BLE001 - straight-line ends instead
                _db["b"] = None
        return _db["b"]
    from .tier1 import kinds_need_meshes
    kb = (display() or b) if kinds_need_meshes(b, definition) else b   # the kinds (E2: a chamber's depth needs meshes)
    definition, kinds, t2, refused = planned_kinds(b, kb, definition)   # Tier 2 spaces as their Tier 1 kind (B-037)
    kreg = {r["name"]: next((x for x in kb.regions if sorted(x["caps"]) == sorted(r["caps"])   # (the Exterior can have
                             and x["exterior"] == r["exterior"]), r) for r in b.regions}   # the same surfaces)
    regs = [r for r in b.regions if not r["exterior"] and r["volume"] >= 1e-5]
    opened_once = OpenModel(step_path, definition)       # one build for the quick solves of every line space (B-174)
    if last.get("d") is not None and last["d"].to_json() == definition.to_json():
        opened_once.adopt(last["m"], last["b"], last["token"])
    last.clear()
    for i, r in enumerate(regs):
        name, kind = r["name"], kinds.get(r["name"], "chamber")
        ends = {cp: list(b.surfaces[cp]["centre"]) for cp in terminal_caps(b, r)   # a driver's rear sealed in the
                if cp in b.surfaces and roles.get(cp) != "cap"}                     # driver: a wall, as a cap
        why = (tier2_reason if name in t2 else kind_reason)(kb, definition, kreg.get(name, r), kind, display)
        if name in refused:
            why += f". Not run as Tier 2: {refused[name]}"
        sp_ = Space(name, kind, why, r["volume"], cents.get(name, list(np.mean(
            np.reshape(r["bbox"], (2, 3)), axis=0))), ends=ends)
        sp_.caps = list(r["caps"])
        sp_.tier2 = name in t2
        spaces[name] = sp_
        if kind != "line":
            continue
        is_port = all(roles.get(cp) == "port end" for cp in r["caps"]) and len(r["caps"]) == 2
        if is_port:
            sp_.kind, sp_.reason = "port", (T2_REASON if name in t2 else "") + (
                "port between its two ends" + (", bent" if folded_port(b, r) else ""))
        if is_port and not folded_port(b, r):            # a straight port: the line between its ends
            pa, pb = (np.asarray(b.surfaces[cp]["centre"], float) for cp in r["caps"])
            sp_.polylines, sp_.branch = [np.vstack([pa, pb])], [False]
            sp_.a, sp_.b = r["caps"][0], r["caps"][1]
            sp_.length = float(np.linalg.norm(pb - pa))
            continue
        a, c, taps, both, side_taps = _plan(b, definition, r, display, sp_.stubs)
        if c is None:
            sp_.reason += ". No two ends to measure between"
            continue
        sp_.a, sp_.b = a, c
        hh = h or float(np.clip(r["volume"] ** (1 / 3) / 22, 0.008, 0.03))
        say(f"Check paths step {i + 1}/{len(regs)}: {name}, {r['volume'] * 1e3:.0f} L, {hh * 1e3:.0f} mm cells")
        t1m = dict(exempt=list(taps), points=_tier1_tap_points(b, definition, name, taps, both, side_taps))
        try:
            mesh, phi, _, x0 = _solve_line(step_path, definition, r, a, c, both, hh, tier1=t1m, model=opened_once)
        except Exception as ex:                          # noqa: BLE001 - one space failing does not stop the check
            sp_.reason += f". Not solved: {ex}"
            continue
        sk = _skeleton(mesh, phi)
        chains = _chains(sk)
        multi = {i_ for i_ in range(sk["nb"]) if len(sk["per_bin"][i_]) >= 2}
        polys, br = [], []
        for ch in chains:
            polys.append(sk["ncen"][ch])
            br.append(any(sk["nbin"][n] in multi for n in ch))
        # the ends: the centreline runs from the surface a (or the closed end) to the surface c
        main = max(range(len(polys)), key=lambda j: len(polys[j])) if polys else None
        if main is not None:                             # sections along it: slab volume over slab length
            ch = chains[main]
            dl = np.linalg.norm(np.diff(sk["ncen"][ch], axis=0), axis=1)
            if len(dl):
                Sx = sk["nvol"][ch[1:]] / np.maximum(dl, 1e-4)
                sp_.passage_range = (float(np.percentile(Sx, 5)), float(np.percentile(Sx, 95)))
            pl = polys[main]
            if c in ends:
                pl = np.vstack([pl, ends[c]])
            if a is not None and a in ends:
                pl = np.vstack([ends[a], pl])
            elif a is None:
                sp_.closed_end = pl[0].tolist()
            polys[main] = pl
        sp_.polylines, sp_.branch = polys, br
        find = _locator(mesh)                            # a centroid inside the air stays (a smooth line); one in a
        ok_c = np.array([find(q) >= 0 for q in sk["ncen"]], bool)   # wall (a fold): its piece's nearest element
        vpts = np.where(ok_c[:, None], sk["ncen"], sk["nin"])
        vl = [vpts[ch] for ch in chains]
        if main is not None:
            if c in ends:
                vl[main] = np.vstack([vl[main], ends[c]])
            if a is not None and a in ends:
                vl[main] = np.vstack([ends[a], vl[main]])
        sp_.view_lines = vl
        sp_.main = main or 0
        L_co, x_at = coarea(mesh, phi, drawn=True)       # the drawn length, as Tier 1's path_length
        sp_.length = L_co + x0
        if t1m.get("section"):                           # Tier 1 measures it on the 2.5D section: its length (B-151)
            sp_.length = t1m["length"]
        sp_.area_range = (section_range(coarea_sections(mesh, phi), mean=sp_.volume / max(sp_.length, 1e-9),
                                        closed=(a is None, False), length=sp_.length)   # (a closed end's taper left out)
                          or sp_.passage_range)          # Tier 1's area profile by length (B-051)
        if main is not None and sp_.length > 0:          # the drawn main line without the slab jitter (B-040)
            from scipy.spatial import cKDTree
            ec = mesh.p[:, mesh.t].mean(axis=1).T        # element centres: the nearest air to a point in a wall
            et = cKDTree(ec)
            wd = float(np.sqrt(r["volume"] / sp_.length))
            vl[main] = end_hooks(vl[main], wd, (a is not None and a in ends, c in ends),
                                 inside=lambda X: np.array([find(q) >= 0 for q in X], bool),
                                 approach=tuple(_in_front(b, x, name, 0.5 * wd) for x in (a, c)))
            sp_.stub_lines = dead_stubs(mesh, phi, {0.0: ends.get(a) if a is not None else None,
                                                    1.0: ends.get(c)}, wd)
            vl[main] = smooth_line(vl[main], float(np.sqrt(r["volume"] / sp_.length)), sp_.length,
                                   inside=lambda X: np.array([find(q) >= 0 for q in X], bool),
                                   nearest=lambda X: ec[et.query(X)[1]])
        # taps: drivers on the way (each side of a diaphragm inside), paths joining on the way
        from skfem import Basis, ElementTetP1
        basis = Basis(mesh, ElementTetP1())

        def at(p):
            try:
                return float(np.clip((basis.probes(np.asarray(p, float)[:, None]) @ phi)[0], 0, 1))
            except Exception:                            # noqa: BLE001 - outside the mesh: nearest vertex
                return float(phi[np.argmin(np.linalg.norm(mesh.p - np.asarray(p, float)[:, None], axis=0))])
        tap_pts = {}
        for dn in taps:
            sd = b.surfaces[dn]
            if dn in both:                               # the front side: along the normal times the front sign
                nn = np.asarray(sd["normal"], float) * float(definition.get(dn).params.get("front_sign", 1) or 1)
                tap_pts[f"{dn} front"] = np.asarray(sd["centre"], float) + 0.006 * nn
                tap_pts[f"{dn} rear"] = np.asarray(sd["centre"], float) - 0.006 * nn
            else:
                tap_pts[f"{dn} {_side(b, dn, name)}"] = np.asarray(sd["centre"], float)
        for srf in side_taps:
            tap_pts[srf] = np.asarray(b.surfaces[srf]["centre"], float)
        for key, p in tap_pts.items():                   # a tap's distance from its potential (both sides of a
            sp_.taps[key] = (p.tolist(), x_at(at(p)) + x0)   # diaphragm sit at one place, at different potentials)
            if key in t1m.get("taps_x", {}):             # Tier 1's own, on the 2.5D section (B-151)
                sp_.taps[key] = (p.tolist(), t1m["taps_x"][key])
        mpl = mirror_planes(sk, hh)
        if mpl:
            sp_.mirror_plane = mpl[0]
        flips = [(np.asarray(b.surfaces[dn]["centre"], float), np.asarray(b.surfaces[dn]["normal"], float))
                 for dn in b.drivers if dn in b.surfaces and name in (b.drivers[dn]["front"], b.drivers[dn]["rear"])]
        dead = [pl for pl in mpl if not any(abs(c_[pl[0]] - pl[1]) <= 2 * hh and abs(n_[pl[0]]) > 0.7
                                            for c_, n_ in flips)]   # (a diaphragm across the plane: mirrored, its
        fk, share = _forks(name, sk, hh, drv_discs, plates, mpl, dead)   # front is its rear: not R1)
        if fk:                                           # Tier 1's own branch count on this solve (B-080)
            fk, share = tier1_branch_gate(mesh, phi, fk, share)
        if any(f.error for f in fk):                     # block N: passages that join again, Tier 1's rule
            from .extraction import branch_counts, passage_rule
            pv = np.asarray(phi, float)[:mesh.p.shape[1]]
            try:
                rule = passage_rule(mesh, pv, BRANCH_LEVELS, branch_counts(mesh, pv, BRANCH_LEVELS), L_co)
            except Exception:                            # noqa: BLE001 - the forks' natures then stand
                rule = {}
            if rule.get("divided"):
                for f in fk:
                    if f.error:
                        f.nature, f.cuts = "divided duct", []
        if a is None and fk and not both and dead_end_zones(mesh, phi) >= 2:   # two equal dead ends of the shape
                                                         # (6x6.5's T channel; a diaphragm's two sides are not)
            for f in fk:
                f.nature, f.cuts = "dead ends", []
        for f in fk:
            if sp_.tier2:                                # no cut offered: it splits the Tier 2 space (its entry lost)
                f.cuts = []
                continue
            f.cuts = _cuts_inside(mesh, f.cuts)
            if f.error:                                  # R2 (VM 09.11, 6x6.5): no cut along the extrusion axis
                keep = []                                # nor one much larger than the line's section
                for c_ in f.cuts:
                    why = _cut_misfit(mesh, c_, sp_.passage_range, _ext.get("axis"))
                    if why:
                        dropped.append(f"fork cut in {name} {_cut_where(c_)} left out. Reason: {why}.")
                    else:
                        keep.append(c_)
                f.cuts = keep
        sp_.forks = fk
        if share < BRANCH_SHARE:                         # short splits around an obstacle: one path
            sp_.branch = [False] * len(sp_.branch)
        sp_.nature = _nature_text(fk, share)
        if fk:
            sp_.reason += f". {sp_.nature[:1].upper()}{sp_.nature[1:]}"
        split, branch = [], []
        mouths_ = [cp for cp in r["caps"] if roles.get(cp) == "mouth"]
        if both and not sp_.tier2:                       # both sides of its drivers in one space
            db_ = display()
            reg_ = next((x for x in db_.regions if x["name"] == name), None) if db_ is not None else None
            if reg_ is not None:
                try:                                     # a dead-end branch past a driver side: cut off at its
                    branch = driver_branch_cuts(step_path, definition, db_, reg_, both)   # outlet as a T
                except Exception as ex:                  # noqa: BLE001 - advisory, said in the Log
                    branch = []
                    dropped.append(f"branch cut in {name} not proposed. Error: {ex}")
                if len(mouths_) == 1:                    # with a mouth: a compound horn drawn as one air space when the
                    try:                                 # rear path joins away from the cone (driver_split_cuts)
                        split = driver_split_cuts(reg_, db_.surfaces, definition, both, mouths_[0])
                    except Exception:                    # noqa: BLE001 - the fork cuts stay the proposal
                        split = []
        dropped += [f"branch cut in {name} {br['left_out']}." for br in branch if "left_out" in br]   # (as R2's)
        branch = [br for br in branch if "left_out" not in br]
        own = [br for br in branch if br.get("own")]
        branch = [br for br in branch if not br.get("own")]
        dropped += [f"entry cut in {name} not placed. {br['note']}" for br in own if br.get("note")]   # (the Log:
                                                         # no silent other cut)
        cut_off = {dn for br in branch for dn in br["drivers"]}
        split = [c_ for c_ in split if c_["driver"] not in cut_off]   # the branch cut parts these sides already
        for br in own:                                   # a dead end closing at the driver with no window split:
            for dn in br["drivers"]:                     # its outlet parts the sides (COMPOUND1 v3's short channel exit)
                if dn not in cut_off and not any(c_["driver"] == dn for c_ in split):
                    split.append(dict(br["cut"], role="interface", driver=dn, own="entry" if br.get("entry") else True))
        for br in branch:                                # Compound_Horn as one space: the chamber's outlet, not the
            sp_.proposals.append(dict(kind="branch", cut=dict(br["cut"], pocket=True), ticked=True,   # U's (V13)
                                      text=br["text"], drivers=list(br["drivers"]),
                                      **({"detail": br["detail"]} if br.get("detail") else {})))
        for c_ in split:                                 # each driver side its own path: cut where the longer path
            own_ = c_.pop("own", False)                  # joins (the window); ticked: a driver with a branch has
            c_.pop("area", None)                         # no split left (cut_off), another driver's stays (B-017)
            sp_.proposals.append(dict(kind="driver split", cut=c_, ticked=c_["driver"] not in cut_off,
                                      text=f"separates the paths of the two sides of {c_['driver']}: " + (
                                          "the other path enters the dead end's way out here. Driver to mouth "
                                          "stays one line" if own_ == "entry" else
                                          "the dead end behind it opens into the other's way out here" if own_ else
                                          "the longer one joins the other's here")))
        for f in fk:
            for c_ in f.cuts:                            # mirror pair: optional (one area profile sums it exactly)
                sp_.proposals.append(dict(kind="fork" if f.error else "mirror", cut=c_,
                                          ticked=f.error and not split and not branch,
                                          text=("separates parallel paths of different length" if f.error else
                                                "splits a mirror pair. Not needed when the drive is symmetric "
                                                "too")))
    opened_once.close()
    paths = Paths(spaces)
    paths.braces, paths.kept = braces_text(braces, n_def, definition, kept), kept
    paths.opens = opened_once.opens
    paths.dropped = dropped
    paths.extrusion_axis = _ext.get("axis")
    if not spaces:
        paths.reason = no_space_reason(b, definition)
    _mirrors(paths)
    _routes(paths, b, definition)
    for s in paths.spaces.values():
        err = [f for f in s.forks if f.error]
        if err and s.tier2:
            paths.checks.append(tier2_fork_check(s, err))
        elif err:
            n = max(f.paths for f in err)
            lens = f", {_and(f'{x:.2f}' for x in err[0].lengths)} m," if len(err[0].lengths) == err[0].paths else ""
            paths.checks.append(Check("error", s.name, f"flow splits into {n} parallel paths of different length"
                                      f"{lens} over {err[0].share:.0%} of the "
                                      f"line. One area profile cannot hold them. " + (
                                          f"Check paths offers {cuts_text(n_c)}." if (n_c := sum(len(f.cuts) for f in err))
                                          else "No cut found. Place an interface on one path.") + REMEDY_CHAMBER,
                                      s.name))
        elif s.forks:
            paths.checks.append(Check("info", s.name, f"{s.nature}. No cut needed.", s.name))
    paths.seconds = time.time() - t0
    return paths


def with_model(paths: Paths | None, build, definition, model) -> Paths:
    """Lengths, taps and centrelines from a Tier 1 run (exact); the forks from the quick solve stay. Without an
    earlier Check paths the spaces come from the run alone (no cut proposals). The route notes are those inside
    the run's range, below its accuracy limit. The plan / drawing mismatch (plan_mismatch) is checked on the run's
    taps and lengths when the paths carry the drawn lines (B-016: before, only Check paths checked it)."""
    from .tier1 import driver_fed_text, kind_reason
    from .tier2 import without_refused
    fresh = paths is None
    if paths is None:
        spaces = {}
        d1, _ = without_refused(build, definition)      # a refused Tier 2 group: plain Tier 1, as the run had it
        for r in build.regions:
            if r["exterior"] or r["name"] not in model.regions:
                continue
            rm = model.regions[r["name"]]
            kind = (rm.info.get("tier1_kind") or "chamber") if rm.kind == "tier2" else rm.kind   # a Tier 2 space: its
            #                                              Tier 1 kind (B-037), a line the FEM covers too (B-337)
            t2 = bool(rm.info.get("tier2"))
            why = (tier2_reason(build, d1, r, kind) if t2 and not rm.info.get("fallback")
                   else kind_reason(build, d1, r, kind, fallback=rm.info.get("fallback")))
            if rm.info.get("tier2_refused"):
                why += f". Not run as Tier 2: {rm.info['tier2_refused']}"
            spaces[r["name"]] = Space(r["name"], kind, why, rm.volume,
                                      list(np.mean(np.reshape(r["bbox"], (2, 3)), axis=0)),
                                      ends={cp: list(build.surfaces[cp]["centre"]) for cp in r["caps"] if cp in build.surfaces},
                                      tier2=t2)
        paths = Paths(spaces)
    match = _space_match(paths, model)
    paths.checks = [c for c in paths.checks if not c.text.startswith(UNMATCHED)]
    for ln, d in model.lines.items():
        s = match.get(ln)
        if s is None:
            paths.checks.append(Check("warning", ln, f"{UNMATCHED}. The Tier 1 run's {ln} has no space with the same "
                                      "surfaces in Check paths. Check again.", ln))
            continue
        info = model.regions[ln].info
        s.length, s.exact = float(info.get("length", s.length)), True
        s.a, s.b = d["a"], d["b"]
        if fresh and info.get("driver_fed"):             # rule A as the run planned it
            s.reason = (T2_REASON if info.get("tier2") else "") + driver_fed_text(
                d["a"], d["b"], [k for k in (info.get("taps") or {}) if k in build.surfaces and k not in build.drivers])
        prof = d["profile"]
        s.area_range = (section_range(prof.S, prof.dx, s.volume / max(s.length, 1e-9),   # as Check paths: 5-95 %
                                      closed=(d["a"] is None, d["b"] is None))
                        or s.area_range)                 # by length (the cuts across a bend are not the passage, audit
                                                         # B7; B-051 follow-up)
        cen = info.get("centre")
        if s.kind == "port":                             # a port stays the straight line between its ends (VM6: the
            cen = None                                   # slab centres zig-zagged inside the short tube)
        if cen is not None and len(cen) >= 2 and not any(f.error for f in s.forks):   # Tier 1's own centreline
            pl = np.asarray(cen, float)
            if d["b"] in s.ends:
                pl = np.vstack([pl, s.ends[d["b"]]])
            if d["a"] is not None and d["a"] in s.ends:
                pl = np.vstack([s.ends[d["a"]], pl])
            if s.length > 0:                             # drawn and carrying the 3D field: without the slab jitter
                ins, near = _inside_region(build, s, ln) or (None, None)   # of a cached record too (B-040)
                pl = smooth_line(pl, float(np.sqrt(s.volume / s.length)), s.length, inside=ins, nearest=near)
            s.polylines, s.branch, s.view_lines, s.main = [pl], [False], [], 0
        for key, x in (info.get("taps") or {}).items():
            k2 = key.replace(":", " ")
            pt = s.taps.get(k2, (None, 0.0))[0]
            if pt is None and key in build.surfaces:
                pt = list(build.surfaces[key]["centre"])
            if pt is None and key.split(":")[0] in build.surfaces:
                pt = list(build.surfaces[key.split(":")[0]]["centre"])
            if k2 == key and key in build.drivers:       # a driver with one side on the line
                bd = build.drivers[key]
                k2 = f"{key} {'front' if bd['front'] == ln else 'rear'}"
            s.taps[k2] = (pt, float(x))
        if info.get("closed") and s.polylines and s.closed_end is None:
            s.closed_end = np.asarray(s.polylines[0][0]).tolist()
    for rn, s in match.items():
        if rn in model.regions and model.regions[rn].kind == "line":
            info_ = model.regions[rn].info
            src = info_.get("source", "")
            if src.startswith("mirror of"):
                s.mirror = src + ", measured once"
                ln1 = info_.get("mirror_of") or partner_from_text(src)   # a project saved before B-304: the text
                s1 = match.get(ln1) or paths.spaces.get(ln1)
                if s1 is not None and s1 is not s:       # the pair by the Check paths names, both ways
                    s.mirror_of = s1.name
                    s1.mirror_of = s1.mirror_of or s.name
    if fresh:                                            # the pairs Check paths would name (a line Tier 1 measured
        _mirrors(Paths({n: x for n, x in paths.spaces.items() if not mirror_partner(x)}))   # twice: no run's pair)
    mirror_measured(paths, model)                        # B-329: one measured line and its mirror image
    paths.band = run_band(build, definition, model)      # the route notes for this run (N8)
    _routes(paths, build, definition)
    plan_mismatch(paths)                                 # the run's plan against the drawn lines (B-016; without
    return paths                                         # lines yet: again when they are attached)


_VOXELS: list = []                    # (mesh points array, voxel grid) of the latest air spaces smoothed in


def _inside_region(build, s, name):
    """(inside(X) -> bool mask, nearest(X) -> the nearest air points) for the build's air space of s (matched by its
    surfaces, else by name): its closed display mesh on voxels (2 mm, coarser only above about 4 million cells: a
    flat sheet of air a few mm thick stays air); None without a mesh."""
    regs = [r for r in getattr(build, "regions", None) or [] if not r.get("exterior")]
    r = next((r for r in regs if s.caps and sorted(r.get("caps", [])) == sorted(s.caps)), None) or \
        next((r for r in regs if r.get("name") == name), None)
    msh = (r.get("mesh_closed") or r.get("mesh")) if r is not None else None
    if not msh or not len(msh.get("triangles", [])):
        return None
    w = np.sqrt(s.volume / s.length) if s.length > 0 else 0.05
    hit = next((c for c in _VOXELS if c[0] is msh["points"]), None)   # (with_model runs after every run and
    if hit is not None:                                                # field view: one grid per mesh)
        grid = hit[1]
    else:
        try:
            from .paths_voxel import voxelise
            V, T = np.asarray(msh["points"], float), np.asarray(msh["triangles"], int)
            box = float(np.prod(np.maximum(V.max(0) - V.min(0), 1e-3)))
            grid = voxelise(V, T, max(0.002, (box / 4e6) ** (1 / 3)))
        except Exception:                                # noqa: BLE001 - smoothed without the check
            return None
        _VOXELS.insert(0, (msh["points"], grid))
        del _VOXELS[16:]
    g = grid.g
    shape = np.array(grid.occ.shape)

    def inside(X):
        I, ok = grid.index(np.atleast_2d(np.asarray(X, float)))
        out = np.zeros(len(I), bool)
        out[ok] = grid.occ[I[ok, 0], I[ok, 1], I[ok, 2]]
        return out

    def nearest(X):
        """The centre of the nearest air voxel within a section width; a point within one voxel of the air stays
        (the voxels' own error at a wall)."""
        X = np.atleast_2d(np.asarray(X, float)).copy()
        r_ = max(int(np.ceil(w / g)), 2)
        for i, x in enumerate(X):
            c = np.clip(np.floor((x - grid.lo) / g).astype(int), 0, shape - 1)
            lo_, hi_ = np.maximum(c - r_, 0), np.minimum(c + r_ + 1, shape)
            J = np.argwhere(grid.occ[lo_[0]:hi_[0], lo_[1]:hi_[1], lo_[2]:hi_[2]])
            if len(J):
                Y = grid.xyz(J + lo_)
                dy = np.linalg.norm(Y - x, axis=1)
                if dy.min() > g:
                    X[i] = Y[int(np.argmin(dy))]
        return X
    return inside, nearest


UNMATCHED = "Tier 1 run and Check paths differ"


def _space_match(paths: Paths, model) -> dict:
    """{run space name: Check paths Space}: matched by the surfaces bounding them, the run's own (RegionModel.surfaces,
    from the run's build: a filled plate can rename spaces between it and the window's build; FINAL: Check paths' Air
    2 was a 24 L phantom while the run's Air 2 was the mid chamber); by name only where Check paths kept no surfaces."""
    by_caps = {tuple(sorted(s.caps)): s for s in paths.spaces.values() if s.caps}
    out = {}
    for name, rm in model.regions.items():
        if rm.kind == "exterior":
            continue
        s = by_caps.get(tuple(sorted(rm.surfaces))) if by_caps else paths.spaces.get(name)
        if s is not None:
            out[name] = s
    return out


# ---- mirror images ---------------------------------------------------------------------------------------------
MIRROR_TOL = dict(volume=0.01, length=0.01, rms=0.002)       # within these: a mirror image
NEAR_TOL = dict(volume=0.05, length=0.05, rms=0.015)         # within these: "nearly a mirror image" (with the deviation)


def _resample(pl, n=48):
    pl = np.asarray(pl, float)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pl, axis=0), axis=1))]
    if s[-1] <= 0:
        return np.repeat(pl[:1], n, axis=0)
    t = np.linspace(0, s[-1], n)
    return np.column_stack([np.interp(t, s, pl[:, i]) for i in range(3)])


_PARTNER = re.compile(r"^mirror of (.+?)(?:, symmetric about | in the plane |, measured once| \(|,|$)")


def partner_from_text(text: str) -> str | None:
    """The partner's name in a mirror text: "mirror of Air 2, symmetric about x = 0 mm" (Check paths) or "mirror of
    Air 4 in the plane x = 225.0 mm, measured once" (a Tier 1 run). For a project saved before the name was a field."""
    m = _PARTNER.match(text or "")
    return m.group(1).strip() if m else None


def mirror_partner(s) -> str | None:
    """The name of the space s is a mirror image of, or None (B-304: the field; else the text, older projects)."""
    return getattr(s, "mirror_of", "") or partner_from_text(getattr(s, "mirror", ""))


_PLANE = re.compile(r"(?:in the plane|symmetric about) ([xyz]) = (-?[\d.]+) mm")


def _mirror_plane(s1, s2) -> tuple[int, float] | None:
    """(axis, value m) of the plane that mirrors s1 onto s2: midway between the two spaces' centroids, equal but along
    one axis. Else the axis of the run's or Check paths' text: Tier 1 rounds its plane to 5 mm (Skhorn: 670.0 against
    667.5 mm), so the text's value is used only without centroids."""
    c1, c2 = np.asarray(s1.centroid, float), np.asarray(s2.centroid, float)
    k = int(np.argmax(np.abs(c1 - c2)))
    o = [j for j in range(3) if j != k]
    if abs(c1[k] - c2[k]) >= 0.01 and np.max(np.abs(c1[o] - c2[o])) <= 0.02:
        return k, float((c1[k] + c2[k]) / 2)
    for t in (getattr(s1, "mirror", ""), getattr(s2, "mirror", "")):
        m = _PLANE.search(t or "")
        if m:
            return "xyz".index(m.group(1)), float(m.group(2)) * 1e-3
    return None


MIRROR_DRAW_TOL = 0.5                # the mirrored line replaces the image's own when it lies within this share of
                                     # the passage's width of it (rms): a pair of the same passage, not a wrong pair


def mirror_measured(paths: Paths, model=None) -> None:
    """B-329 (VM 3.12, Skhorn): after a run each line of a mirror pair showed its own measured centreline, the two
    unlike each other. Now the image's line is the mirror of its partner's: the line Tier 1 measured (the other's
    source "mirror of ..."), else the first by name. Its closed end follows. A line already the exact image stays."""
    regs = getattr(model, "regions", None) or {}
    done = set()
    for s in list(paths.spaces.values()):
        o = paths.spaces.get(mirror_partner(s) or "")
        if o is None or o is s or s.name in done or o.name in done or not s.polylines or not o.polylines:
            continue
        if s.kind != o.kind or any(f.error for f in s.forks + o.forks):
            continue
        plane = _mirror_plane(s, o)
        if plane is None:
            continue
        img_of = lambda x: str((regs[x.name].info if x.name in regs else {}).get("source", "")).startswith("mirror of")
        src, img = (o, s) if img_of(s) and not img_of(o) else (s, o) if img_of(o) and not img_of(s) else \
            sorted((s, o), key=lambda x: natural_key(x.name))
        done.update((s.name, o.name))
        k, v = plane
        P = np.asarray(src.polylines[min(src.main, len(src.polylines) - 1)], float).copy()
        P[:, k] = 2 * v - P[:, k]
        own = np.asarray(img.polylines[min(img.main, len(img.polylines) - 1)], float)
        if np.linalg.norm(P[0] - own[0]) > np.linalg.norm(P[-1] - own[0]):
            P = P[::-1]
        w = float(np.sqrt(img.volume / img.length)) if img.length > 0 and img.volume > 0 else 0.05
        rms = float(np.sqrt(np.mean(np.sum((_resample(P) - _resample(own)) ** 2, axis=1))))
        if rms > MIRROR_DRAW_TOL * w:
            continue
        img.polylines, img.view_lines, img.main = [P], [], 0
        img.branch = [False]
        if src.closed_end is not None:
            ce = np.asarray(src.closed_end, float).copy()
            ce[k] = 2 * v - ce[k]
            img.closed_end = ce.tolist()


def _mirrors(paths: Paths) -> None:
    lines = [s for s in paths.spaces.values() if s.kind in ("line", "port") and s.polylines]
    for i, s1 in enumerate(lines):
        for s2 in lines[i + 1:]:
            if s1.mirror and s2.mirror:
                continue
            c1, c2 = np.asarray(s1.centroid), np.asarray(s2.centroid)
            for k in range(3):
                o = [j for j in range(3) if j != k]
                if np.max(np.abs(c1[o] - c2[o])) > 0.02 or abs(c1[k] - c2[k]) < 0.01:
                    continue
                cval = (c1[k] + c2[k]) / 2
                p1 = _resample(max(s1.polylines, key=len))
                p1[:, k] = 2 * cval - p1[:, k]
                p2 = _resample(max(s2.polylines, key=len))
                rms = min(float(np.sqrt(np.mean(np.sum((p1 - q) ** 2, axis=1)))) for q in (p2, p2[::-1]))
                dv = abs(s1.volume - s2.volume) / max(s1.volume, s2.volume)
                dl = abs(s1.length - s2.length) / max(s1.length, s2.length, 1e-9)
                where = f"{'xyz'[k]} = {cval * 1e3:.0f} mm"
                if rms <= MIRROR_TOL["rms"] and dv <= MIRROR_TOL["volume"] and dl <= MIRROR_TOL["length"]:
                    s2.mirror = s2.mirror or f"mirror of {s1.name}, symmetric about {where}"
                    s1.mirror = s1.mirror or f"mirror of {s2.name}, symmetric about {where}"
                    s2.mirror_of = s2.mirror_of or s1.name
                    s1.mirror_of = s1.mirror_of or s2.name
                elif rms <= NEAR_TOL["rms"] and dv <= NEAR_TOL["volume"] and dl <= NEAR_TOL["length"]:
                    txt = (f"nearly a mirror of {{}} about {where}. Volume differs by {dv:.1%}, length by {dl:.1%}, "
                           f"centrelines by {rms * 1e3:.1f} mm")
                    s1.mirror = s1.mirror or txt.format(s2.name)
                    s2.mirror = s2.mirror or txt.format(s1.name)
                break


# ---- routes from the driver sides to the openings -----------------------------------------------------------
ROUTE_BUDGET = 200000                                    # route search steps per driver side (bounded, fast)
ROUTES_PER_SIDE = 40
ROUTES_STOPPED = "route search for"                     # the Log line when a side's search hits the budget


def _driver_type(definition, dn) -> str:
    """The driver's library entry as a key: identical drivers share it (tier0 groups them the same way)."""
    import json
    e = definition.get(dn) if definition is not None else None
    return json.dumps((e.params.get("driver") if e is not None else None) or dn, sort_keys=True, default=str)


def _routes(paths: Paths, b, definition, c0: float | None = None) -> None:
    """Every route from a driver side to an opening to the outside, with its length (lines along their centreline,
    chambers counted as 0 m), and the comparisons that matter: parallel routes of one side to one opening (the first
    cancellation near c / (2 dl)) and the two sides of a driver reaching the same opening (a tapped horn; identical
    drivers in one note). A driver tap hangs off the line between its neighbouring ends and junctions (no route
    passes through another diaphragm): with 9 drivers on one line the routes stay a few nodes long (6x6.5: the
    16-node limit lost Drivers 3, 7 and 9 front). The search is bounded (ROUTE_BUDGET steps per side); a side whose
    search stops early is logged (Paths.dropped)."""
    c0 = AIR.c if c0 is None else c0   # the air now (set_air), not at import
    drivers = set(b.drivers)
    adj = {}

    def edge(u, v, w, via):
        adj.setdefault(u, []).append((v, w, via))
        adj.setdefault(v, []).append((u, w, via))

    def node(srf, region):
        if srf in drivers:
            return f"{srf} {_side(b, srf, region)}"
        return srf
    side_names = {f"{dn} {sd}" for dn in drivers for sd in ("front", "rear")}
    outside = set()
    roles = definition.surface_roles()
    for name, srf in b.surfaces.items():
        bd = b.drivers.get(name) or {}
        if bd.get("sealed_rear") and bd.get("front") != "Exterior":
            continue                                     # a rear sealed in the driver reaches nothing
        if "Exterior" in (srf.get("plus"), srf.get("minus")) and roles.get(name) != "cap":
            outside.add(node(name, "Exterior"))         # a driver: the side that faces the outside
    for s in paths.spaces.values():
        caps = list(s.ends)
        if s.kind == "chamber":
            ns = [node(cp, s.name) for cp in caps]
            for i, u in enumerate(ns):
                for v in ns[i + 1:]:
                    edge(u, v, 0.0, s.name)
            for dn, bd in b.drivers.items():             # a driver side opening into the chamber
                if s.name in (bd["front"], bd["rear"]) and dn not in caps:
                    for u in ns:
                        edge(f"{dn} {_side(b, dn, s.name)}", u, 0.0, s.name)
            continue
        if s.b is None:
            continue
        A = node(s.a, s.name) if s.a is not None else f"{s.name} closed end"
        B = node(s.b, s.name)
        L = s.length
        chain, leaves = [(0.0, A)], []
        for key, (_, x) in sorted(s.taps.items(), key=lambda t: t[1][1]):
            if key in side_names:                        # a driver side: a leaf off the line
                leaves.append((x, key))
                continue
            at = key
            if getattr(s, "stubs", {}).get(key):         # an opening off the line: its stub to the opening
                at = f"{s.name}@{key}"
                edge(at, key, s.stubs[key], s.name)
            chain.append((x, at))
        chain.append((max(L, chain[-1][0]), B))
        for (x0, u), (x1, v) in zip(chain, chain[1:]):
            edge(u, v, max(x1 - x0, 0.0), s.name)
        for x, key in leaves:                            # linked straight to the line ends / junctions either side
            before = max((c for c in chain if c[0] <= x), key=lambda c: c[0], default=chain[0])
            after = min((c for c in chain if c[0] >= x), key=lambda c: c[0], default=chain[-1])
            edge(key, before[1], max(x - before[0], 0.0), s.name)
            if after[1] != before[1]:
                edge(key, after[1], max(after[0] - x, 0.0), s.name)
        for cp in caps:                                  # other surfaces of the space (taps without a position)
            if cp not in (s.a, s.b) and node(cp, s.name) not in adj:
                edge(node(cp, s.name), B, 0.0, s.name)
    sides = sorted(u for u in adj if u in side_names)
    chambers = {s.name for s in paths.spaces.values() if s.kind == "chamber"}
    routes, known = [], {}
    side_nodes = set(sides)
    stopped = []
    for side in sides:
        stack = [(side, 0.0, [side], [])]
        found = steps = 0
        while stack and found < ROUTES_PER_SIDE and steps < ROUTE_BUDGET:
            steps += 1
            u, d, seen, via = stack.pop()
            if u in outside:
                to = u if u != side else "outside"       # (a driver side facing the outside directly)
                r = dict(side=side, to=to, length=d if u != side else 0.0, via=list(dict.fromkeys(via)) if u != side else [])
                key = (side, to, tuple(r["via"]))      # one route per way through the spaces (the shorter of two
                if key not in known:                     # ways through the same spaces: the halves of a mirror pair)
                    known[key] = r
                    routes.append(r)
                    found += 1
                elif r["length"] < known[key]["length"]:
                    known[key]["length"] = r["length"]
                continue
            for v, w, sp_ in adj.get(u, []):
                if v in side_nodes and v != side and v not in outside:   # not through another diaphragm
                    continue
                if sp_ in via and via[-1] != sp_:        # no space entered twice (a U line's two ends in one space
                    continue                             # gave a false 5.8 m route through it and back)
                if via and via[-1] == sp_ and sp_ in chambers:   # a chamber: one hop per entry (its caps are a 0 m
                    continue                             # clique; every ordering of them used up the budget)
                if v not in seen:
                    stack.append((v, d + w, seen + [v], via + [sp_]))
        if stack and (found >= ROUTES_PER_SIDE or steps >= ROUTE_BUDGET):
            stopped.append(f"{ROUTES_STOPPED} {side} stopped after {found} routes. More may exist.")
    import hashlib
    for r in routes:                                     # the driver's type: the notes group identical drivers
        r["type"] = hashlib.sha1(_driver_type(definition, r["side"].rsplit(" ", 1)[0]).encode()).hexdigest()[:12]
    paths.routes = sorted(routes, key=lambda r: (_natural(r["side"].rsplit(" ", 1)[0]), r["side"], r["to"], r["length"]))
    paths.dropped = [t for t in (getattr(paths, "dropped", None) or []) if not t.startswith(ROUTES_STOPPED)] + stopped
    if getattr(paths, "network", None):                  # a side's own path the plan loses: its drawn length (B-050)
        own_path_routes(paths, c0)
    else:
        _route_notes(paths, c0)


def _route_notes(paths: Paths, c0: float | None = None) -> None:
    """The route comparisons (paths.route_notes, and the notes in the band) from paths.routes: parallel routes of one
    side to one opening, the front and rear of a driver to the same opening (identical drivers in one note). A route
    carrying the drawn length of a side's own path (own_path_routes) is marked "drawn"."""
    c0 = AIR.c if c0 is None else c0   # the air now (set_air), not at import
    from .definition import names_text
    notes = []
    groups = {}
    for r in paths.routes:
        groups.setdefault((r["side"], r["to"]), []).append(r)
    for (side, to), rs in groups.items():
        ls = sorted({round(r["length"], 3) for r in rs})
        if len(ls) >= 2 and ls[-1] - ls[0] > 0.02:
            dl = ls[-1] - ls[0]
            notes.append((f"{side} to {to}: {len(ls)} parallel routes, {ls[0]:.2f} to {ls[-1]:.2f} m. They differ by "
                          f"{dl:.2f} m and first cancel near {c0 / (2 * dl):.0f} Hz.", c0 / (2 * dl)))
    phase = {}                                           # front / rear to one opening: one note per driver type
    for dn in sorted({r["side"].rsplit(" ", 1)[0] for r in paths.routes}, key=_natural):
        for to in sorted({r["to"] for r in paths.routes}):
            fr = [r for r in paths.routes if r["side"] == f"{dn} front" and r["to"] == to]
            re_ = [r for r in paths.routes if r["side"] == f"{dn} rear" and r["to"] == to]
            if fr and re_:
                f_, r_ = min(fr, key=lambda r: r["length"]), min(re_, key=lambda r: r["length"])
                dl = abs(f_["length"] - r_["length"])
                if dl > 0.02:
                    phase.setdefault((f_.get("type", dn), to), []).append((dn, f_, r_, dl))

    def m(r):
        return ("drawn " if "plan" in r else "") + f"{r['length']:.2f} m"
    for (_, to), rows in phase.items():
        if len(rows) == 1:
            dn, f_, r_, dl = rows[0]
            notes.append((f"{dn}: front {m(f_)} and rear {m(r_)} to {to}. The two sides differ by "
                          f"{dl:.2f} m and add in phase near {c0 / (2 * dl):.0f} Hz.", c0 / (2 * dl)))
            continue
        dls = np.array([x[3] for x in rows])
        fs = c0 / (2 * dls)
        who = [x[0] for x in rows]                       # 3 or more counted (the user, 13.11): the names in Routes
        who = f"{len(who)} drivers" if drivers_counted(who) else names_text(who)
        notes.append((f"{who}: front and rear to {to} differ by {dls.min():.2f}-"
                      f"{dls.max():.2f} m, mean {dls.mean():.2f} m. The two sides add in phase near "
                      f"{fs.min():.0f}-{fs.max():.0f} Hz.", float(c0 / (2 * dls.mean()))))
    paths.route_notes = notes
    _band_notes(paths)


def _natural(name: str):
    head, _, num = name.rpartition(" ")
    return (head, int(num)) if num.isdigit() else (name, 0)


def route_groups(paths: Paths, definition) -> list:
    """The routes for the Paths panel, identical drivers grouped: dict(label ("Front x9", or the route's side for a
    single driver), drivers [names], to, lengths [m], via, rows [the routes])."""
    dns = {r["side"].rsplit(" ", 1)[0] for r in paths.routes}
    one_type = len({_driver_type(definition, dn) for dn in dns}) <= 1
    groups = {}
    for r in paths.routes:
        dn, sd = r["side"].rsplit(" ", 1)
        key = (_driver_type(definition, dn), sd, r["to"], tuple(r["via"]))
        groups.setdefault(key, []).append(dict(r, driver=dn, part=sd))
    out = []
    for (_, sd, to, via), rows in groups.items():
        drv = list(dict.fromkeys(x["driver"] for x in rows))
        if len(drv) == 1:                                # one driver: its own routes (parallel ones each a row)
            for x in rows:
                out.append(dict(label=x["side"], drivers=drv, to=to, lengths=[x["length"]], via=list(via), rows=[x]))
            continue
        e = definition.get(drv[0]) if definition is not None else None
        model = ((e.params.get("driver") or {}).get("name") if e is not None else None) or ""
        label = sd.capitalize() if one_type or not model else f"{model} {sd}"
        out.append(dict(label=f"{label} x{len(drv)}", drivers=drv, to=to, lengths=[x["length"] for x in rows],
                        via=list(via), rows=rows))
    return sorted(out, key=lambda g: (_natural(g["drivers"][0]), g["label"], g["to"]))


def route_text(gr, exact: bool = True) -> str:
    """'Front x9 → Mouth: 0.82-1.01 m, mean 0.92 m, via Air 1' / 'Driver 1 rear → Mouth: 0.85 m via Air 1'. exact:
    no longer marked here (the Paths panel's Routes heading says when the lengths are from the quick solve)."""
    ls = gr["lengths"]
    span = (f"{ls[0]:.2f} m" if f"{min(ls):.2f}" == f"{max(ls):.2f}" else
            f"{min(ls):.2f}-{max(ls):.2f} m, mean {float(np.mean(ls)):.2f} m,")
    out = f"{gr['label']} → {gr['to']}: {span} via {', '.join(gr['via']) or '-'}"
    pl = [x["plan"] for x in gr.get("rows") or [] if "plan" in x]
    if pl:                                               # B-050: the side's own path, as drawn (own_path_routes)
        p = f"{min(pl):.2f}" + ("" if f"{min(pl):.2f}" == f"{max(pl):.2f}" else f"-{max(pl):.2f}")
        out += f" as drawn. The Tier 1 plan is {p} m, one closed line without this path."
    return out


def _band_notes(paths: Paths) -> None:
    band, rn = getattr(paths, "band", None), getattr(paths, "route_notes", None)
    if rn is None:                                       # (made before the notes kept their frequency)
        return
    paths.notes = [t for t, f in rn if band is None or f is None or band[0] <= f <= band[1]]


def set_note_band(paths: Paths, f_lo: float, f_hi: float) -> None:
    """The route notes for the frequencies that matter: a comparison whose frequency lies outside the run (f_lo to
    f_hi) or above the Tier 1 accuracy limit (pass the lower of the two as f_hi) is left out (VM round 8, N8: the
    bandpass's front / rear note at 1143 Hz, both sides leaving through the same port, above a 500 Hz run)."""
    paths.band = (float(f_lo), float(f_hi))
    _band_notes(paths)


def run_band(build, definition, model) -> tuple:
    """(f lo, f hi) of a Tier 1 run: its frequencies, up to its accuracy limit (polar.accuracy_limit)."""
    from .polar import accuracy_limit
    f = np.asarray(model.f, float)
    try:
        lim = accuracy_limit(build, definition, model).get("f")
    except Exception:                                    # noqa: BLE001 - the run's range alone
        lim = None
    return float(f[0]), float(min(f[-1], lim) if lim else f[-1])
