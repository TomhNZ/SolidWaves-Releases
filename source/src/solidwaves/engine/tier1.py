"""Tier 1 from a definition: the enclosure's 1D acoustic network, assembled automatically.

Every enclosed air region becomes either
    a chamber  - a lumped compliance V / (rho c^2) at one node (all its boundaries share its pressure), or
    a line     - a duct, line or horn between two boundaries, modelled by its area profile S(x) from a Laplace
                 (potential-flow) extraction (extraction.py): lossy segments, volume-correction shunts.
Default: a region bounded by exactly two surfaces, neither of them a driver, is a line; so is a region closed at
one end by a termination (its end wall) with one open end, whatever drivers open into it on the way (a
transmission line, an offset-driver or tapped line): it runs from the termination (rigid end) to the open end,
and each driver is connected at its position along the line (from the potential at its surface); a driver whose
diaphragm lies inside the line (front and rear both in it: a tapped horn) is connected twice, each side at its
own position, and its surface is a wall for the extraction. A region with one open end and no termination is a
closed line (`extraction.closed_extraction`): it runs from its deepest dead end - an end wall, a wedge tip, the
air behind a driver - to the open end, and its drivers are tapped where they sit. That covers a horn fed by a
driver with one side in it (driver + mouth) and a tapped horn with both sides in it (driver + mouth); a space with
one opening whose drivers form its end wall (end_wall) runs from the drivers instead (rule A). Every other
region is a chamber, except: a driver + mouth space whose other openings are small side openings (a horn with ports
joining, horn_with_sides; also each part of such a horn split by interfaces, fed through one from a driver-fed line
and/or leading through one to the mouth, split_horn), and a driver space whose length matters (length_rule: sealed
with the driver at one end, or one opening with the driver on the far wall; longer than its size and kL >= 0.4 at
the top of its band: 500 Hz, or its driver's low-pass in the signal chain, band_top). A sealed space with one
driver side planned as a line is a closed line from its deepest dead end to the diaphragm. The user can override
this per region (Definition.region_models): a region set to "line" with one open surface is a closed line. A line
that cannot be built falls back to a chamber with a warning and info["fallback"] (the tree flags it).

Joints:
    a boundary between two regions   joins their nodes (pressure and volume velocity are continuous);
    a boundary to the outside        is a radiator (piston radiation, mutual impedances, floor images);
    a driver                         drives its front and rear nodes; its front radiates with area Sd when it
                                     faces the outside; Mm = Mms minus one side's air load (proposal, Tier 1);
                                     a rear sealed in the driver (sealed_rear) has no node: zero volume velocity
                                     into the model, its rear chamber is in the T/S parameters;
    a line entering a chamber        gets an entry inertance: the chamber's share of the kinetic energy of the
                                     potential flow from a uniform source in the chamber out through the line
                                     (3D Poisson on chamber + line), as in the proof of concept.
    a lumped chamber's terminals     share its static mass matrix (B-083, CHAMBER_MATRIX, on by default since
    (driver faces, line ends,        21.11): a potential-flow solve of the chamber gives the mutual masses between
    openings)                        them, joined in by a mass N-port (chamber_couplings), and a face's self mass
                                     where the estimate along the driver axis is more than 1 % off.
    a line end tapped on another     gets the junction's branch mass (B-088): the static inertance from its cut into
    line (a T)                       the main line's ends, less the main line's own two parts in parallel (an extra
                                     Laplace solve per junction), where the main line is 1D both sides of it; else
                                     Dubos et al. 1999's inner correction (junction_corrections).

Each line is extracted on a 2D section when the line itself is an extrusion along z (every face a wall of its full
height, planar or curved, or a plane at its top or bottom; both ends walls), else in 3D with cells sized from its
narrowest end; a failed 2.5D attempt falls back to 3D. The geometry-dependent work (meshes, extractions, line transfer matrices on the frequency grid) is done once
in `assemble`; `Tier1Model.solve` then re-solves the small network in milliseconds per frequency, so driver,
voltage, floor and ear edits are live.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field

import numpy as np

from .definition import Definition, construct, region_key, terminal_caps
from .driver import driver_from_entry, held_per_face
from .duct import profile_T_f, shunt_volumes
from .extraction import CONSERVE, PIECE_FLUX, VOLUME_VERSION, closed_extraction, laplace_extraction, path_section, path_x, phase, solve_spd, to_profile
from .geometry import StepModel
from .medium import AIR, STANDARD, Air
from .meshing import cap_faces, mesh_regions, mesh_section
from .network import Network
from .radiation import Mirror, Radiator


@dataclass
class Tier1Settings:
    fmin: float = 10.0
    fmax: float = 500.0
    n: int = 700
    h_section: float = 0.0025          # 2.5D section mesh of lines [m]
    h_volume: float = 0.010            # 3D meshes of lines without 2.5D [m] (upper limit)
    cells_across: float = 8.0          # ... and at least this many cells across the narrowest end of a 3D line
    h_min: float = 0.002               # smallest 3D cell [m]
    order: int = 2                     # line extraction elements
    h_entry: float = 0.014             # entry correction: P2 at 14 mm gives 49.5 mm on ICX, the proof-of-concept value;
    entry_order: int = 2               # P1 converges to it from below (47.4 / 48.3 / 48.9 mm at 14 / 10 / 7 mm)
    nseg: int = 300
    symmetry: bool = True              # mirror-image lines share one extraction
    workers: int = 0                   # parallel extraction processes (0 = one per core, limited by free memory)
    braces: str = "defined"            # "ignore": every brace, defined or detected, is ignored for this run
    fem_whole: list = field(default_factory=list)   # [sorted surfaces] of Tier 2 spaces whose cached FEM covers the
    #                                    whole range: no Tier 1 line, only their network (fem_covered, B-189)
    whole_t2: list | None = None       # [] a whole-interior Tier 2 run (Analysis > Tier 2): every inside space Tier 2 for
    #                                    this run only (tier2.whole_interior_kinds); None: the definition's own models
    #                                    (hashed only when set)
    inside_air_mass: str = "box"       # air mass on a driver face into an inside space (B-056): "box" the Sd piston in
    #                                    its cut-out's bore, into that space (air_load); "baffle" the infinite-baffle
    #                                    m_a = 8 rho a^3 / 3 (before B-056); "none" no mass (Hornresp's model: Mmd and
    #                                    plane-wave / compliance loads only), for like-for-like comparisons

    def freqs(self) -> np.ndarray:
        return np.geomspace(self.fmin, self.fmax, self.n)

    @classmethod
    def from_dict(cls, d: dict | None) -> "Tier1Settings":
        """Settings from a stored dict (a project, a saved analysis, a test reference): unknown keys are ignored, so
        an old "quality" key loads and changes nothing."""
        return cls(**{k: v for k, v in (d or {}).items() if k in cls.__dataclass_fields__})

    def resolved(self) -> "Tier1Settings":
        """The program mesh (one Tier 1 mesh since 30.11): the least sizes of every job, twice the settings' h_section
        and h_volume, half their cells across, h_entry x 1.6. Each job is made coarser where it would take longer
        than STANDARD_SECONDS (line_h, section_h, entry_h). The stored fields keep their old values, so a project
        saved before meshes the same. Call it once per run."""
        from dataclasses import replace
        return replace(self, h_section=self.h_section * 2, h_volume=self.h_volume * 2, cells_across=self.cells_across / 2,
                       h_entry=self.h_entry * 1.6)


@dataclass
class RegionModel:
    name: str
    kind: str                          # "chamber" | "line" | "exterior"
    volume: float
    surfaces: list
    info: dict = field(default_factory=dict)


@dataclass
class Tier1Result:
    f: np.ndarray
    Z: dict                            # driver -> input impedance [ohm]
    u: dict                            # driver -> cone velocity [m/s] (amplitude of E)
    x: dict                            # driver -> cone excursion [m] (amplitude of E)
    p: dict                            # ear -> total pressure [Pa]
    parts: dict                        # ear -> {radiator: pressure}
    U: dict                            # radiator -> volume velocity [m^3/s]
    E: dict                            # driver -> drive voltage [V]
    lines: dict = field(default_factory=dict)   # line -> {U_a, U_b, U_min: volume velocity a -> b [m^3/s],
                                                #          S_a, S_b, S_min [m^2], x_min [m], a, b (surfaces)}
    drivers: dict = field(default_factory=dict)  # with a DSP chain: ear -> {driver: (through its chain, without)}
    H: dict = field(default_factory=dict)        # with a DSP chain: output name -> transfer function
    outputs: dict = field(default_factory=dict)  # output name -> [drivers]
    Z_out: dict = field(default_factory=dict)    # with a chain: output name -> amplifier load [ohm]
    I_out: dict = field(default_factory=dict)    # with a chain: output name -> channel current [A]
    wiring: dict = field(default_factory=dict)   # output name -> "parallel" / "series" / "3 x 3"
    V_string: dict = field(default_factory=dict)  # driver in a series string -> its terminal voltage at the input
                                                  # level, the chain bypassed [V] (the thermal limit)
    nodes: dict = field(default_factory=dict)     # node -> pressure [Pa]: the Tier 2 terminals and lumped centres
                                                  # (the FEM field between them, engine.tier2_field)

    def velocity(self, line: str, where: str = "min") -> np.ndarray:
        """Peak particle velocity [m/s] in a line (a port): at its narrowest section ("min") or an end ("a",
        "b"); the drive voltages are RMS, so the peak is sqrt(2) |U| / S. A line with drivers on it gives its
        open end for "min"."""
        d = self.lines[line]
        if where == "min" and "U_min" not in d:
            where = "b"
        return np.sqrt(2) * np.abs(d[f"U_{where}"]) / d[f"S_{where}"]


def closed_sides(build, definition: Definition, name: str):
    """The two inside air spaces of surface `name` and those of them that are closed apart from it: (two, closed).
    A side is closed when no route through the air reaches an opening to the outside without crossing `name`.
    Openings: a mouth, a port end or an interface with the Exterior beyond it, a passive radiator with the Exterior
    on its other side. Walls: drivers, terminations, caps, a passive radiator between two inside spaces. None when
    the surface does not lie between two inside spaces (a face in two pieces with its centre in a wall: its sides
    read solid)."""
    regs = {r["name"]: r for r in build.regions if not r["exterior"]}
    two = [n for n, r in regs.items() if name in r["caps"]]
    if len(two) != 2:
        return None
    ext = {r["name"] for r in build.regions if r["exterior"]}
    roles = definition.surface_roles()
    prs = {e.name for e in definition.of_kind("passive_radiator")}
    drivers = {e.name for e in definition.of_kind("driver")}

    def opens(start):
        seen, todo = {start}, [start]
        while todo:
            for c in regs[todo.pop()]["caps"]:
                if c == name or c in drivers or roles.get(c) in ("termination", "cap"):
                    continue
                s = build.surfaces.get(c) or {}
                sides = (s.get("plus"), s.get("minus"))
                if any(m in ext for m in sides):
                    return True
                if c in prs:
                    continue
                for m in sides:
                    if m in regs and m not in seen:
                        seen.add(m)
                        todo.append(m)
        return False
    return two, [n for n in two if not opens(n)]


def branch_choice(build, definition: Definition, name: str, side: str | None = None):
    """Which side of interface `name` joins as a branch (Joins as a branch, boundary param pocket): (branch, trunk,
    how). how "closed": exactly one side is closed apart from this interface; it is the branch whatever `side`
    says. "both closed": `side` (the stored branch_side) decides by volume, the smaller side unless it is "larger".
    "both open": both sides reach an opening; branch and trunk None, the tick has no effect. None when the surface
    does not lie between two inside spaces."""
    cs = closed_sides(build, definition, name)
    if cs is None:
        return None
    two, closed = cs
    if len(closed) == 1:
        return closed[0], next(n for n in two if n != closed[0]), "closed"
    if not closed:
        return None, None, "both open"
    vol = {r["name"]: r["volume"] for r in build.regions if not r["exterior"]}
    p_, m_ = sorted(two, key=lambda n: vol[n])
    if side == "larger":
        p_, m_ = m_, p_
    return p_, m_, "both closed"


from .definition import SLIVER_VOLUME, sub_surfaces  # noqa: E402 - the kind rules' own (B-119, B-122)


def pocket_sides(build, definition: Definition, raw: bool = False) -> dict:
    """Interfaces that close off a pocket or a branch (boundary param pocket, from Check paths or Joins as a branch):
    surface -> (branch region, trunk region), the branch by topology (branch_choice: the side closed apart from the
    interface). The branch is a closed line with the interface as its open end; on the trunk the interface joins on
    the way (tapped on the line, as a junction's third opening). An interface with both sides open is left out. A
    sub-surface of an interface cut into pieces (B-119) is judged on its own, with its parent's tick."""
    out = {}
    for e0 in definition.of_kind("boundary"):
        for name in [e0.name] + sub_surfaces(build, e0.name):
            e = e0 if name == e0.name else _Surface(name, e0.params)
            if not e.params.get("pocket"):
                ch = auto_t(build, definition, e) if AUTO_T else None
                if ch is not None:
                    out[e.name] = ch
                continue
            ch = branch_choice(build, definition, e.name, e.params.get("branch_side"))
            if ch is not None and ch[0] is not None:
                out[e.name] = ch[:2]
    if raw or all(ticked(definition, k) for k in out):  # (only an automatic T can join a chamber's whole)
        return out
    if build.__dict__.get("_wholes_busy"):              # (asked while the wholes are being judged: as they are)
        return out
    joined = whole_kinds(build, definition).get("__joined_auto_t__", ())   # B-122: an automatic T inside a chamber's
    return {k: v for k, v in out.items() if k not in joined}             # whole is a plain cut (the end slab joins)


@dataclass
class _Surface:
    """A sub-surface as the pocket rules read an element: its own name, its parent's parameters."""
    name: str
    params: dict


def _auto_t_mode(v: str | None) -> str | None:
    """SOLIDWAVES_AUTO_T: "driver" (default), "all"; "0", "off", "no", "false" or empty: off (None)."""
    v = (v if v is not None else "driver").strip().lower()
    return None if v in ("", "0", "off", "no", "false") else v


AUTO_T = _auto_t_mode(__import__("os").environ.get("SOLIDWAVES_AUTO_T"))   # auto T-junction (VM 08.11, E1b)


def auto_t(build, definition: Definition, e):
    """An interface left unticked that still joins as a T (round 8, D): one side is a dead end (closed apart from
    this interface: branch_choice "closed") and the other side's air reaches beyond it - besides this interface it
    has another opening and a driver side in it ("all": or two other openings), so the interface sits on that side's
    path, not at its end. (dead end, trunk) or None. Compound_Horn with Interface 1 unticked: the rear chamber tees
    into the exit as when ticked; the front path keeps its air behind the cone (a closed line to the mouth) instead
    of a driver-fed line that started at the cone."""
    if e.params.get("role", "interface") != "interface":
        return None
    ch = branch_choice(build, definition, e.name)
    if ch is None or ch[2] != "closed":
        return None
    dead, trunk = ch[0], ch[1]
    reg = next((r for r in build.regions if r["name"] == trunk), None)
    if reg is None:
        return None
    roles = definition.surface_roles()
    drivers = {d.name for d in definition.driver_like()}
    opens = [c for c in terminal_caps(build, reg) if c != e.name and c not in drivers
             and roles.get(c) not in ("cap", "termination")]
    fed = any(c in drivers for c in reg["caps"]) or any(
        trunk in (bd.get("front"), bd.get("rear")) for bd in (getattr(build, "drivers", None) or {}).values())
    if fed and opens and all(roles.get(c) == "port end" for c in opens):
        return None                                      # a vented box's chamber: no path beyond, two chambers
    if opens and (fed or (AUTO_T == "all" and len(opens) >= 2)):
        return dead, trunk
    return None


def region_kinds(build, definition: Definition) -> dict[str, str]:
    """chamber / line / exterior for every region of a build (the default rule, then user overrides)."""
    return _kinds_fed(build, definition)[0]


def wholes(build, definition: Definition, ps: dict | None = None) -> list[tuple[list[str], list[str]]]:
    """[(spaces, interfaces)]: the inside spaces joined by plain interfaces into one whole (B-122, the user 19.11: "a
    chamber being split by an interface would always remain a chamber & a line being split would always remain a
    line"), with the interfaces between them. Plain: role interface, an inside space on each side, not joining as a
    branch (pocket_sides: the tick, Check paths' pockets, the automatic T). A throat, a port end, a mouth, a cap and
    a driver do not join: each side is judged on its own. A space no interface joins is a whole of its own; so is a
    sliver. In the order of the build's spaces."""
    roles = definition.surface_roles()
    ps = pocket_sides(build, definition) if ps is None else ps
    inside = [r for r in build.regions if not r["exterior"]]
    regs = {r["name"]: r for r in inside if r.get("volume", 1.0) >= SLIVER_VOLUME}
    parent = {r["name"]: r["name"] for r in inside}

    def find(x):
        while parent[x] != x:
            x = parent[x]
        return x
    inner = {}
    for s, c in (build.surfaces or {}).items():
        a, b_ = c.get("plus"), c.get("minus")
        if roles.get(s) != "interface" or s in ps or a == b_ or a not in regs or b_ not in regs \
                or s not in regs[a]["caps"] or s not in regs[b_]["caps"]:
            continue
        inner[s] = (a, b_)
        parent[find(a)] = find(b_)
    out = {}
    for r in inside:
        out.setdefault(find(r["name"]), []).append(r["name"])
    return [(ms, [s for s, (a, _) in inner.items() if a in ms]) for ms in out.values()]


def walls_of(build, region: dict) -> float:
    """A space's wall area without its openings (m^2): its boundary (definition.build, wall_area) less its caps' faces.
    0 for the exterior or where the build has no area."""
    if region.get("exterior") or not region.get("wall_area"):
        return 0.0
    caps = 0.0
    for c in region.get("caps", ()):
        sc = (getattr(build, "surfaces", None) or {}).get(c) or {}
        rear = sc.get("rear_area") is not None and sc.get("minus") == region["name"]   # a driver picked by its faces
        caps += float((sc.get("rear_area") if rear else sc.get("area")) or 0.0)
    return max(float(region["wall_area"]) - caps, 0.0)


def chamber_wall_area(r) -> float:
    """The walls of a chamber (RegionModel) for its thermal layer (losses.WALL_THERMAL), 0 when off or unknown."""
    from . import losses
    return float(r.info.get("walls") or 0.0) if losses.WALL_THERMAL else 0.0


def _region(build, name: str) -> dict | None:
    return next((r for r in build.regions if r["name"] == name), None)


def _members(region: dict) -> tuple:
    """The spaces a region dict stands for: a whole's parts (whole_region), else the space itself."""
    return tuple(region.get("members") or (region["name"],))


def whole_region(build, members: list[str], inner: list[str]) -> dict:
    """A whole of several spaces (wholes) as one region dict for the kind rules: its outer surfaces (every part's,
    less the interfaces between them), the total volume, the outer bounding box, the wall area less the interfaces
    inside it (counted once on each side), and with the display build the parts' closed meshes merged with the
    interfaces between them left out, so the voxel rules (depth, length_rule) measure through the whole air.
    "members": the parts; "name": "Air 1 + Air 2"."""
    regs = [_region(build, n) for n in members]
    bds = getattr(build, "drivers", None) or {}
    inside = {dn for dn, bd in bds.items() if bd.get("front") in members and bd.get("rear") in members}
    caps = list(dict.fromkeys(c for r in regs for c in r["caps"] if c not in inner and c not in inside))   # (a
    #                                                  diaphragm with both sides in the whole bounds it nowhere, as
    #                                                  one with both sides in one space)
    bb = np.array([np.asarray(r["bbox"], float) for r in regs if r.get("bbox") is not None]).reshape(-1, 6)
    area = sum(float((build.surfaces.get(s) or {}).get("area") or 0.0) for s in inner)
    out = dict(name=GROUP.join(members), members=tuple(members), caps=caps, exterior=False,
               volume=float(sum(r["volume"] for r in regs)),
               wall_area=max(float(sum(r.get("wall_area", 0.0) for r in regs)) - 2 * area, 0.0) if
               all(r.get("wall_area") for r in regs) else 0.0)
    if len(bb):
        out["bbox"] = np.concatenate([bb[:, :3].min(0), bb[:, 3:].max(0)])
    meshes = [r.get("mesh_closed") or r.get("mesh") for r in regs]
    if all(m is not None and len(m["triangles"]) for m in meshes):
        P = np.vstack([np.asarray(m["points"], float) for m in meshes])
        n0 = np.cumsum([0] + [len(m["points"]) for m in meshes])[:-1]
        T = np.vstack([np.asarray(m["triangles"]) + k for m, k in zip(meshes, n0)])
        V = np.round(P[T] * 1e7).astype(np.int64)        # (n, 3 corners, xyz), 0.1 µm
        order = np.lexsort((V[:, :, 2], V[:, :, 1], V[:, :, 0]), axis=1)
        key = np.take_along_axis(V, order[:, :, None], axis=1).reshape(len(T), 9)
        _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
        T = T[cnt[inv.ravel()] == 1]                     # a face of two parts: an interface inside the whole
        out["mesh_closed"] = dict(points=P, triangles=T)
    return out


def _part_text(build, members, inner) -> str:
    """kind_reason's lead for a part of a whole: "part of Air 1 + Air 2, split by Interface 1"; three or more parts
    numbered alike "Air 1-4"; the interfaces by their elements (a sub-surface "Interface 1b" as Interface 1)."""
    from .definition import surface_parent
    ms = sorted(members, key=_num_key)
    names = GROUP.join(ms) if len(ms) < 3 else short_names(ms)
    ifs = sorted({surface_parent(build, s) for s in inner}, key=_num_key)
    return f"part of {names}, split by {short_names(ifs)}"


def _rule_kind(build, definition: Definition, r: dict, drivers, roles, ps) -> tuple[str, list]:
    """The default rule on one space or one whole (whole_region): (kind, the surfaces of pockets or branches joining
    it). The pockets' and branches' rules, then _default_kind on its openings."""
    mem = _members(r)
    r = dict(r, caps=[c for c in terminal_caps(build, r) if roles.get(c) != "cap"])   # a cap is a wall of the
    #                                                  space; so is a driver's rear sealed in the driver
    caps = r["caps"]
    if any(ps.get(c, ("",))[0] in mem for c in caps):    # a pocket or branch cut off: a closed line
        return "line", []
    if _pockets_join(build, r, drivers):                 # a driver's space that pockets join along (the large model's short channel,
        return "line", []                                # E1): a line, the pockets tapped on it
    joins = [c for c in caps if ps.get(c, ("", ""))[1] in mem]
    tops = band_tops(definition)
    kind = _default_kind(build, dict(r, caps=[c for c in caps if c not in joins]), drivers, roles, tops)
    auto = [c for c in joins if not ticked(definition, c)]
    if kind == "chamber" and auto:                       # an auto T-junction changes the plan, not the main side's
        kind = _default_kind(build, dict(r, caps=[c for c in caps if c not in joins or c in auto]), drivers,
                             roles, tops)                # kind (COMPOUND5: the front horn with two drivers stays a line)
    return kind, joins


def whole_kinds(build, definition: Definition) -> dict:
    """{space: (kind, members, interfaces)} by the whole each inside space belongs to (wholes): the default rule
    applied once to the whole as one space. Cached on the build per definition."""
    cache = build.__dict__.setdefault("_wholes", {})
    key = (bj() if (bj := getattr(definition, "build_json", None)) else id(definition), AUTO_T,
           tuple(sorted(band_tops(definition).items())))   # the signal chain is not in build_json (B-013)
    if key in cache:
        return cache[key]
    build.__dict__["_wholes_busy"] = True
    try:
        out = _whole_kinds(build, definition)
    finally:
        build.__dict__["_wholes_busy"] = False
    cache[key] = out
    return out


def _whole_kinds(build, definition: Definition) -> dict:
    drivers = {d.name for d in definition.driver_like()}
    roles = definition.surface_roles()
    ps = pocket_sides(build, definition, raw=True)
    auto = {k for k in ps if not ticked(definition, k)}
    joined = set()
    if auto:                                             # B-122: an automatic T (a dead end behind an unticked
        tick = {k: v for k, v in ps.items() if k not in auto}   # interface) joins as a branch only on a line. The
        for ms, inner in wholes(build, definition, tick):   # whole with the dead end joined is judged first: a
            hit = [k for k in inner if k in auto]        # chamber keeps its end slab (a chamber cut by an interface
            if not hit:                                  # stays a chamber, the user 19.11), a line its T
                continue
            r = whole_region(build, ms, inner) if len(ms) > 1 else _region(build, ms[0])
            if _rule_kind(build, definition, r, drivers, roles, tick)[0] == "chamber":
                joined |= set(hit)
        ps = {k: v for k, v in ps.items() if k not in joined}
    out = {"__joined_auto_t__": tuple(sorted(joined))}
    for ms, inner in wholes(build, definition, ps):
        r = whole_region(build, ms, inner) if len(ms) > 1 else _region(build, ms[0])
        kind = _rule_kind(build, definition, r, drivers, roles, ps)[0]
        out.update({n: (kind, tuple(ms), tuple(inner)) for n in ms})
    return out


def throat_cuts(build, definition: Definition, names) -> list[str]:
    """B-122 for the tools that propose cuts (Check paths' Add ticked interfaces, the split assistant): of the plain
    interfaces `names`, those where a chamber meets a line, judged on each side alone (the rule as before the whole:
    one side a chamber with a driver in it, the other a line). A tool sets their role to throat, as the user would:
    as interfaces the chamber would become part of the line (the large model: the chamber in front of the driver and the front
    zone). An interface the user draws is left to the user (assistant.interface_checks says it)."""
    drivers = {d.name for d in definition.driver_like()}
    roles = definition.surface_roles()
    ps = pocket_sides(build, definition)
    regs = {r["name"]: r for r in build.regions if not r["exterior"]}
    out = []
    for n in names:
        c = (build.surfaces or {}).get(n) or {}
        a, b_ = c.get("plus"), c.get("minus")
        if roles.get(n) != "interface" or n in ps or a not in regs or b_ not in regs or a == b_:
            continue
        kinds = {}
        for x in (a, b_):
            kinds[x] = _rule_kind(build, definition, regs[x], drivers, roles, ps)[0]
        cham = [x for x in (a, b_) if kinds[x] == "chamber" and any(d in regs[x]["caps"] for d in drivers)]
        if cham and kinds[b_ if cham[0] == a else a] == "line":
            out.append(n)
    return out


def _kinds_fed(build, definition: Definition) -> tuple[dict, dict]:
    """region_kinds and {space: (feed, mouth end, mouth)} of the parts of a split horn made lines by split_horn
    (kind_reason's text and the line plan; the feed None: the space's drivers). B-122: every part of a whole (spaces
    joined by plain interfaces, wholes) takes the whole's kind; a model set by hand on a part wins for that part."""
    drivers = {d.name for d in definition.driver_like()}
    roles = definition.surface_roles()
    ps = pocket_sides(build, definition)
    wk = whole_kinds(build, definition)
    out, horns = {}, {}
    for r in build.regions:
        if r["exterior"]:
            out[r["name"]] = "exterior"
            continue
        over = definition.model_of(r)                    # the user's choice, by the space's key (B-121: a sealed
        #                                                  space by its own, not every space without surfaces)
        kind, ms, _ = wk[r["name"]]
        out[r["name"]] = (over or kind)
        if over is not None or kind != ("chamber" if len(ms) == 1 else "line"):
            continue                                     # a part of a horn split by interfaces: a chamber on its
        own, joins = _rule_kind(build, definition, r, drivers, roles, ps)   # own (the whole a line): the ends of
        if own == "chamber":                             # its line plan (split_horn)
            horns[r["name"]] = [c for c in terminal_caps(build, r) if roles.get(c) != "cap" and c not in joins]
    cand = dict(horns)                                   # a horn split by interfaces: each part a line when
    ends = {}                                            # it is fed from a driver-fed line and leads on to a
    while cand:                                          # mouth; every part assumed a line, those that fail
        trial = dict(out, **{n: "line" for n in cand})   # dropped until none does (a horn cut into several parts
        ends = {n: split_horn(build, n, caps, trial, drivers, roles) for n, caps in cand.items()}   # with side
        drop = {n for n, e in ends.items() if e is None}  # openings in more than one: each needs the next)
        if not drop:
            break
        cand = {n: c for n, c in cand.items() if n not in drop}
        ends = {}
    for n, e in ends.items():
        out[n] = "line"
    return out, ends


def split_ends(build, definition: Definition, region: dict) -> tuple | None:
    """split_horn's (feed, mouth end, mouth) of a space made a line as a part of a split horn, or None (quick
    without an interface, or with both a driver and a mouth in it)."""
    roles = definition.surface_roles()
    drivers = {d.name for d in definition.driver_like()}
    caps = region["caps"]
    if not any(roles.get(c) == "interface" for c in caps) or (any(c in drivers for c in caps)
                                                               and any(roles.get(c) == "mouth" for c in caps)):
        return None
    return _kinds_fed(build, definition)[1].get(region["name"])


def split_on(b, kb, definition: Definition) -> dict:
    """split_ends for the spaces of `b`, decided on `kb` (as kinds_on), matched by their boundary surfaces."""
    sp = _kinds_fed(kb, definition)[1]
    if kb is b or not sp:
        return dict(sp)
    by_caps = {tuple(sorted(r["caps"])): sp[r["name"]] for r in kb.regions if r["name"] in sp}
    return {r["name"]: by_caps[tuple(sorted(r["caps"]))] for r in b.regions
            if not r["exterior"] and tuple(sorted(r["caps"])) in by_caps}


def _across(build, c: str, n: str, regs: dict):
    """The inside space on the other side of surface c from space n (None: the exterior or none)."""
    s = build.surfaces.get(c) or {}
    return next((m for m in (s.get("plus"), s.get("minus")) if m != n and m in regs), None)


def _reach(build, name: str, c: str, kinds: dict, roles: dict, goal) -> str | None:
    """Through interface c of space `name`: the first space found where goal(space) is true, walking through lines
    and interfaces only, never back through `name` (None: none). goal returns the name to report or None."""
    regs = {r["name"]: r for r in build.regions if not r["exterior"]}
    start = _across(build, c, name, regs)
    if start is None or kinds.get(start) != "line":
        return None
    seen, todo = {name, start}, [start]
    while todo:
        n = todo.pop(0)
        hit = goal(regs[n])
        if hit is not None:
            return hit
        for x in regs[n]["caps"]:
            m = _across(build, x, n, regs) if roles.get(x) == "interface" else None
            if m is not None and m not in seen and kinds.get(m) == "line":
                seen.add(m)
                todo.append(m)
    return None


def mouth_side(build, name: str, caps: list, kinds: dict, roles: dict) -> tuple | None:
    """(interface, mouth) of a space with no mouth of its own: its one interface whose other side is a line that
    reaches a mouth, directly or through further lines and interfaces (not back through this space). None when
    there is none or more than one. B-038 review: a cut between the side openings and the mouth."""
    hits = []
    for c in caps:
        if roles.get(c) != "interface":
            continue
        m = _reach(build, name, c, kinds, roles, lambda r: next((x for x in r["caps"] if roles.get(x) == "mouth"),
                                                                None))
        if m is not None:
            hits.append((c, m))
    return hits[0] if len(hits) == 1 else None


def split_horn(build, name: str, caps: list, kinds: dict, drivers, roles: dict) -> tuple | None:
    """(feed, mouth end, mouth) of a part of a horn split by interfaces, or None. The feed: the space's driver
    sides (feed None), or with none its one interface whose other side is a line with a driver side in it, or a
    line reached from one through further lines and interfaces. The mouth end: its mouth, or with none its one
    interface that leads through lines and interfaces to one (mouth_side). The horn shape test of horn_with_sides
    then applies with these ends: every other opening below FLOW_SHARE of the mouth end's area (an interface's area
    is the horn's section at the cut). B-038: an interface across PHstandard's throat (to stuff it) left the 58 L
    flare (mouth 1400 cm2, two port ends 45 cm2) without a driver; one between the ports and the mouth left the
    driver part without a mouth; both read "chamber: mouth and 3 small openings". The plane wave runs through an
    interface as without the cut (the FEM with and without it agrees within 0.02 dB)."""
    bds = getattr(build, "drivers", None) or {}
    on = [c for c in caps if c in drivers]
    if any(roles.get(c) == "termination" for c in caps):
        return None
    holds = [dn for dn, bd in bds.items() if name in (bd.get("front"), bd.get("rear"))]
    if on:                                               # driver ends: as horn_with_sides
        if any(bds.get(dn) is None or bds[dn].get("front") == bds[dn].get("rear") for dn in on) \
                or any(dn not in on for dn in holds):
            return None
        feed = None
    else:
        if holds:                                        # a driver side here, not among its openings: not this rule
            return None
        fed = {bd.get(s) for bd in bds.values() for s in ("front", "rear")}
        feeds = [c for c in caps if roles.get(c) == "interface"
                 and _reach(build, name, c, kinds, roles, lambda r: r["name"] if r["name"] in fed else None)]
        if len(feeds) != 1:
            return None
        feed = feeds[0]
    others = [c for c in caps if c not in on and c != feed]
    mouths = [c for c in others if roles.get(c) == "mouth"]
    if len(mouths) > 1:
        return None
    if mouths:
        end, mouth = mouths[0], mouths[0]
        if feed is None:                                 # driver + mouth in one space: horn_with_sides' own case
            return None
    else:
        ms = mouth_side(build, name, others, kinds, roles)
        if ms is None:
            return None
        end, mouth = ms
    if not _horn_shape(build, others, end):
        return None
    return feed, end, mouth


def split_text(caps: list, drivers, feed, end: str, mouth: str) -> str:
    """kind_reason's text for a part of a split horn (split_horn's ends)."""
    src = f"fed through {feed}" if feed else f"from {short_names([c for c in caps if c in drivers])}"
    to = mouth if end == mouth else f"{end} (on to {mouth})"
    side = [c for c in caps if c not in drivers and c not in (feed, end)]
    return f"horn {src} to {to}" + (f", {short_names(side)} joining" if side else "")


def _default_kind(build, r: dict, drivers: set, roles: dict, tops: dict | None = None) -> str:
    """line / chamber of an inside space by the default rule, from its openings r["caps"]. tops: band_tops of the
    definition (the length rule's band per driver)."""
    caps = r["caps"]
    term = [c for c in caps if roles.get(c) == "termination"]
    others = [c for c in caps if c not in drivers and c not in term]
    on = [c for c in caps if c in drivers]
    mem = _members(r)                                    # a whole (B-122): both sides in its parts
    bds = getattr(build, "drivers", None) or {}          # (a stand-in build in a test may have none)
    both = [dn for dn in drivers if bds.get(dn) and bds[dn]["front"] in mem and bds[dn]["rear"] in mem]
    kind = "line" if (len(caps) == 2 and not on) or (len(term) == 1 and len(others) == 1) \
        or (len(on) == 1 and len(others) == 1 and not term and roles.get(others[0]) == "mouth") \
        or (both and len(others) == 1 and not term) else "chamber"   # the last: a closed line (tapped horn)
    driver_box = bool(on) and len(others) == 1 and roles.get(others[0]) != "mouth"
    if kind == "chamber" and others and not term and not vented(r, on, others, roles, build) \
            and duct_like(r, DUCT_RATIO_DRIVER if driver_box else DUCT_RATIO):
        kind = "line"                    # a duct-shaped space: a line (closed with one open end, a junction with
        #                                  3+); a driver's chamber with one opening only when clearly a duct
    if kind == "chamber" and not term and flow_through(build, r, others):
        kind = "line"                                    # the flow passes through it: its air mass counts
    if kind == "chamber" and others and not term and folded(r, build):
        kind = "line"                                    # a folded duct (B2: COMPOUND1's 2.2 m long channel + exit, three passages)
    if kind == "chamber" and driver_box and not term and deep(build, r, others[0]):
        kind = "line"                                    # a driver's chamber far deeper than its size (E2)
    if kind == "chamber" and not term and horn_with_sides(build, r, on, others, roles):
        kind = "line"                                    # driver + mouth with small side openings (PHstandard's flare
        #                                                  with two port ends, VM 09.11): a horn, the ports joining
    if kind == "chamber" and not term and not both \
            and length_rule(build, r, on, others, roles, top=space_top(tops, on)) is not None:
        kind = "line"                                    # a sealed line / far-wall driver whose length acts in Tier 1's
    return kind                                          # band (the user, VM 09.11)


def horn_with_sides(build, r: dict, on: list, others: list, roles: dict) -> bool:
    """A driver's space with one mouth whose other openings are all small beside it (each below FLOW_SHARE of the
    mouth's area): a horn or a driver-fed line to the mouth, the others side openings joining on the way. The
    flow-through test leaves the driver out and compares a 45 cm2 port end with the space's section, so PHstandard's
    62 L flare with two ports was lumped (Ze peak at 74.5 Hz that the FEM does not have; 4.3 dB rms). Several drivers
    each with one side in the space count as one driver end (6x6.5's centre space, 9 driver rears: lumped, 12.6 dB rms
    above 142 Hz against the line; VM 11.11)."""
    if not on:
        return False
    for dn in on:                                        # a driver with both sides here is no driver end
        bd = build.drivers.get(dn)
        if bd is None or bd.get("front") == bd.get("rear"):
            return False
    mouths = [c for c in others if roles.get(c) == "mouth"]
    return len(mouths) == 1 and _horn_shape(build, others, mouths[0])


def _horn_shape(build, others: list, end: str) -> bool:
    """The openings of a horn with side openings, its driver end left out: the mouth end `end` and at least one
    other, each other below FLOW_SHARE of the mouth end's area."""
    if end not in others or len(others) < 2:
        return False
    A = {c: float((build.surfaces.get(c) or {}).get("area", 0.0)) for c in others}
    return A[end] > 0 and all(A[c] < FLOW_SHARE * A[end] for c in others if c != end)


def vented(region: dict, on: list, others: list, roles: dict, build=None) -> bool:
    """A driver's chamber whose only openings are port ends: a vented box (Helmholtz), lumped whatever its outer
    shape (the ported horn's two 93 L driver chambers with two ports each read as lines by their shape). A folded or
    deep chamber stays a line (a vented transmission line); so does one the flow passes through (large ports). With
    the build, a throat into a vent counts as a port end (vent_throat): the setup check asks for a throat where the
    chamber meets the vent's line (B-203, PORTED7's 48 L box with two bent ports read as a line by its shape)."""
    return bool(on) and bool(others) and all(roles.get(c) == "port end" or vent_throat(build, region, c, roles)
                                             for c in others)


def vent_throat(build, region: dict, c: str, roles: dict) -> bool:
    """A throat of `region` into a vent: the space on its other side has one other opening, a mouth or a port end
    (a port's channel from the box to the outside), and is small beside the region: its volume at most VENT_SHARE of
    the region's, the throat's area below FLOW_SHARE of V^(2/3). A throat across a horn is none (FLH_basic: the rest
    of the horn 99 L beside the first part's 17 L, the cut 976 cm2 beside 660 cm2. PORTED4's vents 11.7 L and 181 cm2
    beside 221.5 L and 3660 cm2)."""
    if build is None or roles.get(c) != "throat":
        return False
    s = (build.surfaces or {}).get(c) or {}
    mem = _members(region)
    other = s.get("minus") if s.get("plus") in mem else s.get("plus") if s.get("minus") in mem else None
    reg = _region(build, other) if other else None
    if reg is None or reg["exterior"]:
        return False
    V = float(region.get("volume", 0.0))
    if not (V > 0 and float(reg["volume"]) <= VENT_SHARE * V and float(s.get("area") or 0.0) < FLOW_SHARE * V ** (2 / 3)):
        return False
    rest = [x for x in terminal_caps(build, reg) if x != c and roles.get(x) != "cap"]
    return len(rest) == 1 and roles.get(rest[0]) in ("mouth", "port end")


VENT_SHARE = 0.25                    # a vent's volume at most this share of its box's (vent_throat)


def _pockets_join(build, region: dict, drivers) -> bool:
    """A space with a driver and openings into pockets (spaces with no other opening and no driver): the pockets join
    along it, so it is a line whatever its other openings (E1: they were counted as openings, so the large model's short channel with
    its four corner pockets read as a chamber with "5 small openings")."""
    caps = region["caps"]
    return any(c in drivers for c in caps) and any(_into_pocket(build, region["name"], c, _members(region))
                                                   for c in caps if c not in drivers)


DEPTH_RATIO = 0.8                    # a driver's chamber whose air lies, by its median, this many times its size
                                     # (V^1/3) from its opening, through the air, is a folded duct


def depth(build, region: dict, opening) -> float | None:
    """The median route (m) from a space's opening to its air, through the air: a voxel Dijkstra on the display
    build's region mesh (None without it). opening: a surface's name, or a tuple of names (the route to the nearest
    of them). Cached on the build."""
    cache = build.__dict__.setdefault("_depths", {})
    key = (region["name"], opening)
    if key in cache:
        return cache[key]
    names = (opening,) if isinstance(opening, str) else tuple(opening)
    msh = region.get("mesh_closed") or region.get("mesh")                      # every face
    srfs = [build.surfaces.get(n, {}) for n in names]
    srfs = [x for x in srfs if "mesh" in x]
    out = None
    if msh is not None and len(msh["triangles"]) and srfs and region.get("volume", 0) >= 1e-5:   # no sliver
        try:
            from .paths_voxel import MAX_VOXELS, dijkstra, seeds_on, voxelise
            V = float(region["volume"])
            g = max(float(np.clip(V ** (1 / 3) / 50, 0.005, 0.015)), (V / MAX_VOXELS) ** (1 / 3))
            grid = voxelise(np.asarray(msh["points"], float), np.asarray(msh["triangles"]), g)
            sd = [seeds_on(grid, np.asarray(x["mesh"]["points"], float), np.asarray(x["mesh"]["triangles"]))
                  for x in srfs]
            sd = np.vstack([x for x in sd if len(x)]) if any(len(x) for x in sd) else ()
            if len(sd):
                d = dijkstra(grid, sd)[0]
                d = d[np.isfinite(d)]
                out = float(np.median(d)) if d.size else None   # half the air lies farther: a folded duct has most
                                                                 # of it far away, a box with deep pockets does not
        except Exception:                                # noqa: BLE001 - no depth: the space stays as it was
            out = None
    cache[key] = out
    return out


END_FED = 0.8                        # driver -> farthest air at least this share of the space's span: the driver sits at
                                     # one end of the space's length (a sealed line, a backwave trap), not on its side
BAND_TOP = 500.0                     # Hz: the top of Tier 1's band (the default solve range), where the length rule
                                     # judges the lumped error; never the solve range: a kind follows the geometry and
                                     # the signal chain only (band_top), so every tool sees the same kind
BAND_DB = 6.0                        # a driver's band ends where its output's level is this far below its peak
L_FLOOR = 0.05                       # m: the shortest line by the length rule at BAND_TOP (a band above it: shorter,
L_FLOOR_MIN = 0.01                   # in proportion, down to this)
KL_LINE = 0.4                        # kL at BAND_TOP from which a closed line's input impedance -j Z0 cot(kL) is more
                                     # than 0.5 dB off the lumped compliance's -j Z0 / (kL) (their ratio kL cot kL)
LINE_SHAPE = 1.0                     # length at least this x V^(1/3): the length mode comes before any cross mode


def band_top(top: float | None) -> float | None:
    """A band's top (Hz) as the length rule takes it: snapped up to BAND_TOP x 2^k (an octave ladder through 500 Hz),
    so a crossover edit within an octave leaves every kind and the Tier 1 model as they are (crossover edits stay
    live); None for a top that snaps to BAND_TOP or has none (the default band). Snapped up, the band errs on the
    accurate side: a line is never less accurate than the chamber, it only costs its extraction."""
    if top is None or not np.isfinite(top) or top <= 0:
        return None
    k = int(np.ceil(np.log2(float(top) / BAND_TOP) - 0.015))  # (1 %: a corner on a step stays on it)
    return None if k == 0 else float(BAND_TOP * 2.0 ** k)


def band_tops(definition: Definition) -> dict[str, float]:
    """{driver: the top of its band (band_top)} for the drivers the signal chain feeds through a low-pass (B-013, the
    user 20.11: the kind rule reads the crossover, biased to the most accurate). A driver's top is where its output's
    level falls BAND_DB below its peak for good (a low-pass, a crossover's low or mid band, a band-pass); an output
    with no such fall (a high-pass, no filter) has none, nor has a driver on no output or a bypassed chain: those
    keep BAND_TOP. Cached on the definition by its chain."""
    sig = getattr(definition, "signal", None) or {}     # (a stand-in definition in a test may have none)
    if not sig or sig.get("bypass") or not any(o.get("drivers") for o in sig.get("outputs", [])):
        return {}                                        # (Definition.dsp_active)
    key = json.dumps(sig, sort_keys=True, default=str)
    hit = getattr(definition, "_band_tops", None)
    if hit is not None and hit[0] == key:
        return dict(hit[1])
    from .dsp import chain_responses
    f = np.geomspace(10.0, 20000.0, 600)
    try:
        H = chain_responses(sig, f)
    except Exception:                                    # noqa: BLE001 - a broken chain: the default band
        H = {}
    out = {}
    for o in sig.get("outputs", []):
        h = np.abs(np.asarray(H[o["id"]])).astype(float) if o["id"] in H else None
        if h is None or not len(h) or h.max() <= 0:
            continue
        lv = 20 * np.log10(np.maximum(h, 1e-12) / h.max())
        above = np.where(lv >= -BAND_DB)[0]
        if not len(above) or above[-1] >= len(f) - 1:   # still in band at 20 kHz: no low-pass
            continue
        i = int(above[-1])                               # the last frequency in band, then interpolated in log f
        t = (lv[i] + BAND_DB) / max(lv[i] - lv[i + 1], 1e-12)
        top = float(np.exp(np.log(f[i]) + t * (np.log(f[i + 1]) - np.log(f[i]))))
        for dn in o.get("drivers", []):
            out[dn] = max(out.get(dn, 0.0), top)
    out = {dn: b for dn, t in out.items() if (b := band_top(t)) is not None}
    try:
        definition._band_tops = (key, dict(out))
    except Exception:                                    # noqa: BLE001 - (a frozen stand-in) not cached
        pass
    return out


def space_top(tops: dict | None, on: list) -> float:
    """The length rule's band top (Hz) for a space with the driver sides `on`: the highest of their drivers' band
    tops (band_tops), BAND_TOP for a driver with none; BAND_TOP without drivers."""
    if not on:
        return BAND_TOP
    return max((tops or {}).get(dn, BAND_TOP) for dn in on)


def length_measures(build, region: dict, driver: str, opening: str | None = None) -> dict | None:
    """Route lengths (m) through a space's air from its driver, on the display build's voxels: Lmax the driver to its
    farthest air, L the driver to the nearest part of the far end (10th percentile on the far end's layer, so not the
    diagonal into a corner), span the space's longest route (from the farthest air, a double sweep), and with an
    opening: to_opening (driver to it) and behind (the air beyond the driver seen from the opening, as air_behind).
    None without the meshes; dict(error=why) when they are there but a length cannot be measured (the caller logs
    it, length_notes). Cached on the build."""
    cache = build.__dict__.setdefault("_lengths", {})
    key = (region["name"], driver, opening)
    if key in cache:
        return cache[key]
    out = None
    msh = region.get("mesh_closed") or region.get("mesh")
    names = [driver] + ([opening] if opening else [])
    if msh is not None and len(msh["triangles"]) and region.get("volume", 0) >= 1e-5 and \
            all("mesh" in (build.surfaces.get(n) or {}) for n in names):
        try:
            out = _length_measures(build, region, msh, driver, opening, names)
        except Exception as e:                           # noqa: BLE001 - reported (length_notes), kept a chamber
            out = dict(error=f"{type(e).__name__}: {e}")
    cache[key] = out
    return out


def _length_measures(build, region, msh, driver, opening, names) -> dict:
    from .paths_voxel import MAX_VOXELS, dijkstra, seeds_on, voxelise
    V = float(region["volume"])
    g = max(float(np.clip(V ** (1 / 3) / 60, 0.004, 0.012)), (V / MAX_VOXELS) ** (1 / 3))
    grid = voxelise(np.asarray(msh["points"], float), np.asarray(msh["triangles"]), g)
    sd = {n: seeds_on(grid, np.asarray(build.surfaces[n]["mesh"]["points"], float),
                      np.asarray(build.surfaces[n]["mesh"]["triangles"])) for n in names}
    miss = [n for n, s in sd.items() if not len(s)]
    if miss:
        return dict(error=f"no air voxel next to {', '.join(miss)} at a {g * 1e3:.0f} mm pitch")
    d = dijkstra(grid, sd[driver])[0]
    ok = grid.occ & np.isfinite(d)
    if not ok.any():
        return dict(error="no air reached from the driver")
    dm = np.where(ok, d, -1.0)
    far = np.unravel_index(int(np.argmax(dm)), d.shape)
    Lmax = float(dm[far])
    d2 = dijkstra(grid, np.array([far]))[0]
    dv = d[ok]
    X = grid.xyz(np.argwhere(ok))
    hi, mid = dv >= 0.9 * Lmax, (dv >= 0.7 * Lmax) & (dv < 0.8 * Lmax)
    L = Lmax
    if hi.any() and mid.any():                           # the far end's direction, its last layer across it
        u = X[hi].mean(0) - X[mid].mean(0)
        if np.linalg.norm(u) > 0:
            p = X @ (u / np.linalg.norm(u))
            end = dv >= 0.8 * Lmax
            lay = end & (p >= p[end].max() - 1.5 * grid.g)
            if lay.any():
                L = float(np.percentile(dv[lay], 10))
    out = dict(L=L, Lmax=Lmax, span=float(np.max(d2[grid.occ & np.isfinite(d2)])))
    if opening:
        do = dijkstra(grid, sd[opening])[0]
        to_op = float(np.min(d[tuple(sd[opening].T)]))
        fin = grid.occ & np.isfinite(do)
        beh = float(np.max(do[fin]) - np.min(do[tuple(sd[driver].T)])) if fin.any() else np.inf
        if not (np.isfinite(to_op) and np.isfinite(beh)):
            return dict(error=f"{opening} not reached from {driver} through the air, a passage below the "
                              f"{g * 1e3:.0f} mm pitch")
        out.update(to_opening=to_op, behind=beh)
    if not all(np.isfinite(v) for v in out.values()):
        return dict(error="length not finite")
    return out


def length_notes(build) -> list[str]:
    """Log lines for the spaces whose length could not be measured (length_measures): kept as chambers."""
    out = []
    for (name, _drv, _op), m in (build.__dict__.get("_lengths") or {}).items():
        if m and m.get("error"):
            out.append(f"{name}: length not measured, kept as a chamber. Reason: {m['error']}.")
    return list(dict.fromkeys(out))


def length_rule(build, region: dict, on: list, others: list, roles: dict, air: Air = AIR, top: float = BAND_TOP):
    """A driver's space whose length matters (the user, VM 09.11: "When there would be an acoustic influence from
    the length of the chamber then this should generally be modelled as a line"): (L, f_mode, how) when it is a line
    by this rule, else None.

    Spaces: one driver side and no opening (a sealed line, a backwave trap), or one opening (not a mouth) with the
    driver on the far wall from it (less air beyond the driver, seen from the opening, than end_wall allows). The
    driver must sit at an end of the space's length (sealed: driver -> farthest air >= END_FED x the span), so a box
    with its driver on a side wall stays a chamber: its length modes hardly couple to the cone.
    Criterion: a chamber is the compliance -j Z0 / (kL); a line of length L driven at one end and closed at the other
    has -j Z0 cot(kL). Their ratio kL cot(kL) is -0.5 dB at kL = 0.4 (f = 0.25 c/4L), -2 dB at kL = 0.8 and zero at the
    quarter-wave c/4L, so the length acts well below its first mode. The space is a line when kL >= KL_LINE at BAND_TOP
    (L >= 44 mm) and it is longer than its size (L >= LINE_SHAPE x V^(1/3): plane waves along it, the length mode
    before any cross mode). The kind is a property of the geometry and the signal chain, never of the solve range
    (the same model gives the same result at a frequency for any range). B-013 (the user 20.11): `top` is the space's
    band top (space_top: its driver's low-pass, snapped up to an octave ladder, band_top), so a sub's 80 Hz chamber
    is judged at 125 Hz and a mid's at its upper crossover; the shortest line L_FLOOR scales with it (a band above
    BAND_TOP: shorter, to L_FLOOR_MIN). In a driver's low band the line tends to the chamber, so a line there costs
    its extraction (1-2 s), not accuracy.
    FINAL's mid chamber (3.99 L, 0.58 m folded): FEM half-wave 325.6 Hz, line 326.0 Hz (chamber: none)."""
    if len(on) != 1 or len(others) > 1:
        return None
    if others and roles.get(others[0]) in ("mouth", "termination"):
        return None
    m = length_measures(build, region, on[0], others[0] if others else None)
    if m is None or m.get("error") or m["L"] <= 0:
        return None
    if others:
        if m["behind"] >= end_wall(build, on):
            return None                                  # the driver is not on the far wall from the opening
        L, how = m["to_opening"], "driver on the far wall from the opening"
    else:
        if m["span"] <= 0 or m["Lmax"] < END_FED * m["span"]:
            return None                                  # the driver on a side of the space, not at an end
        L, how = m["L"], "sealed, driver at one end"
    if not np.isfinite(L) or L <= max(L_FLOOR * min(1.0, BAND_TOP / float(top)), L_FLOOR_MIN):
        return None
    if lumped_to(L, air) > float(top) or L < LINE_SHAPE * float(region["volume"]) ** (1 / 3):
        return None
    return (L, air.c / (4 * L), how)


def lumped_to(L: float, air: Air = AIR) -> float:
    """Block O's one criterion: the frequency (Hz) up to which a space of size L (m) is small against the wavelength,
    kL = KL_LINE. Below it a lumped volume is within 0.5 dB of the line it stands for (kL cot kL, length_rule); above
    it the length acts. The length rule makes a driver's space a line where this falls inside its band."""
    return KL_LINE * air.c / (2 * np.pi * max(float(L), 1e-9))


FOLD_TURN = 135.0                    # deg: the line's direction turns this far between the points FOLD_REACH x its
FOLD_REACH = 2.0                     # width before and after a point of its centreline: a fold (180 deg in the bend
                                     # set: 140-166 deg at 2 widths; a 90 deg bend about 90)
FOLD_K = 0.080                       # fold limit f = FOLD_K c / sqrt(sum E^2) (B-005, B-238: fold_limit)
FOLD_DEV = 0.03                      # the feature deviation from Tier 2 the fold limit allows below it (fold_limit)


def folds(centre, S, dx) -> list[dict]:
    """The folds of a Tier 1 line (B-005), from its own centreline (slab centroids at equal steps of the co-area
    length, a -> b) and area profile: where the direction from the point FOLD_REACH widths back to a centreline point,
    and from it to the point as far ahead, turn by FOLD_TURN or more (a U-turn; a 90-degree bend is none). Per fold:
    x (m, its middle along the line), w (m, the legs' width), W (m, the widest section across the turn) and E = W - w,
    the turn's expansion over the legs. The legs' width is their centreline distance (the pitch: one leg's width and
    the wall) and W the pitch times S max / S of the legs. A smooth bend of constant width has E about 0.
    B-321: a turn whose middle is no wider than the flare from leg to leg (log-linear between the legs' median S at
    their middles) is read against that flare: W the pitch times the largest ratio of S to it. FLH_basic's turn read 503 mm
    against its legs' median and 87 mm against its flare. Tier 1 lies within 2 % of Tier 2 there up to 177 Hz. A
    turn wider than the flare, a turn chamber, keeps the reading FOLD_K is fitted on.
    B-319: a 2.5D line is read the same way as in 3D. FOLD_K is fitted on this reading (B-238), and the section's
    S / height reads a turn chamber short: COMPLEX_TH's inner turn, about 330 mm across, gave E 32 mm against 202 mm in 3D."""
    P = np.asarray(centre if centre is not None else (), float).reshape(-1, 3)
    S, dx = np.asarray(S, float), np.asarray(dx, float)
    n = len(P)
    if n < 5 or not len(S) or len(S) != len(dx):
        return []
    L = float(dx.sum())
    xs = np.cumsum(dx) - dx / 2                          # segment centres
    xc = (np.arange(n) + 0.5) / n * L                    # the centreline points along the line
    Sc = np.interp(xc, xs, S)
    width = np.sqrt(Sc)
    arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    idx = np.arange(n, dtype=float)

    def at(s_):                                          # a point of the centreline by its arc length
        k = float(np.interp(s_, arc, idx))
        return np.array([np.interp(k, idx, P[:, q]) for q in range(3)]), k
    turn = np.zeros(n)
    for i in range(n):
        h = FOLD_REACH * width[i]
        if arc[i] - h < 0 or arc[i] + h > arc[-1]:
            continue
        u, v = P[i] - at(arc[i] - h)[0], at(arc[i] + h)[0] - P[i]
        nu, nv = np.linalg.norm(u), np.linalg.norm(v)
        if nu > 0 and nv > 0:
            turn[i] = np.degrees(np.arccos(np.clip(u @ v / (nu * nv), -1.0, 1.0)))
    runs, on = [], False
    for i in range(n):                                   # each run of turning points: one fold
        if turn[i] >= FOLD_TURN:
            if not on:
                runs.append([i, i])
            runs[-1][1], on = i, True
        else:
            on = False
    out = []
    for a, b in runs:
        c = a + int(np.argmax(turn[a:b + 1]))
        near = np.abs(arc - arc[c]) <= FOLD_REACH * width[c]
        w_loc = float(width[near].min())                 # the legs' width (the turn itself is wider)
        h = FOLD_REACH * w_loc
        (pa, ka), (pb, kb) = at(arc[c] - h), at(arc[c] + h)
        xa, xb = np.interp(ka, idx, xc), np.interp(kb, idx, xc)
        inside = (xs >= xa) & (xs <= xb)
        leg_a = (xs >= xa - 1.5 * w_loc) & (xs < xa)
        leg_b = (xs > xb) & (xs <= xb + 1.5 * w_loc)
        if not inside.any() or not (leg_a.any() or leg_b.any()):
            continue
        s_a = float(np.median(S[leg_a] if leg_a.any() else S[leg_b]))
        s_b = float(np.median(S[leg_b] if leg_b.any() else S[leg_a]))
        x_ab, ln_ab = [xa - 0.75 * w_loc, xb + 0.75 * w_loc], np.log(np.maximum([s_a, s_b], 1e-12))
        flare = lambda x_: np.exp(np.interp(x_, x_ab, ln_ab))   # noqa: E731 - log-linear from leg middle to leg middle
        d, t = pb - pa, P[c] - pa
        t = t / max(np.linalg.norm(t), 1e-12)
        w = float(np.linalg.norm(d - (d @ t) * t))       # the pitch of the two legs
        if float(Sc[c]) > float(flare(xc[c])):           # the turn widens past the flare: as fitted (B-238)
            W = w * float(S[inside].max()) / max(float(np.median(S[leg_a | leg_b])), 1e-12)
        else:                                            # B-321: a turn within the flare, against it
            W = w * float(np.max(S[inside] / flare(xs[inside])))
        out.append(dict(x=float(xc[c]), w=float(w), W=float(W), E=float(max(W - w, 0.0)), turn=float(turn[c])))
    return out


def fold_limit(fl: list[dict], air: Air = AIR) -> float | None:
    """B-005: the frequency (Hz) above which Tier 1's line model of a folded line may deviate from Tier 2 by more
    than FOLD_DEV: at a fold the path length differs between the inner and the outer route, and the 1D model holds
    while the turn is narrow against the wavelength. f = FOLD_K c / sqrt(sum E^2) over the folds' expansions E
    (folds). None without an expanded fold.
    The bend set (0-3 folds of 180 deg, the turn gap 1.0 / 1.33 / 2.0 x the 150 mm channel, 2.5D FEM, 21.11) put
    the 2 % crossing at k = 0.063-0.089, mean 0.079; FOLD_K was 0.063. B-238, 29.11: the five 3D folded horns with
    both tiers in the VM runs of 28.11 (the user's saved analyses), the first feature of |Ze| or SPL more than 2 % off
    Tier 2 against the fold limit at 0.063: TH2 158 against 45 Hz, TH1 above 175 against 90 Hz, TH1 PRO5100
    167 against 97 Hz, the large model 67 against 61 Hz, a second large model 89 against 65 Hz (a -2.2 % Fb at 35 Hz aside). At
    FOLD_K = 0.080 every feature below the limit lies within FOLD_DEV = 3 % of Tier 2 on all five: TH2 1.7 %,
    TH1 1.2 and 1.4 %, the large model 2.6 and 2.2 %. 0.089 would take a second large model past 88.7 Hz, 4.4 % off. On the bend set
    0.080 is the mean crossing: its lines lie within about 3 % below it if the error grows with f^2. A Tier 2 result
    of the same model replaces this estimate by the actual deviation (tier_check)."""
    e2 = sum(f["E"] ** 2 for f in fl)
    if e2 <= (0.005 ** 2):
        return None
    return float(FOLD_K * air.c / np.sqrt(e2))


def deep(build, region: dict, opening: str) -> bool:
    d = depth(build, region, opening)
    return d is not None and d >= DEPTH_RATIO * float(region["volume"]) ** (1 / 3)


def kinds_on(b, kb, definition: Definition) -> dict:
    """region_kinds decided on `kb` (the display build, for E2's depths) for the regions of `b`, matched by their
    boundary surfaces (the two builds may number their spaces differently)."""
    k = region_kinds(kb, definition)
    if kb is b:
        return k
    by_caps = {tuple(sorted(r["caps"])): k[r["name"]] for r in kb.regions if not r["exterior"]}   # (the Exterior
    #                                                              can have the same surfaces as a space: a TL's)
    base = region_kinds(b, definition)
    return {r["name"]: by_caps.get(tuple(sorted(r["caps"])), base[r["name"]]) if not r["exterior"] else base[r["name"]]
            for r in b.regions}


def kinds_need_meshes(build, definition: Definition) -> bool:
    """Some space, or some whole of spaces joined by interfaces (B-122: wholes), is a driver's chamber with one
    opening: its kind needs the display build (its depth, E2). So does a space with the walls of a folded duct that
    no earlier rule makes a line: the fold rule measures its route (folded, B-203)."""
    drivers = {d.name for d in definition.driver_like()}
    roles = definition.surface_roles()
    whole = [whole_region(build, ms, inner) for ms, inner in wholes(build, definition) if len(ms) > 1]
    for r in list(build.regions) + whole:
        if r["exterior"] or r.get("volume", 0) < 1e-5:
            continue
        caps = terminal_caps(build, r)
        on = [c for c in caps if c in drivers]
        oth = [c for c in caps if c not in drivers and roles.get(c) not in ("termination", "cap")]
        if len(on) == 1 and len(oth) <= 1 and (not oth or roles.get(oth[0]) != "mouth"):
            return True                                  # (sealed: the length rule measures it too)
        if oth and folded(r) and not (len(caps) == 2 and not on) \
                and not (len(on) == 1 and len(oth) == 1 and roles.get(oth[0]) == "mouth"):
            return True                                  # B-203: the fold rule's route (folded) needs the meshes
    return False


FLOW_SHARE = 0.25                    # openings this share of a space's section or larger: the flow passes through


def flow_through(build, region: dict, opens: list) -> bool:
    """A space the flow passes through: two or more open surfaces (interfaces, mouth, port ends), the two
    largest each at least FLOW_SHARE of the space's mean section (its volume over the distance between them).
    Lumping such a space keeps its compliance but drops the mass of the air moving through it, which raises the
    resonances (Compound_Horn: 2nd impedance peak 63 Hz as a chamber, 54 Hz as a line). A box with two small
    ports stays a chamber."""
    if len(opens) < 2 or region.get("volume", 0) <= 0:
        return False
    srf = sorted((build.surfaces[c] for c in opens if c in build.surfaces), key=lambda x: -x["area"])
    section = mean_section(build, region, opens)
    return section is not None and srf[1]["area"] >= FLOW_SHARE * section


def mean_section(build, region: dict, opens: list) -> float | None:
    """A space's mean section (m2): its volume over the distance between its two largest openings (at least its
    size, V^1/3). None with fewer than two openings or no volume."""
    srf = sorted((build.surfaces[c] for c in opens if c in build.surfaces), key=lambda x: -x["area"])
    if len(srf) < 2 or region.get("volume", 0) <= 0:
        return None
    a, b = srf[0], srf[1]
    L = float(np.linalg.norm(np.asarray(a["centre"], float) - np.asarray(b["centre"], float)))
    L = max(L, region["volume"] ** (1 / 3))
    return region["volume"] / L


def kind_reason(build, definition: Definition, region: dict, kind: str, junction_build=None,
                fallback: str | None = None) -> str:
    """Why a space is a line or a chamber, in a few words (the tree and Check paths show it). junction_build: a
    callable giving a build with region meshes, for the driver-fed test (rule A); without it a driver-fed line gets
    the reason of its openings. fallback: the model's info["fallback"] when the line asked for could not be built.
    A part of a whole (B-122: spaces joined by plain interfaces) says so, then the whole's reason: "part of Air 1 +
    Air 2, split by Interface 1. As one space, sealed, short or driver on a side wall: lumped volume"."""
    if fallback:                                         # the kind used is not the one asked for: say why
        return fallback
    asked = definition.model_of(region)                  # by the space's key (B-121)
    if asked:
        if asked == "tier2":
            return "set by hand: Tier 2 (FEM)"
        if kind in ("line", "chamber") and asked != kind:
            return f"set to {asked}, modelled as a {kind}"
        return f"set by hand: {asked}"
    wk = whole_kinds(build, definition).get(region["name"])
    if wk is not None and len(wk[1]) > 1 and wk[0] == kind:
        lead = _part_text(build, wk[1], wk[2])
        plan = None                                      # a line part: what Tier 1 runs on it, when the plan says
        if kind == "line":                               # more than its kind (a split horn's ends, rule A)
            sp = split_ends(build, definition, region)
            fed = None if sp is not None else driver_fed_plan(junction_build, build, definition, region)
            plan = (split_text(region["caps"], {d.name for d in definition.driver_like()}, *sp) if sp is not None
                    else driver_fed_text(*fed) if fed is not None else None)
        if plan:
            return f"{lead}. {plan[:1].upper()}{plan[1:]}"
        why = _rule_reason(build, definition, whole_region(build, list(wk[1]), list(wk[2])), kind, None)
        return f"{lead}. As one space, {why}"
    return _rule_reason(build, definition, region, kind, junction_build)


def _rule_reason(build, definition: Definition, region: dict, kind: str, junction_build) -> str:
    """kind_reason by the default rule's own tests, on one space or a whole (whole_region)."""
    drivers = {d.name for d in definition.driver_like()}
    roles = definition.surface_roles()
    caps = region["caps"]
    mem = _members(region)
    walls = [c for c in caps if roles.get(c) == "cap" or c not in terminal_caps(build, region)]
    if walls:                                            # a cap is a wall of the space; so is a sealed driver rear
        region = dict(region, caps=[c for c in caps if c not in walls])
        caps = region["caps"]
        if not caps and all(roles.get(c) == "driver" for c in walls):
            return "behind drivers · Rear: Sealed back, not coupled, left out"
        if not caps:
            return "closed off by a cap: no opening, left out"
    ps = pocket_sides(build, definition)
    if kind == "line" and any(ps.get(c, ("",))[0] in mem for c in caps):
        if not any(ps.get(c, ("",))[0] in mem and ticked(definition, c) for c in caps):
            return "dead end behind an interface: closed line joining as a T"
        return "pocket / branch cut off at an interface: closed line"
    split = split_ends(build, definition, region) if kind == "line" else None
    if split is not None:                                # a part of a horn split by interfaces (B-038); not a line
        return split_text(caps, drivers, *split)         # by another rule (6x6.5's flow-through mouth space)
    fed = driver_fed_plan(junction_build, build, definition, region) if kind == "line" else None
    if fed is not None:                                  # what Tier 1 runs: from the drivers to the mouth
        return driver_fed_text(*fed)
    if kind == "line" and _pockets_join(build, region, drivers):
        n = sum(1 for c in caps if c not in drivers and _into_pocket(build, region["name"], c, mem))
        return f"a driver's space with {n} pocket{'s' if n != 1 else ''} joining along it: line"
    joins = [c for c in caps if ps.get(c, ("", ""))[1] in mem]
    if joins:                                            # the reason without its pockets, and that they join
        auto = [c for c in joins if not ticked(definition, c)]       # unticked into a dead end: auto T-junction
        pk = [c for c in joins if ticked(definition, c)]
        return (_rule_reason(build, definition, dict(region, caps=[c for c in caps if c not in joins]), kind, None)
                + (f", {len(pk)} pocket{'s' if len(pk) != 1 else ''} joining {'on the way' if kind == 'line' else 'it'}"
                   if pk else "")
                + (f", dead end beyond {', '.join(auto)} joining as a T" if auto else ""))
    opens = [c for c in caps if c not in drivers and roles.get(c) != "termination"]
    on_ = [c for c in caps if c in drivers]
    top = space_top(band_tops(definition), on_)
    lr = length_rule(build, region, on_, opens, roles, top=top) if len(on_) == 1 and len(opens) <= 1 else None
    if lr is None and kind == "chamber" and top < BAND_TOP and len(on_) == 1 and len(opens) <= 1:
        lo = length_rule(build, region, on_, opens, roles)   # a line at the default band, a chamber in its own
        if lo is not None:
            return f"{lo[2]}, {lo[0]:.2f} m, short for its band to {top:.0f} Hz: lumped volume"
    if lr is not None and kind == "line":
        return (f"{lr[2]}, {lr[0]:.2f} m, c/4L {lr[1]:.0f} Hz: line"
                + ("" if opens else " closed at its far end"))
    if kind == "line" and not opens and len(on_) == 1:
        return f"sealed line fed by {on_[0]}, closed at its far end"
    if kind == "line" and len(opens) == 1 and roles.get(opens[0]) != "mouth" and any(c in drivers for c in caps) \
            and deep(build, region, opens[0]):
        return (f"a driver's chamber {depth(build, region, opens[0]):.2f} m deep for {region['volume'] * 1e3:.0f} L: "
                "folded duct, line")
    if kind == "line" and opens and not flow_through(build, region, opens) and folded(region, build) \
            and len(opens) <= 1 and not any(roles.get(c) in ("termination", "mouth") for c in caps):
        return "folded duct, large wall area for its volume: line"
    if kind == "chamber":
        if opens and vented(region, on_, opens, roles, build) and duct_like(region, DUCT_RATIO_DRIVER if len(opens) == 1
                                                                      else DUCT_RATIO):
            return f"a driver's chamber vented by {len(opens)} port{'s' if len(opens) != 1 else ''}: lumped volume"
        if len(opens) <= 1 and any(c in drivers for c in caps) and duct_like(region):
            return "a driver's chamber with one opening, not clearly a duct: lumped volume. Right-click > Model changes it."
        if not opens and len(on_) == 1:
            return "sealed, short or driver on a side wall: lumped volume"
        if len(opens) <= 1:
            return "one opening: lumped volume"
        big = [c for c in opens if roles.get(c) == "mouth"]          # the mouth is no small opening (VM 09.11)
        sec = mean_section(build, region, opens)         # nor an opening of FLOW_SHARE of the section or more
        large = [c for c in opens if c not in big and sec and c in build.surfaces
                 and build.surfaces[c]["area"] >= FLOW_SHARE * sec]          # (a cut across a horn: B-038 review)
        n = len(opens) - len(big) - len(large)
        head = (["mouth"] if big else []) + [f"{c} ({build.surfaces[c]['area'] * 1e4:.0f} cm2)" for c in large]
        lead = (", ".join(head[:-1]) + " and " + head[-1] if len(head) > 1 else "".join(head)) if head else ""
        if not n:
            return f"{lead}: lumped volume"
        return (f"{lead + ' and ' if lead else ''}{n} small opening{'s' if n != 1 else ''} against its section: "
                "lumped volume")
    if any(roles.get(c) == "termination" for c in caps):
        return "closed by a termination"
    if len(opens) == 1:
        return "one open end: closed line"
    if flow_through(build, region, opens):
        return f"flow passes through, {len(opens)} openings"
    return f"between {len(opens)} surfaces"


FOLD_RATIO = 10.5                    # wall area / volume^(2/3) at or above which a space is a folded duct (a cube: 6;
                                     # boxes and driver chambers 7-8.9; folded lines 9.5-16: COMPOUND1's long channel 13.1) ...
FOLD_DEPTH = 0.6                     # ... when its air lies, by its median, this many times its size (V^1/3) from the
                                     # nearest opening or driver, through the air (B-203: braced boxes 0.36-0.43;
                                     # folded and closed lines 0.66-1.54. A fold of two passes open at both ends:
                                     # about 0.7 by its shape)


def folded(region: dict, build=None) -> bool:
    """A space whose walls are large for its volume and whose air lies far from its openings along the air: a folded
    or divided duct, whatever its outer box. Braces, a motor proxy and ports inside a box add wall area without
    lengthening the route (B-203: PORTED4's braced 221.5 L box, wall ratio 10.85, median route 0.36 V^1/3, read as a
    line). The route needs the display build's meshes (depth); without them the wall area decides alone."""
    w, v = region.get("wall_area", 0.0), region.get("volume", 0.0)
    if not (w and v > 0 and w / v ** (2 / 3) >= FOLD_RATIO):
        return False
    if build is None:
        return True
    caps = tuple(c for c in region.get("caps", ()))
    d = depth(build, region, caps) if caps else None
    return d is None or d >= FOLD_DEPTH * float(v) ** (1 / 3)


DUCT_RATIO = 2.0                     # longest box edge / sqrt(volume / that edge) above which a space is a line
DUCT_RATIO_DRIVER = 3.0              # the same for a space with a driver and one opening (a driver's chamber)


def duct_like(region: dict, ratio: float = DUCT_RATIO) -> bool:
    """A space much longer than it is wide (its longest box edge over the root of volume / that length)."""
    bb = np.asarray(region.get("bbox", ()), float)
    if bb.size != 6 or region.get("volume", 0) <= 0:
        return False
    L = float(np.max(bb[3:] - bb[:3]))
    return L / np.sqrt(region["volume"] / L) > ratio


def _route_distances(build, surfaces, region: dict | None) -> dict | None:
    """Route lengths through the air between the surfaces (both orders), or None without a display build's meshes."""
    if region is None:
        return None
    from .paths_voxel import opening_distances
    try:
        d = opening_distances(region, build.surfaces, list(surfaces))
    except Exception:                                    # noqa: BLE001 - the caller falls back to straight lines
        return None
    return {**d, **{(b, a): v for (a, b), v in d.items()}} if d else None


def _junction_ends(build, surfaces, region: dict | None = None, d: dict | None = None) -> tuple[str, str]:
    """The two open surfaces of a junction farthest apart along the air: the ends of its line (the others are
    tapped). With `region` (a display build's region and surface meshes) the distance is the route through the
    space; a U fed in the middle (the large model's long channel: the throat at the top, both arms down to their interfaces) has its arm
    ends close in a straight line but farthest apart along the path. Without the meshes: the straight line."""
    pairs = [(a, b) for i, a in enumerate(surfaces) for b in surfaces[i + 1:]]
    d = d if d is not None else _route_distances(build, surfaces, region)
    if d:
        return max(pairs, key=lambda ab: d[ab])
    P = {c: np.asarray(build.surfaces[c]["centre"], float) for c in surfaces}
    return max(pairs, key=lambda ab: float(np.linalg.norm(P[ab[0]] - P[ab[1]])))


STUB_MIN = 0.02                      # m: a side opening nearer the line than this joins it directly
import os as _os
DRIVER_START = _os.environ.get("SOLIDWAVES_DRIVER_START", "1") != "0"   # driver-fed lines (rule A, 2026-11-06); 0 turns off
FED_RATIO = 0.6                      # every other opening nearer the mouth than this share of the drivers' distance
GROUP = " + "                        # a line end made of several surfaces (the drivers of a driver-fed space)


DEAD_BEHIND = 0.15                   # m of air beyond a space's drivers, seen from its mouth: a closed line, not rule A


def ticked(definition: Definition, name: str) -> bool:
    """Interface `name` joins as a branch by the user's tick (boundary param pocket); False: by the auto T rule."""
    e = definition.get(definition.owner(name))          # a sub-surface (B-119): its parent's tick
    return e is None or bool(e.params.get("pocket"))


def air_behind(junction_build, name: str, mouth: str, inside: list) -> float | None:
    """How far a space's air reaches beyond its drivers, seen from `mouth`: the route to its farthest air less the
    route to the nearest driver (m), on the display build's voxels; None without its meshes. Cached on the build."""
    bd_ = junction_build() if junction_build is not None else None
    region = next((x for x in bd_.regions if x["name"] == name), None) if bd_ else None
    if region is None:
        return None
    cache = bd_.__dict__.setdefault("_behind", {})
    key = (name, mouth, tuple(sorted(inside)))
    if key in cache:
        return cache[key]
    out = None
    msh = region.get("mesh_closed") or region.get("mesh")
    names = [mouth] + list(inside)
    if msh is not None and len(msh["triangles"]) and all("mesh" in bd_.surfaces.get(n, {}) for n in names):
        try:
            from .paths_voxel import MAX_VOXELS, dijkstra, seeds_on, voxelise
            V = float(region["volume"])
            g = max(float(np.clip(V ** (1 / 3) / 70, 0.005, 0.012)), (V / MAX_VOXELS) ** (1 / 3))
            grid = voxelise(np.asarray(msh["points"], float), np.asarray(msh["triangles"]), g)
            sd = {n: seeds_on(grid, np.asarray(bd_.surfaces[n]["mesh"]["points"], float),
                              np.asarray(bd_.surfaces[n]["mesh"]["triangles"])) for n in names}
            if all(len(s) for s in sd.values()):
                d = dijkstra(grid, sd[mouth])[0]
                far = float(np.max(d[grid.occ & np.isfinite(d)]))
                dd = min(float(np.min(d[tuple(sd[n].T)])) for n in inside)
                out = far - dd if np.isfinite(dd) else None
        except Exception:                                # noqa: BLE001 - no measure: the closed line stays
            out = None
    cache[key] = out
    return out


def end_wall(b, inside: list) -> float:
    """The air beyond a space's drivers (seen from its opening) below which the drivers form its end wall: DEAD_BEHIND,
    and no more than the largest diaphragm's radius. COMPOUND1's short channel 0.056 m (cone radius 0.25), FINAL's mid 0.033 m (0.049),
    the stress horns 0-0.002 m: the end wall; the T duct's side-wall driver 0.115 m (0.040): a closed line beyond it."""
    r = max((float(np.sqrt(float((b.surfaces.get(dn) or {}).get("area", 0.0)) / np.pi)) for dn in inside), default=0.0)
    return min(DEAD_BEHIND, r)


def auto_t_fed(junction_build, b, definition: Definition, name: str, ends: list, joins: list, inside: list,
               roles: dict):
    """The mouth of rule A's driver-fed line for a space left with one opening by the branches joining it (interfaces
    into a dead end, ticked or by auto_t), when its drivers sit at its far wall (less than DEAD_BEHIND of air beyond
    them): the branches joining on the way (COMPOUND1 v3 with Interface 1: the short channel from the driver rear), the same plan
    ticked or not. None: a closed line from the space's far air (Compound_Horn with Interface 1: the front cavity
    holds 0.29 m of air behind the cone, which rule A's line left out)."""
    if not DRIVER_START or junction_build is None or len(ends) != 1:
        return None
    if any(b.drivers.get(dn, {}).get("front") == b.drivers.get(dn, {}).get("rear") for dn in inside):
        return None
    if not joins:                                        # one opening, nothing joining (COMPOUND1's cut plan: the short channel
        if roles.get(ends[0]) == "termination":          # behind the cut; a horn from its throat driver; a far-wall
            return None                                  # driver's chamber): rule A's line from the drivers when they
        beh = air_behind(junction_build, name, ends[0], inside)   # sit at its far wall, not a closed line from a dead
        return ends[0] if beh is not None and beh < end_wall(b, inside) else None   # end under the motor (notch_120
        #                                                  check 2 b; stress set: cone horn 0.22 -> 0.12 dB, waveguide
        #                                                  1.31 -> 0.78)
    fed = _driver_fed(junction_build, b, name, list(ends) + list(joins), list(inside), roles)
    if fed is None:
        return None
    beh = air_behind(junction_build, name, fed, inside)
    return fed if beh is not None and beh < DEAD_BEHIND else None


MOUTHS_GROUPED = _os.environ.get("SOLIDWAVES_T1_MOUTHS", "1") != "0"   # block N (B-250): mouths_end


def mouths_end(junction_build, b, name: str, ends: list, inside: list) -> list:
    """Block N, several mouths of one space (B-250): the space's openings to the outside that lie at about the same
    route length from its drivers are one end of its line, its mouths together (GROUP). The line then runs from the
    drivers' end to all of them, and its potential reaches each mouth: a branch to each, summed by the passage rule
    (extraction.passage_rule) when their lengths agree, parallel paths when not. Before, the two openings farthest
    apart were the line's ends: FLH1's three mouths between the horn shelves gave one line from Mouth to Mouth 3
    with the throat in its middle, P1 +19 %. "About the same": the route lengths from the nearest driver within
    DIVIDE_DL of the longest. A vent near the drivers and a mouth at the far end are not: they keep their plan.
    Returns the ends with the grouped mouths as one, in place of the first of them."""
    from .extraction import DIVIDE_DL
    if not MOUTHS_GROUPED or not inside or len(ends) < 2 or junction_build is None:
        return ends
    ext = {r_["name"] for r_ in b.regions if r_.get("exterior")}
    out_ = [x for x in ends if x is not None and GROUP not in x and x in b.surfaces
            and ({b.surfaces[x].get("plus"), b.surfaces[x].get("minus")} - {name}) & ext]
    if len(out_) < 2:
        return ends
    bd_ = junction_build()
    region = next((x for x in bd_.regions if x["name"] == name), None) if bd_ else None
    d = _route_distances(bd_, list(dict.fromkeys(out_ + list(inside))), region) if region else None
    if not d:
        return ends
    dist = {x: min(d.get((x, dn), np.inf) for dn in inside) for x in out_}
    far = max(dist.values())
    if not np.isfinite(far) or far <= 0:
        return ends
    grp = [x for x in out_ if far - dist[x] <= DIVIDE_DL * far]
    if len(grp) < 2 or len(ends) - len(grp) + 1 > 2:   # (a group with two or more other ends: the junction plan)
        return ends
    i = ends.index(grp[0])
    rest = [x for x in ends if x not in grp]
    return rest[:i] + [GROUP.join(sorted(grp))] + rest[i:]


def _driver_fed(junction_build, b, name: str, ends: list, inside: list, roles: dict, mouth: str | None = None):
    """The mouth of a space whose drivers sit on the wall farthest from it (route length through the space,
    surface to surface), every other opening joining nearer the mouth than FED_RATIO of that: the line runs from
    the drivers' wall to the mouth. None otherwise (the farthest-apart rule stays). mouth: the mouth end of a part
    of a split horn (split_horn: an interface leading on to the mouth) when the space has no mouth."""
    mouths = [x for x in ends if roles.get(x) == "mouth"] or ([mouth] if mouth in ends else [])
    if len(mouths) != 1:
        return None
    bd_ = junction_build()
    region = next((x for x in bd_.regions if x["name"] == name), None) if bd_ else None
    if region is None:
        return None
    from .paths_voxel import opening_distances
    names = list(dict.fromkeys(ends + inside))
    try:
        d = opening_distances(region, bd_.surfaces, names)
    except Exception:                                    # noqa: BLE001
        return None
    if not d:
        return None
    dist = lambda x: d.get((x, mouths[0]), d.get((mouths[0], x)))
    dd = min(dist(x) for x in inside)
    others = [dist(x) for x in ends if x != mouths[0]]
    return mouths[0] if dd > 0.05 and all(o < FED_RATIO * dd for o in others) else None


def driver_fed_plan(junction_build, b, definition: Definition, region: dict):
    """Rule A on a line space as Tier 1 plans it (the same ends, the same `_driver_fed` test): (drivers, mouth,
    joining) - the drivers as one end (GROUP), the mouth, the other openings joining on the way - or None.
    junction_build: a callable giving a build with region and surface meshes (None: no test)."""
    if not DRIVER_START or junction_build is None:
        return None
    drivers = {d.name for d in definition.driver_like()}
    roles = definition.surface_roles()
    name = region["name"]
    ps = pocket_sides(b, definition)
    joins = [x for x in region["caps"] if ps.get(x, ("", ""))[1] == name]
    ends = [x for x in region["caps"] if x not in drivers and x not in joins and roles.get(x) != "cap"]
    inside = sorted(dn for dn, bd in b.drivers.items() if name in (bd["front"], bd["rear"]))
    if inside and len(ends) == 1 and roles.get(ends[0]) != "termination":   # auto T-junctions left one opening
        fed = auto_t_fed(junction_build, b, definition, name, ends, joins, inside, roles)
        return None if fed is None else (GROUP.join(inside), fed, joins)
    if not inside or len(ends) < 2 or any(b.drivers[dn]["front"] == b.drivers[dn]["rear"] for dn in inside):
        return None
    sp = split_ends(b, definition, region)
    fed = _driver_fed(junction_build, b, name, ends, inside, roles, sp[1] if sp else None)
    return None if fed is None else (GROUP.join(inside), fed, joins + [x for x in ends if x != fed])


def line_refusal(ends: list, inside: list, both: list) -> str:
    """Why a space planned as a line has no two ends (the fallback's reason, in the Log and on the tree)."""
    if both:                                             # 3 or more counted (the user, 13.11): line_refusal_detail
        from .definition import drivers_text
        return f"{drivers_text(both)} {'has' if len(set(both)) == 1 else 'have'} both sides in it and no opening"
    if not ends:                                         # sealed with drivers: a closed line (B-012, sealed_end)
        return "no opening and no driver"
    return f"{len(ends)} ends, a line needs two"


def line_refusal_detail(both: list) -> str:
    """The drivers line_refusal counts, by name (the warning's tooltip); '' when it names them."""
    from .definition import counted_names
    return f"Both sides in it: {t}" if (t := counted_names(sorted(both, key=_num_key))) else ""


def _num_key(n: str):
    head, _, tail = n.rpartition(" ")
    return (head, int(tail)) if tail.isdigit() else (n, 0)


def line_refusal_of(build, definition: Definition, region: dict, detail: bool = False):
    """Why a space set to 1D line cannot be planned as one (as assemble's plan sees it, without meshes), or "":
    the same ends, drivers and pockets; a junction (3+ openings) or one open end always gives two ends. detail:
    (why, the counted drivers by name: line_refusal_detail)."""
    drivers = sorted((d.name for d in definition.driver_like()), key=_num_key)   # a fixed order (a set's varied
    #                                                    with the hash seed: "Driver 2 and Driver 1 have ...")
    roles = definition.surface_roles()
    name = region["name"]
    pockets = pocket_sides(build, definition)
    inside = [dn for dn in drivers if dn in build.drivers and name in (build.drivers[dn]["front"], build.drivers[dn]["rear"])]
    both = [dn for dn in inside if build.drivers[dn]["front"] == build.drivers[dn]["rear"] == name]
    joins = [x for x in region["caps"] if pockets.get(x, ("", ""))[1] == name]
    ends = [x for x in region["caps"] if x not in drivers and x not in joins and roles.get(x) != "cap"]
    term = any(roles.get(x) == "termination" for x in ends)
    if (not ends and inside and not both) or (len(ends) == 1 and not term) or len(ends) == 2 \
            or (len(ends) >= 3 and not term):
        return ("", "") if detail else ""
    why = line_refusal(ends, inside, both)
    return (why, line_refusal_detail(both)) if detail else why


def sealed_end(build, name: str, inside: list) -> str:
    """The driver a sealed line runs to from its deepest dead end (B-012): with one driver that one; with several, the
    outermost along the space's longest axis whose closed end beyond it is shorter. The others lie between it and the
    far dead end, tapped on the line; the short stub beyond it joins the line's last piece."""
    if len(inside) == 1:
        return inside[0]
    inside = sorted(inside, key=_num_key)               # ties: the same driver for Check paths and the run
    reg = build.region(name) or {}
    bb = np.asarray(reg.get("bbox", np.zeros(6)), float)
    k = int(np.argmax(bb[3:] - bb[:3]))

    def at(dn):
        sd = build.surfaces[dn]
        bd = build.drivers.get(dn, {})
        c = sd.get("rear_centre", sd["centre"]) if (sd.get("method") == "faces" and bd.get("front") != name) \
            else sd["centre"]
        return float(np.asarray(c, float)[k])
    lo, hi = min(inside, key=at), max(inside, key=at)
    return lo if at(lo) - bb[k] <= bb[k + 3] - at(hi) else hi


def short_names(names, plural: bool = False) -> str:
    """Numbered names of one kind, short: "Drivers 1-9" (plural) / "Driver 1-9", "Interface 1, 2"; others listed."""
    names = list(names)
    parts = [n.rpartition(" ") for n in names]
    if len(names) > 1 and all(p[0] == parts[0][0] and p[0] and p[2].isdigit() for p in parts):
        nums = sorted(int(p[2]) for p in parts)
        head = parts[0][0] + ("s" if plural else "")
        if len(nums) > 2 and nums == list(range(nums[0], nums[0] + len(nums))):
            return f"{head} {nums[0]}-{nums[-1]}"
        return f"{head} {', '.join(map(str, nums))}"
    return ", ".join(names)


def driver_fed_text(drivers: str, mouth: str, joining) -> str:
    """The reason of a driver-fed line (rule A), as the tree and Check paths show it: "driver-fed line: Drivers 1-9 to
    Mouth, Interface 1, 2 joining"."""
    return f"driver-fed line: {short_names(drivers.split(GROUP), plural=True)} to {mouth}" \
        + (f", {short_names(joining)} joining" if joining else "")


def _into_pocket(build, name: str, srf: str, skip=()) -> bool:
    """`srf` leads from space `name` into a pocket: a space with no other opening and no driver. skip: the parts of
    a whole (B-122) `name` stands for."""
    for r in build.regions:
        if r["name"] != name and r["name"] not in skip and not r["exterior"] and srf in r["caps"]:
            return len(terminal_caps(build, r)) == 1 and not any(r["name"] in (bd.get("front"), bd.get("rear"))
                                                                 for bd in build.drivers.values())
    return False


def junction_plan(build, name: str, ends: list, region: dict | None = None, driver: bool = False):
    """A space with three or more open surfaces as one line: (a, c, side, stubs). a is None for a closed line.

    The line's ends are the two openings farthest apart along the air. In a space with a driver (`driver`), an
    opening into a pocket (a space with no other opening, the large model's four corner pockets of the short channel) is never an end:
    the line runs from the driver's side to the through openings, and the pockets join on the way. With one through
    opening left the space is a closed line to it, from the end the flow finds (the large model's short channel as a line: the driver
    near its closed end, the pockets joining, the exit at the open end); before B12 it ran pocket to pocket, with the
    driver and the exit at one point. Without a driver, closed spaces beyond the ends stay ends (a U fed in the
    middle whose arms end in closed stubs runs arm to arm).
    The other openings join on the way; `stubs` gives each one's distance from the line along the air (routes
    a-x + x-c - a-c, halved; the large model exit's mouth sits about 70 mm below the line between the two arms), m."""
    dead = [x for x in ends if _into_pocket(build, name, x)] if driver else []
    live = [x for x in ends if x not in dead] or list(ends)
    if len(live) == 1:
        return None, live[0], [x for x in ends if x != live[0]], {}
    d = _route_distances(build, ends, region)
    a, c = live if len(live) == 2 else _junction_ends(build, live, region, d)
    side = [x for x in ends if x not in (a, c)]
    stubs = {}
    for x in side if d else ():
        s = (d[(x, a)] + d[(x, c)] - d[(a, c)]) / 2
        if s > STUB_MIN:
            stubs[x] = float(s)
    return a, c, side, stubs


def radiation_spaces(definition: Definition) -> dict:
    """Solid angle (units of pi) per radiating boundary surface: a boundary's "space", a port's "space_a" /
    "space_b" for its ends; 4 (full space) when not given."""
    from .definition import PORT_ENDS, port_end
    out = {}
    for e in definition.of_kind("boundary"):
        if e.params.get("space"):
            out[e.name] = float(e.params["space"])
    for e in definition.of_kind("port"):
        for k in PORT_ENDS:
            if e.params.get(f"space_{k}"):
                out[port_end(e.name, k)] = float(e.params[f"space_{k}"])
    return out


# ---- B-148 (block 4): the open baffle, a path round the board's edge between the two faces of one diaphragm ------
BAFFLE_RAYS = 48                     # directions in the board's plane along which its edge is found
BAFFLE_STEP = 0.015                  # m, the march along each ray (at least the model's diagonal / 100); the last
#                                      crossing refined to BAFFLE_TOL
BAFFLE_TOL = 0.0005
BAFFLE_DEPTH = 0.25                  # m, how far the board's thickness is searched each side of the cut-out's rim


def board_probe(m, c: dict, a_cut: float) -> dict:
    """The board round a diaphragm whose two faces radiate (an open baffle), probed on the open model m
    (StepModel.region_at: None in the solid). Its thickness T along the surface normal next to the cut-out's rim
    (4 rim points, the median), and in its middle plane the distance r(theta) from the surface centre to the board's
    outer edge along BAFFLE_RAYS directions: the last solid point before the model's box, a_cut where there is none.
    Returns dict(T, r, u (the rays' unit vectors, 3D), e1, e2, normal, centre)."""
    n = np.asarray(c["normal"], float)
    n = n / np.linalg.norm(n)
    p0 = np.asarray(c["centre"], float)
    e1 = np.cross(n, [1.0, 0, 0] if abs(n[0]) < 0.9 else [0, 1.0, 0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(n, e1)
    solid = lambda x: m.region_at(x) is None             # noqa: E731
    lo, hi = np.asarray(m.bbox_mm[:3]) * 1e-3, np.asarray(m.bbox_mm[3:]) * 1e-3
    inbox = lambda x: bool(np.all(x >= lo - 1e-9) and np.all(x <= hi + 1e-9))   # noqa: E731
    runs = []
    s_n = np.arange(-BAFFLE_DEPTH, BAFFLE_DEPTH + 1e-9, 0.002)
    for v in (e1, -e1, e2, -e2):                         # the solid across the board just outside the cut-out
        q = p0 + v * (a_cut + 0.003)
        sol = np.array([inbox(q + s * n) and solid(q + s * n) for s in s_n])
        if not sol.any():
            continue
        idx = np.flatnonzero(sol)
        groups = np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1)   # the solid runs; the one at the rim, else
        g = next((g_ for g_ in groups if s_n[g_[0]] <= 0 <= s_n[g_[-1]]), None)
        if g is None:                                     # the nearest
            g = min(groups, key=lambda g_: min(abs(s_n[g_[0]]), abs(s_n[g_[-1]])))
        ends = []
        for i_in, i_out in ((g[0], g[0] - 1), (g[-1], g[-1] + 1)):   # each face of the board to BAFFLE_TOL / 5
            s_in, s_out = s_n[i_in], s_n[i_out] if 0 <= i_out < len(s_n) else s_n[i_in] + (i_out - i_in) * 0.002
            while abs(s_out - s_in) > BAFFLE_TOL / 5:
                x = 0.5 * (s_in + s_out)
                s_in, s_out = (x, s_out) if inbox(q + x * n) and solid(q + x * n) else (s_in, x)
            ends.append(0.5 * (s_in + s_out))
        runs.append((ends[1] - ends[0], 0.5 * (ends[0] + ends[1])))
    if not runs:                                          # no board round it: the diaphragm alone
        k = np.arange(BAFFLE_RAYS) * 2 * np.pi / BAFFLE_RAYS
        u = np.cos(k)[:, None] * e1 + np.sin(k)[:, None] * e2
        return dict(T=0.0, r=np.full(BAFFLE_RAYS, a_cut), u=u, e1=e1, e2=e2, normal=n, centre=p0)
    T = float(np.median([x[0] for x in runs]))
    mid = p0 + n * (float(np.median([x[1] for x in runs])) + 0.00037)   # (off a section plane in the board's middle)
    rs, us = [], []
    step = max(BAFFLE_STEP, float(np.linalg.norm(hi - lo)) / 100)   # at most about 100 steps along a ray
    for kk in range(BAFFLE_RAYS):
        t = 2 * np.pi * kk / BAFFLE_RAYS
        u = np.cos(t) * e1 + np.sin(t) * e2
        s, last = a_cut + 0.003, None
        while inbox(mid + s * u):
            if solid(mid + s * u):
                last = s
            s += step
        if last is None:
            r = a_cut
        else:
            a_, b_ = last, last + step                    # solid at a_, air (or outside the box) at b_
            while b_ - a_ > BAFFLE_TOL:
                x = 0.5 * (a_ + b_)
                a_, b_ = (x, b_) if inbox(mid + x * u) and solid(mid + x * u) else (a_, x)
            r = 0.5 * (a_ + b_)
        rs.append(max(r, a_cut))
        us.append(u)
    return dict(T=T, r=np.asarray(rs), u=np.asarray(us), e1=e1, e2=e2, normal=n, centre=p0)


def dipole_path(probe: dict, a: float, sep: float = 0.0) -> dict:
    """The path D round the board's edge between the two faces of a diaphragm of radius a (B-148). For a thin
    circular board of radius R and a piston at x, the low-frequency far field of the pair is that of two monopoles
    D = (4 / pi) sqrt(R^2 - |x|^2) apart: reciprocity with Lamb's disk in a uniform stream, whose potential jumps by
    (4 / pi) U sqrt(R^2 - r^2) across it. sqrt(R^2 - |x|^2) is the geometric mean of the two chords from x to the edge
    in any direction, so for any board: (4 / pi) times the mean over directions of sqrt(r(theta) r(theta + pi)),
    averaged over the diaphragm (24 points of equal area; a centred piston of radius a on a disk:
    (8 / 3) (R^3 - (R^2 - a^2)^1.5) / (pi a^2)). The board's thickness T adds to the path, less the faces' own
    separation sep along the normal. Returns dict(D, R (the mean edge distance from the centre), T, D_thin)."""
    r, u = np.asarray(probe["r"], float), np.asarray(probe["u"], float)
    e1, e2 = probe["e1"], probe["e2"]
    P = np.column_stack([r * (u @ e1), r * (u @ e2)])    # the outline in the board's plane, about the surface centre
    E = np.roll(P, -1, axis=0) - P
    pts = [rho * np.array([np.cos(t), np.sin(t)]) for i in range(3) for rho in [a * np.sqrt((i + 0.5) / 3)]
           for t in (np.arange(8) + 0.5 * (i % 2)) * np.pi / 4]   # 3 rings of equal area, 8 points each
    nd = len(r) // 2
    th = np.arange(nd) * np.pi / nd
    dirs = np.column_stack([np.cos(th), np.sin(th)])

    def chord(x, d):                                     # distance from x along d to the outline (nearest crossing)
        cr = lambda a_, b_: a_[..., 0] * b_[..., 1] - a_[..., 1] * b_[..., 0]   # noqa: E731
        den = cr(d[None], E)
        with np.errstate(divide="ignore", invalid="ignore"):
            t = cr(P - x, E) / den
            s = cr(P - x, d[None]) / den
        ok = (np.abs(den) > 1e-15) & (s >= -1e-9) & (s <= 1 + 1e-9) & (t > 0)
        return float(np.min(t[ok])) if ok.any() else 0.0
    g = [float(np.mean([np.sqrt(chord(x, d) * chord(x, -d)) for d in dirs])) for x in pts]
    D_thin = 4 / np.pi * float(np.mean(g))
    T = float(probe.get("T", 0.0))
    return dict(D=D_thin + max(T - sep, 0.0), R=float(np.mean(r)), T=T, D_thin=D_thin)


def open_baffles(step_path, definition: Definition, b, radiators: dict, held=()) -> dict:
    """B-148: each driver or passive radiator whose two faces radiate to the outside (both its sides a radiator) gets
    the path round its board's edge (board_probe, dipole_path) on both radiators: "normal" (the face's outward
    normal) and "path" (Radiator.normal, Radiator.path). Probed on the run's own model while Gmsh holds it, else on
    the STEP opened for it. Returns {name: dict(D, R, T, D_thin)}."""
    dip = [d for d in definition.driver_like() if f"{d.name}:front" in radiators and f"{d.name}:rear" in radiators]
    if not dip:
        return {}
    mm = next((h.current() for h in held if h.current() is not None), None)
    opened = None if mm is not None else _open(step_path, definition)
    mm = mm if mm is not None else opened[0]
    out = {}
    try:
        for d in dip:
            c = b.surfaces[d.name]
            sh = c.get("shape") or {}
            a_cut = max(0.5 * float(sh.get("long") or 0.0), 0.5 * float(sh.get("short") or 0.0),
                        float(np.sqrt(c["area"] / np.pi)))
            Sd = float(b.drivers[d.name].get("Sd") or c["area"])
            sign = 1 if c.get("method") == "faces" else d.params.get("front_sign", 1)
            nf = np.asarray(c["normal"], float) * sign
            nf = nf / np.linalg.norm(nf)
            nr = np.asarray(c.get("rear_normal", -nf), float)
            sep = abs(float(nf @ (np.asarray(c["centre"], float) - np.asarray(c.get("rear_centre", c["centre"]), float))))
            rec = dipole_path(board_probe(mm, c, a_cut), float(np.sqrt(Sd / np.pi)), sep)
            radiators[f"{d.name}:front"].update(normal=nf.tolist(), path=rec["D"])
            radiators[f"{d.name}:rear"].update(normal=(nr / np.linalg.norm(nr)).tolist(), path=rec["D"])
            out[d.name] = rec
    finally:
        if opened is not None:
            _close(opened)
    return out


def geometry_key(definition: Definition, settings: Tier1Settings) -> str:
    """What the geometric part of Tier 1 depends on: surfaces, motor proxies, region models, mesh settings.
    Driver T/S parameters, voltages, floors and ears are left out (they only change the network)."""
    d = definition.to_dict()
    d.pop("signal", None)                                # the DSP chain only weights the drivers' solutions, except
    band = band_tops(definition)                         # the band tops the kind rule reads (B-013): an octave
    if band:                                             # ladder, so the key changes only when a low-pass crosses a
        d["band"] = sorted(band.items())                 # step (crossover edits stay live within it)
    d["region_models"] = [dict(caps=r["caps"], model=r.get("model")) for r in d.get("region_models", []) if r.get("model")]
    cover = settings.whole_t2 is not None or bool(settings.fem_whole)   # spaces the FEM covers: a port keeps its
    for e in d["elements"]:                                              # bore's Tier 1 line (fem_covered, port_bores)
        if cover and e["kind"] == "port":
            e["params"]["qp_line"] = True
        if e["kind"] in ("driver", "passive_radiator"):
            kept = {k: v for k, v in e["params"].items() if k in ("surface", "motor", "front_sign")}
            if (e["params"].get("driver") or {}).get("sealed_rear"):
                kept["sealed_rear"] = True               # (the driver's parameter: no rear, no motor proxy)
            e["params"] = kept
        elif e["kind"] in ("boundary", "port"):          # radiation space and port loss only change the network
            e["params"] = {k: v for k, v in e["params"].items() if not (k.startswith("space") or k == "QP")}
    d["elements"] = [e for e in d["elements"] if e["kind"] in ("boundary", "driver", "passive_radiator", "port", "brace")]
    d.pop("region_names", None)
    d.pop("up_axis", None)                               # views and polar planes only
    st = {k: v for k, v in settings.__dict__.items() if k not in ("workers", "symmetry")   # same result either way
          and not (k == "fem_whole" and not v) and not (k == "whole_t2" and v is None)}
    if st.get("whole_t2") is not None:
        st["whole_t2"] = sorted(st["whole_t2"])
    return json.dumps(dict(d=d, s=st), sort_keys=True, default=float)


_OPENED = [0.0]                      # seconds this process spent in _open (a job's share: _opening)


def _open(step_path, definition, lean: bool = False):
    """The STEP opened and the air built (m, build, None). lean: for a job's mesh only. The build then leaves out
    what only the run's own build needs: the inside spaces' boundaries (inside_air_masses) and the probing of each
    driver's recess (B-056). Neither changes the model, so the meshes are the same, node for node (FINAL: 3.1-3.7 s
    against 7.3-7.8 s per job). step_path a built air (built_air.write, block L): the run's build read back, no
    build at all (a second large model: 8 s per job before)."""
    t0 = time.time()
    from .built_air import is_built, open_built, step_of
    if is_built(step_path):                              # block L: the run's own build, read back (built_air)
        got = open_built(step_path, definition)
        if got is not None:
            if not lean:
                inside_boundaries(*got)
            _OPENED[0] += time.time() - t0
            return got[0], got[1], None
        step_path = step_of(step_path)
    m = StepModel(step_path).__enter__()
    if lean:
        from . import definition as _dm
        probe = getattr(_dm, "_recess", None)            # (a job never reads the build's recess)
        if probe is not None:
            _dm._recess = lambda *a, **k: (0.0, 0.0)
        try:
            b = construct(m, definition, display=False)
        finally:
            if probe is not None:
                _dm._recess = probe
    else:
        b = construct(m, definition, display=False)
        inside_boundaries(m, b)
    _OPENED[0] += time.time() - t0
    return m, b, None


def _opening(fn, *args):
    """(fn(*args), the seconds it spent opening the STEP): a job's fixed cost, apart from its meshing (B-105)."""
    t0 = _OPENED[0]
    return fn(*args), _OPENED[0] - t0


def inside_boundaries(m, b) -> None:
    """The outward boundary triangles of each inside space a driver (or passive radiator) face opens into, while the
    model is open (StepModel.region_boundary): inside_air_masses takes a chamber's section profile along the driver
    axis from them. Stored in b.inside[region] with the seconds it took; dict(error) when the space could not be
    meshed or oriented (the chamber face then falls back to the bounding box). B-122: also every space joined to such
    a space through interfaces, so a chamber split by interfaces is profiled whole (_whole_chamber)."""
    order = [reg for bd in b.drivers.values() for reg in (bd.get("front"), bd.get("rear")) if reg]
    adj = {}
    for c in b.surfaces.values():                        # the spaces interfaces join (the wholes' superset)
        if c.get("role") == "interface" and c.get("plus") != c.get("minus"):
            adj.setdefault(c.get("plus"), []).append(c.get("minus"))
            adj.setdefault(c.get("minus"), []).append(c.get("plus"))
    k = 0
    while k < len(order):
        order += [x for x in adj.get(order[k], ()) if x not in order and x != "Exterior"]
        k += 1
    for reg in order:
        r = b.region(reg) if reg else None
        if r is None or r["exterior"] or r["volume"] < 1e-5 or reg in b.inside:
            continue
        t0 = time.perf_counter()
        try:
            out = m.region_boundary(int(r["tag"]), loose=True)
        except Exception as e:                           # noqa: BLE001 - the bounding box instead (noted)
            out = dict(error=f"{type(e).__name__}: {e}")
        if out and out.get("loose"):                     # B-091: sliver faces left out. A chamber keeps the closed
            out = dict(error="boundary not closed or not oriented", loose_mesh=out)   # rule. recess_neck reads it
        b.inside[reg] = dict(out or dict(error="boundary not closed or not oriented"),
                             seconds=time.perf_counter() - t0)


def lumped_or_fem_chamber(r) -> bool:
    """A space a line entering it takes an entry correction from (entry_length): a lumped chamber, or a Tier 2 space
    whose Tier 1 kind is a chamber. The correction always sits on the line's profile (end mass), once; at the FEM
    frequencies engine.tier2 decides who holds that end (the entry rule, tier2._port_end_fem): the FEM's own flow
    (line and chamber in one FEM component: the line gated), Tier 1's correction in place of the FEM terminal's
    uniform-velocity end mass (a Tier 1 line at a one-space component, B-065), or the FEM's end mass with the
    correction taken off (a component of several spaces), or, a Tier 2 line at a lumped chamber, the correction in
    series with the line's FEM terminal; outside the FEM range the lumped fallback uses it as plain Tier 1 does
    (B-085)."""
    return r is not None and (r.kind == "chamber" or (r.kind == "tier2" and r.info.get("tier1_kind") == "chamber"))


def _close(opened):
    """The build of an _open, its model closed."""
    opened[0].__exit__(None, None, None)
    return opened[1]


def _line_profile(step_path, definition, line: str, a: str | None, b_: str, s: Tier1Settings, exempt=(), walls=None,
                  lean: bool = False, solve=None):
    """Extraction of a line region from surface a (phi = 0) to surface b (phi = 1), or - a = None - a closed line
    from its closed end to b (`extraction.closed_extraction`): on a 2D section when the line is an extrusion along
    z, x or y (`StepModel.region_extrusion`), else in 3D. A 2.5D attempt that fails falls back to 3D. Returns
    (result, how) with how = dict(ok, height, span, axis, reason, note). It opens the STEP itself (lean: _open).
    A job's 2.5D section is meshed on the run's own build instead (_line_section). solve(md, depth): another solve of
    the same mesh in place of the extraction (_branch_job's mouth as a piston)."""
    ends, parts = _line_ends(a, b_)
    run = solve or (lambda md_, depth=1.0: _extract(md_, a, b_, s, walls, depth))
    m, b, _ = _open(step_path, definition, lean)
    note = ""
    touched = False                                      # the 2.5D attempt changed the model: opened again for 3D
    try:
        how = _section_plan(m, line, parts, exempt, walls or ())
        if how["ok"]:
            touched = True
            md = _section_mesh(m, line, how, parts, s, walls)
            return run(_grouped(md, ends), how["height"]), how
    except Exception as ex:                              # noqa: BLE001 - retried in 3D below
        note = SECTION_FAILED.format(ex)
        how = dict(ok=False, height=None, span=None, axis=None, reason=note)
    finally:
        if touched:
            m.__exit__(None, None, None)
    if touched:                                          # (no extrusion found: the model is as opened, B-105)
        m, b, _ = _open(step_path, definition, lean)
    try:
        md, h = _volume_mesh(m, line, parts, s, walls)
        res = run(_grouped(md, ends))
    finally:
        m.__exit__(None, None, None)
    return res, dict(how, ok=False, height=None, note=note, h=h)


SECTION_FAILED = "measured in 3D because the 2.5D section failed. Error: {}"


def _line_ends(a, b_):
    """The line's end surfaces, and their parts: a group end (GROUP-joined) has its surfaces meshed, then one facet
    set (_grouped)."""
    ends = [x for x in (a, b_) if x is not None]
    return ends, [y for x in ends for y in x.split(GROUP)]


def _grouped(md, ends):
    for x in ends:
        if GROUP in x:
            md.facets[x] = np.unique(np.concatenate([md.facets[y] for y in x.split(GROUP) if y in md.facets]))
    return md


def _section_plan(m, line: str, parts, exempt, walls=()) -> dict:
    """Whether the line is an extrusion along z, x or y, tried in that order: region_extrusion's answer with its axis.
    A line measured as a whole ("Air 1 + Air 2", B-135): every part an extrusion along that axis over the same span.
    A body in the line (a motor proxy, StepModel.inner_bodies) keeps the section, a tapped horn's too (B-308: its
    faces' near field solved on the section, near_field_section_solves). The drivers' cut-out bores (cutout_bores) go
    with the plan, walls naming the diaphragms inside the line."""
    vols = [m.regions[x].tag for x in ([line] if line in m.regions else line.split(GROUP))]
    tries = []
    for k in (2, 0, 1):
        ts = [m.region_extrusion(v, k, ends=parts, exempt=exempt) for v in vols]
        bad = next((t for t in ts if not t["ok"]), None)
        if bad is None and len({tuple(t["span"]) for t in ts}) > 1:
            bad = dict(ts[0], ok=False, height=None, span=None,
                       reason=f"the parts of the line span different heights along {'xyz'[k]}")
        tries.append(bad or ts[0])
    k = next((i for i, t in zip((2, 0, 1), tries) if t["ok"]), None)
    if k is None:
        return dict(tries[0], axis=None)
    bores = [dict(b, wall=b["cap"] in (walls or ())) for v in vols for b in m.cutout_bores(v, exempt, k)]
    return dict(tries[(2, 0, 1).index(k)], axis=k, bores=bores)


def _section_mesh(m, line: str, how: dict, parts, s: Tier1Settings, walls, keep: bool = False):
    """The 2.5D section's mesh of a line. A body inside it (how["bodies"], a motor proxy) is meshed as air, and each
    triangle carries the share of the depth its air keeps (section_thickness)."""
    k = how["axis"]
    z0, z1 = how["span"]
    bodies = how.get("bodies") or []
    hs = section_h(s, (_region_volume(m, [line]) + sum(np.pi * b["radius"] ** 2 * b["length"] for b in bodies))
                   / max(float(how.get("height") or (z1 - z0) * 1e-3), 1e-3))
    phase(f"2.5D section mesh along {'xyz'[k]}, {hs * 1e3:.1f} mm")
    bores = how.get("bores") or []
    slabs = [dict(b, slab=True) for b in bores if not b.get("wall") and abs(b["axis"][k]) < 0.5]   # (a diaphragm's
    #                                                    bore: its notch, if any. A bore along the axis: its depth)
    md = mesh_section(m, [line], k, (z0 + z1) / 2 * 1e-3, hs, caps=parts, walls=list(walls or {}), keep=keep,
                      fill=bodies + slabs)
    if bodies or bores:
        md.stats["thickness"] = section_thickness(md.mesh, k, float(how["height"]), bodies, bores,
                                                  (z0 * 1e-3, z1 * 1e-3))
    md.stats["section"] = dict(axis=int(k), z0=float(z0) * 1e-3, height=float(how["height"]), bodies=bodies,
                               bores=bores)
    phase(f"mesh of {md.mesh.nelements:,} triangles")
    return md


def body_chord(Q, k: int, body: dict) -> np.ndarray:
    """The length [m] along axis k through each point Q (n, 3) that lies in a cylinder body (start, axis, radius,
    length; m): the line through Q parallel to k against the cylinder's side and its two ends."""
    lo, hi = body_interval(Q, k, body)
    return np.maximum(hi - lo, 0.0)


def body_interval(Q, k: int, body: dict) -> tuple[np.ndarray, np.ndarray]:
    """(lo, hi): where the line through each point Q (n, 3) parallel to axis k enters and leaves a cylinder body, as
    the distance along k from Q [m]. hi < lo where it misses the body."""
    P, a = np.asarray(body["start"], float), np.asarray(body["axis"], float)
    a = a / np.linalg.norm(a)
    r, L = float(body["radius"]), float(body["length"])
    d = np.asarray(Q, float) - P
    da = d @ a
    p0 = d - np.outer(da, a)
    ak = a[k]
    big = 1e9
    lo, hi = np.full(len(d), -big), np.full(len(d), big)
    if abs(ak) > 1e-12:                                 # between the two ends
        t1, t2 = -da / ak, (L - da) / ak
        lo, hi = np.maximum(lo, np.minimum(t1, t2)), np.minimum(hi, np.maximum(t1, t2))
    else:
        out = (da < 0) | (da > L)
        hi[out] = -big
    c2 = 1.0 - ak * ak                                  # inside the side: c2 t^2 + 2 p0_k t + |p0|^2 - r^2 <= 0
    q = np.einsum("ij,ij->i", p0, p0) - r * r
    if c2 > 1e-12:
        disc = p0[:, k] ** 2 - c2 * q
        ok = disc >= 0
        sq = np.sqrt(np.where(ok, disc, 0.0))
        lo = np.where(ok, np.maximum(lo, (-p0[:, k] - sq) / c2), lo)
        hi = np.where(ok, np.minimum(hi, (-p0[:, k] + sq) / c2), -big)
    else:
        hi[q > 0] = -big
    return lo, hi


SECTION_SAMPLES = 4                  # each triangle's thickness: the mean over its 4 x 4 sub-triangles' centres
THICK_MIN = 0.05                     # the least share of the depth a triangle keeps (a guard: inner_bodies keeps a
#                                      body under 90 % of the height)


def bore_chord(Q, k: int, bore: dict, span) -> tuple[np.ndarray, np.ndarray]:
    """(inside, chord [m]) of points Q (n, 3) against a cut-out bore (start, axis, radius, length; m) whose axis lies in
    the section plane: inside its slab on the section (0 <= along <= length, |lateral| <= radius) and the bore's air
    along axis k through Q, within the span (z0, z1)."""
    P, a = np.asarray(bore["start"], float), np.asarray(bore["axis"], float)
    a = a / np.linalg.norm(a)
    e = np.zeros(3)
    e[k] = 1.0
    t = np.cross(a, e)
    t = t / (np.linalg.norm(t) or 1.0)
    d = np.asarray(Q, float) - P
    d[:, k] = 0.0
    r, L = float(bore["radius"]), float(bore["length"])
    along, lat = d @ a, d @ t
    inside = (along >= -1e-6) & (along <= L + 1e-6) & (np.abs(lat) <= r + 1e-6)
    h = np.sqrt(np.clip(r * r - lat * lat, 0.0, None))
    zc = P[k]
    chord = np.clip(zc + h, span[0], span[1]) - np.clip(zc - h, span[0], span[1])
    return inside, np.where(inside, chord, 0.0)


def section_thickness(mesh, k: int, height: float, bodies, bores=(), span=None) -> np.ndarray:
    """Each triangle's share of the 2.5D section's depth `height` [m] that is air: 1 less the bodies' chords along the
    extrusion axis k (body_chord), averaged over the triangle. Each body's sum is scaled to its exact volume, so
    the section holds the space's air to the litre. B-308: in a driver's cut-out bore (bores, cutout_bores) the
    share is the bore's chord along k over the depth. The section shows the bore as a slot across the whole depth,
    the build has a cylinder: Othorn's 508 mm cut-out, 18 mm deep, 1.6 L too much on its section before."""
    n = SECTION_SAMPLES
    ij = [(i, j) for i in range(n) for j in range(n - i)]
    bary = [((i + 1 / 3) / n, (j + 1 / 3) / n) for i, j in ij] + \
        [((i + 2 / 3) / n, (j + 2 / 3) / n) for i, j in ij if i + j < n - 1]
    X = mesh.p[:, mesh.t]                               # (2, 3, ne)
    ax = [i for i in range(3) if i != k]
    area = 0.5 * np.abs((X[0, 1] - X[0, 0]) * (X[1, 2] - X[1, 0]) - (X[0, 2] - X[0, 0]) * (X[1, 1] - X[1, 0]))
    blocked = np.zeros(mesh.nelements)
    for b in bodies:
        c = np.zeros(mesh.nelements)
        for u, v in bary:
            pt = X[:, 0] + u * (X[:, 1] - X[:, 0]) + v * (X[:, 2] - X[:, 0])
            Q = np.zeros((mesh.nelements, 3))
            Q[:, ax[0]], Q[:, ax[1]] = pt[0], pt[1]
            c += body_chord(Q, k, b)
        c /= len(bary)
        vol = float(c @ area)
        if vol > 0:
            c *= np.pi * b["radius"] ** 2 * b["length"] / vol
        blocked += c
    for b in bores or ():
        c = np.zeros(mesh.nelements)
        axial = abs(float(b["axis"][k])) > 0.5           # a bore along the axis, beyond the span: depth added on
        for u, v in bary:                                # the cut-out's disc
            pt = X[:, 0] + u * (X[:, 1] - X[:, 0]) + v * (X[:, 2] - X[:, 0])
            Q = np.zeros((mesh.nelements, 3))
            Q[:, ax[0]], Q[:, ax[1]] = pt[0], pt[1]
            if axial:
                d = Q[:, ax] - np.asarray(b["start"], float)[ax]
                c -= np.where(np.hypot(d[:, 0], d[:, 1]) <= float(b["radius"]), float(b["length"]), 0.0)
                continue
            inside, ch = bore_chord(Q, k, b, span if span is not None else (-np.inf, np.inf))
            c += np.where(inside, height - ch, 0.0)
        blocked += c / len(bary)
    return np.maximum(1.0 - blocked / max(height, 1e-9), THICK_MIN)


def _volume_mesh(m, line: str, parts, s: Tier1Settings, walls):
    """The 3D mesh of a line, and its smallest cell size."""
    h, refine = _line_mesh_size(m, line, parts, s)
    phase(f"3D mesh {h * 1e3:.0f} mm" + (f", {min(x for _, x in refine) * 1e3:.0f} mm at narrow ends" if refine else ""))
    md = mesh_regions(m, [line], h, caps=parts, walls=list(walls or {}), refine=refine)
    from .paths import close_seams                       # B-207: a CAD seam's cells span it wall to wall and the
    md = close_seams(md, h)                              # line's flow passed through it, as Check paths' did
    phase(f"{md.mesh.nelements:,} mesh cells")
    return md, min([h] + [x for _, x in refine])


def _extract(md, a, b_, s: Tier1Settings, walls, depth: float = 1.0):
    if a is None:
        return closed_extraction(md, b_, order=s.order, depth=depth, walls=walls)
    return laplace_extraction(md, a, b_, order=s.order, depth=depth, walls=walls)


STANDARD_SECONDS = 45.0              # the program mesh: a job's time by the default rates (extract_jobs.DEFAULT_RATES,
#                                      this container, one process, cells^SIZE_EXP) with its near-field solves at most
#                                      this; never finer than the least sizes (resolved). Deterministic (not this
#                                      computer's rates): the job keys stay. TH2's line 20 -> 24 mm (20 mm: 89 s here).
BRANCH_COST = 2.5                    # a junction-flow job (_branch_job: the mouth as a piston, the siblings) against a
#                                      plain extraction of the same mesh (6x6.5: 104 s against a 37 s solve + 12 s mesh)
_JOB_COST = [1.0]                    # the cost factor of the job this process runs (near_cost, BRANCH_COST): line_h


def budget_cells(kind: str, cost: float = 1.0) -> float:
    """The most cells (extract_jobs.job_cells) a job of `kind` may have: its predicted time, cells / rate
    x size_factor(cells) x cost, at STANDARD_SECONDS."""
    from .extract_jobs import DEFAULT_RATES, REF_CELLS, SIZE_EXP
    return (STANDARD_SECONDS * DEFAULT_RATES[kind] * REF_CELLS ** (SIZE_EXP - 1.0) / max(float(cost), 1.0)) \
        ** (1.0 / SIZE_EXP)


def line_h(s: Tier1Settings, volume: float, cost: float | None = None) -> tuple[float, float]:
    """(h, cells across a narrow end) of a 3D line of this volume [m^3] (s: the resolved settings): their h_volume,
    coarser where the job with its cost factor (near_cost of the driver faces tapped on it, BRANCH_COST; default: this
    process's job, _JOB_COST) would take longer than STANDARD_SECONDS (budget_cells; cells_estimate 6 V / h^3)."""
    c = budget_cells("line3d", _JOB_COST[0] if cost is None else cost)
    h = max(float(s.h_volume), (6.0 * max(float(volume), 0.0) / c) ** (1 / 3))
    return h, float(s.cells_across)


def section_h(s: Tier1Settings, area: float) -> float:
    """The 2.5D section's cell size for a section of this area [m^2] (s: the resolved settings): their h_section,
    coarser where the section's job would take longer than STANDARD_SECONDS (2 A / h^2 triangles)."""
    return max(float(s.h_section), float(np.sqrt(2.0 * max(float(area), 0.0) / budget_cells("section"))))


def entry_h(s: Tier1Settings, volume: float) -> float:
    """The entry correction's cell size for a chamber and line of this volume [m^3] (s: the resolved settings): their
    h_entry, coarser where the job would take longer than STANDARD_SECONDS (job_cells: 18 V / h^3)."""
    return max(float(s.h_entry), (18.0 * max(float(volume), 0.0) / budget_cells("entry")) ** (1 / 3))


def job_size(kind: str, s: Tier1Settings, volume: float, height: float | None = None, cost: float = 1.0) -> float:
    """A job's cells as extract_jobs.job_cells counts them, at the size the job meshes with (line_h, section_h,
    entry_h): the estimate and the timing records alike (B-205, B-206: a job's own size). cost: a 3D line's factor
    (near_cost, BRANCH_COST)."""
    from .extract_jobs import job_cells
    if kind == "section":
        return job_cells(kind, volume, section_h(s, volume / max(float(height or 0.1), 1e-3)), height)
    if kind == "entry":
        return job_cells(kind, volume, entry_h(s, volume))
    return job_cells(kind, volume, line_h(s, volume, cost)[0])


def section_flags(step_path, definition, items) -> dict:
    """B-206: {line: whether its 2.5D section holds} for the planned lines items [(line, a, c, exempt)], on one build
    (the run's own test, _section_plan; a line that is no extrusion runs in 3D whatever the model's extrusion says).
    Kept in the memo per STEP, definition and items: the estimate of the next run reads it."""
    from .memo import memo
    items = [(ln, a, c, list(ex)) for ln, a, c, ex in items]

    def run():
        out = {}
        with StepModel(str(step_path)) as m:
            b = construct(m, definition, display=False)
            for ln, a, c, ex in items:
                mem = ln.split(GROUP)
                both = [dn for dn, bd in b.drivers.items() if bd.get("front") in mem and bd.get("rear") in mem]
                try:
                    out[ln] = bool(_section_plan(m, ln, _line_ends(a, c)[1], ex, both)["ok"])
                except Exception:                    # noqa: BLE001 - 3D then, as the run would
                    out[ln] = False
        return out
    return memo("section-flags", step_path, (definition.build_json(), items, PATH_METHOD), run)


PATH_METHOD = {"2D": 3, "3D": 1}     # B-311: each measurement path's method. The path a line takes (_line_paths) and
#                                      its method's number are hashed into the line and branch job keys: a line that
#                                      moves to the other path, or whose path's method changes, is measured again once.
#                                      2D 2: a body inside the line keeps it on the section, depth-weighted (2.12).
#                                      2D 3: B-308 / B-310, a cut-out bore keeps its cylinder's air, a body's 3D mass
#                                      in the flow, a tapped horn with its motor on the section


def _line_paths(step_path, definition, plans: dict, jm) -> dict:
    """B-311: {line: "2D" or "3D"}, the path each planned line is measured on, by the job's own test (_section_plan).
    On the run's kept build when there is one, else on one build (section_flags, kept in the memo)."""
    m = jm.model() if jm is not None else None
    if m is None:
        flags = section_flags(step_path, definition, [(ln, p["a"], p["c"], sorted(p["taps"])) for ln, p in plans.items()])
    else:
        flags = {}
        for ln, p in plans.items():
            try:
                flags[ln] = bool(_section_plan(m, ln, _line_ends(p["a"], p["c"])[1], sorted(p["taps"]),
                                               list(p["walls"]))["ok"])
            except Exception:                        # noqa: BLE001 - 3D then, as the job would
                flags[ln] = False
    return {ln: "2D" if flags.get(ln) else "3D" for ln in plans}


def _region_volume(m, names) -> float:
    """The air volume [m^3] of these regions of an open model."""
    return float(sum(m.occ.getMass(3, m.regions[n].tag) for n in names if n in m.regions)) * 1e-9


def _line_mesh_size(m, line: str, caps, s: Tier1Settings) -> tuple[float, list]:
    """3D cell size for a line: the setting (line_h: by the line's volume), and finer near a narrow end
    only - the hydraulic diameter 4 A / P of that end divided by the cells across (a 42 mm port gets 5 mm cells there,
    not 10 mm). Returns (h, refine) with refine = [(cap, size)] for `meshing.mesh_regions`; a narrow end no longer
    sizes the whole line."""
    import gmsh
    h, across = line_h(s, _region_volume(m, [line]))
    refine = []
    for c in caps:
        cap = m.caps.get(c)
        if cap is None:
            continue
        faces = cap_faces(cap)
        P = sum(m.occ.getMass(1, abs(e)) for f in faces for _, e in gmsh.model.getBoundary([(2, f)], oriented=False))
        if P > 0:
            hl = max(4 * cap.area / (P * 1e-3) / across, s.h_min)
            if hl < h:
                refine.append((c, float(hl)))
    return float(h), refine


def _phi_at(res, point) -> float:
    """Potential (0 at end a, 1 at end b) of a line's Laplace solution at a point (m; in the section plane for a
    2.5D extraction): interpolated in the element containing it, else the mean over the nearest vertices."""
    p = np.asarray(point, float)
    P = res.mesh.p
    q = np.delete(p, getattr(res, "axis", 2)) if P.shape[0] == 2 else p
    try:
        from skfem import Basis, ElementTetP1, ElementTriP1
        b = Basis(res.mesh, ElementTriP1() if P.shape[0] == 2 else ElementTetP1())
        return float(np.clip((b.probes(q[:, None]) @ res.phi)[0], 0.0, 1.0))
    except Exception:                                    # noqa: BLE001 - outside the mesh: nearest vertices
        d = np.linalg.norm(P - q[:, None], axis=0)
        near = np.argsort(d)[:8]
        return float(np.clip(np.mean(res.phi[near]), 0.0, 1.0))


def _sub_profile(prof, k0: int, k1: int):
    """Segments k0..k1-1 of an area profile; the entry mass stays at the start, the exit mass at the end."""
    from .duct import AreaProfile
    sl = slice(k0, k1)
    return AreaProfile(prof.dx[sl], prof.S[sl], None if prof.P is None else prof.P[sl],
                       None if prof.extra_volume is None else prof.extra_volume[sl],
                       prof.entry_mass if k0 == 0 else 0.0, dict(prof.meta),
                       prof.exit_mass if k1 == len(prof.S) else 0.0)


CHORD_FIX = _os.environ.get("SOLIDWAVES_T1_CHORD", "1") != "0"   # B-152: a line's measured areas and flux times the build's
CHORD_MAX = 0.06                     # volume over its mesh's (chord_corrected), where they differ by at most this share


def chord_corrected(rec, volume: float):
    """B-152: a line's extraction record with its areas, flux and volumes times k = V_build / V_mesh. The line mesh is
    straight-sided, so a curved wall's polygon holds less air than the CAD (the chordal error): a round port's area,
    and with it rho / Q, follow the cells round the bore. Bandpass_box's ports, r 35 / 40 mm: the area 3.7 / 3.2 % low
    at coarse, 0.9 % at fine, the inertance +3.0 / +2.6 and +0.8 / +0.7 %; corrected, both qualities give 46.77 / 35.81
    kg/m^4, the closed form rho L / (pi r^2). The lengths (x = S dphi / Q) and taps are unchanged, a flat-walled line
    has k = 1. A k off by more than CHORD_MAX is not a chord (the record left as it is). SOLIDWAVES_T1_CHORD=0: as before."""
    if not CHORD_FIX or not volume or not getattr(rec, "V", 0.0):
        return rec
    k = float(volume) / float(rec.V)
    if abs(k - 1) < 1e-9 or abs(k - 1) > CHORD_MAX:
        return rec
    from dataclasses import replace
    return replace(rec, S=np.asarray(rec.S) * k, Q=rec.Q * k, V=rec.V * k, area_a=rec.area_a * k,
                   area_b=rec.area_b * k, V1D=rec.V1D * k, vol_bins=np.asarray(rec.vol_bins) * k,
                   how=dict(rec.how, chord=k))


WHOLE_LINES = _os.environ.get("SOLIDWAVES_T1_WHOLE_LINES", "1") != "0"   # B-135: a line cut across by plain interfaces
#                                      measured once as a whole; 0: each part on its own, as before 21.11


def line_chains(b, definition: Definition, plans: dict, regions: dict) -> list[dict]:
    """B-135: the lines a whole of parts joined by plain interfaces makes (wholes), to be measured once over the parts'
    air together and split at the interfaces, as the undivided line is measured. Before, each part was measured on
    its own with its interface as an end of one potential: FLH_basic cut across its horn, the driver part 723 mm and
    the mouth part 687 mm long against 1541 mm undivided, the first |Ze| maximum +3.5 %.
    A whole qualifies when its parts are all lines in a row (each interface between two of them, one between a pair),
    each part planned from its interface(s) to its interface(s) and the two end parts each to one outer end, the two
    outer ends not pieces of one surface (a cut along a line through its mouth: the parts stay side by side, warned
    by assistant.interface_checks). Not with a Tier 2 part, a stub, a branch joining a part (its junction is the
    part's, B-088) or a diaphragm with its sides in two parts. Any other whole keeps its parts' own measurements (a
    part with the interface tapped on its way: a T, as before).
    Returns [dict(name, members in order from end a, inner interfaces in that order, plan)]: the plan as a line's
    (a, c, taps, both, walls, tap_points, ch, ch_b, closed, stubs) for the whole, with members, inner, inner_sig (the
    interfaces' places, for the job key) and owners (tap -> its part)."""
    from .definition import surface_parent
    drivers = {d.name for d in definition.driver_like()}
    roles = definition.surface_roles()
    bds = getattr(b, "drivers", None) or {}
    out = []
    for ms, inner in wholes(b, definition):
        if len(ms) < 2 or any(x not in plans for x in ms):
            continue
        if any(regions[x].info.get("tier2") or plans[x].get("stubs") for x in ms):
            continue
        ends_elsewhere = {e for y, q in plans.items() if y not in ms for e in (q["a"], q["c"]) if e is not None}
        if any(t in ends_elsewhere for x in ms for t in plans[x]["tap_points"]):
            continue
        if any(bd.get("front") in ms and bd.get("rear") in ms and bd.get("front") != bd.get("rear")
               for bd in bds.values()):
            continue
        adj, pairs = {x: [] for x in ms}, set()
        for i in inner:
            c = b.surfaces[i]
            pair = frozenset((c["plus"], c["minus"]))
            if pair in pairs:                            # two surfaces between one pair: a ring, not a row
                adj = None
                break
            pairs.add(pair)
            adj[c["plus"]].append((i, c["minus"]))
            adj[c["minus"]].append((i, c["plus"]))
        if adj is None or len(inner) != len(ms) - 1 or any(len(v) > 2 for v in adj.values()):
            continue
        tips = [x for x in ms if len(adj[x]) == 1]
        if len(tips) != 2:
            continue
        order, ifs = [tips[0]], []
        while len(order) < len(ms):
            nxt = [(i, y) for i, y in adj[order[-1]] if y not in order]
            if len(nxt) != 1:
                break
            ifs.append(nxt[0][0])
            order.append(nxt[0][1])
        if len(order) != len(ms):
            continue
        outer, fits = [], True
        for k, x in enumerate(order):                    # each part's own plan runs between its places in the row
            want = ({ifs[k - 1]} if k else set()) | ({ifs[k]} if k < len(ifs) else set())
            got = [plans[x]["a"], plans[x]["c"]]
            rest = [e for e in got if e not in want]
            if not want <= set(got) or len(rest) != (1 if k in (0, len(order) - 1) else 0):
                fits = False
                break
            outer += rest
        if not fits:
            continue
        e0, e1 = outer
        tops = [{surface_parent(b, y) for y in e.split(GROUP)} if e is not None else set() for e in (e0, e1)]
        if (e0 is None and e1 is None) or tops[0] & tops[1]:
            continue
        start = lambda e: e is not None and (roles.get(e) == "termination" or e in drivers   # noqa: E731
                                             or (GROUP in e and all(y in drivers for y in e.split(GROUP))))
        if e0 is not None and (e1 is None or (start(e1) and not start(e0))):   # the closed end, or a termination
            order, ifs, e0, e1 = order[::-1], ifs[::-1], e1, e0                 # or driver end, as end a
        p0, p1 = plans[order[0]], plans[order[-1]]
        tap_points = {t: v for x in order for t, v in plans[x]["tap_points"].items()}
        for i in ifs:
            tap_points[i] = np.asarray(b.surfaces[i]["centre"], float).tolist()
        plan = dict(a=e0, c=e1, taps=sorted({t for x in order for t in plans[x]["taps"]}),
                    both=sorted({t for x in order for t in plans[x]["both"]}),
                    walls={k: v for x in order for k, v in plans[x]["walls"].items()}, tap_points=tap_points,
                    ch=p0["ch"] if p0["a"] == e0 else p0["ch_b"], ch_b=p1["ch_b"] if p1["c"] == e1 else p1["ch"],
                    closed=e0 is None, stubs={}, members=list(order), inner=list(ifs),
                    owners={t: x for x in order for t in plans[x]["tap_points"]},
                    near={k: v for x in order for k, v in (plans[x].get("near") or {}).items()},
                    inner_sig=[(i, [round(float(v), 4) for v in b.surfaces[i]["centre"]],
                                round(float(b.surfaces[i]["area"]) * 1e6)) for i in ifs])
        plan["ch_b"] = None if plan["ch_b"] == plan["ch"] else plan["ch_b"]
        out.append(dict(name=GROUP.join(order), members=list(order), inner=list(ifs), plan=plan))
    return out


def split_whole(lines: dict, regions: dict, name: str, p: dict, whole) -> list[tuple]:
    """B-135: the line of a whole (line_chains), measured once, split at its interfaces into one line per part. A
    part's segments end at the potential of its interfaces' centres (as a driver's tap is placed); each tap stays at
    its own place on the whole and goes with the part whose segments hold it. The entry mass stays with the first
    part, the exit mass with the last; each part's info takes its share of the length, volumes, branch levels and the
    centreline, and info["whole"] the whole's name. Replaces lines[name] by lines[part]; whole: the whole's
    RegionModel. Returns the taps that went with another part than their own, [(tap, own part, part)]: the caller
    joins their two nodes."""
    d = lines.pop(name)
    prof, n = d["profile"], len(d["profile"].S)
    taps = dict(d["taps"])
    m = len(p["members"])
    K = [0]
    for i, x in enumerate(p["inner"]):
        k = int(taps.pop(x, round((i + 1) * n / m)))
        K.append(min(max(k, K[-1] + 1), n - (m - 1 - i)))   # every part at least one segment
    K.append(n)
    info = whole.info
    for x in p["inner"]:
        info.get("taps", {}).pop(x, None)
    xe = np.r_[0.0, np.cumsum(prof.dx)]
    vt = prof.S * prof.dx + (prof.extra_volume if prof.extra_volume is not None else 0.0)
    levels = list(info.get("branch_levels") or [])
    cen = list(info.get("centre") or [])
    host, moved = {}, []
    wn = dict(profile=prof, a=p["a"], taps=dict(taps), near=dict(d.get("near") or {}), chord=d.get("chord"))
    for t, k in taps.items():                            # the part whose segments hold the tap (at a joint: its own)
        js = [j for j in range(m) if K[j] <= k <= K[j + 1]]
        own = p["owners"].get(t)
        host[t] = own if own in [p["members"][j] for j in js] else p["members"][js[0]]
        if own is not None and host[t] != own:
            moved.append((t, own, host[t]))
    for j, x in enumerate(p["members"]):
        k0, k1 = K[j], K[j + 1]
        sub = _sub_profile(prof, k0, k1)
        mine = {t: int(k) - k0 for t, k in taps.items() if host[t] == x}
        cut = lambda arr: arr[int(round(k0 / n * len(arr))):max(int(round(k1 / n * len(arr))),   # noqa: E731
                                                                 int(round(k0 / n * len(arr))) + 1)]
        lev = cut(levels) if levels else []
        r = regions[x]
        r.info.update({k: v for k, v in info.items() if k in ("L_eff", "method", "method_reason", "mesh_h", "height",
                                                                "source", "axis", "parallel")})
        r.info.update(length=sub.length, V_1D=sub.volume_1d, V_true=float(vt[k0:k1].sum()),
                      branches=sorted(set(lev)) or list(info.get("branches") or []), branch_levels=lev,
                      entry=d["entry"] if j == 0 else 0.0, exit=info.get("exit", 0.0) if j == m - 1 else 0.0,
                      area_a=float(sub.S[0]), area_b=float(sub.S[-1]), S_max=float(sub.S.max()),
                      closed=bool(p.get("closed")) and j == 0, centre=cut(cen) if cen else [], whole=name,
                      taps={t: float(xe[k0 + k] - xe[k0]) for t, k in mine.items()})
        lines[x] = dict(a=p["a"] if j == 0 else p["inner"][j - 1], b=p["c"] if j == m - 1 else p["inner"][j],
                        profile=sub, entry=d["entry"] if j == 0 else 0.0, taps=mine, stubs={}, whole=name,
                        whole_near=wn if wn["near"] else None,
                        inertance=np.asarray(d["inertance"][k0:k1 + 1]) - d["inertance"][k0])
    return moved


def entry_length(step_path, definition, chamber: str, line: str, far: str, entry: str, s: Tier1Settings,
                 air: Air = AIR, lean: bool = False) -> float:
    """Entry correction [m] where `line` enters `chamber` through surface `entry` (proof-of-concept method):
    uniform source in the chamber, phi = 0 on the line's far surface; the chamber's share of the kinetic
    energy, E_chamber / Q^2, times the entry area. lean: a job's build (_open). B-152: the entry's rim refined
    (ENTRY_RIM) and the entry area the build's own, not the mesh's polygon."""
    m, b, _ = _open(step_path, definition, lean)
    A = float((b.surfaces.get(entry) or {}).get("area") or 0.0) if ENTRY_EXACT else 0.0
    try:
        md = _entry_mesh(m, chamber, line, far, entry, s, rim=ENTRY_RIM * 2 * np.sqrt(A / np.pi) if A else None)
    finally:
        m.__exit__(None, None, None)
    return _entry_value(md, chamber, far, entry, s, area=A or None)


ENTRY_EXACT = _os.environ.get("SOLIDWAVES_T1_ENTRY", "1") != "0"   # B-152: the entry correction's mesh refined at the entry's
ENTRY_RIM = 1 / 20                   # rim, cells d / 20 within d / 20 of it (meshing.RIM: growing to h_entry at a slope
#                                      of 1/2; d the entry's equivalent diameter), and its area the build's own. The
#                                      chamber's share of the energy converges from below at the rim's edge: Bandpass_box
#                                      Port 1 end A E / Q^2 7.071 / 7.133 / 7.170 1/m at h_entry 22.4 / 14 / 10 mm, with
#                                      the rim d/10, d/20, d/40 7.175 / 7.211 / 7.230 at coarse and 7.184 / 7.218 / 7.236
#                                      at fine. The mesh's polygon held 2-4.5 % less entry area than the circle.
#                                      SOLIDWAVES_T1_ENTRY=0: as before (docs/bug_reports/batches/2026-11-21_block4/D1)
ENTRY_VERSION = 2                    # hashed into the entry job's key: the rule above


def end_mass(b, surface, length: float, mesh_area: float, air: Air = AIR) -> float:
    """The acoustic mass of an entry correction (entry_length) where a line opens into a chamber: rho E / Q^2, the
    chamber's share of the flow's energy. entry_length gives it as a length times the build's area of the entry
    surface, so it is divided by that same area here. Block M (B-253): before, it was divided by the line's area
    read at its end face on the line's mesh. A knife edge at PORTED5's inner port end read 30.7 cm² there against the
    60.3 cm² bore, and Fb moved 10 % through that area alone."""
    if not length:
        return 0.0
    A = float((b.surfaces.get(surface) or {}).get("area") or 0.0) if ENTRY_EXACT and surface else 0.0
    return air.rho * float(length) / (A or float(mesh_area))


def _entry_mesh(m, chamber: str, line: str, far: str, entry: str, s: Tier1Settings, rim: float | None = None):
    from .meshing import RIM
    he = entry_h(s, _region_volume(m, [chamber, line]))
    phase(f"3D mesh {he * 1e3:.0f} mm")
    md = mesh_regions(m, [chamber, line], he, caps=[far, entry],
                      refine=[(entry, rim, rim, RIM)] if rim and rim < he else None)
    phase(f"{md.mesh.nelements:,} mesh cells")
    return md


ENTRY_TOL = 1e-8                     # block L: the entry flow's relative residual. A large chamber with a small fixed end
#                                      stalls near 1e-9 in every multigrid: BANDPASS4's 156,000 points 601 cycles without
#                                      reaching 1e-10, then a second solver. At 1e-8: 193 cycles, the value within 4e-9
ENTRY_PLAIN = _os.environ.get("SOLIDWAVES_T1_PLAIN", "1") != "0"   # the entry flow solved with plain aggregation first
#                                      (extraction.solve_spd): FINAL fine, 19-22 s down to 7-8 s per entry correction,
#                                      the same value within 1e-10. SOLIDWAVES_T1_PLAIN=0: smoothed aggregation, as before.


def _entry_value(md, chamber: str, far: str, entry: str, s: Tier1Settings, area: float | None = None) -> float:
    """The entry correction [m] on the mesh of chamber and line (entry_length): E / Q^2 times the entry area, the
    build's own (area) or else the mesh's."""
    from skfem import Basis, BilinearForm, ElementTetP1, ElementTetP2, FacetBasis, LinearForm, asm, condense
    from skfem.helpers import dot, grad
    mesh = md.mesh
    E = ElementTetP1() if s.entry_order == 1 else ElementTetP2()
    io = 2 if s.entry_order == 1 else 4
    ib = Basis(mesh, E, intorder=io)
    ch = md.elements[chamber]
    A = asm(BilinearForm(lambda u, v, w: dot(grad(u), grad(v))), ib).tocsr()
    rhs = asm(LinearForm(lambda v, w: v), Basis(mesh, E, elements=ch, intorder=io))
    D = ib.get_dofs(md.facets[far]).all()
    I = ib.complement_dofs(D)
    Ai, bi = condense(A, rhs, D=D)[:2]
    x = np.zeros(ib.N)
    x[I] = solve_spd(Ai.tocsr(), bi, 3, tol=ENTRY_TOL, what="entry flow", plain=ENTRY_PLAIN)[0]
    g2 = (ib.interpolate(x).grad ** 2).sum(0)
    sel = np.zeros(mesh.nelements, bool)
    sel[ch] = True
    Ech = float((g2[sel] * ib.dx[sel]).sum())
    Q = float(rhs.sum())
    S_entry = area or float(FacetBasis(mesh, ElementTetP1(), facets=md.facets[entry]).dx.sum())
    return Ech / Q ** 2 * S_entry


@dataclass
class Tier1Model:
    """The geometric part of Tier 1 (assembled once) and the network it feeds."""
    regions: dict
    lines: dict                        # line -> dict(a, b, profile, T (n, 2, 2) on f, entry)
    nodes: dict                        # (surface, region) -> node name
    radiators: dict                    # surface -> dict(node, position, area, kind)
    drivers: dict                      # driver -> dict(front_node, rear_node, surface, Sd_area)
    f: np.ndarray
    warnings: list
    seconds: float
    air: Air = AIR
    cache: dict = field(default_factory=dict, repr=False)
    extractions: dict = field(default_factory=dict, repr=False)   # job key -> record used by this model
    timings: list = field(default_factory=list, repr=False)       # the jobs run: dict(kind, cells, seconds)

    def losses_key(self, definition: Definition) -> str:
        from . import losses
        ports = {e.name: e.params.get("QP") for e in definition.of_kind("port")}
        return json.dumps(dict(r=sorted((json.dumps(r["caps"]), json.dumps(r.get("losses"), sort_keys=True))
                                        for r in definition.region_models if r.get("losses")), p=ports,
                               e=bool(losses.PORT_END_VISCOUS)), sort_keys=True, default=float)

    def port_end_R(self, ln: str, owners: dict) -> tuple:
        """(R_a, R_b) on self.f, or None per end: the viscous loss where the flow turns into each end of a port whose
        bore is line ln (losses.port_end_resistance, Ingard's end, B-312). Only a Port element's two ends: a line's
        mouth, throat or interface gets none. With losses.PORT_END_VISCOUS off: (None, None)."""
        from . import losses
        d = self.lines.get(ln)
        if not losses.PORT_END_VISCOUS or d is None:
            return None, None
        port = owners.get(d["a"])
        if port is None or port is not owners.get(d["b"]):
            return None, None
        ends = getattr(self, "port_ends", None) or {}
        prof = d["profile"]
        out = []
        for s_, k in ((d["a"], 0), (d["b"], -1)):
            A, P = ends.get(s_, (0.0, 0.0))
            if not (A > 0 and P > 0):                    # a model assembled before B-312: the bore's end section
                A = float(prof.S[k])
                P = float(prof.P[k]) if prof.P is not None else 2 * float(np.sqrt(np.pi * A))
            out.append(losses.port_end_resistance(self.f, A, P, self.air))
        return tuple(out)

    def effective(self, definition: Definition) -> dict:
        """The network elements that depend on the losses (engine.losses): chamber admittances, and line / piece
        transfer matrices with stuffing and port loss. Cached per set of losses; lossless = the assembled ones."""
        from .losses import Stuffing, chamber_admittance
        key = self.losses_key(definition)
        if key in self.cache:
            return self.cache[key]
        f = self.f
        out = dict(chambers={}, lines={}, notes=[])
        for r in self.regions.values():
            if r.kind == "chamber":
                lo = definition.region_losses(r.info.get("key") or r.surfaces)
                st = Stuffing.from_dict(lo.get("stuffing"))
                wa = chamber_wall_area(r)
                if st is not None or lo.get("QB") or wa:
                    out["chambers"][r.name] = chamber_admittance(f, r.volume, st, float(lo.get("fill", 1.0)), lo.get("QB"),
                                                                 self.air, wa)
        from .definition import PORT_ENDS, port_end
        owners = {port_end(e.name, k): e for e in definition.of_kind("port") for k in PORT_ENDS}
        for ln, d in self.lines.items():
            r = self.regions[ln]
            lo = definition.region_losses(r.info.get("key") or r.surfaces)
            st = Stuffing.from_dict(lo.get("stuffing"))
            T, T_min, pieces = d["T"], d.get("T_min"), [pc["T"] for pc in d.get("pieces", [])]
            if st is not None:
                prof = d["profile"]
                xm = prof.x_mid / prof.length
                if lo.get("from") == d["b"]:
                    xm = 1 - xm
                mask = (xm >= float(lo.get("start", 0.0))) & (xm <= float(lo.get("end", 1.0)))
                T = profile_T_f(f, prof, self.air, mask, st)
                T_min = profile_T_f(f, prof, self.air, mask, st, k_stop=d["k_min"]) if T_min is not None else None
                pieces = [profile_T_f(f, pc["profile"], self.air, mask[pc["k0"]:pc["k1"]], st) for pc in d.get("pieces", [])]
                out["notes"].append(f"{ln}: stuffed ({st.density:g} kg/m³) over {mask.mean() * 100:.0f} % of its length")
            Ra, Rb = self.port_end_R(ln, owners)
            if Ra is not None:                           # B-312: in series at each end, the same volume velocity
                Sa, Sb = _series_stack(Ra), _series_stack(Rb)
                T = Sa @ T @ Sb
                T_min = Sa @ T_min if T_min is not None else None
                if pieces:
                    pieces = list(pieces)
                    pieces[0] = Sa @ pieces[0]
                    pieces[-1] = pieces[-1] @ Sb
            ql = self.port_loss(definition, ln, owners)
            if ql is not None:
                R = ql["R"]
                S = np.zeros((len(f), 2, 2), complex)
                S[:, 0, 0] = S[:, 1, 1] = 1
                S[:, 0, 1] = R
                if ql["outer"] is not None and ql["outer"] == d["b"]:   # at the radiating end, where Tier 2 puts it
                    T = T @ S                                          # (tier2.port_loss_fem; the bore's own air
                else:                                                  # between the ends: W3, 2.12)
                    T = S @ T
                    T_min = S @ T_min if T_min is not None else None
                out["notes"].append(f"{ql['port'].name}: port loss QP {ql['QP']:g} (R = {R:.3g} Pa·s/m³ at fb "
                                    f"{ql['fb']:.1f} Hz)")
            out["lines"][ln] = dict(T=T, T_min=T_min, pieces=pieces)
        self.cache[key] = out
        return out

    def port_loss(self, definition: Definition, ln: str, owners: dict | None = None) -> dict | None:
        """The port loss of line ln when it is a port with a QP next to a chamber, or any Tier 2 space (its FEM
        component's volume without the port's own air: a port kept as a Tier 1 line, design step 8): {port, QP, R, fb,
        outer}, R = w_b M / QP (Pa s/m^3) the series resistance Tier 1 puts on the line at its outer end, the port's end
        that radiates (or None: the line's first end). Tier 2 puts the same R at that end's FEM terminal when the bore
        is air in the FEM (tier2.add_to_network)."""
        from .tier0 import port_mass
        if owners is None:
            from .definition import PORT_ENDS, port_end
            owners = {port_end(e.name, k): e for e in definition.of_kind("port") for k in PORT_ENDS}
        d, r = self.lines.get(ln), self.regions.get(ln)
        if d is None or r is None:
            return None
        port = owners.get(d["a"]) if owners.get(d["a"]) is not None and owners.get(d["a"]) is owners.get(d["b"]) else None
        QP = port.params.get("QP") if port is not None else None
        if not QP:
            return None
        ends = {d["node_a"], d["node_b"]}           # next to a chamber, or any Tier 2 space (its FEM component's
        ch = next((x for x in self.regions.values() if x.kind == "chamber" and x.info.get("node") in ends
                   or (x.info.get("tier2") or x.kind == "tier2") and x.name != ln
                   and ends & set(x.info.get("nodes", {}).values())), None)
        if ch is None:
            return None
        pm = port_mass(r.info, d, outer=d["a"] in self.radiators or d["b"] in self.radiators)
        vol = ch.volume
        if ch.kind != "chamber":                     # the FEM component's air without the port's own (W3, 2.12: the
            from .tier2 import component_volume      # chamber's volume, as next to a Tier 1 chamber)
            vol = component_volume(self, definition, ch.name, without=ln)
        fb = self.air.c / (2 * np.pi * np.sqrt(vol * pm["m"]))
        R = 2 * np.pi * fb * self.air.rho * pm["m"] / QP
        outer = d["b"] if d["b"] in self.radiators else d["a"] if d["a"] in self.radiators else None
        return dict(port=port, QP=float(QP), R=float(R), fb=float(fb), outer=outer)

    def network(self, definition: Definition, library_driver=None) -> Network:
        from .driver_import import dish_volume
        net = Network(self.air)
        self.dish_notes = []
        self.dish_at = {}                                # node -> [cone dish compliances there] (tier2.dish_behind_mass)
        idx = {float(fi): i for i, fi in enumerate(self.f)}
        eff = self.effective(definition)
        from .tier2 import driver_fem_side_flags, moving_mass_sides
        t2 = any(r.info.get("tier2") or r.kind == "tier2" for r in self.regions.values())
        fem_flags = driver_fem_side_flags(self, definition) if t2 else {}   # Tier 2: each driver's sides in the FEM
        self.mass_sides = {}                             # driver -> n(f) where it changes with f (design 1.5)

        def mass(dn, Mms, m_a):
            """Mm(f) = Mms - sum over the faces of (m_h - m_inside) (B-056): the published free-air Mms holds m_h per
            face (driver.held_per_face, B-294: half the free disk's 8 rho a^3 / 3), m_a = 8 rho a^3 / 3 the face's
            infinite-baffle load; a face with a radiator or in the FEM gets its air load from the network
            (m_inside = 0), a face into a Tier 1 space carries m_inside (inside_air_masses). Without air_mass
            (Tier1Settings inside_air_mass "baffle", a model from before B-056) m_inside = m_a: n(f) the radiator
            faces, plus the FEM faces at the FEM frequencies of a group holding a face (tier2.moving_mass_sides;
            B-053)."""
            dd = self.drivers[dn]
            fl = fem_flags.get(dn, {})
            n = moving_mass_sides(dd, sum(x.astype(int) for x in fl.values()) if fl else None)
            if np.ndim(n):
                self.mass_sides[dn] = n
            am = dd.get("air_mass")
            m_h = held_per_face(m_a)                     # the share of the published Mms one face holds (B-294)
            if am is None:                               # each face's held share off, m_a back on the inside faces
                nf = sum(1 for side in ("front", "rear") if dd.get(f"{side}_node") is not None)
                return Mms - nf * m_h + (nf - n) * m_a
            M = Mms
            for side in ("front", "rear"):
                if dd.get(f"{side}_node") is None:
                    continue                             # no face there (a rear sealed in the driver)
                mi = (am.get(side) or {}).get("m", 0.0) if dd.get(side) is not None else 0.0
                M = M - m_h + (np.where(fl[side], 0.0, mi) if side in fl else mi)
            for side, x in am.items():
                txt = f"{dn}: {x['text']}; infinite baffle {m_a * 1e3:.2f} g"  # text-rule: not shown
                if txt not in self.dish_notes:
                    self.dish_notes.append(txt)
            return M
        for r in self.regions.values():
            if r.kind == "chamber":
                if r.name in eff["chambers"]:
                    Y = eff["chambers"][r.name]
                    net.add_shunt(r.info["node"], lambda f, Y=Y: Y[idx[float(f)]])
                else:
                    net.add_compliance(r.info["node"], r.volume)
        line_tp = {}                                     # line -> its twoports' indices (chamber_couplings)
        for ln_name, ln in self.lines.items():
            e = eff["lines"][ln_name]
            k0 = len(net.twoports)
            if ln.get("pieces"):
                for pc, T in zip(ln["pieces"], e["pieces"]):
                    net.add_twoport(pc["node_a"], pc["node_b"], lambda f, T=T: T[idx[float(f)]])
            else:
                T = e["T"]
                net.add_twoport(ln["node_a"], ln["node_b"], lambda f, T=T: T[idx[float(f)]])
            line_tp[ln_name] = list(range(k0, len(net.twoports)))
            for n1, n2, L_, S_ in ln.get("stub_nodes", ()):   # a side opening's stub: the mass of its air (its volume is
                M = self.air.rho * L_ / S_                      # in the line's area profile already)
                net.add_series(n1, n2, lambda f, M=M: 2j * np.pi * f * M)
        for d in definition.of_kind("driver"):
            dd = self.drivers.get(d.name)
            if dd is None:
                continue
            drv = driver_from_entry(with_zma(d.params["driver"], d.params)) if isinstance(d.params.get("driver"), dict) \
                else d.params["driver"]
            for side in ("front", "rear"):
                if dd[side] is None and not (side == "rear" and dd.get("sealed_rear")):
                    rad = self.radiators[f"{d.name}:{side}"]
                    sp = float(d.params.get("space" if side == "front" else "space_rear") or 4.0)
                    net.add_radiator(rad["node"], Radiator(f"{d.name}:{side}", np.asarray(rad["position"]), drv.Sd,
                                                           space=sp, normal=rad.get("normal"),
                                                           path=float(rad.get("path") or 0.0)))
            net.add_driver(drv, dd["front_node"], dd["rear_node"], d.params.get("E", 2.83),
                           Mm=mass(d.name, drv.Mms, drv.air_mass_one_side(STANDARD)), name=d.name, grid=self.f)
            dish, est = dish_volume(d.params, drv.Sd)       # air in the cone's dish, on its front unless said otherwise
            side = d.params.get("dish_side") or "front"     # (typed, or 0.112 Sd^1.5 when none is typed: B-033)
            other = "rear" if side == "front" else "front"
            # B-192 (the user, 25.11): the cone volume is always used. The surface lies in the cut-out's plane, the
            # dish behind it between the plane and the cone, so the geometry puts the dish's air on the other side.
            # It is added to the dish side's space when that faces in, and taken from the other side's space when
            # that faces in. B-229 (2.12): a driver between two inside spaces does both; before, the rear kept it.
            for sd_, sign in ((side, 1.0), (other, -1.0)):
                if not dish or dd.get(sd_) is None or not dd.get(f"{sd_}_node"):
                    continue                                # the Exterior, or a rear sealed in the driver
                net.add_compliance(dd[f"{sd_}_node"], sign * float(dish))
                am_ = ((self.drivers[d.name].get("air_mass") or {}).get(sd_) or {}).get("m", 0.0)
                self.dish_at.setdefault(dd[f"{sd_}_node"], []).append(dict(
                    driver=d.name, side=sd_, V=sign * float(dish), Sd=float(drv.Sd), m=float(am_ or 0.0)))
                self.dish_notes.append(f"{d.name}: cone dish {dish * 1e3:.2f} L "  # text-rule: not shown
                                       + ("added to" if sign > 0 else "taken from") + f" the {sd_} ({dd[sd_]})"  # text-rule: not shown
                                       + (", estimated from Sd (0.112·Sd^1.5, ±15 %)" if est else ""))  # text-rule: not shown
        from .passive import pr_from_entry
        for d in definition.of_kind("passive_radiator"):  # a surface between two spaces with no motor
            dd = self.drivers.get(d.name)
            if dd is None or not d.params.get("pr"):
                continue
            pr = pr_from_entry(d.params["pr"])
            for side in ("front", "rear"):
                if dd[side] is None:
                    rad = self.radiators[f"{d.name}:{side}"]
                    sp = float(d.params.get("space" if side == "front" else "space_rear") or 4.0)
                    net.add_radiator(rad["node"], Radiator(f"{d.name}:{side}", np.asarray(rad["position"]), pr.Sp,
                                                           space=sp, normal=rad.get("normal"),
                                                           path=float(rad.get("path") or 0.0)))
            # the datasheet mass carries its air load: one side of it is in the network already (as for a driver)
            M = mass(d.name, pr.mass(float(d.params.get("added_mass") or 0.0)), pr.air_mass_one_side(STANDARD))
            net.add_passive_radiator(pr.Sp, M, pr.Cmp, pr.Rmp, dd["front_node"], dd["rear_node"], name=d.name,
                                     grid=self.f)
        spaces = radiation_spaces(definition)
        for name, rad in self.radiators.items():
            if rad["kind"] == "boundary":
                net.add_radiator(rad["node"], Radiator(name, np.asarray(rad["position"]), rad["area"],
                                                       space=spaces.get(name, 4.0)))
        self.coupling_notes = chamber_couplings(self, net, line_tp)   # B-083: the chambers' mutual air masses
        self.coupling_notes += junction_couplings(self, net, line_tp)  # block 4: branches at one mouth
        if any(r.info.get("tier2") or r.kind == "tier2" for r in self.regions.values()):   # Tier 2: the FEM N-port
            from .tier2 import add_to_network                       # (or a lumped chamber outside its range)
            self.tier2_notes = add_to_network(net, self, definition)
        mirrors = [Mirror(axis=fl.params["axis"], value=fl.params["value"]) for fl in definition.planes()]
        if mirrors:
            net.set_mirrors(*mirrors)
        return net

    def _ears(self, definition, ears):
        if ears is None:
            ears = {e.name: np.asarray(e.params["point"], float) for e in definition.of_kind("ear")}
        return ears

    def _arrays(self, net, sols, ears, definition, k=None) -> dict:
        """The result arrays of one set of network solutions (one per frequency): pressure and its parts at the
        ears, radiator flows, cone velocities and currents, line flows. k: the indices into self.f the solutions are
        at (default: all of them, in order)."""
        at = slice(None) if k is None else np.asarray(k, int)
        names = [d.name for d in definition.of_kind("driver") if d.name in self.drivers]
        prs = [d.name for d in definition.of_kind("passive_radiator") if d.name in self.drivers and d.params.get("pr")]
        out = dict(i={n: np.array([s.i[n] for s in sols]) for n in names},
                   u={n: np.array([s.u[n] for s in sols]) for n in names + prs},
                   parts={e: {} for e in ears}, p={}, lines={})
        for e, pt in ears.items():
            contrib = [net.pressure(s, pt) for s in sols]
            for k in contrib[0]:
                out["parts"][e][k] = np.array([c[k] for c in contrib])
            out["p"][e] = np.array([sum(c.values()) for c in contrib])
        out["U"] = {k: np.array([s.U_rad[k] for s in sols]) for k in sols[0].U_rad}
        eff = self.effective(definition)
        alias = getattr(net, "line_alias", None) or {}  # a line end on its chamber's mass coupling (B-083)
        for ln, d in self.lines.items():
            e = eff["lines"][ln]
            pcs = d.get("pieces") or [d]

            def nd(j, end, ln=ln, pcs=pcs):              # the node of piece j's end as the network holds it
                x = pcs[j][f"node_{end}"]
                return alias.get((ln, end), x) if (end == "a" and j == 0) or (end == "b" and j == len(pcs) - 1) else x
            pa, pa1 = (np.array([s.p[nd(j, "a")] for s in sols]) for j in (0, len(pcs) - 1))
            pb1, pb = (np.array([s.p[nd(j, "b")] for s in sols]) for j in (0, len(pcs) - 1))
            T, T1 = (e["pieces"][-1][at], e["pieces"][0][at]) if d.get("pieces") else (e["T"][at], e["T"][at])
            Ub = (pa1 - T[:, 0, 0] * pb) / T[:, 0, 1]   # volume velocity a -> b at each end
            Ua = T1[:, 1, 0] * pb1 + T1[:, 1, 1] * (pa - T1[:, 0, 0] * pb1) / T1[:, 0, 1]
            o = dict(U_a=Ua, U_b=Ub, S_a=self.regions[ln].info["area_a"], S_b=self.regions[ln].info["area_b"],
                     a=d["a"], b=d["b"])
            for j, pc in enumerate(pcs):                   # node pressures of each piece (the Line tab)
                o[f"p_{j}a"] = np.array([s.p[nd(j, "a")] for s in sols])
                o[f"p_{j}b"] = np.array([s.p[nd(j, "b")] for s in sols])
            if e.get("T_min") is not None and not d.get("pieces"):   # [p, U] at the narrowest section = T_m^-1 [p, U]_a
                Tm = e["T_min"][at]
                det = Tm[:, 0, 0] * Tm[:, 1, 1] - Tm[:, 0, 1] * Tm[:, 1, 0]
                o.update(U_min=(-Tm[:, 1, 0] * pa + Tm[:, 0, 0] * Ua) / det, S_min=d["S_min"], x_min=d["x_min"])
            out["lines"][ln] = o
        keep = [t["node"] for ts in (getattr(self, "tier2_terms", None) or {}).values() for t in ts] + \
            list((getattr(self, "tier2_centres", None) or {}).values())
        out["nodes"] = {x: np.array([s.p[x] for s in sols]) for x in dict.fromkeys(keep) if x in sols[0].p}
        return out

    def _edge_tier1(self, definition: Definition, ears: dict, units: bool = False):
        """B-066: (indices k, weights w at k, Tier 1's result arrays at k) in the edge band of the Tier 2 records
        (tier2.edge_weights: the band above the FEM range set, where the result moves from the FEM to Tier 1), or
        None. Tier 1's arrays come from the network with the records left out there (tier2_skip); it is built before
        the FEM's own network, so the model keeps that one's notes and masks. units: per driver (solve_units)."""
        if getattr(self, "tier2", None) is None:
            return None
        from .tier2 import edge_weights
        w = edge_weights(self)
        if w is None:
            return None
        k = np.flatnonzero(w > 0)
        self.tier2_skip = w > 0
        try:
            net = self.network(definition)
        finally:
            self.tier2_skip = None
        if not units:
            return k, w[k], self._arrays(net, [net.solve(float(self.f[i])) for i in k], ears, definition, k)
        per_f = [net.solve_units(float(self.f[i])) for i in k]
        return k, w[k], {d.name: self._arrays(net, [sols[j] for sols in per_f], ears, definition, k)
                         for j, d in enumerate(net.drivers)}

    def solve(self, definition: Definition, ears: dict | None = None) -> Tier1Result:
        if corrections(definition, self.f):              # measured FRD: each driver's own response corrected
            return self.solve_units(definition, ears).combine()
        ears = self._ears(definition, ears)
        edge = self._edge_tier1(definition, ears)
        net = self.network(definition)
        sols = [net.solve(float(fi)) for fi in self.f]
        r = self._arrays(net, sols, ears, definition)
        if edge is not None:                             # B-066: from the FEM to Tier 1 over the edge band
            from .tier2 import blend_arrays
            blend_arrays(r, edge[2], edge[0], edge[1])
        E = {d.name: d.params.get("E", 2.83) for d in definition.of_kind("driver") if d.name in self.drivers}
        w = 2 * np.pi * self.f
        Z = {n: E[n] / r["i"][n] for n in r["i"]}
        return Tier1Result(self.f, Z, r["u"], {n: v / (1j * w) for n, v in r["u"].items()}, r["p"], r["parts"],
                           r["U"], E, r["lines"], nodes=r["nodes"])

    def solve_units(self, definition: Definition, ears: dict | None = None) -> "Tier1Units":
        """Each driver's own response, 1 V on it and 0 V on the others (superposition: the network is linear in
        the drive voltages). Any drive, a DSP chain per driver included, is then a weighted sum (Tier1Units.combine)
        without a new solve."""
        ears = self._ears(definition, ears)
        edge = self._edge_tier1(definition, ears, units=True)
        net = self.network(definition)
        per_f = [net.solve_units(float(fi)) for fi in self.f]
        names = [d.name for d in net.drivers]
        units = {}
        C = corrections(definition, self.f)
        for k, n in enumerate(names):
            units[n] = self._arrays(net, [sols[k] for sols in per_f], ears, definition)
            if edge is not None and n in edge[2]:        # B-066: from the FEM to Tier 1 over the edge band
                from .tier2 import blend_arrays
                blend_arrays(units[n], edge[2][n], edge[0], edge[1])
            if n in C:                                   # the measured FRD's correction on this driver's sound
                units[n]["p"] = {e: v * C[n] for e, v in units[n]["p"].items()}
                units[n]["parts"] = {e: {k_: v * C[n] for k_, v in pp.items()} for e, pp in units[n]["parts"].items()}
        E = {d.name: d.params.get("E", 2.83) for d in definition.of_kind("driver") if d.name in self.drivers}
        return Tier1Units(self.f, names, units, E)


from .measured import _ZMA_FITS, with_zma  # noqa: E402,F401 - moved to measured (Tier 0 takes it too)


def corrections(definition: Definition, f) -> dict:
    """{driver: C(f)} for the drivers whose library entry holds a measured FRD and whose "Use measured FRD" is on
    (measured.correction)."""
    from .measured import correction
    out = {}
    for d in definition.of_kind("driver"):
        e = d.params.get("driver") or {}
        from .measured import use_frd_default
        if e.get("frd") and d.params.get("use_frd", use_frd_default(e)):
            C = correction(with_zma(e, d.params), f)     # against the simulation it corrects (with the ZMA's loss)
            if C is not None:
                out[d.name] = C
    return out


def line_matrices(lines: dict, f, air: Air) -> None:
    """Each line's and piece's transfer matrix on the frequency grid, and the one to its narrowest section."""
    for d in lines.values():
        d["T"] = profile_T_f(f, d["profile"], air)
        for pc in d.get("pieces", []):
            pc["T"] = profile_T_f(f, pc["profile"], air)
        S_ = d["profile"].S                             # the narrowest section (air velocity is highest there);
        k0 = len(S_) // 5 if d["a"] is None else 0       # a closed line: not its closed end, where nothing moves
        k = k0 + int(np.argmin(S_[k0:]))
        d["T_min"] = profile_T_f(f, d["profile"], air, k_stop=k)
        d["k_min"] = k
        d["S_min"], d["x_min"] = float(d["profile"].S[k]), float(d["profile"].x_mid[k])


def reair(model: "Tier1Model", air: Air) -> None:
    """The model with other losses of the same air (lossless: nu -> 0): the line matrices again, the cached losses
    dropped. Only the viscosity may change. The masses of the entries, junctions, stubs and inside faces hold rho
    from the assembly, so another rho or c needs a new assembly from the cached extractions (air batch, 23.11:
    reair from 0 to 40 C read up to 49 % off the new assembly on Bandpass_box)."""
    if abs(air.rho - model.air.rho) > 1e-9 * model.air.rho or abs(air.c - model.air.c) > 1e-9 * model.air.c:
        raise ValueError("reair changes the viscosity only. Assemble again for another density or speed of sound.")
    model.air = air
    model.cache.clear()
    line_matrices(model.lines, model.f, air)


def line_field(model: "Tier1Model", definition: Definition, result: Tier1Result, line: str, i: int) -> dict:
    """Pressure and particle velocity along a line at the frequency index i: from each piece's node pressures, the
    volume velocity at its start, then marched cell by cell (the inverse of each cell's transfer matrix). Returns
    x [m] at the segment centres, S [m^2], p [Pa] and u [m/s] (complex, the result's drive) and the taps {name: x}."""
    from .duct import cylinder_T, series_mass_T, shunt_compliance_T
    d, o = model.lines[line], result.lines[line]
    eff = model.effective(definition)["lines"][line]
    pieces = d.get("pieces") or [dict(profile=d["profile"], k0=0, k1=len(d["profile"].S))]
    Ts = eff["pieces"] if d.get("pieces") else [eff["T"]]
    f = float(model.f[i])
    air = model.air
    xs, Ss, ps, us = [], [], [], []
    x0 = 0.0
    from .definition import PORT_ENDS, port_end
    Ra, _ = model.port_end_R(line, {port_end(e.name, k): e for e in definition.of_kind("port") for k in PORT_ENDS})

    def back(M, v):                                      # [p, U] after a cell: M^-1 v (det M = 1)
        return np.array([M[1, 1] * v[0] - M[0, 1] * v[1], -M[1, 0] * v[0] + M[0, 0] * v[1]])

    for j, pc in enumerate(pieces):
        pa, pb = complex(o[f"p_{j}a"][i]), complex(o[f"p_{j}b"][i])
        T = Ts[j][i]
        Ub = (pa - T[0, 0] * pb) / T[0, 1]
        v = np.array([pa, T[1, 0] * pb + T[1, 1] * Ub])
        prof = pc["profile"]
        if j == 0 and Ra is not None:                    # B-312: the port end's viscous loss ahead of the bore
            v = np.array([v[0] - Ra[i] * v[1], v[1]])
        if prof.entry_mass:
            v = back(series_mass_T(f, prof.entry_mass), v)
        Y0 = shunt_volumes(prof)
        P = prof.P if prof.P is not None else [None] * len(prof.S)
        e = np.r_[0, np.cumsum(prof.dx)]
        if j == 0:                                       # the line's start
            xs.append(0.0), Ss.append(prof.S[0]), ps.append(v[0]), us.append(v[1] / prof.S[0])
        for k in range(len(prof.S)):
            half = cylinder_T(f, prof.dx[k] / 2, prof.S[k], P[k], air)
            v = back(half, v)
            xs.append(x0 + 0.5 * (e[k] + e[k + 1]))
            Ss.append(prof.S[k])
            ps.append(v[0])
            us.append(v[1] / prof.S[k])
            v = back(half, back(shunt_compliance_T(f, Y0[k], air), v))
        x0 += float(e[-1])
    xs.append(x0), Ss.append(Ss[-1]), ps.append(v[0]), us.append(v[1] / Ss[-1])   # the line's end
    taps = dict(model.regions[line].info.get("taps", {})) if line in model.regions else {}
    return dict(x=np.array(xs), S=np.array(Ss), p=np.array(ps), u=np.array(us), taps=taps, f=f,
                length=x0, a=o.get("a"), b=o.get("b"))


def solve_signal(model: "Tier1Model", definition: Definition, ears: dict | None = None, units=None,
                 level: float = 2.83) -> Tier1Result:
    """Tier 1 with the definition's DSP chain: each driver's unit solution weighted by its voltage, the input level
    (2.83 V = 0 dB; the results' Drive scales it) times its output's chain. Drivers on no output keep their own E.
    Without an active chain: the plain solve. `units` (Tier1Units of this model and definition) is reused when
    given: a DSP edit then solves nothing.

    Wiring (series / series-parallel strings, reversed drivers on an output) is solved as a circuit on the units'
    terminal admittance matrix (wiring.solve): a string's voltage divides by its drivers' coupled loads. A
    bypassed chain keeps the wiring with the input level on every output. The result's Z_out / I_out hold each
    output's amplifier load and current."""
    from . import dsp, wiring
    sig = definition.signal or {}
    wired = wiring.active(sig)
    if not definition.dsp_active() and not wired:
        if units is None:
            return _parallel_loads(model.solve(definition, ears), sig)
        r = units.combine()                              # several drivers, no chain: each at its own E, its own
        for ear in r.p:                                  # curve on the SPL tab
            r.drivers[ear] = {d: (units.E.get(d, level) * units.units[d]["p"][ear],) * 2 for d in units.drivers}
        return _parallel_loads(r, sig)
    if units is None:
        units = model.solve_units(definition, ears)
    Y = wiring.admittance(units)
    ws = wiring.terminal_voltages(units, sig, level, Y)
    V = ws.V
    raw = {d: level for d in units.drivers}              # without the chain: the input level, through the wiring
    if wired:
        st = {d for o in sig.get("outputs", []) for s in wiring.strings(o) if len(s) > 1 for d in s}
        st |= {d for o in sig.get("outputs", []) for d in o.get("reverse", []) if d in o.get("drivers", [])}
        vb = wiring.terminal_voltages(units, dict(sig, bypass=True), level, Y).V
        raw.update({d: vb[d] for d in st if d in vb})
    r = units.combine(V, E_label={d: level for d in units.drivers})
    names = {o["id"]: o.get("name", o["id"]) for o in sig.get("outputs", [])}
    if not sig.get("bypass"):
        H = dsp.chain_responses(sig, units.f)
        r.H = {names[k]: v for k, v in H.items()}
    r.outputs = {names[o["id"]]: list(o.get("drivers", [])) for o in sig.get("outputs", [])}
    r.Z_out = {names[k]: v for k, v in ws.Z_out.items() if k in names}
    r.I_out = {names[k]: v for k, v in ws.I_out.items() if k in names}
    r.wiring = {names[o["id"]]: wiring.describe(o) for o in sig.get("outputs", [])}
    r.V_string = {d: np.broadcast_to(raw[d], units.f.shape) for d in units.drivers if not np.isscalar(raw[d])}
    for ear in r.p:
        r.drivers[ear] = {d: (np.broadcast_to(V[d], units.f.shape) * units.units[d]["p"][ear],
                              np.broadcast_to(raw[d], units.f.shape) * units.units[d]["p"][ear]) for d in units.drivers}
    return r


def _parallel_loads(r: Tier1Result, sig: dict) -> Tier1Result:
    """Without a chain (none, or bypassed) and without strings: each output with two or more drivers still gets its
    amplifier load, the drivers in parallel at their own E: I_out = sum E_k / Z_k, Z_out = E / I_out (E the
    drivers' mean voltage; equal in a real parallel group)."""
    from . import wiring
    for o in sig.get("outputs", []):
        ds = [d for d in o.get("drivers", []) if d in r.Z]
        if len(ds) < 2:
            continue
        nm = o.get("name", o["id"])
        E = {d: float(r.E.get(d, 2.83)) for d in ds}
        with np.errstate(divide="ignore", invalid="ignore"):
            I = sum(E[d] / np.asarray(r.Z[d], complex) for d in ds)
            r.Z_out[nm] = float(np.mean(list(E.values()))) / I
        r.I_out[nm] = I
        r.outputs[nm] = list(o.get("drivers", []))
        r.wiring[nm] = wiring.describe(o)
    return r


@dataclass
class Tier1Units:
    """Per-driver unit solutions of the Tier 1 network: units[driver] holds the result arrays (p, parts, U, u, i,
    lines) with 1 V on that driver and 0 V on the others; units[k]["i"][j] is the terminal admittance Y_jk."""
    f: np.ndarray
    drivers: list
    units: dict
    E: dict                                  # each driver's own drive voltage in the definition

    def Y(self, j: str, k: str) -> np.ndarray:
        """Current in driver j per volt on driver k."""
        return self.units[k]["i"][j]

    def combine(self, V: dict | None = None, E_label: dict | None = None) -> Tier1Result:
        """The result for complex drive voltages V[driver] (a number or an array over f; default: each driver's own
        E, which equals Tier1Model.solve). Impedance Z_j = V_j / i_j with i_j = sum_k Y_jk V_k; where a driver's
        voltage is nil (> 120 dB down) its own 1 / Y_jj."""
        f, n = self.f, len(self.f)
        V = {d: np.broadcast_to(np.asarray((V or {}).get(d, self.E.get(d, 2.83)), complex), (n,)) for d in self.drivers}

        def mix(get):
            acc = None
            for d in self.drivers:
                x = get(self.units[d])
                if x is None:
                    continue
                acc = V[d] * x if acc is None else acc + V[d] * x
            return acc

        first = self.units[self.drivers[0]] if self.drivers else None
        if first is None:
            raise ValueError("no drivers")
        p = {e: mix(lambda u, e=e: u["p"][e]) for e in first["p"]}
        parts = {e: {k: mix(lambda u, e=e, k=k: u["parts"][e][k]) for k in first["parts"][e]} for e in first["parts"]}
        U = {k: mix(lambda u, k=k: u["U"][k]) for k in first["U"]}
        u = {m: mix(lambda u, m=m: u["u"][m]) for m in first["u"]}
        i = {m: mix(lambda u, m=m: u["i"][m]) for m in first["i"]}
        nodes = {x: mix(lambda u, x=x: u["nodes"][x]) for x in first.get("nodes", {})}
        lines = {}
        for ln, o in first["lines"].items():
            lines[ln] = {k: (mix(lambda u, ln=ln, k=k: u["lines"][ln][k]) if k.startswith(("U_", "p_")) else v)
                         for k, v in o.items()}
        Z = {}
        for d in self.drivers:
            vd = V[d]
            alone = 1 / self.Y(d, d)
            ref = max(float(np.max(np.abs(vd))), 1e-30)
            with np.errstate(divide="ignore", invalid="ignore"):
                Z[d] = np.where(np.abs(vd) > 1e-6 * ref, vd / i[d], alone)
        w = 2 * np.pi * f
        E = dict(E_label) if E_label else {d: float(np.max(np.abs(V[d]))) for d in self.drivers}
        return Tier1Result(f, Z, u, {m: v / (1j * w) for m, v in u.items()}, p, parts, U, E, lines, nodes=nodes)


def _brace_losses(b, line: str, taps_phi: dict, prof, r, air: Air) -> None:
    """Braces counted as a loss in a line (they were filled with air for the extraction). Across the flow: a
    perforated plate in series, an added mass rho / S ((t + 1.7 a F) / phi_open - t) at its position (a = hole radius,
    F = Fok's function of sqrt(phi_open)) and its solid volume taken off;
    along the flow: its solid volume taken back off the segments it spans. Changes the profile in place."""
    n = len(prof.S)
    for bn, br in b.braces.items():
        if br["mode"] != "loss" or br.get("region") != line or f"brace:{bn}" not in taps_phi:
            continue
        g = np.array([taps_phi[f"brace:{bn}:+{a}"] - taps_phi[f"brace:{bn}:-{a}"] for a in "xyz"])
        if np.linalg.norm(g) < 1e-9:
            continue                                     # in a dead corner: no flow through it
        u = g / np.linalg.norm(g)
        k = int(np.clip(round(taps_phi[f"brace:{bn}"] * n - 0.5), 0, n - 1))
        if prof.extra_volume is None:
            prof.extra_volume = np.zeros(n)
        t = br["thickness"]
        if abs(u @ np.asarray(br["normal"])) > 0.7:     # across the flow: a perforated plate
            phi_o = max(br["open_ratio"], 0.02)
            a_h = br["hole_radius"] or np.sqrt(br["open_area"] / np.pi)
            xi = np.sqrt(phi_o)                          # Fok's function: neighbouring holes shorten the end correction
            fok = 1 - 1.40925 * xi + 0.33818 * xi ** 3 + 0.06793 * xi ** 5 - 0.02287 * xi ** 6 + 0.03015 * xi ** 7 - 0.01641 * xi ** 8
            S0, dx = prof.S[k], prof.dx[k]
            dM = air.rho / S0 * ((t + 1.7 * a_h * fok) / phi_o - t)
            S1 = air.rho * dx / (air.rho * dx / S0 + dM)
            prof.extra_volume[k] += (S0 - S1) * dx - br["volume"]   # the segment keeps its air, less the plate's solid
            prof.S[k] = S1
            txt = f"across the flow: perforated plate, {phi_o * 100:.0f} % open, +{dM:.3g} kg/m4 at {prof.dx[:k].sum():.2f} m"
        else:                                            # along the flow: its solid volume back off the line
            bb = np.asarray(br["bbox"], float)
            half = 0.5 * abs((bb[3:] - bb[:3]) @ u)
            x = np.cumsum(prof.dx) - prof.dx / 2
            sel = np.abs(x - x[k]) <= max(half, prof.dx[k] / 2)
            prof.extra_volume[sel] -= br["volume"] * prof.dx[sel] / prof.dx[sel].sum()
            txt = f"along the flow: {br['volume'] * 1e3:.2f} L taken off over {prof.dx[sel].sum():.2f} m"
        r.info.setdefault("braces", {})[bn] = txt


def _walls(walls):
    return {k: (np.asarray(p, float), np.asarray(n, float)) for k, (p, n) in (walls or {}).items()} or None


# ---- the jobs (the user, 18.11: Tier 1 speed) ----------------------------------------------------------------------
# A job that needs a 3D mesh builds the model itself, in its worker process, as before: a mesh is only the same as
# today's, node for node, on a model built afresh (meshing.kept). Its build is lean (_open): FINAL 3.1-3.7 s against
# 7.3-7.8 s. A line's 2.5D section is meshed on the run's own build, kept open (JobModel), and only the mesh goes to the
# worker: no build at all for it. The env switches keep the old ways for the tests and a comparison on the VM.
KEEP_MODEL = _os.environ.get("SOLIDWAVES_T1_KEEP", "1") != "0"      # 2.5D sections meshed on the run's own build
ONE_BUILD = _os.environ.get("SOLIDWAVES_T1_ONE_BUILD", "1") != "0"  # the display build made on the run's own model (2c)
LEAN_JOB_BUILD = _os.environ.get("SOLIDWAVES_T1_LEAN", "1") != "0"  # a job's own build lean
LEAN_SHARE = 0.45                    # a lean build's time against the run's own build (FINAL 0.41-0.50, Bandpass 0.5)
READ_SHARE = 0.03                    # block L: a job's read of the built air against the run's build (a second large model:
#                                      0.16 s against 7.8 s, TH7 0.2 against 0.4 s with its 0.1 s floor)


def job_build_share() -> float:
    """A job's own opening of the model against the run's build: the built air read back (ONE_AIR), a lean build, or
    a full one."""
    return READ_SHARE if ONE_AIR else LEAN_SHARE if LEAN_JOB_BUILD else 1.0


def _line_job(step_path, definition_dict, line, a, c, s_dict, exempt, walls, tap_points, near=None, section=None):
    """One line extraction (in a worker process): the compact record of extract_jobs. section: the line's 2.5D section
    meshed on the run's own build (_line_section), extracted here. Without one, or when its extraction fails, the job
    opens the STEP itself (_line_profile: the 2.5D attempt, then 3D with the note why). near {tap: face}
    (near_field_faces, B-177): each driver face tapped on the line gets its static near-field solve on the same mesh,
    stored in how["near_field"]."""
    from .extract_jobs import record_from_result
    s = Tier1Settings(**s_dict)
    w = _walls(walls)
    res = None
    _JOB_COST[0] = near_cost(len(near or {}))          # (line_h sizes the mesh with its near-field solves)
    run = lambda md_, depth=1.0: _extract_near(md_, a, c, s, w, depth, near)
    if section is not None:
        try:
            res, how = run(section["md"], section["how"]["height"]), dict(section["how"], open_s=0.0)
        except Exception:                                # noqa: BLE001 - from the STEP below, as before
            res = None
    if res is None:
        d = Definition.from_dict(definition_dict)
        (res, how), opened = _opening(lambda: _line_profile(step_path, d, line, a, c, s, exempt=exempt, walls=w,
                                                            lean=LEAN_JOB_BUILD, solve=run))
        how = dict(how, open_s=opened)
    if near:
        how = dict(how, near_field=getattr(res, "near", None) or {})
    if getattr(res, "body_mu", None):
        how = dict(how, body_mu=[list(x) for x in res.body_mu])
    return record_from_result(res, s.nseg, {k: _phi_at(res, np.asarray(p, float)) for k, p in tap_points.items()}, how)


NEAR_FIELD = _os.environ.get("SOLIDWAVES_T1_NEAR_FIELD", "1") != "0"   # B-177: a driver face tapped on a line, its near-field
NEAR_VERSION = 2                     # mass from a static solve on the line's mesh. Hashed into the line job's key
NEAR_BAND = 1.5e-3                   # boundary facets this close to the face's plane (m) ...
NEAR_RIM = 1.003                     # ... and inside this share of its radius are the face
NEAR_AREA = (0.8, 1.25)              # the facets found must cover this range of the face's area
NEAR_TOL = 1e-6                      # block L: the near-field solve's relative residual. G is the flow's energy, its
#                                      error second order in the solution's: TH7's G the same to 13 digits at 1e-5 and
#                                      1e-10, 33 against 49 cycles


NEAR_COST = (1.4, 0.3)               # B-177: a line job's time with the near-field solves, as shares of its extraction:
#                                      the first face (the matrix and its multigrid hierarchy), each further face. TL7
#                                      fine 51 s, TH7 fine 137 s per face before the faces shared the hierarchy.
#                                      27.11: measured 1.3-1.5 for the first face (0.6 before, B-206)


def near_cost(n: int) -> float:
    """The factor on a 3D line job's estimated cells for n driver faces tapped on it (NEAR_COST)."""
    return 1.0 + (NEAR_COST[0] + NEAR_COST[1] * (n - 1) if n > 0 and NEAR_FIELD else 0.0)


def near_field_faces(b, definition, tapped, both, region: str) -> dict:
    """{tap: dict(centre, normal, r, side)} of the driver faces tapped on a line (B-177): the face's plane and radius
    from the build's surface, side "front" or "rear" for a diaphragm inside the line (both), the normal then pointing
    to its front. Only faces with an Sd."""
    out = {}
    for dn in tapped:
        sd, bd = b.surfaces.get(dn), b.drivers.get(dn) or {}
        if sd is None or not bd.get("Sd") or not sd.get("area"):
            continue
        n = np.asarray(sd["normal"], float)
        n = n / (np.linalg.norm(n) or 1.0)
        r = float(np.sqrt(float(sd["area"]) / np.pi))
        if dn in both:
            sgn = 1 if sd.get("method") == "faces" else next(e.params.get("front_sign", 1) for e in
                                                             definition.driver_like() if e.name == dn)
            for side in ("front", "rear"):
                c = sd.get("rear_centre", sd["centre"]) if side == "rear" else sd["centre"]
                out[f"{dn}:{side}"] = dict(centre=np.asarray(c, float).tolist(), normal=(n * sgn).tolist(), r=r,
                                           side=side)
            continue
        c = sd.get("rear_centre", sd["centre"]) if (sd.get("method") == "faces" and bd.get("front") != region) \
            else sd["centre"]                            # as the tap point
        out[dn] = dict(centre=np.asarray(c, float).tolist(), normal=n.tolist(), r=r, side=None)
    return out


def _extract_near(md, a, b_, s: Tier1Settings, walls, depth: float, near):
    """_extract, and the near-field solve of each face in near as res.near: near_field_solves on a 3D mesh,
    near_field_section_solves on a 2.5D section (B-308). A failed solve is stored as dict(error): the run then keeps
    the coaxial-duct estimate."""
    res = _extract(md, a, b_, s, walls, depth)
    if res.dim == 2:
        try:
            res.body_mu = body_line_mass(res, md)
        except Exception:                                # noqa: BLE001 - the section's flow as it is
            res.body_mu = []
    if near:
        out = {}
        if res.dim != 3:
            try:
                out = near_field_section_solves(md, [x for x in (a, b_) if x is not None], near, s.order, walls)
            except Exception as ex:                      # noqa: BLE001 - the estimate stays (noted)
                out = {k: dict(error=str(ex) or type(ex).__name__) for k in near}
        else:
            try:
                out = near_field_solves(md, [x for x in (a, b_) if x is not None], near, s.order, walls)
            except Exception as ex:                      # noqa: BLE001 - the estimate stays (noted)
                out = {k: dict(error=str(ex) or type(ex).__name__) for k in near}
        res.near = out
    return res


def near_field_solve(md, ends, face: dict, order: int = 1, walls=None) -> dict:
    """One face's near_field_solves; an error raised."""
    r = near_field_solves(md, ends, {"face": face}, order, walls)["face"]
    if "error" in r:
        raise ValueError(r["error"])
    return r


def near_field_solves(md, ends, faces: dict, order: int = 1, walls=None) -> dict:
    """B-177: the static mass from each driver face tapped on a line to the line's open ends, on the line's own mesh.
    Laplace with a unit volume flow spread uniformly over the face and phi = 0 on the ends (the caps); walls and all
    other surfaces no flow. Returns {key: dict(G, area, dofs, seconds) or dict(error)}: G = a(u, u) for the unit flow
    (1/m), the acoustic mass rho G. The face: the boundary facets within NEAR_BAND of its plane and inside its radius,
    for a diaphragm inside the line those on its own side (the element behind the facet in front of or behind the
    plane). The faces share one matrix and one multigrid hierarchy."""
    from skfem import FacetBasis, LinearForm, asm

    from .extraction import _elements, crack, spd_solve, stiffness
    t0 = time.perf_counter()
    if walls:
        md = crack(md, walls)
    m = md.mesh
    el = _elements(3, order)
    q = 2 if order == 1 else 4
    bf = m.boundary_facets()
    P = m.p[:, m.facets[:, bf]].mean(1)
    out, loads = {}, {}
    for key, face in faces.items():
        c0 = np.asarray(face["centre"], float)
        n = np.asarray(face["normal"], float)
        r = float(face["r"])
        dist = (P - c0[:, None]).T @ n
        rad = np.linalg.norm((P - c0[:, None]) - np.outer(n, dist), axis=0)
        sel = (np.abs(dist) < NEAR_BAND) & (rad < r * NEAR_RIM)
        if face.get("side"):
            ec = m.p[:, m.t[:, m.f2t[0, bf]]].mean(1)
            into = ((ec - c0[:, None]).T @ n) > 0
            sel &= into if face["side"] == "front" else ~into
        fcs = bf[sel]
        if len(fcs) == 0:
            out[key] = dict(error="face not found in the line mesh")  # text-rule: not shown
            continue
        fb = FacetBasis(m, el, facets=fcs, intorder=q)
        A = float(fb.dx.sum())
        lo, hi = NEAR_AREA
        if not lo * np.pi * r * r <= A <= hi * np.pi * r * r:
            out[key] = dict(error=f"face found with {A * 1e4:.0f} cm² against {np.pi * r * r * 1e4:.0f} cm²")  # text-rule: not shown
            continue
        loads[key] = (fb, A)
    if not loads:
        return out
    phase("solving the air mass at the driver face" if len(loads) == 1
          else f"solving the air mass at {len(loads)} driver faces")
    ib, K = stiffness(m, order)                          # (the line's own, when its flow was solved on this mesh)
    D = [ib.get_dofs(md.facets[e]).all() for x in ends for e in x.split(GROUP) if len(md.facets.get(e, [])) > 0]
    if not D:
        return dict(out, **{k: dict(error="no open end in the line mesh") for k in loads})  # text-rule: not shown
    unused = np.nonzero(np.abs(K.diagonal()) < 1e-300)[0]   # a wall's copied nodes no element uses
    D = np.unique(np.concatenate(D + [unused]))
    I = ib.complement_dofs(D)
    Ki = K[I][:, I].tocsr()
    for key, (fb, A) in loads.items():
        t1 = time.perf_counter()
        g = asm(LinearForm(lambda v, w: v), fb) / A      # a unit volume flow, uniform over the face
        u = np.zeros(ib.N)
        try:
            ok = False
            if Ki.shape[0] > 0:
                x = spd_solve(Ki, g[I], NEAR_TOL, 400, rhs=len(loads))
                ok = float(np.linalg.norm(g[I] - Ki @ x) / max(np.linalg.norm(g[I]), 1e-300)) <= 10 * NEAR_TOL
            if not ok:
                x = solve_spd(Ki, g[I], 3, tol=1e-10)[0]
            u[I] = x
            out[key] = dict(G=float(g @ u), area=A, dofs=int(ib.N),
                            seconds=time.perf_counter() - t1 + (t1 - t0) / len(loads))
        except Exception as ex:                          # noqa: BLE001 - the estimate stays (noted)
            out[key] = dict(error=str(ex) or type(ex).__name__)
    return out


MODE_KH = 0.6                        # B-308: the depth modes are solved up to k h = this, h the section's cells at the face
MODE_REACH = 6.0                     # a depth mode n >= 1 decays as exp(-k d): solved within d = MODE_REACH / k of the face
#                                      (its energy outside that within exp(-12))
MODE_TOL = 1e-4                      # the modes stop where the last two add less than this share of the energy so far
#                                      (Othorn's front face: G_n ~ n^-3, the rest 2e-5 of G)
MODE_MAX = 400                       # at most this many depth modes


def _depth_projection(s, r: float, zc: float, W: float, n: int) -> np.ndarray:
    """B-308: a circular face's flow across the depth, projected on depth mode n. The face (radius r, centre zc along
    the axis, 0..W the span) at lateral position s covers zc - h..zc + h, h = sqrt(r^2 - s^2). Modes c_0 = 1 / sqrt(W),
    c_n = sqrt(2 / W) cos(n pi z / W): the integral of c_n over that chord."""
    h = np.sqrt(np.clip(r * r - np.asarray(s, float) ** 2, 0.0, None))
    lo, hi = np.clip(zc - h, 0.0, W), np.clip(zc + h, 0.0, W)
    if n == 0:
        return (hi - lo) / np.sqrt(W)
    k = n * np.pi / W
    return np.sqrt(2.0 / W) * (np.sin(k * hi) - np.sin(k * lo)) / k


def _lu_solve(A):
    """A solve with SuperLU's factor of A (the coupled depth modes: PARDISO stopped the process on them)."""
    from scipy.sparse.linalg import splu
    return splu(A.tocsc(), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0,
                options=dict(SymmetricMode=True)).solve


def _spd_factor(A, last=None):
    """A solve with the symmetric positive definite A: PARDISO's factor where it loads, else SuperLU's. last: the solve
    of a matrix with the same pattern, its PARDISO analysis reused."""
    from scipy.sparse.linalg import splu

    from .sparse_solve import pardiso, set_threads
    A = A.tocsr()
    s = getattr(last, "pardiso", None)
    if s is not None:
        try:
            s.refactor(A)
            f = lambda b: s.solve(np.asarray(b, float))  # noqa: E731
            f.pardiso = s
            return f
        except Exception:                                # noqa: BLE001 - a new factor below
            pass
    m = pardiso() if A.shape[0] > 2000 else None
    if m is not None:
        try:
            set_threads()
            s = m.MKLPardisoSolver(A, matrix_type=2)
            f = lambda b: s.solve(np.asarray(b, float))  # noqa: E731
            f.pardiso = s
            return f
        except Exception:                                # noqa: BLE001 - SuperLU then
            pass
    return splu(A.tocsc()).solve


def _mode_overlap(lo, hi, W: float, N: int) -> tuple[np.ndarray, np.ndarray]:
    """B-310: (A, B), each (N + 1, N + 1, points): the integrals over z = lo..hi of c_m c_n and of c_m' c_n', the
    depth modes c_0 = 1 / sqrt(W), c_n = sqrt(2 / W) cos(n pi z / W) (_depth_projection)."""
    k = np.arange(N + 1) * np.pi / W
    sc = np.where(np.arange(N + 1) == 0, 1.0 / np.sqrt(W), np.sqrt(2.0 / W))
    a, b = k[:, None, None], k[None, :, None]
    L, H = np.asarray(lo, float)[None, None, :], np.asarray(hi, float)[None, None, :]

    def cint(f):                                         # the integral of cos(f z) over lo..hi
        z = np.abs(f) < 1e-12
        fs = np.where(z, 1.0, f)
        return np.where(z, H - L, (np.sin(fs * H) - np.sin(fs * L)) / fs)
    cm, cp = cint(a - b), cint(a + b)
    s2 = sc[:, None, None] * sc[None, :, None]
    return 0.5 * (cm + cp) * s2, 0.5 * a * b * (cm - cp) * s2


COUPLED_REACH = 4.0                  # B-310: the coupled modes solved within COUPLED_REACH / k_n (exp(-8)). The 15 mm
#                                      motor: every feature the same within 0.001 % at 6
COUPLED_PER_BODY = 4.0               # B-310: depth modes per body depth: the last mode's half wave W / N at most a quarter
#                                      of the body's extent along the axis. The 15 mm motor (90 mm in 164 mm): 8, 12 and
#                                      24 modes give every feature within 0.002 %
COUPLED_MAX = 32                     # at most this many coupled modes


def coupled_modes(W: float, bodies, k_ax: int, nmax: int) -> int:
    """B-310: the depth modes of a coupled solve: COUPLED_PER_BODY per body depth, the least body's extent along
    the axis k_ax, at most nmax (the section's cells) and COUPLED_MAX."""
    ext = []
    for b in bodies:
        a = np.asarray(b["axis"], float)
        a = a / (np.linalg.norm(a) or 1.0)
        ext.append(2 * float(b["radius"]) * np.sqrt(max(1 - a[k_ax] ** 2, 0.0)) + float(b["length"]) * abs(a[k_ax]))
    e = min(ext) if ext else W
    return int(max(2, min(nmax, COUPLED_MAX, np.ceil(COUPLED_PER_BODY * W / max(e, 1e-3)))))


def _blocked(x, k_ax: int, ax, z0: float, W: float, bodies, bores) -> list:
    """B-310: the depth intervals (lo, hi), z from the span's start, that are not air at section points x (2, n): a
    body's chord along the axis, and in a cut-out bore's slab the depth outside the bore's chord."""
    Q = np.zeros((x.shape[1], 3))
    Q[:, ax[0]], Q[:, ax[1]] = x[0], x[1]
    out = []
    for b in bodies or ():
        lo, hi = body_interval(Q, k_ax, b)
        lo, hi = np.clip(lo - z0, 0.0, W), np.clip(hi - z0, 0.0, W)
        out.append((lo, np.maximum(hi, lo)))
    for b in bores or ():
        if abs(float(b["axis"][k_ax])) > 0.5:
            continue
        inside, ch = bore_chord(Q, k_ax, b, (z0, z0 + W))
        zc = float(b["start"][k_ax]) - z0
        lo_b = np.clip(zc - ch / 2, 0.0, W)
        out.append((np.zeros(len(Q)), np.where(inside, lo_b, 0.0)))
        out.append((np.where(inside, lo_b + ch, W), np.full(len(Q), W)))
    return out


def near_field_section_solves(md, ends, faces: dict, order: int = 1, walls=None) -> dict:
    """B-308: near_field_solves on a 2.5D section. A driver face on a wall parallel to the extrusion axis (or a
    diaphragm inside the line) is a segment of the section, a circle in the build. Its static flow is the sum of the
    depth modes cos(n pi z / W) of the extrusion, each a 2D problem on the section: -div(grad u) + k_n^2 u = 0,
    k_n = n pi / W. Its flux on the face's segment is the circle's flow at that point projected on the mode
    (_depth_projection). The energies add up: G = sum G_n. Mode 0 carries the flow to the open ends, the others decay
    within W / (n pi) of the face. Exact for a pure extrusion: Othorn's front face 1187.7 g on the section against
    1188.8 g in 3D. A face in an end panel of the extrusion (its normal along the axis) is a disc on the section, its
    flow entering every mode at that end, and its bore along the axis adds the bore's own flow, length / area.
    A triangle's share of the depth weights each mode. Where the depth is not the extrusion's, the modes are solved
    together, the 3D problem on coupled_modes modes (_coupled_modes, _mode_overlap): a cut-out bore beside the face
    (the flow runs straight down it, the separate modes would spread it across the whole depth: the T duct's 80 mm
    hole 18 mm deep, 7.17 g against 6.93 g in 3D, together 6.91 g), and B-310 a body within the modes' reach of a face
    (a motor proxy behind the cone). Same result as near_field_solves: G for a unit volume flow uniform over
    the face."""
    from skfem import Basis, BilinearForm, FacetBasis, LinearForm, asm

    from .extraction import _elements, crack, stiffness, thickness
    t0 = time.perf_counter()
    sec = (getattr(md, "stats", None) or {}).get("section")
    if sec is None:
        return {k: dict(error="2.5D section without its axis") for k in faces}   # text-rule: not shown
    k_ax, z0, W = int(sec["axis"]), float(sec["z0"]), float(sec["height"])
    bodies, bores = sec.get("bodies") or [], sec.get("bores") or []
    th = thickness(md)
    if th is not None:
        th = np.minimum(th, 1.0)                         # (a bore along the axis: its own flow, bore_G)
    if walls:
        md = crack(md, walls)
    m = md.mesh
    ax = [i for i in range(3) if i != k_ax]
    el = _elements(2, order)
    q = 6 if order == 1 else 8
    bf = m.boundary_facets()
    P = m.p[:, m.facets[:, bf]].mean(1)
    out, loads = {}, {}
    for key, face in faces.items():
        c3, n3 = np.asarray(face["centre"], float), np.asarray(face["normal"], float)
        n3 = n3 / (np.linalg.norm(n3) or 1.0)
        r = float(face["r"])
        c2 = c3[ax]
        lo, hi = NEAR_AREA
        if abs(n3[k_ax]) > 0.999:                        # a face in an end panel: a disc on the section
            zf = c3[k_ax] - z0
            if -NEAR_BAND > zf > -1.0 or W + NEAR_BAND < zf < W + 1.0 or -NEAR_BAND <= zf <= NEAR_BAND or \
                    W - NEAR_BAND <= zf <= W + NEAR_BAND:
                end = 0.0 if zf < W / 2 else W
            else:
                out[key] = dict(error="face inside the extrusion's span")   # text-rule: not shown
                continue
            near_el = np.nonzero(np.hypot(*(m.p[:, m.t].mean(1) - c2[:, None])) < r + 0.05)[0]
            fb = Basis(m, el, elements=near_el, intorder=q)
            inside = lambda x, c2=c2, r=r: (np.hypot(x[0] - c2[0], x[1] - c2[1]) <= r).astype(float)   # noqa: E731
            A = float((inside(fb.global_coordinates().value) * fb.dx).sum())
            if not lo * np.pi * r * r <= A <= hi * np.pi * r * r:
                out[key] = dict(error=f"face found with {A * 1e4:.0f} cm² against {np.pi * r * r * 1e4:.0f} cm²")  # text-rule: not shown
                continue
            proj = lambda x, n, inside=inside, end=end: inside(x) * (   # noqa: E731
                1.0 / np.sqrt(W) if n == 0 else np.sqrt(2.0 / W) * np.cos(n * np.pi * end / W))
            bore = abs(zf - end)                         # the bore along the axis, beyond the span
            loads[key] = dict(fb=fb, A=A, proj=proj, c2=c2, r=r, kind="cap", extra=bore / A, G=[],
                              at=near_el[np.unique(np.nonzero(inside(fb.global_coordinates().value))[0])])
            continue
        if np.linalg.norm(n3[ax]) < 0.999:
            out[key] = dict(error="face slanted to the extrusion axis")   # text-rule: not shown
            continue
        n2 = n3[ax] / np.linalg.norm(n3[ax])
        t2 = np.array([-n2[1], n2[0]])
        dist = (P - c2[:, None]).T @ n2
        lat = (P - c2[:, None]).T @ t2
        sel = (np.abs(dist) < NEAR_BAND) & (np.abs(lat) < r * NEAR_RIM)
        if face.get("side"):
            ec = m.p[:, m.t[:, m.f2t[0, bf]]].mean(1)
            into = ((ec - c2[:, None]).T @ n2) > 0
            sel &= into if face["side"] == "front" else ~into
        fcs = bf[sel]
        if len(fcs) == 0:
            out[key] = dict(error="face not found in the line's section")   # text-rule: not shown
            continue
        fb = FacetBasis(m, el, facets=fcs, intorder=q)
        zc = c3[k_ax] - z0
        sq = lambda x, c2=c2, t2=t2: (x[0] - c2[0]) * t2[0] + (x[1] - c2[1]) * t2[1]   # noqa: E731
        A = float((_depth_projection(sq(fb.global_coordinates().value), r, zc, W, 0) * np.sqrt(W) * fb.dx).sum())
        if not lo * np.pi * r * r <= A <= hi * np.pi * r * r:
            out[key] = dict(error=f"face found with {A * 1e4:.0f} cm² against {np.pi * r * r * 1e4:.0f} cm²")  # text-rule: not shown
            continue
        proj = lambda x, n, sq=sq, r=r, zc=zc: _depth_projection(sq(x), r, zc, W, n)   # noqa: E731
        loads[key] = dict(fb=fb, A=A, proj=proj, c2=c2, n2=n2, t2=t2, r=r, kind="edge", extra=0.0, G=[],
                          at=m.f2t[0, fcs])
    if not loads:
        return out
    phase("solving the air mass at the driver face" if len(loads) == 1
          else f"solving the air mass at {len(loads)} driver faces")
    ib, K = stiffness(m, order, th)
    kq = np.ones(ib.dx.shape) if th is None else np.repeat(np.asarray(th, float)[:, None], ib.dx.shape[1], 1)
    M = asm(BilinearForm(lambda u, v, w: w.k * u * v), ib, k=kq).tocsr()
    D = [ib.get_dofs(md.facets[e]).all() for x in ends for e in x.split(GROUP) if len(md.facets.get(e, [])) > 0]
    if not D:
        return dict(out, **{k: dict(error="no open end in the line's section") for k in loads})  # text-rule: not shown
    unused = np.nonzero(np.abs(K.diagonal()) < 1e-300)[0]
    D = np.unique(np.concatenate(D + [unused]))
    X = ib.doflocs
    dseg = np.full(ib.N, np.inf)                         # each mesh point's distance from the nearest face
    for L in loads.values():
        d = X - L["c2"][:, None]
        if L["kind"] == "cap":
            dseg = np.minimum(dseg, np.clip(np.hypot(d[0], d[1]) - L["r"], 0.0, None))
        else:
            dseg = np.minimum(dseg, np.hypot(np.clip(np.abs(d.T @ L["t2"]) - L["r"], 0.0, None), d.T @ L["n2"]))
    at = np.concatenate([L["at"] for L in loads.values()])   # the cells at the faces
    hf = float(np.sqrt(2.0 * np.mean(ib.dx[at].sum(1))))
    nmax = int(min(MODE_MAX, np.floor(MODE_KH * W / (np.pi * hf))))
    free = np.ones(ib.N, bool)
    free[D] = False

    def load(L, n):
        return asm(LinearForm(lambda v, w: L["proj"](w.x, n) / L["A"] * v), L["fb"])
    reach = MODE_REACH * W / np.pi                       # mode 1's
    near_body = [b for b in bodies
                 if np.any(dseg[ib.element_dofs[:, _body_cells(m, k_ax, ax, z0, W, [b])].ravel()] < reach)]
    side_bores = [b for b in bores if abs(float(b["axis"][k_ax])) < 0.5 and float(b["length"]) > 0]
    try:
        if near_body or side_bores:
            nc = coupled_modes(W, near_body + side_bores, k_ax, nmax)
            G = _coupled_modes(m, ib, M if th is None else None, free, dseg, loads, load, k_ax, ax, z0, W,
                               bodies, bores, nc, order)
            for key, g in G.items():
                loads[key].update(G=g, modes=nc + 1)
        else:
            Rmax, regions = float(dseg[np.isfinite(dseg)].max()), {}
            for n in range(nmax + 1):
                kn = n * np.pi / W
                bs = {}
                for key, L in loads.items():
                    b = load(L, n)
                    if n == 0 or np.abs(b).max() > 1e-4 * np.abs(L["b0"]).max():   # (a face centred in the depth:
                        bs[key] = b                      # no odd mode. Below this its energy is under 1e-8 of mode 0's)
                    if n == 0:
                        L["b0"] = b
                    else:
                        L["G"].append(0.0)
                if not bs:
                    continue
                j = 0 if n == 0 else max(0, int(np.floor(np.log2(Rmax * kn / MODE_REACH))))
                if j not in regions:                     # regions halving in size: one analysis each, then refactored
                    regions[j] = [np.nonzero(free & (dseg < Rmax / 2 ** j if j else True))[0], None]
                I = regions[j][0]
                regions[j][1] = solve = _spd_factor((K if n == 0 else K + kn * kn * M)[I][:, I], regions[j][1])
                for key, b in bs.items():
                    g = float(b[I] @ solve(b[I]))
                    if n == 0:
                        loads[key]["G"].append(g)
                    else:
                        loads[key]["G"][-1] = g
                if n >= 2 and all(sum(L["G"][-2:]) < MODE_TOL * sum(L["G"]) for L in loads.values()):
                    break                                # (two modes: a centred face has no odd ones)
    except Exception as ex:                              # noqa: BLE001 - the estimate stays (noted)
        return dict(out, **{k: dict(error=str(ex) or type(ex).__name__) for k in loads})
    for key, L in loads.items():
        G = np.asarray(L["G"], float)
        out[key] = dict(G=float(G.sum() + L["extra"]), modes=int(L.get("modes", len(G))), area=L["A"],
                        dofs=int(ib.N), coupled=bool(near_body or side_bores),
                        seconds=(time.perf_counter() - t0) / len(loads))
    return out


def _body_cells(m, k_ax: int, ax, z0: float, W: float, bodies) -> np.ndarray:
    """The section's cells whose centre lies in a body's footprint."""
    c = m.p[:, m.t].mean(1)
    iv = _blocked(c, k_ax, ax, z0, W, bodies, ())
    return np.nonzero(np.any([hi > lo for lo, hi in iv], axis=0))[0] if iv else np.zeros(0, int)


BLOCKED_KEEP = 1e-3                  # B-310: the share of the energy a blocked depth keeps. The modes can hold a field
#                                      inside a body, which then costs nothing: the matrix is singular without it. Its
#                                      error is of this order (the 15 mm motor: the same G at 1e-3 and 1e-4 within ...)


def _coupled_system(m, ib, keeps, k_ax, ax, z0, W, bodies, bores, order, M1=None):
    """B-310: the depth modes 0..N (one region of mesh points each, keeps[n]) on one matrix, where bodies and the bores
    beside them take part of the depth: the energy of u = sum u_n(x) c_n(z) over the air only, each section point's
    blocked depth (_blocked) taken out through _mode_overlap. Returns (base, delta, regions, off): base the separate
    modes at the whole depth, delta the blocked depth's share coupling them, regions [(points, index)] per mode, off
    the offsets of the modes in the unknowns."""
    from scipy import sparse as sp
    from skfem import Basis, BilinearForm, asm
    from skfem.helpers import dot, grad

    from .extraction import _elements
    N = len(keeps) - 1
    K1 = asm(BilinearForm(lambda u, v, w: dot(grad(u), grad(v))), ib).tocsr()
    M1 = asm(BilinearForm(lambda u, v, w: u * v), ib).tocsr() if M1 is None else M1
    cells = np.unique(np.concatenate([_body_cells(m, k_ax, ax, z0, W, bodies)] + [
        np.nonzero(np.any([hi > lo for lo, hi in _blocked(m.p[:, m.t].mean(1), k_ax, ax, z0, W, (), [b])],
                          axis=0))[0] for b in bores if abs(float(b["axis"][k_ax])) < 0.5]))
    regions = []
    for keep in keeps:
        idx = np.full(ib.N, -1)
        sel = np.nonzero(keep)[0]
        idx[sel] = np.arange(len(sel))
        regions.append((sel, idx))
    off = np.cumsum([0] + [len(r[0]) for r in regions])
    Ntot = int(off[-1])
    rows, cols, vals = [], [], []
    for n in range(N + 1):                               # the separate modes, the whole depth
        sel = regions[n][0]
        kn = n * np.pi / W
        A = (K1 + kn * kn * M1)[sel][:, sel].tocoo()
        rows.append(A.row + off[n])
        cols.append(A.col + off[n])
        vals.append(A.data)
    base = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(Ntot, Ntot))
    rows, cols, vals = [np.zeros(0, int)], [np.zeros(0, int)], [np.zeros(0)]
    if len(cells):                                       # the blocked depth: every pair of modes coupled
        bb = Basis(m, _elements(2, order), elements=cells, intorder=4 if order == 1 else 6)
        x = bb.global_coordinates().value                # (2, cells, points)
        npnt = x.shape[1] * x.shape[2]
        Am, Bm = np.zeros((N + 1, N + 1, npnt)), np.zeros((N + 1, N + 1, npnt))
        for lo, hi in _blocked(x.reshape(2, -1), k_ax, ax, z0, W, bodies, bores):
            a_, b_ = _mode_overlap(lo, hi, W, N)
            Am += (1.0 - BLOCKED_KEEP) * a_
            Bm += (1.0 - BLOCKED_KEEP) * b_
        sh = (N + 1, N + 1) + x.shape[1:]
        Am, Bm = (Am * bb.dx.ravel()).reshape(sh), (Bm * bb.dx.ravel()).reshape(sh)
        nb = bb.Nbfun
        phi = np.array([bb.basis[i][0].value for i in range(nb)])          # (nb, cells, points)
        gph = np.array([bb.basis[i][0].grad for i in range(nb)])          # (nb, 2, cells, points)
        loc = -(np.einsum("mncp,ijcp->mnijc", Am, np.einsum("idcp,jdcp->ijcp", gph, gph))
                + np.einsum("mncp,ijcp->mnijc", Bm, np.einsum("icp,jcp->ijcp", phi, phi)))
        dofs = bb.element_dofs                           # (nb, cells)
        for mm in range(N + 1):
            R = np.broadcast_to(regions[mm][1][dofs][:, None, :], (nb, nb, dofs.shape[1]))
            for nn in range(N + 1):
                C = np.broadcast_to(regions[nn][1][dofs][None, :, :], (nb, nb, dofs.shape[1]))
                ok = (R >= 0) & (C >= 0)
                rows.append(R[ok] + off[mm])
                cols.append(C[ok] + off[nn])
                vals.append(loc[mm, nn][ok])
    delta = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(Ntot, Ntot))
    return base, delta, regions, off


def _coupled_modes(m, ib, M0, free, dseg, loads, load, k_ax, ax, z0, W, bodies, bores, N, order) -> dict:
    """B-310: the faces' static flow with the depth modes 0..N solved together (_coupled_system): mode 0 on the
    whole section, mode n within MODE_REACH / k_n of the faces. Returns {face: [G]}, the energy of the whole solve."""
    keeps = [free if n == 0 else free & (dseg < COUPLED_REACH * W / (n * np.pi)) for n in range(N + 1)]
    base, delta, regions, off = _coupled_system(m, ib, keeps, k_ax, ax, z0, W, bodies, bores, order, M0)
    solve = _lu_solve(base + delta)
    out = {}
    for key, L in loads.items():
        b = np.concatenate([load(L, n)[regions[n][0]] for n in range(N + 1)])
        out[key] = [float(b @ solve(b))]
    return out


BODY_FLOW = _os.environ.get("SOLIDWAVES_T1_BODY_FLOW", "1") != "0"   # B-310: a body's 3D mass in the line's flow


def body_line_mass(res, md, N: int | None = None) -> list:
    """B-310: the mass a body (a motor proxy) adds to a line's flow beyond the section's share of the depth. The
    section weights the flow by the depth the body leaves, as if the air beside it were parallel layers; in 3D the
    flow also bends round the body along the axis. With the depth modes coupled through the body (_coupled_system)
    the line's own flow (res.phi, mode 0) loses energy E = r A^-1 r, r the coupling of mode 0 into the others: its
    conductance Q falls to Q - E, the line's inertance rises by 1 / (Q - E) - 1 / Q. Solved within MODE_REACH * W / pi
    of the body, the flow held at the section's beyond. Returns [(phi_lo, phi_hi, inertance (1/m))], one per body,
    the potentials its cells span: to_profile adds the inertance to those bins."""
    sec = (getattr(md, "stats", None) or {}).get("section") or {}
    bodies = sec.get("bodies") or []
    if not bodies or not BODY_FLOW or getattr(res, "dim", 3) != 2:
        return []
    m = res.mesh
    if m.nvertices != len(res.phi):
        return []
    from skfem import Basis, ElementTriP1
    k_ax, z0, W = int(sec["axis"]), float(sec["z0"]), float(sec["height"])
    ax = [i for i in range(3) if i != k_ax]
    order = 1                                            # (phi on the vertices)
    ib = Basis(m, ElementTriP1(), intorder=2)
    phi = np.asarray(res.phi, float)
    out = []
    reach = COUPLED_REACH * W / np.pi
    for b in bodies:
        cells = _body_cells(m, k_ax, ax, z0, W, [b])
        if not len(cells):
            continue
        cb = m.p[:, m.t[:, cells]].reshape(2, -1)
        d = np.min(np.hypot(*(ib.doflocs[:, :, None] - cb[:, None, :])), axis=1) if cb.shape[1] < 4000 else             np.hypot(*(ib.doflocs - cb.mean(1)[:, None]))
        keep = d < reach
        free = keep.copy()
        edge = np.unique(m.t[:, np.any(~keep[m.t], axis=0)])     # the region's rim: held at the section's flow
        free[edge] = False
        Nb = coupled_modes(W, [b], k_ax, MODE_MAX) if N is None else N
        keeps = [free] + [free & (d < COUPLED_REACH * W / (n * np.pi)) for n in range(1, Nb + 1)]
        base, delta, regions, off = _coupled_system(m, ib, keeps, k_ax, ax, z0, W, [b], (), order)
        u0 = np.sqrt(W) * phi                            # mode 0 of the section's flow, phi = u0 c_0
        sel0 = regions[0][0]
        r = -(delta[:, off[0]:off[1]] @ u0[sel0])
        r[off[0]:off[1]] = 0.0                           # (mode 0 is the section's own solution)
        E = float(r @ _lu_solve(base + delta)(r))
        Q = float(res.Q)
        if not np.isfinite(E) or E <= 0 or E >= Q:
            continue
        ph = phi[np.unique(m.t[:, cells])]
        out.append((float(ph.min()), float(ph.max()), 1.0 / (Q - E) - 1.0 / Q))
    return out


def mouth_flow(md, x: str, mouth: str, others, order: int = 1, depth: float = 1.0, walls: dict | None = None,
               siblings=()):
    """B-006 / B-088 (21.11): the static flow from a branch's cut x into its main line with the mouth as a piston. The
    Laplace problem of the main line's region: phi = 0 on x, phi = 1 on the main line's other open ends (others), and
    on the mouth a uniform normal velocity whose mean potential is 1, the mouth's own condition in Tier 1 (a piston
    radiator: its radiation mass is the piston's, outside this solve). Walls and all other surfaces: no flow. Two
    solves: (i) phi = 1 on others, no flow through the mouth, (ii) phi = 0 on others, a unit outflow spread uniformly
    over the mouth; phi = (i) + alpha (ii) with the mouth's mean potential 1. Returns (Q, mean potential of (ii) on the
    mouth) with Q the flux from x for a unit potential difference (m; rho / Q the inertance from x to the grounded
    ends and mouth). A plain phi = 1 on the mouth lets the branch's flow take the shortest way to its nearest part,
    a uniform velocity makes it spread over the whole mouth, as the piston does: COMPOUND1 v3 41 mm plain (B-088), 111 mm
    as a piston; COMPOUND1 MK1 131 / 132 mm.
    siblings (block 4): the cuts of other branches joining the same main line near the same mouth, walls in this solve.
    The third value returned is {cut: its mean potential}: with x at 0 and the ground at 1, the static mutual mass from x
    to a sibling j is M_jx = (rho / Q) (1 - mean phi_j) (junction_mutuals)."""
    from skfem import FacetBasis, LinearForm, asm, condense

    from .extraction import _elements, crack, stiffness, thickness
    if walls:
        md = crack(md, walls)
    m = md.mesh
    dim = m.dim()
    H = depth if dim == 2 else 1.0
    th = thickness(md) if dim == 2 else None             # (a body's depth out of the section)
    for c in [x, mouth, *others]:
        if len(md.facets.get(c, [])) == 0:
            raise ValueError(f"the surface {c!r} is not part of this line's mesh")
    el = _elements(dim, order)
    ib, A = stiffness(m, order, th)                      # (both solves share it and their multigrid set-up)
    fb = FacetBasis(m, el, facets=md.facets[mouth], intorder=2 if order == 1 else 4)
    k = np.ones_like(fb.dx) if th is None else np.repeat(th[m.f2t[0][md.facets[mouth]]][:, None], fb.dx.shape[1], 1)
    L_P = float((fb.dx * k).sum())
    g = asm(LinearForm(lambda v, w: w.k * v / L_P), fb, k=k)   # a unit outflow, uniform over the mouth; g @ phi: its mean
    D0 = ib.get_dofs(md.facets[x]).all()
    D1 = np.unique(np.concatenate([ib.get_dofs(md.facets[o]).all() for o in others])) if others else np.zeros(0, int)
    D1 = np.setdiff1d(D1, D0)
    unused = np.nonzero(np.abs(A.diagonal()) < 1e-300)[0]  # nodes no element uses (a wall's copies)

    def solve(x1, load):
        D = np.unique(np.r_[D0, D1, unused])
        u = np.zeros(ib.N)
        u[D1] = x1
        Ai, bi = condense(A, load, x=u, I=ib.complement_dofs(D))[:2]
        u[ib.complement_dofs(D)] = solve_spd(Ai.tocsr(), bi, dim, tol=1e-10)[0]
        return u
    u2 = solve(0.0, g)
    p2 = float(g @ u2)                                   # (ii): the mouth's mean potential for a unit outflow

    def means(u):                                        # each sibling cut's mean potential (a wall here)
        out = {}
        for c in siblings or ():
            if len(md.facets.get(c, [])) == 0:
                continue
            fs = FacetBasis(m, el, facets=md.facets[c], intorder=2 if order == 1 else 4)
            out[c] = float(asm(LinearForm(lambda v, w: v), fs) @ u / fs.dx.sum())
        return out
    if len(D1) == 0:                                     # a closed main line: all the flow leaves by the mouth
        u = (1.0 / p2) * u2                              # (phi = 0 on x, the mouth's mean potential 1)
        return H / p2, p2, means(u)
    u1 = solve(1.0, np.zeros(ib.N))
    u = u1 + (1.0 - float(g @ u1)) / p2 * u2
    return H * float(u @ (A @ u)), p2, means(u)


def _branch_job(step_path, definition_dict, line, x, ends, s_dict, exempt, walls, mouth=None, siblings=None,
                section=None):
    """B-088, the static flow from a branch's cut x into the main line it joins (in a worker process): the Laplace
    extraction of the main line's region with phi = 0 on x and phi = 1 on the main line's ends together (both, or the
    open one of a closed line). rho / Q is the static inertance from x to those ends (junction_corrections).
    mouth (B-006, 21.11): the main line's mouth near x, as a piston (mouth_flow); the mouth is meshed with the ends.
    siblings (block 4): the other branch cuts at that mouth, meshed with the ends as walls; their mean potentials in
    the record ("sib") give the branches' mutual masses (junction_mutuals). section: as _line_job."""
    s = Tier1Settings(**s_dict)
    w = _walls(walls)
    _JOB_COST[0] = BRANCH_COST                           # (line_h sizes the mesh with its solves)
    sib = [c for c in (siblings or ()) if c != x]
    cut = GROUP.join(list(ends) + ([mouth] if mouth and mouth not in ends else []) + sib)
    others = [e for e in ends if e != mouth]

    def piston(md, depth=1.0):
        Q, p2, phis = mouth_flow(md, x, mouth, others, s.order, depth, w, sib)
        return dict(kind="branch", Q=float(Q), mouth=mouth, phi_mouth=p2, rule="piston",
                    **({"sib": phis} if sib else {}))
    if section is not None:
        try:
            if mouth:
                return dict(piston(section["md"], section["how"]["height"]), method="2.5D section")
            res = _extract(section["md"], x, GROUP.join(ends), s, w, section["how"]["height"])
            return dict(kind="branch", Q=float(res.Q), area=float(res.area_a), method="2.5D section")
        except Exception:                                # noqa: BLE001 - from the STEP below, as before
            pass
    d = Definition.from_dict(definition_dict)
    try:
        res, how = _line_profile(step_path, d, line, x, cut, s, exempt=[e for e in exempt if e != x and e not in sib],
                                 walls=w, lean=LEAN_JOB_BUILD, solve=piston if mouth else None)
    except Exception as ex:                              # noqa: BLE001 - the junction keeps Dubos' inner correction
        return dict(kind="branch", Q=0.0, error=str(ex))
    if mouth:
        return dict(res, method="2.5D section" if how.get("ok") else "3D")
    return dict(kind="branch", Q=float(res.Q), area=float(res.area_a), method="2.5D section" if how.get("ok") else "3D")


CHAMBER_MATRIX = _os.environ.get("SOLIDWAVES_T1_MATRIX", "1") != "0"   # B-083 / B-061 / B-064 / B-086: the static mass
#                                      matrix of each lumped chamber with a driver face (chamber_matrix_plans). On by
#                                      default (the user, 21.11, block 4): Ported_Box and BANDPASS3 move onto the
#                                      whole-interior FEM (largest 0.68 -> 0.07 %, 1.29 -> 0.19 %), Bandpass_box onto
#                                      its converged FEM (largest 0.56 -> 0.34 %, rms 0.38 -> 0.21 % at fine). Left
#                                      against it: BANDPASS1's peak 3 above the chamber limit, +2.31 -> +2.99 %.
#                                      SOLIDWAVES_T1_MATRIX=0 switches it off (docs/bug_reports/batches/2026-11-21_bugs_night/F,
#                                      docs/bug_reports/batches/2026-11-21_block4/D1)
MATRIX_VERSION = 2                   # hashed into the job key: a change of the solve's mesh rule. 2: the thin-gap spots
#                                      found on the job's own mesh, no reference mesh (tier2.THIN_OWN)
MATRIX_H = (10.0, 0.02, 0.06)        # mesh size: V^(1/3) / 10, clipped to 20-60 mm (the far field is smooth; Ported_Box's
#                                      M12 -0.7049 / -0.7049 / -0.7055 kg/m^4 at 60 / 40 / 30 mm)
MATRIX_PISTON = 1 / 6                # an Sd piston's edge: cells a/6 within MATRIX_REACH a of the driver's cap (the energy
MATRIX_REACH = 1.5                   # converges from below at the edge: Sealed_box's rear 2.879 / 2.894 / 2.900 / 2.903 g
#                                      at a/2 / a/6 / a/10 / a/16 against the mode matching's 2.908 g; a/10 costs 3.5 x
#                                      the points; Ported_Box's 3.980 / 4.023 / 4.034 / 4.039 g)
MATRIX_AGREE = 0.01                  # a face's self mass: the static solve's where it differs from the estimate along the
#                                      driver axis by more than this (the solve's own mesh error, -0.3 to -0.6 % at
#                                      MATRIX_PISTON); within it the estimate, whose mode matching is finer for a box
#                                      (Sealed_box -0.14 %)


def _mass_job(step_path, definition_dict, group_caps, terms, h, refine):
    """B-083: one chamber's static mass matrix (air_load.static_mass_matrix) on the Tier 2 whole rule's mesh of the
    chamber alone (tier2._mesh_group: curved P2 cells, Sd pistons, the motor proxy in the air's shape, the port rims
    refined) with `refine` for the pistons' edges. G = M / rho (the record does not depend on the air)."""
    from .air_load import static_mass_matrix
    from .tier2 import THIN_OWN, _mesh_group
    t0 = time.time()
    try:                                                 # (its one mesh size: the thin-gap spots on its own mesh, no
        md, info = _mesh_group(step_path, Definition.from_dict(definition_dict), group_caps, list(terms), h,
                               refine=[tuple(x) for x in refine], rule="whole", thin=THIN_OWN)   # reference mesh)
        r = static_mass_matrix(md, list(terms), info["weights"], 2, 1.0)
    except Exception as ex:                              # noqa: BLE001 - the chamber keeps its section-profile masses
        return dict(kind="mass", error=str(ex) or type(ex).__name__, seconds=time.time() - t0)
    return dict(kind="mass", terms=list(terms), G=r["M"].tolist(), A=r["A"].tolist(), V=float(r["V"]),
                ndof=int(r["ndof"]), h=float(h), seconds=time.time() - t0, checks=list(info.get("warnings") or []))


def _series_stack(R) -> np.ndarray:
    """(n, 2, 2) transfer matrices of a series resistance R (n,)."""
    S = np.zeros((len(R), 2, 2), complex)
    S[:, 0, 0] = S[:, 1, 1] = 1
    S[:, 0, 1] = R
    return S


def port_end_openings(b, definition) -> dict:
    """{port end surface: (area m^2, rim m)} of every Port element's two ends (tier2.rim_length: pi d of a round end,
    else 2 (long + short))."""
    from .definition import PORT_ENDS, port_end
    from .tier2 import rim_length
    out = {}
    for e in definition.of_kind("port"):
        for k in PORT_ENDS:
            c = b.surfaces.get(port_end(e.name, k))
            if c and c.get("area"):
                out[port_end(e.name, k)] = (float(c["area"]), float(rim_length(c)))
    return out


def qp_bores(b, definition) -> set:
    """The bores of the ports with a port loss QP (port_bores): their Tier 1 line gives the FEM's port loss its mass."""
    qp = {e.name for e in definition.of_kind("port") if e.params.get("QP")}
    return port_bores(b, definition, qp) if qp else set()


def port_bores(b, definition, only=None) -> set:
    """The spaces that are the bore of a port: both port ends among the space's caps. B-385: every port, not only one
    with a port loss QP, so a failed Tier 2 group falls back with the port's mass and not a hole."""
    from .definition import PORT_ENDS, port_end
    out = set()
    for e in definition.of_kind("port"):
        if only is not None and e.name not in only:
            continue
        ends = {port_end(e.name, k) for k in PORT_ENDS}
        out |= {r["name"] for r in b.regions if not r["exterior"] and ends <= set(r["caps"])}
    return out


def fem_covered(b, t2_kinds: dict, s: Tier1Settings, keep=()) -> set:
    """B-189: the spaces set to Tier 2 whose FEM covers the whole run, so Tier 1 builds only their network (a node per
    terminal, the drivers, the radiation outside): every Tier 2 space of a whole-interior run (Analysis > Tier 2 runs
    Tier 1 over the Tier 2 range only, tier2.cover_whole), and the spaces whose stored FEM covers the Tier 1 range
    (s.fem_whole, by their surfaces). A space the FEM refuses is not in t2_kinds: it keeps its Tier 1 model. keep:
    spaces that keep their Tier 1 line all the same, the bores of ports whose Tier 1 kind is a line (port_bores): the
    port loss R = w_b M / QP at the FEM terminal takes M from that line (Tier1Model.port_loss), and a failed FEM falls
    back to that line with the port's mass (B-385)."""
    keep = {n for n in keep if t2_kinds.get(n) == "line"}
    if s.whole_t2 is not None:
        return set(t2_kinds) - keep
    whole = {tuple(sorted(x)) for x in (s.fem_whole or [])}
    if not whole:
        return set()
    caps = {r["name"]: tuple(sorted(r["caps"])) for r in b.regions}
    return {n for n in t2_kinds if caps.get(n) in whole and n not in keep}


def chamber_matrix_plans(b, definition, regions: dict, drivers, digest: str, braces, s) -> dict:
    """{chamber: plan} of the static mass-matrix jobs (_mass_job): each lumped chamber (a whole of lumped chambers
    split by interfaces as one, B-122) with a driver or passive radiator face in it (one side only; both sides in one
    chamber are short-circuited). plan: parts, caps per part, terminals (tier2.build_terminals: the faces, port ends,
    interfaces and openings), h, refine, volume and the job key (extract_jobs.job_key: the parts' shapes, the
    terminals, each face's Sd and motor proxy, the mesh rule)."""
    from .extract_jobs import job_key
    from .tier2 import build_terminals, refine_plan, terminal_cap
    out = {}
    def lumped(x):                                   # a chamber, or a space set to Tier 2 whose Tier 1 kind is a
        return x is not None and (x.kind == "chamber" or (x.kind == "tier2" and x.info.get("tier1_kind") == "chamber"))
    for rn, r in regions.items():                    # chamber (tier2.add_to_network's lumped fallback outside the
        if not lumped(r) or r.info.get("fem_only"):  # FEM range uses its matrix, block 4; none when the FEM covers
            continue                                 # the whole run, B-189)
        wn = _entry_chamber(b, definition, regions, rn) or rn
        if wn in out:
            continue
        parts = wn.split(GROUP)
        if any(not lumped(regions.get(p)) or (regions[p].kind == "tier2") != (r.kind == "tier2") for p in parts):
            continue
        terms = build_terminals(b, definition, parts)
        faces = [t for t in terms if terminal_cap(t)[0] in drivers]
        if not faces or any(terminal_cap(t)[1] for t in faces) or any(not b.drivers.get(t, {}).get("Sd") for t in faces):
            continue
        V = float(sum(b.region(p)["volume"] for p in parts))
        k, lo, hi = MATRIX_H
        h = float(np.clip(V ** (1 / 3) / k, lo, hi))
        refine = [list(x) for x in refine_plan(b, definition, parts, h, 2) if x[0] not in faces]
        sd, motors = {}, {}
        for t in faces:
            Sd, A = float(b.drivers[t]["Sd"]), float(b.surfaces.get(t, {}).get("area") or 0.0)
            a = float(np.sqrt((Sd if 0 < Sd < 0.995 * A else A or Sd) / np.pi))
            if MATRIX_PISTON * a < h:
                refine.append([t, MATRIX_PISTON * a, MATRIX_REACH * a])
            sd[t] = round(Sd * 1e7)
            mo = b.drivers[t].get("motor")
            if mo:
                motors[t] = [round(float(mo["radius"]) * 1e4), round(float(mo["length"]) * 1e4),
                             [round(float(x) * 1e4) for x in mo["start"]]]
        caps = [sorted(b.region(p)["caps"]) for p in parts]
        key = job_key("mass", digest, b, parts, dict(terms=terms, sd=sd, motors=motors, h=round(h, 5),
                                                     refine=[[x[0]] + [round(float(v), 5) for v in x[1:3]] for x in refine],
                                                     v=MATRIX_VERSION), s, braces)
        out[wn] = dict(parts=parts, caps=caps, terms=terms, h=h, refine=refine, volume=V, key=key, faces=faces)
    return out


def _entry_job(step_path, definition_dict, chamber, line, far, entry, s_dict):
    v, opened = _opening(entry_length, step_path, Definition.from_dict(definition_dict), chamber, line, far, entry,
                         Tier1Settings(**s_dict), AIR, LEAN_JOB_BUILD)
    return dict(kind="entry", value=float(v), open_s=opened)


def _line_job_s(section, *args):
    """_line_job with the section made in the calling process (run_jobs' prep) first."""
    return _line_job(*args, section=section)


def _branch_job_s(section, *args):
    return _branch_job(*args, section=section)


def display_copy(m, b):
    """A display build (definition.build with display) of the run's own build b, its model m still open: b's surfaces
    and spaces copied, their triangle meshes added (definition.display_meshes). The same air and the same meshes as
    building the definition again, without opening the STEP twice (2c, 19.11: FINAL 6-8 s less per run). b itself is
    left as it is."""
    import dataclasses

    from .definition import display_meshes
    kb = dataclasses.replace(b, surfaces={n: dict(v) for n, v in b.surfaces.items()},
                             regions=[dict(r) for r in b.regions])
    display_meshes(m, kb.surfaces, kb.regions, [n for n, v in kb.surfaces.items() if "faces" in v])
    return kb


class JobModel:
    """The run's own build, kept open in the calling process for the 2.5D sections of its lines. Each section puts the
    model back afterwards (meshing.kept). It is never built for them: when Gmsh no longer holds it (another build in
    between, or a section that could not put it back), the jobs open the STEP themselves."""

    def __init__(self, step_path, definition_dict: dict, opened=None):
        self.step_path, self.ddict = str(step_path), definition_dict
        self.m, self.token, self.entities = None, None, None
        if opened is not None:
            self._adopt(opened[0])

    def current(self):
        """The kept model while Gmsh still holds it, else None."""
        return self.m if self._ours() else None

    def adopt(self, m, definition_dict: dict):
        """Another build of the run kept instead (the display build: Gmsh holds one model)."""
        self.close()
        self.ddict = definition_dict
        self._adopt(m)

    def _adopt(self, m):
        import uuid

        import gmsh
        self.m, self.token = m, uuid.uuid4().hex
        gmsh.model.setAttribute("swv_job_model", [self.token])
        self.entities = sorted(gmsh.model.getEntities())

    def for_definition(self, ddict: dict) -> "JobModel":
        """The jobs' definition: the model kept when it builds the same air, else none."""
        if not _same_build(self.ddict, ddict):
            self.close()
        self.ddict = ddict
        return self

    def _ours(self) -> bool:
        import gmsh
        if self.m is None or not gmsh.isInitialized():
            return False
        try:
            return list(gmsh.model.getAttribute("swv_job_model")) == [self.token]
        except Exception:                                # noqa: BLE001 - another model: not ours
            return False

    def model(self):
        """The kept model, or None."""
        import gmsh
        ok = self._ours() and not getattr(self.m, "changed", False) and sorted(gmsh.model.getEntities()) == self.entities
        return self.m if ok else None

    def close(self):
        if self._ours():
            self.m.__exit__(None, None, None)
        self.m = None


def _same_build(a: dict, b: dict) -> bool:
    """Whether two definitions build the same air: construct reads the elements and the space names only."""
    return all(json.dumps(a.get(k), sort_keys=True, default=float) == json.dumps(b.get(k), sort_keys=True, default=float)
               for k in ("elements", "region_names"))


def _line_section(jm: JobModel, line, a, c, s_dict, exempt, walls):
    """A line's 2.5D section meshed on the run's own build (in the calling process), or None: no build kept, the line
    is no extrusion, or its section could not be meshed (the job then tries again from the STEP and says why). A
    section's mesh depends on the CAD only: every volume is out of the mesh, so it is the mesh of a model built afresh
    whatever was meshed on the build before (TL_box, the large model, 6x6.5: node for node)."""
    m = jm.model() if jm is not None else None
    if m is None:
        return None
    ends, parts = _line_ends(a, c)
    try:
        how = _section_plan(m, line, parts, exempt, walls or ())
        if not how["ok"]:
            return None
        md = _section_mesh(m, line, how, parts, Tier1Settings(**s_dict), _walls(walls), keep=True)
        md = _grouped(md, ends)                          # (an end group the section does not cross: the job's own
    except Exception:                                    # noqa: BLE001 - the job's own build tries again
        return None                                      # build tries again; COMPOUND5 stopped the run here, 21.11)
    return dict(md=md, how=how)


def job_phase(label: str, text: str) -> str:
    """A job's step as the status bar shows it: "Area profile of Air 2. 3D mesh 20 mm, 15 mm at narrow ends"."""
    return f"{label[:1].upper() + label[1:]}. {text[:1].upper() + text[1:]}"


def _job(kind: str, jm, step_path, ddict, args: tuple, label: str, key: str):
    """A job for extract_jobs.run_jobs: (key, fn, args, label) or, for a line with a build kept, with its section made
    here first (run_jobs' prep)."""
    full = (str(step_path), ddict) + tuple(args)
    if kind == "entry" or jm is None:
        return (key, dict(line=_line_job, branch=_branch_job, entry=_entry_job)[kind], full, label)
    if kind == "line":
        line, a, c, sd, exempt, walls = args[:6]
        return (key, _line_job_s, full, label, lambda: _line_section(jm, line, a, c, sd, exempt, walls))
    line, x, ends, sd, exempt, walls = args[:6]
    mo = args[6] if len(args) > 6 else None              # B-006: the mouth as a piston, meshed with the ends
    sib = [c for c in (args[7] if len(args) > 7 else None) or () if c != x]   # the other branches at that mouth
    cut = GROUP.join(list(ends) + ([mo] if mo and mo not in ends else []) + sib)
    return (key, _branch_job_s, full, label,
            lambda: _line_section(jm, line, x, cut, sd, [e for e in exempt if e != x and e not in sib], walls))


def mesh_text(s: Tier1Settings) -> str:
    """The line mesh a run uses, as the status bar states it (s: the resolved settings)."""
    return f"2.5D sections {s.h_section * 1e3:.1f} mm, 3D lines {s.h_volume * 1e3:.0f} mm, coarser on large spaces"


def assemble(step_path, definition: Definition, settings: Tier1Settings | None = None, progress=None,
             air: Air = AIR, extraction_cache: dict | None = None, plan_only: bool = False, prebuilt=None):
    """Build the geometric part of Tier 1 for a definition (meshes, extractions, entry corrections).

    `extraction_cache` {key: record} supplies earlier extractions and receives the new ones; the model's
    `extractions` holds the records this run used (what a project keeps).
    plan_only: stop once the extraction jobs are planned and return {jobs: [{kind, line, chamber, key, cached,
    mirror}], run: [keys that would run]} (the estimate, B-042: the planner's own job keys against the cache);
    prebuilt: a display build of the same definition (the window's) used in place of building it again."""
    held = []                                        # the run's open build for the jobs (JobModel), closed at the end
    run_air = RunAir()                               # block L: that build written once for every job
    try:
        return _assemble(step_path, definition, settings, progress, air, extraction_cache, plan_only, prebuilt, held,
                         run_air)
    finally:
        for jm in held:
            jm.close()
        run_air.close()


ONE_AIR = _os.environ.get("SOLIDWAVES_T1_ONE_AIR", "1") != "0"   # block L: the jobs read the run's build (built_air)


class RunAir:
    """The run's build written once to a temporary folder for its jobs (built_air.write): path, the file the jobs get
    in place of the STEP, or None while none is written (the jobs then build from the STEP); deleted at the end."""

    def __init__(self):
        self.path, self.folder, self.tried, self.seconds = None, None, False, 0.0

    def write(self, m, b, definition) -> None:
        import tempfile

        from .built_air import write
        if not ONE_AIR or self.tried:
            return
        self.tried = True
        t0 = time.time()
        try:
            self.folder = tempfile.mkdtemp(prefix="solidwaves-air-")
            self.path = write(m, b, self.folder, definition)
        except Exception:                                # noqa: BLE001 - the jobs build from the STEP
            self.path = None
        self.seconds = time.time() - t0

    def source(self, step_path, definition) -> str:
        """The jobs' model: the written build; with none open (braces ignored for the run) the air is built once here
        for them."""
        if ONE_AIR and not self.tried:
            m, b, _ = _open(step_path, definition, lean=True)
            try:
                self.write(m, b, definition)
            finally:
                m.__exit__(None, None, None)
        return self.path or str(step_path)

    def close(self):
        if self.folder:
            import shutil
            shutil.rmtree(self.folder, ignore_errors=True)
        self.path = self.folder = None


def _assemble(step_path, definition: Definition, settings, progress, air, extraction_cache, plan_only, prebuilt, held,
              run_air):
    s = (settings or Tier1Settings()).resolved()
    report = progress or (lambda text: None)
    step = {"k": 0, "n": None}

    def say(text, advance=1):
        """Progress as "Tier 1 [k/n]: what" once the number of steps is known (the app shows a bar)."""
        step["k"] += advance
        if step["n"]:
            step["n"] = max(step["n"], step["k"])             # an extra entry correction adds a step
        report(f"Tier 1 [{step['k']}/{step['n']}]: {text}" if step["n"] else f"Tier 1: {text}")

    t0 = time.time()
    report(f"Tier 1: {mesh_text(s)}")
    say("building the surfaces and air spaces", 0)
    kept = []
    if s.braces == "ignore":                         # quick preview: every brace and sensed plate filled with air,
        from .definition import braces_filled       # never opening a space to the outside
        definition, b, kept = braces_filled(definition, step_path, lambda d: _close(_open(step_path, d)))
    elif prebuilt is not None:
        b = prebuilt
    elif KEEP_MODEL and not plan_only:               # kept open: the jobs mesh on it (JobModel)
        opened = _open(step_path, definition)
        held.append(JobModel(step_path, definition.to_dict(), opened))
        b = opened[1]
        run_air.write(opened[0], b, definition)      # (before anything meshes on it)
    else:
        b = _close(_open(step_path, definition))
    b_json = definition.build_json()                 # the air b was built for (junction_build: same air, same model)
    t_open = time.time() - t0                        # the build (KEEP_MODEL False: each job builds it again, B-105)
    if b.errors:
        raise ValueError("the definition has errors. " + " ".join(f"{k}: {str(v).rstrip('.')}." for k, v in b.errors.items()))
    _jb = {}

    def junction_build():
        """The display build (region and surface meshes) for the route lengths of a junction, made once."""
        if "b" not in _jb and prebuilt is not None and s.braces != "ignore":
            _jb["b"] = prebuilt
        if "b" not in _jb:
            from .definition import build
            from .memo import memo

            def kept_build():                            # as definition.build, its model then kept for the jobs: Gmsh
                if ONE_BUILD and held[0].current() is not None and definition.build_json() == b_json:
                    return display_copy(held[0].m, b)    # (2c: the run's own model, still open: no second build)
                from .built_air import open_air          # (Gmsh holds one model, so the run's own build is gone
                same = run_air.path and definition.build_json() == b_json   # now: read back, block L)
                m, out = open_air(run_air.path if same else str(step_path), definition, display=True)
                held[0].adopt(m, definition.to_dict())
                return out
            try:
                _jb["b"] = memo("build", step_path, (definition.build_json(), True), kept_build) if held else \
                    build(step_path, definition, display=True)
            except Exception:                            # noqa: BLE001 - straight-line ends instead
                _jb["b"] = None
        return _jb["b"]
    if s.whole_t2 is not None:                       # a whole-interior Tier 2 run: every inside space Tier 2 (this
        from .tier2 import whole_interior_definition  # run's copy; the ports named keep their Tier 1 line)
        definition = whole_interior_definition(b, definition)
    kb = (junction_build() or b) if kinds_need_meshes(b, definition) else b
    from .tier2 import without_refused
    definition, refused = without_refused(b, definition)   # a Tier 2 group the FEM refuses (a group with no
    kinds = kinds_on(b, kb, definition)                     # terminal): plain Tier 1, the earlier hand choice or Automatic
    split = split_on(b, kb, definition)                     # the parts of a horn split by interfaces: their ends
    t2_kinds = {}
    if "tier2" in kinds.values():                    # Tier 2 spaces: assembled as their Tier 1 line (engine.tier2)
        from .tier2 import tier1_kinds
        kinds, t2_kinds = tier1_kinds(kinds, lambda d: kinds_on(b, kb, d), definition)
    qp = qp_bores(b, definition)                     # their line also gives the FEM's port loss its mass
    covered = fem_covered(b, t2_kinds, s, port_bores(b, definition))   # B-189: the FEM covers the run, Tier 1 gives
    #                                                  the network only
    for n in covered:                                # (a node per terminal, the lumped fallback): no line, no
        kinds[n] = "tier2"                           # extraction, no near field, no mass job for that space
    # the step total is shown once the jobs are known (it does not change mid-run)
    say("geometry built")
    warnings = length_notes(kb)                          # a length the kind rule could not measure: kept a chamber
    regions = {r["name"]: RegionModel(r["name"], kinds[r["name"]], r["volume"], list(r["caps"]),
                                      dict(key=region_key(r), walls=walls_of(b, r)))   # B-121: a sealed space's own key
               for r in b.regions if r["exterior"] or r["volume"] >= 1e-5}
    for r in b.regions:                              # the user's choice, for the fallback's message
        if r["name"] in regions and definition.model_of(r):
            regions[r["name"]].info["requested"] = definition.model_of(r)
    for n, k in t2_kinds.items():
        if n in regions:
            regions[n].info.update(tier2=True, tier1_kind=k)
            if n in covered:
                regions[n].info["fem_only"] = True
    for n, why in refused.items():
        if n in regions:
            regions[n].info["tier2_refused"] = why
    drivers = {d.name for d in definition.driver_like()}
    side_region = {}                                     # surface -> (plus region, minus region)
    for name, c in b.surfaces.items():
        side_region[name] = (c["plus"], c["minus"])
    # nodes: one per chamber; one per line end; one per outside side of a surface
    parent = {}

    def find(x):
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, c):
        parent[find(a)] = find(c)

    def end_node(surface, region):
        r = regions.get(region)
        if r is None:
            return None
        if r.kind == "chamber":
            return region
        if r.kind == "exterior":
            return f"out@{surface}"
        return f"{region}@{surface}"

    roles = definition.surface_roles()
    for name, (plus, minus) in side_region.items():
        if name in drivers or roles.get(name) == "cap":  # a cap joins nothing: a wall on both sides
            continue
        a, c = end_node(name, plus), end_node(name, minus)
        if a and c and a != c:
            union(a, c)
    # lines
    lines = {}
    for dn in drivers:                               # both sides in one lumped chamber: no pressure difference
        bd = b.drivers.get(dn)
        if bd and bd["front"] == bd["rear"] and regions.get(bd["front"]) is not None and regions[bd["front"]].kind == "chamber":
            warnings.append(f"{dn}: short-circuited, front and rear open into the same chamber {bd['front']}. Only the "
                            "free-air resonance shows. Split the air with interfaces or close a line with a "
                            "termination.")
    # 1. plan every line: its ends, the drivers on it, the walls inside it, the chambers at its ends
    plans = {}
    pockets = pocket_sides(b, definition)
    for r in regions.values():
        if r.kind != "line":
            continue
        inside = [dn for dn in drivers if dn in b.drivers and r.name in (b.drivers[dn]["front"], b.drivers[dn]["rear"])]
        both = [dn for dn in inside if b.drivers[dn]["front"] == b.drivers[dn]["rear"] == r.name]
        joins = [x for x in r.surfaces if pockets.get(x, ("", ""))[1] == r.name]   # pockets cut off: tapped
        ends = [x for x in r.surfaces if x not in drivers and x not in joins and roles.get(x) != "cap"]
        if inside and not both:                          # block N: mouths at one end of the space, one end
            ends = mouths_end(junction_build, b, r.name, ends, inside)
        closed = False
        if not ends and inside and not both:             # sealed: a closed line from the space's deepest dead end to
            ends, closed = [None, sealed_end(b, r.name, inside)], True   # a diaphragm (a backwave trap; FINAL's mid
            r.info["driver_closed"] = True               # chamber without its interface, VM 09.11); other drivers
            #                                              tapped on the way (B-012)
        elif len(ends) == 1 and roles.get(ends[0]) != "termination":
            ends, closed = [None, ends[0]], True     # one open end, no end wall: a closed line, drivers tapped on it
            ft = auto_t_fed(junction_build, b, definition, r.name, [ends[1]], joins, inside, roles) \
                if inside and not both and GROUP not in ends[1] else None
            if ft is not None:                       # an auto T-junction on a space whose drivers sit at its far
                ends, closed = [GROUP.join(sorted(inside)), ft], False   # wall: rule A's line, the T joining
                r.info["driver_fed"] = True
        side_taps = list(joins)
        stubs = {}
        sp = split.get(r.name) if not closed and not both else None   # a part of a horn split by interfaces
        fed = _driver_fed(junction_build, b, r.name, ends, inside, roles, sp[1] if sp else None) if DRIVER_START \
            and inside and not both and len(ends) >= 2 and not closed else None
        if sp is not None and sp[0] is not None and {sp[0], sp[1]} <= set(ends):   # fed through an interface: a
            side_taps += [x for x in ends if x not in sp[:2]]   # line from it to the mouth end, the other openings
            ends = [sp[0], sp[1]]                               # joining on the way (as rule A from a driver)
        elif fed is not None:                          # drivers on the far wall from the mouth (a compound horn's front
            side_taps += [x for x in ends if x != fed]   # cavity): a line from the drivers' faces (one end, all of
            ends, closed = [GROUP.join(sorted(inside)), fed], False   # them) to the mouth, the other openings
            r.info["driver_fed"] = True                  # joining on the way
        elif sp is not None and sp[1] in ends:           # a split horn's driver part, its drivers off the far wall:
            side_taps += [x for x in ends if x != sp[1]]  # a closed line to the mouth end, the drivers and the other
            ends, closed = [None, sp[1]], True            # openings tapped (not a line between two side openings)
        elif len(ends) >= 3 and not any(roles.get(x) == "termination" for x in ends):
            bd_ = junction_build()                       # a junction: a line between its farthest through openings,
            a_, c_, side_, stubs = junction_plan(        # the others (pockets, the mouth of an exit) join on the way
                bd_ or b, r.name, ends, next((x for x in bd_.regions if x["name"] == r.name), None) if bd_ else None,
                driver=bool(inside))
            side_taps += side_
            ends, closed = [a_, c_], a_ is None
        taps = [dn for dn in inside if dn not in ends] + side_taps
        if len(ends) != 2:
            why = line_refusal(ends, inside, both)
            how = "set to 1D line" if r.info.get("requested") == "line" else "a line by the default rule"
            warnings.append(f"{r.name} is {how} but modelled as a chamber. Reason: {why}.")
            r.info["fallback"] = f"{how[0].upper()}{how[1:]}, modelled as a chamber. Reason: {why}"
            if line_refusal_detail(both):                # the counted drivers by name (the warning's tooltip)
                r.info["fallback_detail"] = line_refusal_detail(both)
            r.kind = "chamber"
            continue
        a, c = ends
        other = lambda srf: None if srf is None or GROUP in srf else next((x for x in side_region[srf] if x != r.name), None)
        if closed:                                   # runs from its closed end (no surface) to the open end
            pass
        elif c in drivers or roles.get(c) == "termination":   # a line runs from its termination or driver end
            a, c = c, a
        elif a not in drivers and roles.get(a) != "termination" and \
                lumped_or_fem_chamber(regions.get(other(c))) and \
                not lumped_or_fem_chamber(regions.get(other(a))):
            a, c = c, a                              # start the profile at the end that joins a chamber (a chamber
            #                                          set to Tier 2 too: the line's ends, its job key and its stored
            #                                          extraction stay the same whatever the Tier 2 setting, A3)
        walls = {}
        for dn in both:                              # a diaphragm inside the line: a wall between its two taps
            sd = b.surfaces[dn]
            walls[dn] = (np.asarray(sd["centre"], float), np.asarray(sd["normal"], float))
        # drivers on the way: their position along the line from the potential at their surface; a diaphragm
        # inside the line is tapped on each side, 5 mm in front of and behind it
        tap_points = {}
        for srf in side_taps:                        # a path joining on the way: at its surface's centre
            tap_points[srf] = np.asarray(b.surfaces[srf]["centre"], float).tolist()
        for dn in [x for x in taps if x not in side_taps]:
            sd = b.surfaces[dn]
            front = b.drivers.get(dn, {}).get("front")
            if dn in both:
                sgn = 1 if sd.get("method") == "faces" else next(e.params.get("front_sign", 1) for e in
                                                                 definition.driver_like() if e.name == dn)
                n = np.asarray(sd["normal"], float) * sgn
                tap_points[f"{dn}:front"] = (np.asarray(sd["centre"]) + 0.005 * n).tolist()
                tap_points[f"{dn}:rear"] = (np.asarray(sd.get("rear_centre", sd["centre"])) - 0.005 * n).tolist()
                continue
            centre = sd.get("rear_centre", sd["centre"]) if (sd.get("method") == "faces" and front != r.name) else sd["centre"]
            tap_points[dn] = np.asarray(centre, float).tolist()
        near_faces = near_field_faces(b, definition, [x for x in taps if x not in side_taps], both, r.name) if NEAR_FIELD else {}
        for bn, br in b.braces.items():              # a brace counted as a loss: the potential at and around it
            if br["mode"] == "loss" and br.get("region") == r.name:
                cpt = np.asarray(br["centre"], float)
                tap_points[f"brace:{bn}"] = cpt.tolist()
                for k, ax in enumerate("xyz"):
                    e = np.zeros(3)
                    e[k] = 0.01
                    tap_points[f"brace:{bn}:+{ax}"] = (cpt + e).tolist()
                    tap_points[f"brace:{bn}:-{ax}"] = (cpt - e).tolist()
        ch, ch_b = (None if a in drivers else other(a)), (None if c in drivers else other(c))
        ch = ch if lumped_or_fem_chamber(regions.get(ch)) else None   # a Tier 2 chamber too: the entry rule at
        ch_b = ch_b if lumped_or_fem_chamber(regions.get(ch_b)) and ch_b != ch else None   # lumped_or_fem_chamber
        ch, ch_b = (_entry_chamber(b, definition, regions, x) for x in (ch, ch_b))   # B-122: a split chamber whole
        ch_b = None if ch_b == ch else ch_b
        est = {}                                     # B-385: a port bore kept beside chambers the FEM covers: its line
        if r.name not in qp:                         # is the fallback's port mass only. No entry correction solves,
            from .tier0 import port_end_correction   # the flanged closed form at that end
            for k, x, srf in (("e_est", ch, a), ("x_est", ch_b, c)):
                if x and regions.get(x) is not None and regions[x].info.get("fem_only"):
                    area = float((b.surfaces.get(srf) or {}).get("area") or 0.0)
                    est[k] = port_end_correction(np.sqrt(area / np.pi)) / 2
            ch = None if "e_est" in est else ch
            ch_b = None if "x_est" in est else ch_b
        plans[r.name] = dict(a=a, c=c, taps=taps, both=both, walls=walls, tap_points=tap_points, ch=ch, ch_b=ch_b,
                             closed=closed, stubs=stubs, near=near_faces, **est)
    # 1b. a line cut across by plain interfaces: its parts measured once as one whole (B-135), split after
    chains = {}
    for chn in (line_chains(b, definition, plans, regions) if WHOLE_LINES else []):
        for x in chn["members"]:
            del plans[x]
        plans[chn["name"]] = chn["plan"]
        chains[chn["name"]] = chn
    # 2. the jobs: cached, mirrored or run (in parallel)
    from .extract_jobs import JOB_OVERHEAD, CachedExtraction, job_key, mirror_maps, step_digest, worker_count
    cache = extraction_cache if extraction_cache is not None else {}
    for k in [k for k, rec in cache.items() if getattr(rec, "branches", None) is not None
              and max(rec.branches or [1]) > 1 and not getattr(rec, "parallel", None)]:
        del cache[k]                                 # split, but its nature never classified (the 2.5D crash fixed
                                                     # 2026-11-01): extracted again rather than read as invalid
    used = {}
    digest = step_digest(step_path)
    braces = [e.name for e in definition.of_kind("brace") if e.params.get("mode", "keep") != "keep"]
    ddict = definition.to_dict()
    sdict = dict(s.__dict__)
    fem_lines = set(covered)                         # (their Tier 1 line is never used: none is made, B-189)
    jm = held[0].for_definition(ddict) if held and KEEP_MODEL and not plan_only else None   # sections on the build
    def line_key(ln, p, kind):
        path = dict(kind=kind, v=PATH_METHOD.get(kind))
        return path, job_key("line", digest, b, [ln], dict(a=p["a"], c=p["c"], exempt=sorted(p["taps"]),
                                                           walls=sorted(p["walls"]), taps=sorted(p["tap_points"]), path=path,
                                                           **({"inner": p["inner_sig"]} if ln in chains else {}),
                                                           **({"near": dict(v=NEAR_VERSION, faces=p["near"])}
                                                              if p.get("near") else {}),
                                                           **({"vol": VOLUME_VERSION} if CONSERVE else {}),
                                                           **({"pieces": PIECE_FLUX} if PIECE_FLUX else {})),
                             s, braces)

    if plan_only:                                    # an estimate: a stored line under either path is reused, so its
        paths = {}                                   # path is the stored one's. No build for the section test: a line
        for ln, p in plans.items():                  # stored under neither path runs either way (B-385, the Tier 2
            paths[ln] = next((k for k in ("2D", "3D") if line_key(ln, p, k)[1] in cache), None)   # popup's plan)
    else:
        paths = _line_paths(step_path, definition, plans, jm) if plans else {}
    for ln, p in plans.items():
        p["s"] = s
        p["path"], p["key"] = line_key(ln, p, paths.get(ln))
        ev = dict(v=ENTRY_VERSION) if ENTRY_EXACT else {}   # (B-152: the rim refined, the build's area)
        p["ekey"] = job_key("entry", digest, b, [p["ch"], ln], dict(far=p["c"], entry=p["a"], **ev), p["s"], braces) \
            if p["ch"] else None
        p["xkey"] = job_key("entry", digest, b, [p["ch_b"], ln], dict(far=p["a"], entry=p["c"], **ev), p["s"], braces) \
            if p["ch_b"] and p["a"] is not None else None   # a closed line has no far surface for the energy method
    branch_jobs = {}                                 # B-088: a line end tapped on another line, {(main, cut): plan}
    for ln, p in plans.items():
        for srf in (p["a"], p["c"]):
            if srf is None or GROUP in srf or srf in drivers or srf.split(":")[0] in drivers:
                continue
            mn = next((x for x, q in plans.items() if x != ln and srf in q["tap_points"]), None)
            if mn is None or (mn, srf) in branch_jobs:
                continue
            q = plans[mn]
            ends = [y for e in (q["a"], q["c"]) if e is not None for y in e.split(GROUP)]
            key = job_key("branch", digest, b, [mn], dict(x=srf, ends=ends, exempt=sorted(q["taps"]),
                                                         walls=sorted(q["walls"]), path=q["path"]), q["s"], braces)
            branch_jobs[(mn, srf)] = dict(key=key, ends=ends, branch=ln)
    if s.symmetry and len(plans) > 1:               # mirror images: the second of a pair reuses the first
        simple = [ln for ln, p in plans.items() if not p["taps"] and not p["walls"] and ln not in chains]
        for M in mirror_maps(b, simple):
            mp = M["map"]
            for ln2 in simple:
                p2, ln1 = plans[ln2], mp.get(ln2)
                if ln1 is None or ln1 == ln2 or ln1 not in simple or "mirror" in plans[ln1] or "mirror" in p2:
                    continue
                if any(q.get("mirror", ("",))[0] == ln2 for q in plans.values()):
                    continue                             # ln2 is the source of another image already (the large model's four
                                                         # pockets: two planes would chain images of images)
                p1 = plans[ln1]
                if mp.get(p2["a"]) == p1["a"] and mp.get(p2["c"]) == p1["c"]:
                    rev = False
                elif mp.get(p2["a"]) == p1["c"] and mp.get(p2["c"]) == p1["a"]:
                    rev = True
                else:
                    continue
                ok_e = (p2["ch"] is None or mp.get(p2["ch"]) == (p1["ch_b"] if rev else p1["ch"])) and \
                       (p2["ch_b"] is None or mp.get(p2["ch_b"]) == (p1["ch"] if rev else p1["ch_b"]))
                if ok_e:
                    p2["mirror"] = (ln1, rev, M["axis"], M["value"])
    from .extract_jobs import job_cells

    def src():                                       # block L: a job's model, the run's build written once
        return run_air.source(step_path, definition) if not plan_only else str(step_path)
    jobs, cells, sizes = [], [], {}
    for ln, p in plans.items():
        reg = b.region(ln)
        wl = {k: (v[0].tolist(), v[1].tolist()) for k, v in p["walls"].items()}
        sd = sdict
        if "mirror" not in p and p["key"] not in cache:
            jobs.append(_job("line", jm, src(), ddict, (ln, p["a"], p["c"], sd, list(p["taps"]), wl, p["tap_points"],
                                                            p.get("near") or {}),
                             f"area profile of {ln}", p["key"]))
            nc = near_cost(len(p.get("near") or {}))
            cells.append(job_size("line3d", p["s"], reg["volume"], cost=nc))
            sizes[p["key"]] = ("line", reg["volume"], nc)
        for k, chn, far, ent in (("ekey", p["ch"], p["c"], p["a"]), ("xkey", p["ch_b"], p["a"], p["c"])):
            if p[k] and "mirror" not in p and p[k] not in cache and all(j[0] != p[k] for j in jobs):
                jobs.append(_job("entry", jm, src(), ddict, (chn, ln, far, ent, sd), f"entry correction {ln} / {chn}",
                                 p[k]))
                cells.append(job_size("entry", p["s"], b.region(chn)["volume"] + reg["volume"]))
                sizes[p[k]] = ("entry", b.region(chn)["volume"] + reg["volume"], 1.0)
    mass_plans = (chamber_matrix_plans(b, definition, regions, drivers, digest, braces, s)   # (a run with Tier 2
                  if CHAMBER_MATRIX and s.inside_air_mass == "box" else {})   # too: its fallback equals plain Tier 1)
    mjobs, mcells = [], []                           # B-083: each chamber's static mass matrix, run after the junction
    for wn, mp in mass_plans.items():                # flows (its own build would take Gmsh's one model from the run's
        if mp["key"] not in cache and all(j[0] != mp["key"] for j in mjobs):   # kept build, which those still use)
            mjobs.append((mp["key"], _mass_job, (src(), ddict, mp["caps"], mp["terms"], mp["h"],
                                                 mp["refine"]), f"air masses of {wn}"))
            mcells.append(job_cells("entry", mp["volume"], mp["h"]))
    from .extract_jobs import job_seconds, run_jobs
    job_open = (job_build_share() if run_air.path or not ONE_AIR else LEAN_SHARE if LEAN_JOB_BUILD else 1.0) * t_open
    #                                                  (a job's own opening; a section's: none)
    est = [job_seconds("entry" if sizes[j[0]][0] == "entry" else "line3d", c) + job_open for j, c in zip(jobs, cells)]
    order = sorted(range(len(jobs)), key=lambda i: -est[i])   # the longest first: it starts first
    jobs, cells, est = [jobs[i] for i in order], [cells[i] for i in order], [est[i] for i in order]
    if plan_only:
        out = []
        for ln, p in plans.items():
            out.append(dict(kind="line", line=ln, chamber=None, key=p["key"], cached=p["key"] in cache,
                            mirror="mirror" in p, near=len(p.get("near") or {}), a=p["a"], c=p["c"],
                            exempt=sorted(p["taps"]), **({"section": paths[ln] == "2D"} if ln in paths else {})))
            for k, chn in (("ekey", p["ch"]), ("xkey", p["ch_b"])):
                if p[k]:
                    out.append(dict(kind="entry", line=ln, chamber=chn, key=p[k], cached=p[k] in cache,
                                    mirror="mirror" in p))
        for wn, mp in mass_plans.items():
            out.append(dict(kind="mass", line=None, chamber=wn, key=mp["key"], cached=mp["key"] in cache, mirror=False,
                            volume=mp["volume"], h=mp["h"]))
        b_run = []
        for (mn, srf), bj in branch_jobs.items():       # B-206: the junction flows, run after the lines. B-313: one
            stored = any(k in cache for k in _branch_keys(b, roles, plans, branch_jobs, digest, braces, mn, srf, bj))
            out.append(dict(kind="branch", line=mn, chamber=None, key=bj["key"], cached=stored, mirror=False))
            if not stored:                               # job each, its key at a mouth made by the run: a stored
                b_run.append(bj["key"])                  # one under either key is no job (Type R: counted again)
        return dict(jobs=out, run=[j[0] for j in jobs] + [j[0] for j in mjobs] + b_run)
    n_work = worker_count(cells, s.workers, overhead=JOB_OVERHEAD + job_open, seconds=est)
    step["n"] = step["k"] + len(jobs) + len(mjobs) + 1
    reused = sum(1 for p in plans.values() if "mirror" in p or p["key"] in cache)
    if jobs:
        say(f"{len(jobs)} path {'measurement' if len(jobs) == 1 else 'measurements'} on {n_work} "
            + ("process" if n_work == 1 else "processes") + (f", {reused} stored lines reused" if reused else ""), 0)
    secs = {}
    t_jobs = time.time()
    results = run_jobs(jobs, n_work, done=lambda label, k, n: say(f"{label} done"), seconds=secs,
                       phase=lambda label, text: say(job_phase(label, text), 0))
    t_jobs = time.time() - t_jobs
    phases = {}                                      # job label -> [(phase, seconds)] for the log
    for key, _, _, label, *_ in jobs:
        rec = results.get(key)
        ph = rec.how.get("phases") if isinstance(rec, CachedExtraction) else (rec or {}).get("phases")
        if ph:
            phases[label] = dict(seconds=secs.get(key, 0.0), phases=ph)
    timings = []                                     # for the machine's timing record (the estimate learns from it)
    for k, (what, vol, nc) in sizes.items():            # (seconds without the job's STEP opening: "net", B-105)
        if k in results and k in secs:
            if what == "line":
                how = results[k].how or {}
                kind = "section" if how.get("ok") else "line3d"
                mem = how.get("peak_memory", 0.0) if n_work == 1 else 0.0   # one process: its peak is this job's
                near_s = sum(float(x.get("seconds", 0.0)) for x in (how.get("near_field") or {}).values())
                timings.append(dict(kind=kind, cells=job_size(kind, s, vol, how.get("height"), cost=nc),
                                    seconds=max(secs[k] - how.get("open_s", 0.0) - near_s, 0.05), workers=n_work, memory=mem,
                                    net=True))
                if near_s > 0:                           # B-332: the near-field solves, cells: the driver faces
                    timings.append(dict(kind="near", cells=float(len(how["near_field"])), seconds=near_s))
            else:
                timings.append(dict(kind="entry", cells=job_size("entry", s, vol),
                                    seconds=max(secs[k] - results[k].get("open_s", 0.0), 0.05), workers=n_work,
                                    memory=results[k].get("peak_memory", 0.0) if n_work == 1 else 0.0, net=True))
    if n_work > 1 and secs:                          # B-332: the phase's process start, its wall time less its
        timings.append(dict(kind="start", cells=float(n_work),   # longest job
                            seconds=max(t_jobs - max(secs.values()), 0.0)))
    for k, v in results.items():
        cache[k] = v
    # 3. profiles, taps and pieces from the records
    invalid = []                                     # reasons the result is not valid (parallel paths in a line)
    line_jobs = []                                   # B-235: each line's path measurement for the Workflow tab
    chords = {}                                      # B-152: each line's chord factor (chord_corrected)
    invalid_t2 = {}                                  # ... in a Tier 2 space's line: only where its FEM is not used
    wregions = {ln: RegionModel(ln, "line", sum(regions[x].volume for x in p["members"]), list(b.region(ln)["caps"]))
                for ln, p in plans.items() if ln in chains}   # B-135: a whole's line, split into its parts after
    for ln, p in plans.items():
        r = wregions.get(ln) or regions[ln]
        if "mirror" in p:
            ln1, rev, ax, val = p["mirror"]
            p1 = plans[ln1]
            rec = cache[p1["key"]]
            rec = (rec.reversed() if rev else rec).mirrored(ax, val)
            from dataclasses import replace
            rec = replace(rec, source=f"mirror of {ln1} in the plane {'xyz'[ax]} = {val * 1e3:.1f} mm")
            ent = (cache[p1["xkey"]]["value"] if p1["xkey"] else 0.0) if rev else (cache[p1["ekey"]]["value"] if p1["ekey"] else 0.0)
            ext = (cache[p1["ekey"]]["value"] if p1["ekey"] else 0.0) if rev else (cache[p1["xkey"]]["value"] if p1["xkey"] else 0.0)
            entry = ent if p["ch"] else 0.0
            exit_ = ext if p["ch_b"] else 0.0
        else:
            rec = cache[p["key"]]
            if p["key"] not in results:
                from dataclasses import replace
                rec = replace(rec, source="cache")
            used[p["key"]] = cache[p["key"]]
            entry = cache[p["ekey"]]["value"] if p["ekey"] else p.get("e_est", 0.0)
            exit_ = cache[p["xkey"]]["value"] if p["xkey"] else p.get("x_est", 0.0)
            for k in ("ekey", "xkey"):
                if p[k]:
                    used[p[k]] = cache[p[k]]
        line_jobs.append(dict(line=ln, points=int(getattr(rec, "n_dofs", 0) or 0), dim=int(getattr(rec, "dim", 3)),
                              how=("mirror" if "mirror" in p else "run" if p["key"] in results else "stored"),
                              seconds=float(secs.get(p.get("key"), 0.0))))   # B-235: the Workflow tab's row
        res, how = chord_corrected(rec, r.volume), rec.how   # B-152: the build's own volume
        chords[ln] = float(res.how.get("chord", 1.0))
        a, c, taps, both = p["a"], p["c"], p["taps"], p["both"]
        if how.get("note"):
            warnings.append(f"{r.name}: {how['note']}")
        H = how["height"] if how.get("ok") else None
        base = (lambda S, H=H: 2 * (S / H + H)) if H else (lambda S: 2 * np.sqrt(np.pi * S))
        par = getattr(rec, "parallel", None) or {}
        if par.get("nature") == "dead ends" and both:    # a diaphragm inside: its two sides are no dead ends of
            par = dict(par, nature="parallel")          # the shape (the large model with driver and mouth only: two routes)
        if par.get("nature") == "parallel" and par.get("r1"):   # R1 with the drivers, as Check paths: mirrored
            from .paths import r1_dead_ends                      # dead ends with as many drivers in each (6x6.5's
            discs = [(np.asarray(b.surfaces[dn]["centre"], float),   # front wings) are summed, not an error
                      float(np.sqrt(b.surfaces[dn]["area"] / np.pi))) for dn in b.drivers if dn in b.surfaces]
            flips = [(np.asarray(b.surfaces[dn]["centre"], float), np.asarray(b.surfaces[dn]["normal"], float))
                     for dn in b.drivers if dn in b.surfaces and set(p.get("members", [ln]))
                     & {b.drivers[dn]["front"], b.drivers[dn]["rear"]}]
            if r1_dead_ends(par, discs, flips):
                par = dict(par, nature="dead ends")
        if par.get("nature") in ("divided duct", "mirror pair", "dead ends") and par.get("passages"):
            # several equal passages summed in one profile: each has its own walls (n x the perimeter of S / n)
            pas = np.asarray(par["passages"], float)
            n_seg = pas[np.minimum(((np.arange(s.nseg) + 0.5) / s.nseg * len(pas)).astype(int), len(pas) - 1)]
            perim = (lambda S, n=n_seg, base=base: n * base(np.asarray(S) / n))
        else:
            perim = base
        # the entry correction on the line's profile, next to a Tier 2 chamber too (the rule: lumped_or_fem_chamber)
        prof = to_profile(res, s.nseg, True, perim, entry_mass=end_mass(b, a, entry, res.area_a, air),
                          exit_mass=end_mass(b, c, exit_, res.area_b, air))
        inert = air.rho * np.concatenate([[0.0], np.cumsum(np.asarray(prof.dx) / np.asarray(prof.S))])   # the potential
        #                                  flow's inertance from end a, before any brace plate mass (B-088)
        for x in p.get("members", [ln]):             # a whole's line: the braces of each part (B-135)
            _brace_losses(b, x, res.taps_phi, prof, regions[x] if x in regions else r, air)
        tap_at = {}
        for key, phi in res.taps_phi.items():
            if key.startswith("brace:"):
                continue
            k = int(np.clip(round(phi * s.nseg), 1, s.nseg - 1))
            tap_at[key] = k
            r.info.setdefault("taps", {})[key] = float(prof.dx[:k].sum())
            r.info.setdefault("path_taps", {})[key] = float(path_x(res, phi))
        for dn in both:                              # two taps of one diaphragm must not share a segment
            kf, kr = tap_at[f"{dn}:front"], tap_at[f"{dn}:rear"]
            if kf == kr:
                tap_at[f"{dn}:front"] = min(kf + 1, s.nseg - 1) if kf < s.nseg - 1 else kf
                tap_at[f"{dn}:rear"] = kr if kf < s.nseg - 1 else kr - 1
        pdx, pS = path_section(res, s.nseg)
        r.info.update(length=prof.length, path_length=float(pdx.sum()), path_dx=pdx.tolist(), path_S=pS.tolist(),
                      L_eff=res.L_eff, chord=chords[ln], V_1D=prof.meta["V_1D"], V_true=res.V,
                      branches=sorted(set(res.branches)), branch_levels=[int(x) for x in res.branches], entry=entry, exit=exit_, area_a=res.area_a,
                      area_b=res.area_b, method="2.5D section" if how.get("ok") else "3D",
                      method_reason=how.get("reason", ""), mesh_h=how.get("h"),
                      height=how["height"] if how.get("ok") else None, S_max=float(pS.max()),
                      source=rec.source, mirror_of=p["mirror"][0] if "mirror" in p else "", closed=bool(p.get("closed")),
                      centre=np.asarray(getattr(rec, "centre", np.zeros((0, 3))), float).tolist(),
                      axis=how.get("axis") if how.get("ok") else None)
        from .assistant import BRANCH_SHARE, branch_share
        share, nb = branch_share(r.info)
        r.info["parallel"] = par.get("nature", "")
        if par.get("nature") in ("divided duct", "mirror pair", "dead ends", "single path"):
            if share >= BRANCH_SHARE and par["nature"] != "single path":
                warnings.append(f"{r.name}: {par['nature']} in {nb} pieces over {share:.0%} of the line, summed in one "
                                "area profile.")
        elif share >= BRANCH_SHARE and r.info.get("tier2"):   # set to Tier 2: the FEM solves them in its range;
            warnings.append(f"{r.name}: flow splits into {nb} paths over {share:.0%} of the line. Tier 2 solves them "
                            "in its range. Outside it, one area profile cannot hold them.")
            invalid_t2[r.name] = f"{r.name}: {nb} parallel paths"   # (invalid where the FEM is not used: the window)
        elif share >= BRANCH_SHARE:
            from .paths import REMEDY_CHAMBER
            warnings.append(f"{r.name}: flow splits into {nb} paths over {share:.0%} of the line. The result is not "
                            f"valid. Check paths shows where to cut.{REMEDY_CHAMBER}")
            invalid.append(f"{r.name}: {nb} parallel paths")
        stubs = {x: (L_, float(b.surfaces[x]["area"])) for x, L_ in p.get("stubs", {}).items() if x in tap_at}
        if stubs:
            r.info["stubs"] = {x: v[0] for x, v in stubs.items()}
        lines[r.name] = dict(a=a, b=c, profile=prof, entry=entry, taps=tap_at, stubs=stubs, inertance=inert,
                             near=dict(how.get("near_field") or {}), chord=chords[ln])
    for ln, r in wregions.items():                   # B-135: the whole's line split at its interfaces; a tap on a
        for t, own, host in split_whole(lines, regions, ln, plans[ln], r):   # neighbour part's segments: one node
            union(f"{host}@{t}", f"{own}@{t}")
    # B-088: the static flow of each junction whose main line is 1D on both sides of it (the tap's place is known
    # only now, from the main line's extraction), cached as the other jobs
    need = {mb: bj for mb, bj in branch_jobs.items() if mb[0] in lines and junction_1d(lines[mb[0]], mb[1])}
    mouths = {c for c in b.surfaces if roles.get(c) == "mouth"}
    at_mouth = {}
    for mb, bj in (list(branch_jobs.items()) if MOUTH_T else []):   # B-006: a branch end near the mouth, the mouth a
        bl = lines.get(bj["branch"])
        S_b = float(bl["profile"].S[0 if bl.get("a") == mb[1] else -1]) if bl else None
        mo = mouth_near(lines[mb[0]], mb[1], mouths, S_b) if mb[0] in lines and mb not in need else None   # piston
        if mo:
            at_mouth[mb] = mo
    for mb, mo in at_mouth.items():                  # block 4: the other branches at the same mouth, for their mutual
        sib = sorted(x[1] for x, m2 in at_mouth.items() if x[0] == mb[0] and m2 == mo and x != mb) if MOUTH_MUTUAL else []
        q, bj = plans[mb[0]], branch_jobs[mb]
        need[mb] = dict(bj, mouth=mo, sib=sib, key=job_key("branch", digest, b, [mb[0]], dict(
            x=mb[1], ends=bj["ends"], mouth=mo, v=MOUTH_T_VERSION, exempt=sorted(q["taps"]),
            walls=sorted(q["walls"]), path=q["path"], **({"sib": sib} if sib else {})), q["s"], braces))
    bjobs, bcells = [], []
    for (mn, srf), bj in need.items():
        if bj["key"] not in cache and all(j[0] != bj["key"] for j in bjobs):
            q = plans[mn]
            wl = {k: (v[0].tolist(), v[1].tolist()) for k, v in q["walls"].items()}
            bjobs.append(_job("branch", jm, src(), ddict, (mn, srf, bj["ends"], dict(q["s"].__dict__), list(q["taps"]),
                                                              wl) + ((bj["mouth"], bj["sib"]) if bj.get("mouth") else ()),
                              f"junction flow {srf} into {mn}", bj["key"]))
            bcells.append(job_size("line3d", s, b.region(mn)["volume"], cost=BRANCH_COST))
    def later(kind, pjobs, pcells, w, done):         # B-332: a later phase, its jobs and process start recorded
        tb, psecs = time.time(), {}
        res = run_jobs(pjobs, w, done=done, seconds=psecs, phase=lambda label, text: say(job_phase(label, text), 0))
        wall = time.time() - tb
        cache.update(res)
        for j, c in zip(pjobs, pcells):
            r = res.get(j[0])
            if j[0] in psecs and isinstance(r, dict) and not r.get("error") and r.get("method", "3D") == "3D":
                timings.append(dict(kind=kind, cells=float(c), seconds=float(psecs[j[0]]), net=True))
        if w > 1 and psecs:
            timings.append(dict(kind="start", cells=float(w), seconds=max(wall - max(psecs.values()), 0.0)))
        return wall
    if bjobs:
        say(f"{len(bjobs)} junction flow {'job' if len(bjobs) == 1 else 'jobs'}", 0)
        t_jobs += later("branch", bjobs, bcells, worker_count(bcells, s.workers, overhead=JOB_OVERHEAD + job_open,
                                                              seconds=[job_seconds("line3d", c) + job_open for c in bcells]),
                        lambda label, k, n: say(f"{label} done", 0))
    if mjobs:                                        # B-083: the chambers' static mass matrices
        mest = [job_seconds("mass", c) + job_open for c in mcells]   # B-355: their own rate, in parallel when it pays
        t_jobs += later("mass", mjobs, mcells, worker_count(mcells, s.workers, overhead=JOB_OVERHEAD + job_open,
                                                            seconds=mest),
                        lambda label, k, n: say(f"{label} done"))
    flows = {}                                       # B-088: each branch cut's static flow into its main line
    for mb, bj in need.items():
        rec = cache.get(bj["key"])
        if isinstance(rec, dict) and rec.get("kind") == "branch":
            used[bj["key"]] = rec
            k = chords.get(mb[0], 1.0)                   # B-152: the main line's mesh, so its chord factor
            flows[mb] = dict(rec, Q=float(rec["Q"]) * k) if k != 1.0 and rec.get("Q") else rec
    junction_corrections(lines, regions, drivers, air, flows)   # a line end tapped on another line: the junction mass
    jmutual = junction_mutuals(lines, regions, flows, air)      # block 4: branches at one mouth, their mutual masses
    for bn, br in b.braces.items():                  # a brace counted as a loss in a chamber: its solid volume
        reg = regions.get(br.get("region"))
        if br["mode"] == "loss" and reg is not None and reg.kind in ("chamber", "tier2"):
            reg.volume -= br["volume"]
            reg.info.setdefault("braces", {})[bn] = f"volume {br['volume'] * 1e3:.2f} L taken off"
    def line_nodes(ln, d):                           # a side opening with a stub: its own node on the line, the
        cuts = sorted(d["taps"].items(), key=lambda t: t[1])   # stub's air mass from there to the opening
        nodes = ([end_node(d["a"], ln) if d["a"] is not None else f"{ln}@closed end"]
                 + [f"{ln}@{dn}" + (":stub" if dn in d.get("stubs", {}) else "") for dn, _ in cuts] + [end_node(d["b"], ln)])
        return nodes, [0] + [k for _, k in cuts] + [len(d["profile"].S)]

    for ln, d in lines.items():                      # block N: a line's end at several mouths is one node, each
        for e in (d.get("a"), d.get("b")):           # mouth radiating from it
            if e is not None and GROUP in e and not all(y in drivers for y in e.split(GROUP)):
                for y in e.split(GROUP):
                    union(end_node(e, ln), end_node(y, ln))
    for ln, d in lines.items():                      # taps at one place (mirror-image drivers, a driver at an end):
        nodes, ks = line_nodes(ln, d)                # one node, no piece of zero length between them. All joins
        for i in range(len(nodes) - 1):              # first: a join in a later line can move a node an earlier
            if ks[i] == ks[i + 1]:                   # line or chamber would otherwise keep (B11: the large model's short channel cut off)
                union(nodes[i], nodes[i + 1])
    for name, r in regions.items():
        if r.info.get("tier2") and r.kind == "chamber":  # a Tier 2 line that Tier 1 could not plan: lumped
            r.kind = "tier2"
        if r.kind == "chamber":
            r.info["node"] = find(name)                  # the chamber's pressure node after joining boundaries
        elif r.info.get("tier2") or r.kind == "tier2":   # Tier 2 (engine.tier2): a node per terminal, the N-port's
            nodes = {}                                   # terminals; a driver with both sides in the space (split in
            inner = [dn for dn, bd in b.drivers.items() if dn not in r.surfaces and bd["front"] == bd["rear"] == name]
            for x in list(r.surfaces) + inner:           # the mesh): "<driver>:front" / ":rear", each its own node
                bd = b.drivers.get(x) if x in drivers else None
                if bd and bd["front"] == bd["rear"] == name:
                    for side in ("front", "rear"):
                        nodes[f"{x}:{side}"] = find(f"{name}@{x}:{side}")
                else:
                    nodes[x] = find(end_node(x, name))
            r.info["nodes"] = nodes
    for ln, d in lines.items():
        nodes, ks = line_nodes(ln, d)
        nodes = [find(x) for x in nodes]
        d["node_a"], d["node_b"] = nodes[0], nodes[-1]
        d["stub_nodes"] = [(find(f"{ln}@{x}:stub"), find(end_node(x, ln)), L_, S_) for x, (L_, S_) in d.get("stubs", {}).items()]
        if d["taps"]:                                # the line in pieces between its ends and the drivers on it
            d["pieces"] = [dict(node_a=nodes[i], node_b=nodes[i + 1], profile=_sub_profile(d["profile"], ks[i], ks[i + 1]),
                                k0=ks[i], k1=ks[i + 1]) for i in range(len(nodes) - 1) if ks[i] < ks[i + 1]]
    # radiators: boundaries to the outside, driver sides that face the outside
    radiators, drv = {}, {}
    for name, (plus, minus) in side_region.items():
        c = b.surfaces[name]
        if name in drivers or roles.get(name) == "cap":  # a cap over an opening: the cabinet's wall, no radiator
            continue
        for side, other_side in ((plus, minus), (minus, plus)):
            if regions.get(side) is not None and regions[side].kind == "exterior" and regions.get(other_side):
                radiators[name] = dict(node=find(end_node(name, other_side)), position=c["centre"], area=c["area"],
                                       kind="boundary")
    for d in definition.driver_like():
        bd = b.drivers.get(d.name)
        if bd is None:
            continue
        c = b.surfaces[d.name]
        sides = {}
        for side in ("front", "rear"):
            reg = bd[side]
            if side == "rear" and bd.get("sealed_rear"):  # the rear closed in the driver: no terminal (zero volume
                sides.update(rear=None, rear_node=None, sealed_rear=True)   # velocity into the model's air)
                continue
            if bd["front"] == bd["rear"] == reg and (reg in lines or (regions.get(reg) is not None and (
                    regions[reg].kind == "tier2" or regions[reg].info.get("tier2")))):
                sides[side] = reg                        # tapped on both sides inside the line, or both sides in one
                sides[f"{side}_node"] = find(f"{reg}@{d.name}:{side}")   # Tier 2 space (the diaphragm split in the
                continue                                 # mesh; the lumped fallback joins them, engine.tier2)
            if regions.get(reg) is not None and regions[reg].kind == "exterior":
                node = f"{d.name}:{side}@out"
                pos = c.get("rear_centre", c["centre"]) if side == "rear" else c["centre"]
                radiators[f"{d.name}:{side}"] = dict(node=node, position=pos, area=None, kind="driver")
                sides[side] = None
                sides[f"{side}_node"] = node
            else:
                sides[side] = reg
                sides[f"{side}_node"] = find(end_node(d.name, reg)) if reg in regions else None
        drv[d.name] = dict(sides, surface=d.name)
    baffles = open_baffles(step_path, definition, b, radiators, held)   # B-148: the path round the board's edge
    # line transfer matrices on the frequency grid (independent of the drivers)
    f = s.freqs()
    say("line transfer matrices")
    line_matrices(lines, f, air)
    matrices = {}                                    # B-083: the chambers' static mass matrices
    for wn, mp in mass_plans.items():
        rec = cache.get(mp["key"])
        if isinstance(rec, dict) and rec.get("kind") == "mass":
            used[mp["key"]] = rec
            if rec.get("error"):
                warnings.append(f"{wn}: the chamber's air masses could not be solved. Its driver faces keep the "
                                "estimate along the driver axis.")
            else:
                matrices[wn] = dict(rec, parts=list(mp["parts"]))
    am_notes = inside_air_masses(b, definition, regions, lines, drv, air, s.inside_air_mass, matrices)
    mdl = Tier1Model(regions, lines, {}, radiators, drv, f, kept + warnings + b.warnings, time.time() - t0,
                     Air(rho=air.rho, c=air.c, nu=air.nu, gamma=air.gamma, Pr=air.Pr))   # the run's air, a copy: a
    #                    later set_air changes medium.AIR in place, never a model assembled before it
    mdl.chamber_matrices = matrices                  # B-083: their mutual masses in the network (Tier1Model.network)
    mdl.port_ends = port_end_openings(b, definition)  # B-312: each port end's area and rim (losses.port_end_resistance)
    mdl.junction_mutuals = jmutual                   # block 4: the branches' mutual masses at one mouth (network)
    mdl.baffles = baffles                            # B-148: {driver: the path round its board's edge}
    mdl.air_mass_notes = am_notes                    # fallbacks and clamps of the inside air masses: on the model,
    #                                                  not in the Log (the user, 16.11: internal detail)
    mdl.extractions = used
    mdl.run_info = dict(invalid=invalid, invalid_t2=invalid_t2, jobs=len(jobs), reused=reused, lines=len(plans), phases=phases,
                        made=len(jobs) + len(bjobs) + len(mjobs),   # B-313: every job the run made, as the estimate
                        #                                             counts them (junction flows, chamber masses too)
                        line_jobs=line_jobs, jobs_s=t_jobs,
                        mesh=mesh_text(s), fem_lines=sorted(fem_lines),
                        tier2_rule="space" if s.whole_t2 is None else "whole",
                        job_builds=sum(1 for r in results.values()       # the jobs that built the model themselves
                                       if (r.how if isinstance(r, CachedExtraction) else r).get("open_s", 0.0) > 0))
    run_s = max(mdl.seconds - t_jobs, 0.0)          # the run besides its jobs (wall time: parallel jobs overlap)
    mdl.timings = timings + [dict(kind="run", cells=1.0, seconds=run_s)]
    if prebuilt is None and t_open > 0 and s.braces != "ignore":   # B-105: the run against one opening (estimate)
        mdl.timings.append(dict(kind="overhead", cells=t_open, seconds=run_s))
    return mdl


BOX_FILL = 0.9                       # the section just beyond a chamber face's aperture at least this share of its smallest
                                     # enclosing rectangle: the box near field (side walls' images) in that rectangle;
                                     # below, the coaxial duct (B-056)
SIDE_FED = 0.25                      # the share of a chamber's air behind the driver plane above which the Log notes that
                                     # the mass of its side-fed flow is not in the profile along the driver axis (B-056)
CUTOUT_TOL = 1e-3                    # m the cut-out may reach past the section's rectangle and still count as inside it


def face_axis(c: dict, element, side: str) -> np.ndarray:
    """The unit axis from a driver face into the space on that side, from the face's own orientation, never from where
    the space's air lies (an L-shaped chamber's centroid can be behind the driver plane): driver surfaces ("faces")
    the front faces' normal (into the front air) and the rear faces' normal (into the rear air); any other surface its
    normal times front_sign for the front, the opposite for the rear (as build assigns front and rear)."""
    if c.get("method") == "faces":
        if side == "rear":
            n = np.asarray(c["rear_normal"], float) if "rear_normal" in c else -np.asarray(c["normal"], float)
        else:
            n = np.asarray(c["normal"], float)
    else:
        s = 1.0 if float((element.params.get("front_sign", 1) if element is not None else 1) or 1) > 0 else -1.0
        n = np.asarray(c["normal"], float) * s * (1.0 if side == "front" else -1.0)
    return n / np.linalg.norm(n)


PROFILE_CONNECTED = True             # B-062: a "faces" driver's profile from the piece of each section in line with it.
#                                      Not for a cut-out driver: there it moved BANDPASS1's rear (3.405 -> 3.306 g, FEM
#                                      3.394-3.421) and FLH_basic's (2.539 -> 2.513 g, FEM 2.601) away from the FEM
FACES_BORE_FILL = 1.2                # B-062: a "faces" driver has a bore when the air in line with it, just in front of
FACES_BORE_OPEN = 1.1                # it, is at most this x its own footprint; the bore ends where that section first
FACES_BORE_STEPS = 600               # grows past FACES_BORE_OPEN x its start (sampled in this many steps)


def faces_bore(P, T, ctr, axis, a: float, A: float) -> tuple[float, float]:
    """B-062: (t, b) of a 3D-modelled ("faces") driver's cut-out on one side, as the build probes a section driver's
    (definition._recess) but from the space's own boundary: the piece of each section in line with the face
    (air_load.connected_sections) from the face plane on. A bore applies when that piece just in front of the face is
    at most FACES_BORE_FILL times the face's footprint (the larger of Sd = pi a^2 and the picked faces' area A): its
    radius b from that section (at least a), its length t to where the section first opens past FACES_BORE_OPEN times
    it, at most definition.RECESS_MAX. Else (0, a): the cone flush with the space, as before."""
    from .air_load import connected_sections
    from .definition import RECESS_MAX
    u = (np.asarray(P, float) - np.asarray(ctr, float)) @ (np.asarray(axis, float) / np.linalg.norm(axis))
    depth = min(float(u.max()), RECESS_MAX + 0.01)
    if depth <= 0:
        return 0.0, a
    dz = depth / FACES_BORE_STEPS
    z = (np.arange(FACES_BORE_STEPS) + 0.5) * dz
    S = connected_sections(P, T, ctr, axis, z)
    S0 = float(S[0])
    if S0 <= 0 or S0 > FACES_BORE_FILL * max(np.pi * a * a, float(A or 0.0)):
        return 0.0, a
    open_ = np.nonzero(S > FACES_BORE_OPEN * S0)[0]
    t = float(z[open_[0]] - dz / 2) if len(open_) else depth
    return float(min(t, RECESS_MAX)), float(max(np.sqrt(S0 / np.pi), a))


BORE_NECK = 0.97                     # B-091: a hole behind the cut-out narrower than this x the cut-out's radius is the
#                                      bore of a line face (recess_neck)


def recess_neck(b, reg: str, c: dict, element, side: str, t: float, rc: float, a: float) -> dict | None:
    """B-091: the hole behind a section, edge or opening driver's cut-out on one side, where it is narrower than the
    cut-out (a rebate, a counterbore): air_load.recess_bore on the space's boundary triangles (inside_boundaries), the
    axis into the space by the face's own orientation. Returns its dict (neck, length) where a < neck < BORE_NECK rc,
    else None: the bore is the cut-out's, as before. FINAL's mid driver: a 99 mm cut-out 4 mm deep in front of a hole
    of r 39.7 mm, the recess 43 mm. The line's own profile holds that air already; the face's near field is the
    piston's in the neck (G's FEM, docs/bug_reports/batches/2026-11-21_bugs_night/G)."""
    from .air_load import recess_bore
    bm = (getattr(b, "inside", None) or {}).get(reg) or {}
    bm = bm if "points" in bm else bm.get("loose_mesh") or {}   # (a line's boundary with sliver faces left out)
    if t <= 0 or "points" not in bm:
        return None
    ctr = np.asarray(c["rear_centre"] if side == "rear" and "rear_centre" in c else c["centre"], float)
    try:
        r = recess_bore(bm["points"], bm["triangles"], ctr, face_axis(c, element, side), t, rc)
    except Exception:                                    # noqa: BLE001 - the cut-out's bore, as before
        return None
    return r if r is not None and a < r["neck"] < BORE_NECK * rc else None


def cutout_inside(rect, bc: float, tol: float = CUTOUT_TOL) -> bool:
    """Whether the cut-out (radius bc, centred on the driver axis) lies inside a section rectangle (Lx, Ly, x0, y0) of
    air_load.section_rectangle, within tol; else the box form has no place there."""
    Lx, Ly, x0, y0 = rect
    return bool(bc - tol <= x0 <= Lx - bc + tol and bc - tol <= y0 <= Ly - bc + tol)


def motor_on_axis(motor, centre, axis, bc: float):
    """A driver's built motor proxy (definition.build: start, axis, radius, length) as (radius, z1, z2) along a face's
    axis into a space, z from the face's centre (the driver plane), when it lies on that axis on that side; else None
    (no proxy, the other side, or not coaxial)."""
    if not motor:
        return None
    ax = np.asarray(axis, float)
    d = np.asarray(motor["start"], float) - np.asarray(centre, float)
    z1 = float(d @ ax)
    if float(np.asarray(motor["axis"], float) @ ax) < 0.99 or z1 < 0 or np.linalg.norm(d - z1 * ax) > 0.1 * bc:
        return None
    return float(motor["radius"]), z1, z1 + float(motor["length"])


MOTOR_CUT = 0.97                     # a motor proxy cutting less than this share of its cylinder from the air: noted


def motor_term_notes(where: str, motor: dict, mot, depth: float) -> list[str]:
    """Notes on a face's motor term (B-064; Tier1Model.air_mass_notes, not in the Log): it is the obstruction of a free rigid cylinder in a closed coaxial
    space (air_load.motor_excess_mass). Where part of the proxy lies in the model's material (definition.build's
    removed against full volume: a structure round the magnet, e.g. a slot's inlet or a brace) or the proxy reaches
    beyond the farthest air on the axis, the real obstruction is not that shape: noted, the term kept as it is. B&C
    BANDPASS1 (the proxy 78 % in the air, its end in the centre slot's inlet): the rear mass 3.40 g against the FEM's
    3.53 / 3.55 / 3.56 g at h 57 / 29 / 20 mm; the motor's share 0.11 against 0.17 g. Scaling the proxy by the share
    it cuts lowers the term (0.140 -> 0.105 g), away from the FEM: not done."""
    out = []
    full, cut = float(motor.get("cylinder") or 0.0), float(motor.get("volume") or 0.0)
    if full > 0 and cut < MOTOR_CUT * full:
        out.append(f"{where}: {(1 - cut / full) * 100:.0f} % of the motor proxy lies in the model's material, a "
                   "structure at the magnet. Its air-mass term assumes a free cylinder in a coaxial space. The face's "
                   "air mass is approximate.")
    if mot[2] > depth + 1e-6:
        out.append(f"{where}: the motor proxy reaches {(mot[2] - depth) * 1e3:.0f} mm beyond the space's farthest air "
                   "on the driver axis. Its air-mass term is clipped there.")
    return out


def _entry_chamber(b, definition, regions: dict, ch: str | None) -> str | None:
    """The chamber a line's entry correction is measured in: the whole (B-122, wholes) when `ch` is a part of a whole
    whose parts are all lumped chambers, by the parts' names joined ("Air 1 + Air 2": BuildResult.region and
    meshing.mesh_regions take it), so a port into a chamber split by interfaces gets the correction of the undivided
    chamber; else `ch`."""
    wk = whole_kinds(b, definition).get(ch) if ch else None
    if wk is None or len(wk[1]) < 2 or any((regions.get(n) is None or regions[n].kind != "chamber") for n in wk[1]):
        return ch
    return GROUP.join(wk[1])


def _whole_chamber(b, definition, regions: dict, reg: str, rg, bb, bm):
    """inside_air_masses on a chamber that is a part of a whole (B-122, wholes) whose parts are all lumped chambers:
    the whole's volume, outer box and boundary (the parts' outward triangles together: the interfaces between them
    come in twice with opposite normals and cancel in section_profile), so a chamber split by interfaces gives the
    driver the air mass of the undivided chamber. Else (rg, bb, bm) as given."""
    wk = whole_kinds(b, definition).get(reg)
    if wk is None or len(wk[1]) < 2 or any((regions.get(n) is None or regions[n].kind != "chamber") for n in wk[1]):
        return rg, bb, bm
    ins = getattr(b, "inside", None) or {}
    parts = [ins.get(n) or {} for n in wk[1]]
    w = whole_region(b, list(wk[1]), list(wk[2]))
    rg = RegionModel(w["name"], "chamber", w["volume"], list(w["caps"]))
    bb = np.asarray(w.get("bbox", bb), float)
    if all("points" in p for p in parts):
        n0 = np.cumsum([0] + [len(p["points"]) for p in parts])[:-1]
        bm = dict(points=np.vstack([p["points"] for p in parts]),
                  triangles=np.vstack([np.asarray(p["triangles"]) + k for p, k in zip(parts, n0)]))
    else:
        bm = dict(error=next((p.get("error") for p in parts if p.get("error")), "no boundary mesh"))
    return rg, bb, bm


def inside_air_masses(b, definition, regions: dict, lines: dict, drv: dict, air: Air = AIR, mode: str = "box",
                      matrices: dict | None = None) -> list:
    """The air mass of each driver (and passive radiator) face that opens into an inside space, B-056: stored as
    drv[name]["air_mass"][side] = dict(m (kg), text). The network uses Mm = Mms - sum over faces (m_a - m_inside),
    m_inside = 0 for a face with a radiator (the radiator carries it) or in the FEM (Tier 2), so a face into a space
    carries m_inside in place of the infinite-baffle m_a = 8 rho a^3 / 3 of the datasheet's Mms. m_inside: an Sd
    piston at the outer end of its cut-out's bore (b and t the cut-out radius and the panel round it), static mode
    matching (engine.air_load):
      chamber (lumped): chamber_face_mass on the space's section profile S(z) along the driver axis, z from the
        driver plane (air_load.section_profile on the outward boundary triangles inside_boundaries took while the
        model was open; exact on planar walls): the plane-wave inertance integral of rho / S(z) (V_beyond(z) / V)^2
        dz from the aperture to the farthest air (rho D / (3 S) Sd^2 for a prism, the first term of the closed duct's
        kD cot kD), D the farthest air's depth beyond the aperture. The axis points into the space by the face's own
        orientation (face_axis: front_sign, or the driver surfaces' side normals), never by where the air lies (an
        L-shaped chamber's air can lie mostly behind the driver plane; a share above SIDE_FED is noted: that side-fed
        flow's mass is not in the profile). The near field: the box in the smallest rectangle round the section just
        beyond the aperture, in the driver's frame (side walls' images), when the section fills at least BOX_FILL of
        it and the cut-out lies inside it (cutout_inside), else the coaxial duct of the section at the cut-out (its
        mean over 2 b). Each part weighted by the compliance beyond it (the
        bore's air is compressed too). Without the boundary (it could not be meshed or oriented): the bounding box as
        a prism, S = (V - bore) / D. The driver's motor proxy on that axis (motor_on_axis) adds its obstruction's excess
        (air_load.motor_excess_mass, B-064; the Log gives it). A fallback or clamp is returned as a note for the Log.
        This is the face's own (diagonal) term of the closed space's low-frequency mass matrix; the terms it shares with the space's other
        openings (a port: + rho D / (3 S) on the same wall, - rho D / (6 S) on the opposite one, for a prism) have no
        place in a one-node chamber and are left out;
      line, the driver at an end: the piston's excess over the equipotential cut-out the line extraction starts
        from, B from the line's largest area within 2 b of that end;
      line, the driver tapped on it: the whole near-field mass (the tap is a node), B from the area at the tap.
    mode "baffle": nothing stored (the network keeps m_a per inside face, as before B-056); "none": 0 on every
    inside face (Hornresp's model). Returns the notes (fallbacks, clamps); each face's dict holds ms, its cost.
    matrices {chamber: record} (B-083 / B-061 / B-064 / B-086, chamber_matrix_plans / _mass_job): a chamber face whose
    chamber has its static mass matrix carries that solve's self mass, rho G_ii Sd^2, where it differs from the
    estimate along the driver axis by more than MATRIX_AGREE: the real shape of the air (a cut-out by a wall, air
    beside or behind the driver plane, the motor proxy beside a wall) is in it, and the estimate's assumptions do not
    hold there (the L probe 4.07 against 7.99 g, Ported_Box 4.16 against 4.04 g). Within it the estimate stays (its
    mode matching is finer than the solve's mesh). Both are kept in the face's dict ("estimate", "static"). The
    mutual terms go into the network (Tier1Model.network, chamber_couplings)."""
    if mode == "baffle":
        return []
    from .air_load import chamber_face_mass, near_field_mass, section_profile, section_rectangle
    rho = air.rho
    notes = []
    names = {d.name for d in definition.driver_like()}
    for dn, dd in drv.items():
        bd = b.drivers.get(dn)
        if bd is None or dn not in names or not bd.get("Sd"):
            continue
        c = b.surfaces[dn]
        Sd = float(bd["Sd"])
        a = float(np.sqrt(Sd / np.pi))
        faces = c.get("method") == "faces"
        A = float(c.get("area") or 0.0)
        # B-094: a cut-out smaller than the cone (A < Sd: a hole through a panel in front of a larger cone). The FEM
        # and the network move the cut-out's surface at uniform velocity with the volume velocity of Sd, so the air in
        # the hole moves Sd / A times as fast as the cone. Its mass referred to the cone: the mass of a uniform piston
        # filling the hole (radius b_h, bore t, the same near field beyond) times (Sd / A)^2 (the acoustic mass
        # M_ac = m_hole / A^2 seen with the volume velocity Sd u: m = M_ac Sd^2; the bore alone rho t Sd^2 / A).
        # Before, the larger of the two radii was taken (a piston of Sd in a bore of radius a: rho t Sd, 2.6 times
        # too little on the T duct's 80 mm hole). A >= Sd: unchanged.
        small = not faces and 0 < A < Sd * (1 - 1e-6)
        scale = (Sd / A) ** 2 if small else 1.0
        if small:
            a = float(np.sqrt(A / np.pi))                # the piston is the hole, its velocity Sd / A times the cone's
        bc = a if faces else max(float(np.sqrt(A / np.pi)), a)
        out = {}
        for side in ("front", "rear"):
            reg = dd.get(side)
            if reg is None or dd.get(f"{side}_node") is None:
                continue                                 # a radiator side (or none): not an inside face
            t = 0.0 if faces else float((bd.get("recess") or {}).get(side) or 0.0)
            bcs = bc
            if mode == "none":
                out[side] = dict(m=0.0, text=f"{side} into {reg}: no inside air mass (Hornresp's model)")  # text-rule: not shown
                continue
            where = f"Sd piston in its {2 * bcs * 1e3:.0f} mm cut-out, {t * 1e3:.0f} mm bore"  # text-rule: not shown
            if small:
                where = (f"the {2 * bcs * 1e3:.0f} mm cut-out's air at {np.sqrt(scale):.2f} times the cone "  # text-rule: not shown
                         f"velocity, {t * 1e3:.0f} mm bore")
            ms, parts = 0.0, {}
            if reg in lines:
                ln = lines[reg]
                prof = ln["profile"]
                S = np.asarray(prof.S, float)
                t0 = time.perf_counter()
                nk = None if faces or small else recess_neck(b, reg, c, definition.get(dn), side, t, bc, a)
                ms = (time.perf_counter() - t0) * 1e3
                if nk is not None:                       # B-091: a hole narrower than the cut-out behind it
                    bcs, t = nk["neck"], nk["length"]
                    parts["neck"] = dict(radius=bcs, length=t, cutout=bc)
                    where = (f"Sd piston in its {2 * bc * 1e3:.0f} mm cut-out, the hole behind it "  # text-rule: not shown
                             f"{2 * bcs * 1e3:.0f} mm across, {t * 1e3:.0f} mm bore")
                end = "a" if ln.get("a") in (dn, f"{dn}:{side}") else "b" if ln.get("b") in (dn, f"{dn}:{side}") else None
                if end is not None:
                    Se = S if end == "a" else S[::-1]
                    x = np.cumsum(prof.dx if end == "a" else prof.dx[::-1])
                    near = Se[: max(int(np.searchsorted(x, 2 * bcs)), 1)]
                    B = float(np.sqrt(near.max() / np.pi))
                    m = scale * (near_field_mass(a, bcs, t, B, rho) - near_field_mass(a, bcs, t, B, rho, piston=False))
                    txt = f"{where}, at the end of line {reg} (excess over its equipotential start)"  # text-rule: not shown
                else:
                    taps = ln.get("taps") or {}
                    k = taps.get(f"{dn}:{side}", taps.get(dn))
                    if k is None and ln.get("whole"):    # B-135: the tap on a neighbour part of the same line
                        nb = next((y for y in lines.values() if y.get("whole") == ln["whole"]
                                   and (f"{dn}:{side}" in y["taps"] or dn in y["taps"])), None)
                        if nb is not None:
                            S = np.asarray(nb["profile"].S, float)
                            k = nb["taps"].get(f"{dn}:{side}", nb["taps"].get(dn))
                    St = float(S[int(np.clip(k if k is not None else 0, 0, len(S) - 1))])
                    B = float(np.sqrt(St / np.pi))
                    m = scale * near_field_mass(a, bcs, t, B, rho)
                    txt = f"{where}, on line {reg} ({St * 1e4:.0f} cm² there)"  # text-rule: not shown
                    src = ln.get("whole_near") or ln     # B-177: the solve on the whole's line (B-135), as undivided
                    nf, kw = (src.get("near") or {}), src.get("taps") or {}
                    nf, kw = nf.get(f"{dn}:{side}", nf.get(dn)), kw.get(f"{dn}:{side}", kw.get(dn))
                    if nf is not None and "G" in nf and kw is not None:
                        dp = definition.get(dn).params.get("driver") or {}
                        Mmd = float(dp["Mms"]) - 2 * held_per_face(8 * rho * (Sd / np.pi) ** 1.5 / 3) \
                            if dp.get("Mms") else None
                        r3 = near_field_from_solve(nf, src, int(kw), Sd, rho, Mmd)
                        parts.update(estimate=float(m), static=r3["m"], M3=r3["M3"], M1D=r3["M1D"])
                        if r3["clamped"]:
                            notes.append(f"{dn} {side} on {reg}: the static solve gives {r3['raw'] * 1e3:.2f} g, "  # text-rule: not shown
                                         f"clamped to {r3['m'] * 1e3:.2f} g. {r3['clamped']}")
                        elif r3["m"] < 0:
                            notes.append(f"{dn} {side} on {reg}: near-field mass {r3['m'] * 1e3:.2f} g. The face "  # text-rule: not shown
                                         "is closer to the open end than the line's tap point. Total mass to the "
                                         f"open end {r3['M3'] * Sd * Sd * 1e3:.2f} g from the static solve")
                        m = r3["m"]
                        txt = (f"static solve on line {reg}, {nf['dofs']:,} mesh points, total to the open end "  # text-rule: not shown
                               f"{r3['M3'] * Sd * Sd * 1e3:.2f} g less the line's own "
                               f"{r3['M1D'] * Sd * Sd * 1e3:.2f} g; the coaxial-duct estimate {parts['estimate'] * 1e3:.2f} g")
                    elif nf is not None and nf.get("error"):
                        notes.append(f"{dn} {side} on {reg}: no static near-field solve ({nf['error']}); "  # text-rule: not shown
                                     "near field from the coaxial-duct estimate")
            else:
                rg = regions.get(reg)
                br = b.region(reg)
                if rg is None or br is None:
                    continue
                t0 = time.perf_counter()
                nv = face_axis(c, definition.get(dn), side)    # into the space: the face's own orientation
                ctr = np.asarray(c["rear_centre"] if side == "rear" and "rear_centre" in c else c["centre"], float)
                n = np.abs(nv)
                bb = np.asarray(br.get("bbox", np.zeros(6)), float)
                bm = (getattr(b, "inside", None) or {}).get(reg) or {}
                rg, bb, bm = _whole_chamber(b, definition, regions, reg, rg, bb, bm)   # B-122: split, still one
                sec, why = None, bm.get("error", "no boundary mesh")
                if "points" in bm:
                    P, T = bm["points"], bm["triangles"]
                    if faces:                            # B-062: the cut-out's bore in front of a 3D-modelled cone
                        t, bcs = faces_bore(P, T, ctr, nv, a, A)
                        where = (f"Sd piston in its {2 * bcs * 1e3:.0f} mm cut-out, "  # text-rule: not shown
                                 f"{t * 1e3:.0f} mm bore")
                    sec = section_profile(P, T, ctr, nv, z0=t, n=400, connected=PROFILE_CONNECTED and faces)
                    if sec["D"] <= t + 1e-3 or sec["Vb"].max() <= 0:
                        sec, why = None, "no air beyond the cut-out along the driver axis"
                    elif sec["behind"] > SIDE_FED * sec["V"]:
                        notes.append(f"{dn} {side} into {reg}: {sec['behind'] / sec['V'] * 100:.0f} % of the air lies "  # text-rule: not shown
                                     "behind the driver plane, fed from the side; the mass of that flow is not in the "
                                     "profile along the driver axis (air mass low)")
                if sec is not None:
                    D = max(sec["D"] - t, 0.01)
                else:
                    D_all = float(n @ (bb[3:] - bb[:3])) if bb.any() else rg.volume ** (1 / 3)
                    D = max(D_all - t, 0.01)
                    notes.append(f"{dn} {side} into {reg}: no section profile ({why}); air mass from the bounding "  # text-rule: not shown
                                 "box as a prism")
                box, shape = None, "the coaxial duct of the section at the cut-out"
                k = int(np.argmax(n))
                if sec is not None:                      # the section just beyond the aperture, in the driver's frame
                    rect = section_rectangle(P, T, ctr, nv, sec["z"][0], connected=PROFILE_CONNECTED and faces)
                    S0 = float(sec["S"][0])              # the section there: a rectangle it fills, the box form
                    inside = rect is not None and cutout_inside(rect, bcs)
                    if inside and min(rect[:2]) > 2 * bcs and S0 >= BOX_FILL * rect[0] * rect[1]:
                        box = rect
                    elif rect is not None and not inside:
                        notes.append(f"{dn} {side} into {reg}: the cut-out is not inside the section beyond it (its "  # text-rule: not shown
                                     f"centre at {rect[2] * 1e3:.0f}, {rect[3] * 1e3:.0f} mm in a {rect[0] * 1e3:.0f} x "
                                     f"{rect[1] * 1e3:.0f} mm rectangle); near field as a coaxial duct")
                    else:
                        notes.append(f"{dn} {side} into {reg}: not a box at the cut-out (" + (  # text-rule: not shown
                            f"{S0 * 1e4:.0f} cm² in a {rect[0] * 1e3:.0f} x {rect[1] * 1e3:.0f} mm rectangle"
                            if rect is not None else "no section") + "); near field as a coaxial duct")  # text-rule: not shown
                elif bb.any() and n[k] > 0.99:           # walls on the axes: the box with the cut-out where it is
                    i, j = (x for x in range(3) if x != k)
                    Lx, Ly = float(bb[3 + i] - bb[i]), float(bb[3 + j] - bb[j])
                    rect = (Lx, Ly, float(ctr[i] - bb[i]), float(ctr[j] - bb[j]))
                    if min(Lx, Ly) > 2 * bcs and cutout_inside(rect, bcs):
                        box = rect
                else:
                    notes.append(f"{dn} {side} into {reg}: driver axis "  # text-rule: not shown
                                 f"{np.degrees(np.arccos(min(n[k], 1.0))):.1f}° off the model axes; near field as a "
                                 "coaxial duct")
                if box is not None:
                    Lx, Ly = box[:2]
                    wall = min(box[2] - bcs, Lx - box[2] - bcs, box[3] - bcs, Ly - box[3] - bcs)
                    shape = f"{Lx * 1e3:.0f} x {Ly * 1e3:.0f} mm, cut-out {max(wall, 0) * 1e3:.0f} mm from a side wall"
                mot = motor_on_axis(bd.get("motor"), ctr, nv, bcs)
                r = chamber_face_mass(a, bcs, t, rg.volume, D, rho, box, sec, motor=mot)
                if small:                                # B-094: referred to the cone (the hole's air Sd / A as fast)
                    r = dict(r, **{k: r[k] * scale for k in ("m", "near", "bore", "plane", "motor")})
                if mot:
                    notes += motor_term_notes(f"{dn} {side} into {reg}", bd["motor"], mot, D + t)
                m = r["m"]
                if "area" in r["clamped"]:
                    notes.append(f"{dn} {side} into {reg}: section at the cut-out below the cut-out's "  # text-rule: not shown
                                 f"{np.pi * bcs * bcs * 1e4:.0f} cm²; duct radius clamped to the cut-out's")
                if "bore" in r["clamped"]:
                    notes.append(f"{dn} {side} into {reg}: the bore holds over half the space's air; compliance "  # text-rule: not shown
                                 "weighting clamped at 0.5")
                prof = (f"section {sec['S'][0] * 1e4:.0f} cm² at the cut-out, {(sec['V'] - np.pi * bcs * bcs * t) / D * 1e4:.0f}"
                        f" cm² mean" if sec is not None else f"{r['S'] * 1e4:.0f} cm² across (bounding box)")  # text-rule: not shown
                txt = (f"{where}, into {reg} ({shape}, {D * 1e3:.0f} mm deep, {prof}, plane wave "  # text-rule: not shown
                       f"{r['plane'] * 1e3:.2f} g" + (f", motor proxy +{r['motor'] * 1e3:.2f} g" if mot else "") + ")")
                ms = (time.perf_counter() - t0 + bm.get("seconds", 0.0)) * 1e3
                parts = dict(plane=r["plane"], near=r["near"], box=box, D=D, profile=sec is not None, motor=r["motor"])
                st = matrix_self_mass(matrices, reg, dn, float(bd["Sd"]), rho)
                if st is not None and abs(st[0] / m - 1) > MATRIX_AGREE:   # the chamber's static solve (B-061)
                    parts.update(estimate=float(m), static=float(st[0]))
                    txt = (f"static solve of {st[1]}, {st[2]:,} mesh points; the estimate along the driver axis "  # text-rule: not shown
                           f"{m * 1e3:.2f} g" + (f", motor proxy +{r['motor'] * 1e3:.2f} g" if mot else ""))
                    m = st[0]
                    notes[:] = [x for x in notes if not (x.startswith(f"{dn} {side} into {reg}:")
                                                         and "fed from the side" in x)]   # the solve holds that flow
                elif st is not None:                     # confirmed: the estimate's mode matching is the finer one
                    parts.update(estimate=float(m), static=float(st[0]))
                    txt += f"; static solve of {st[1]} {st[0] * 1e3:.2f} g"  # text-rule: not shown
            out[side] = dict(m=float(m), text=f"{side} air mass {m * 1e3:.2f} g ({txt})", ms=ms, **parts)
        dd["air_mass"] = out
    return notes


NEAR_MIN_SHARE = 0.5                 # B-177: the driver's moving mass with a negative near-field mass keeps at least this
#                                      share of its Mms less the baffle's air mass (near_field_from_solve)


def near_field_from_solve(nf: dict, ln: dict, k: int, Sd: float, rho: float, Mmd: float | None = None) -> dict:
    """B-177: a tapped face's near-field mass from its static solve (near_field_solve): the total mass from the face
    to the line's open ends, rho G Sd^2 (G over the build's volume by the chord factor, as the profile's areas), less
    the 1D line's own mass for the same path, rho sum dx / S from the tap to each open end (both ends in parallel,
    the profile's end masses lie beyond the caps and are left out). It is negative where the face's flow reaches the
    open end on a shorter path than the 1D line from the tap point (a face wide against the line, near its end): the
    total stays the solve's, positive. Mmd: the driver's Mms less the baffle's air mass; a negative mass is clamped
    to NEAR_MIN_SHARE of it. Returns dict(m, raw, M3, M1D, clamped)."""
    prof = ln["profile"]
    dx, S = np.asarray(prof.dx, float), np.asarray(prof.S, float)
    M3 = rho * float(nf["G"]) / float(ln.get("chord") or 1.0)
    mb = rho * float(np.sum(dx[k:] / S[k:]))
    M1 = mb
    if ln.get("a") is not None:                          # open at a too: the two ways in parallel
        ma = rho * float(np.sum(dx[:k] / S[:k]))
        M1 = ma * mb / (ma + mb) if ma + mb > 0 else 0.0
    raw = (M3 - M1) * Sd * Sd
    m, why = raw, ""
    if Mmd is not None and raw < -NEAR_MIN_SHARE * Mmd:
        m, why = -NEAR_MIN_SHARE * Mmd, "The moving mass would fall below half the driver's."  # text-rule: not shown
    return dict(m=float(m), raw=float(raw), M3=M3, M1D=M1, clamped=why)


COUPLING_MIN = 1e-3                  # a chamber's mutual masses below this share of the smallest self mass of the pair are
#                                      left out (a mass N-port of nothing)


def chamber_couplings(model, net, line_tp: dict) -> list[str]:
    """B-083: each chamber's mutual air masses in the network. A chamber's static mass matrix M (rho G of its record,
    chamber_matrix_plans) has the terminals' self masses on its diagonal, carried where they always were (a driver
    face's in its moving mass, inside_air_masses; a line's entry correction on its profile; a radiator's outside load
    in the radiator), and the mutual masses off it, which a one-node chamber had no place for. Each terminal's element
    (the driver or passive radiator side, the line end, the boundary radiator) moves from the chamber node C onto a
    node of its own, joined to C by a mass N-port (Network.add_mass_coupling) with X = M less its diagonal:
    p_k = p_C + j w sum_(j != k) M_kj U_j, the compliance and the losses stay at C. Exact for any number of
    terminals; with two it is the T network (M11 - M12, M22 - M12, M12 to the compliance). A terminal on a Tier 2
    space, a line that is Tier 2 or has an end at a Tier 2 space (tier2's entry rule finds it by its nodes), or one no
    element of this network holds is left out (rigid in the coupling: its mutual masses as before). Sets
    net.line_alias {(line, end): node} for the result arrays. Returns notes (model.coupling_notes)."""
    notes = []
    net.line_alias = {}
    rho = model.air.rho
    t2_caps = {x for r in model.regions.values() if r.info.get("tier2") or r.kind == "tier2" for x in r.surfaces}
    for wn, rec in (getattr(model, "chamber_matrices", None) or {}).items():
        parts = rec.get("parts") or [wn]
        C = model.regions[parts[0]].info.get("node") if parts[0] in model.regions else None
        if C is None or any(model.regions.get(p) is None or model.regions[p].info.get("node") != C for p in parts):
            continue
        terms, G = list(rec["terms"]), np.asarray(rec["G"], float)
        hooks = []
        for i, t in enumerate(terms):
            new = f"{C}@coupling:{t}"
            found = []
            dd = model.drivers.get(t)
            if dd is not None:                           # a driver or passive radiator side in this chamber
                sides = [k for k in ("front", "rear") if dd.get(k) in parts]
                for el in list(net.drivers) + list(net.passives):
                    if el.name == t and len(sides) == 1 and getattr(el, sides[0]) == C:
                        found.append(lambda el=el, k=sides[0], new=new: setattr(el, k, new))
            for ln, L in model.lines.items():            # a line's end at this terminal (not a line with an end at a
                r = model.regions.get(ln)                # Tier 2 space: tier2._port_end_fem finds it by its nodes)
                if (r is None or r.info.get("tier2") or r.kind == "tier2" or not line_tp.get(ln)
                        or L.get("a") in t2_caps or L.get("b") in t2_caps):
                    continue
                for end, j in (("a", 0), ("b", -1)):
                    if L.get(end) == t and L.get(f"node_{end}") == C:
                        k = line_tp[ln][j]

                        def go(k=k, end=end, ln=ln, new=new):
                            a_, c_, T_ = net.twoports[k]
                            net.twoports[k] = (new, c_, T_) if end == "a" else (a_, new, T_)
                            net.line_alias[(ln, end)] = new
                        found.append(go)
            for k, (node, rad) in enumerate(net.radiators):   # an opening of the chamber to the outside
                if rad.name == t and node == C:
                    found.append(lambda k=k, new=new: net.radiators.__setitem__(k, (new, net.radiators[k][1])))
            if len(found) == 1:
                hooks.append((i, new, found[0]))
        if len(hooks) < 2:
            continue
        idx = [i for i, _, _ in hooks]
        X = rho * G[np.ix_(idx, idx)]
        d = np.abs(np.diag(X)).copy()
        np.fill_diagonal(X, 0.0)
        small = np.abs(X) < COUPLING_MIN * np.minimum.outer(d, d)
        X[small] = 0.0
        if not np.any(X):
            continue
        for _, new, hook in hooks:
            net.node(new)
            hook()
        net.add_mass_coupling(C, [n for _, n, _ in hooks], X)
        pairs = [f"{terms[i]} / {terms[j]} {X[a, b_]:+.3f} kg/m^4" for a, i in enumerate(idx) for b_, j in enumerate(idx)
                 if b_ > a and X[a, b_]]
        notes.append(f"{wn}: mutual air masses " + ", ".join(pairs))  # text-rule: not shown
    return notes


def matrix_self_mass(matrices, reg: str, dn: str, Sd: float, rho: float):
    """(m (kg), chamber, mesh points) of a driver face's self mass in its chamber's static mass matrix (rho G_ii Sd^2;
    the terminal moves with the volume velocity of Sd, so a cut-out smaller than Sd is in it too, B-094), or None."""
    for wn, rec in (matrices or {}).items():
        if reg in rec.get("parts", ()) and dn in rec.get("terms", ()):
            i = rec["terms"].index(dn)
            return float(rho * rec["G"][i][i] * Sd * Sd), wn, int(rec.get("ndof", 0))
    return None


JUNCTION_D = 0.9                     # branch / main radius above which a T gets no inner correction: near d = 1 the main
                                     # line's negative series term cancels it (stress set, notch_120/notes.md check 1)
STATIC_T_DIAMETERS = 1.0             # B-088: the static T where the tap is this many main-line diameters from its open
                                     # ends (a 1D main line both sides: the first cross mode decays as exp(-1.84 x / a))


def _branch_keys(b, roles, plans, branch_jobs, digest, braces, mn, srf, bj) -> list:
    """B-313: the keys a junction flow's job may have in the run: its own, and one per mouth at an end of the main
    line or tapped on it (B-006: a cut near the mouth runs with the mouth in its key, block 4 with its siblings at
    that mouth). Which one runs is known only from the main line's measurement; the plan takes either as stored."""
    from .extract_jobs import job_key
    q = plans[mn]
    keys = [bj["key"]]
    if not MOUTH_T:
        return keys
    mouths = [x for x in [q["a"], q["c"], *q["tap_points"]] if x is not None and roles.get(x) == "mouth"]
    others = sorted(x[1] for x in branch_jobs if x[0] == mn and x[1] != srf)
    for mo in dict.fromkeys(mouths):
        for sib in ([], others) if MOUTH_MUTUAL and others else ([],):
            keys.append(job_key("branch", digest, b, [mn], dict(
                x=srf, ends=bj["ends"], mouth=mo, v=MOUTH_T_VERSION, exempt=sorted(q["taps"]),
                walls=sorted(q["walls"]), path=q["path"], **({"sib": sib} if sib else {})), q["s"], braces))
    return keys


def junction_1d(md: dict, srf: str) -> bool:
    """B-088: is the main line md 1D on both sides of the tap srf: the tap at least STATIC_T_DIAMETERS of its
    diameter (2 sqrt(S_m / pi), S_m its area around the tap) from each of its open ends along the line."""
    k = (md.get("taps") or {}).get(srf)
    if k is None:
        return False
    pm = md["profile"]
    k = int(k)
    S_m = float(np.mean(pm.S[max(k - 1, 0):k + 1]))
    x_t = float(np.sum(pm.dx[:k]))
    gaps = ([x_t] if md.get("a") is not None else []) + [float(np.sum(pm.dx)) - x_t]
    return S_m > 0 and min(gaps) >= STATIC_T_DIAMETERS * 2 * np.sqrt(S_m / np.pi)


MOUTH_T = int(_os.environ.get("SOLIDWAVES_T1_MOUTH_T", "2") or 0)   # B-006 (21.11): a branch end tapped within
#                                      STATIC_T_DIAMETERS of the mouth gets the static T with the mouth as a piston
#                                      (mouth_flow). 1: where d > JUNCTION_D, which had no junction mass (COMPOUND1 MK1
#                                      minimum 2 +8.1 -> +1.4 %, COMPOUND2 v2 x3 +3.9..4.4 -> -0.2..-0.7 %, the large model's notch
#                                      +4.1 -> -2.4 %). 2 (default since block 4, with MOUTH_MUTUAL): also where
#                                      d <= JUNCTION_D in place of Dubos' t_i (COMPOUND1 v3's spike +1.29 -> +0.59 %, a T duct
#                                      +3.8 -> +0.4 %, two branches at one mouth +2.27 -> -0.36 %, COMPOUND5's SPL against its
#                                      FEM to 300 Hz 0.98 -> 0.92 dB rms). 0: as before. Studies:
#                                      docs/bug_reports/batches/2026-11-21_bugs_night/H/README.md, 2026-11-21_block4/D2/
MOUTH_T_VERSION = 1                  # hashed into the job key


def mouth_near(md: dict, srf: str, mouths, S_b: float | None = None) -> str | None:
    """B-006: the mouth (an end of the main line md or a tap on it, its role "mouth") within STATIC_T_DIAMETERS of
    the main line's diameter from the tap srf along the line, the nearest one, or None. S_b, the branch's end area:
    None also where Dubos' t_i is kept, d = b / a <= JUNCTION_D: always at MOUTH_T 1, at MOUTH_T 2 where the mouth is
    at least STATIC_T_DIAMETERS of the branch's own diameter away (the inner correction is the branch's near field,
    which then does not reach the mouth: PHstandard's ports, d 0.19, 0.1 m from the mouth, Dubos 28 mm, static T 26)."""
    k = (md.get("taps") or {}).get(srf)
    if k is None:
        return None
    pm = md["profile"]
    k = int(k)
    S_m = float(np.mean(pm.S[max(k - 1, 0):k + 1]))
    x_t, L = float(np.sum(pm.dx[:k])), float(np.sum(pm.dx))
    cand = [(x_t, md.get("a")), (L - x_t, md.get("b"))]
    cand += [(abs(float(np.sum(pm.dx[:int(kk)])) - x_t), t) for t, kk in md["taps"].items() if t != srf]
    near = [(g, t) for g, t in cand if t in mouths and g < STATIC_T_DIAMETERS * 2 * np.sqrt(max(S_m, 0.0) / np.pi)]
    if not near:
        return None
    gap, mo = min(near)
    if S_b and S_m > 0:
        b_ = float(np.sqrt(S_b / np.pi))
        dubos = b_ / float(np.sqrt(S_m / np.pi)) <= JUNCTION_D
        if dubos and (MOUTH_T < 2 or gap >= STATIC_T_DIAMETERS * 2 * b_):
            return None
    return mo


def grounded_parallel(md: dict, k: int, mouth: str | None = None) -> float:
    """The main line's own static inertance from its node k to the grounded nodes either side (its open ends and a
    tapped mouth), in parallel: what the 1D network already holds of a junction's static flow M_x."""
    inert = md["inertance"]
    n = len(inert) - 1
    g = ([0] if md.get("a") is not None else []) + [n] + ([int(md["taps"][mouth])] if mouth in md.get("taps", {}) else [])
    left, right = [i for i in g if i <= k], [i for i in g if i >= k]
    ms = [float(inert[k] - inert[max(left)])] if left else []
    ms += [float(inert[min(right)] - inert[k])] if right else []
    if any(x <= 0 for x in ms):
        return 0.0
    return float(1.0 / sum(1.0 / x for x in ms)) if ms else 0.0


def junction_length(d: float, b: float) -> float:
    """Inner length correction [m] of a side branch of radius b where it joins a main duct, d = b / a (a the main
    duct's radius): Dubos, Kergomard, Khettabi, Dalmont, Keefe, Nederveen, Acustica 85 (1999), from the modal solution.
    0.82 b at d = 0 (a flanged end), 0.097 b at d = 1."""
    d = min(max(float(d), 0.0), 1.0)
    return b * (0.82 - 0.193 * d - 1.09 * d ** 2 + 1.27 * d ** 3 - 0.71 * d ** 4)


def junction_corrections(lines: dict, regions: dict, drivers, air: Air = AIR, flows: dict | None = None) -> list:
    """The end of a line tapped on another line (a branch joining on the way: a pocket's interface, a port end into a
    flare, a junction's side opening) gets the junction's branch mass as a series mass at that end. Returns
    [(line, surface, t, d)] with t = M S_b / rho, the mass as a length on the branch's end area. Each applied mass is
    kept in the branch's info["junction"] {surface: dict(t, d, main, end, mass, rule, static, dubos)}.

    B-088 (14.11), the static T: flows[(main, cut)] (the _branch_job record) is the Laplace solve of the main line's
    region with the cut at phi = 0 and the main line's ends at phi = 1, the inertance M_x = rho / Q from the cut into
    both ends. In the T network of the junction's static mass matrix (main parts M1, M2 from the main line's own profile
    either side of the tap, the branch M_b) M_x = M_b + M1 M2 / (M1 + M2), so M_b = M_x - M1 M2 / (M1 + M2) (a closed
    main line: M_x - M2). M_b holds the air between the main line's flow and the cut (the T duct's 62 mm stub from the
    main duct's wall: its volume in the main line's profile already, its mass missing before) and the inner end
    correction; the main line's side of Dubos' T (the negative series term t_a) is in the main line's own profile (the T
    duct's main line has 1.0003 m of inertance length over 1.019 m; Dubos: t_a = -0.283 b = -19 mm). T duct: t = 75 mm
    (Dubos: 62 mm stub + t_i 6.6 mm), the peaks against the 3D FEM +0.9 / +1.5 / +1.8 % -> +0.9 / +1.2 / +0.1 %.
    It holds where the main line is 1D on both sides of the junction: the tap at least one main-line diameter
    (STATIC_T_DIAMETERS x 2 sqrt(S_m / pi)) from each of its open ends, so that the ends' own conditions (a mouth's
    uniform piston, a chamber's entry) do not reach the junction's flow. Nearer an end (COMPOUND1 v3's long channel, 0.11 m before
    a 0.64 m mouth) neither the static T without the exterior nor Dubos' T (an infinite main duct) is valid; there
    Dubos' inner correction is kept, as before (static T 41 mm, Dubos 94 mm; the 3D FEM needs more than either: B-088
    open), and where the solve failed: d = b / a <= JUNCTION_D, a and b from the areas at the tap and at the branch's
    end (Dubos, Kergomard, Khettabi, Dalmont, Keefe, Nederveen, Acustica 85, 1999). Before any of this a T had none:
    COMPOUND1 v3's notch sat at 121.75 Hz (3D FEM 117.8), PHstandard's ports were tuned 6 % high.
    B-006 (21.11): a branch end within STATIC_T_DIAMETERS of the mouth (mouth_near) has flows[(main, cut)] from the
    solve with the mouth as a piston (rule "piston", mouth_flow); M_b = M_x less the main line's own inertance from the
    tap to its grounded ends and mouth (grounded_parallel), for d > JUNCTION_D (MOUTH_T 1) or any d (MOUTH_T 2)."""
    out = []
    flows = flows or {}
    for ln, d in lines.items():
        prof = d["profile"]
        for end, srf in (("a", d.get("a")), ("b", d.get("b"))):
            if srf is None or GROUP in srf or srf in drivers or srf.split(":")[0] in drivers:
                continue                                 # a closed end, or a driver end (rule A's line)
            for mn, md in lines.items():
                if mn == ln or srf not in md.get("taps", {}):
                    continue
                k = int(md["taps"][srf])
                pm = md["profile"]
                S_m = float(np.mean(pm.S[max(k - 1, 0):k + 1]))
                S_b = float(prof.S[0 if end == "a" else -1])
                if S_m <= 0 or S_b <= 0:
                    continue
                b_ = float(np.sqrt(S_b / np.pi))
                dd = b_ / float(np.sqrt(S_m / np.pi))
                t_d = junction_length(dd, b_) if dd <= JUNCTION_D else 0.0
                fl = flows.get((mn, srf))
                inert = md.get("inertance")
                M_s = None
                if fl and fl.get("Q") and inert is not None:
                    M1, M2 = float(inert[k]), float(inert[-1] - inert[k])
                    Mp = M2 if md.get("a") is None else (M1 * M2 / (M1 + M2) if M1 > 0 and M2 > 0 else 0.0)
                    if fl.get("rule") == "piston":
                        Mp = grounded_parallel(md, k, fl.get("mouth"))
                    M_s = max(air.rho / float(fl["Q"]) - Mp, 0.0)
                if M_s is not None and fl.get("rule") == "piston":
                    M, rule = M_s, f"static T, {fl['mouth']} as a piston"
                elif M_s is not None and junction_1d(md, srf):
                    M, rule = M_s, "static T"
                elif dd <= JUNCTION_D:
                    M = air.rho * t_d / S_b
                    rule = "Dubos t_i" + (f" (the junction flow failed: {fl['error']})" if fl and fl.get("error") else
                                          "" if junction_1d(md, srf) else " (within a diameter of the main line's end)")
                else:
                    break
                t = M * S_b / air.rho
                if end == "a":
                    prof.entry_mass += M
                else:
                    prof.exit_mass += M
                regions[ln].info.setdefault("junction", {})[srf] = dict(
                    t=round(t, 5), d=round(dd, 3), main=mn, end=end, mass=M, rule=rule, dubos=round(t_d, 5),
                    static=None if M_s is None else round(M_s * S_b / air.rho, 5))
                out.append((ln, srf, t, dd))
                break
    return out


def line_static_matrix(md: dict, ks, mouth: str | None = None) -> np.ndarray:
    """The main line's own static inertance matrix (kg/m^4) at its nodes ks: the 1D chain of its profile's inertances
    with its open ends and a tapped mouth grounded, as grounded_parallel. M[i, j]: the potential at ks[i] for a unit
    flow into ks[j]. What the network already holds of several junctions' static flows on one line."""
    inert = np.asarray(md["inertance"], float)
    n = len(inert) - 1
    g = ([0] if md.get("a") is not None else []) + [n] + ([int(md["taps"][mouth])] if mouth in md.get("taps", {}) else [])
    y = 1.0 / np.maximum(np.diff(inert), 1e-12 * max(float(inert[-1]), 1e-30))
    Y = np.zeros((n + 1, n + 1))
    i = np.arange(n)
    np.add.at(Y, (i, i), y)
    np.add.at(Y, (i + 1, i + 1), y)
    np.add.at(Y, (i, i + 1), -y)
    np.add.at(Y, (i + 1, i), -y)
    free = np.setdiff1d(np.arange(n + 1), g)
    ks = [int(k) for k in ks]
    out = np.zeros((len(ks), len(ks)))
    if any(k not in free for k in ks):
        return out                                   # a junction on a grounded node: no flow along the line
    pos = {int(v): j for j, v in enumerate(free)}
    E = np.zeros((len(free), len(ks)))
    for j, k in enumerate(ks):
        E[pos[k], j] = 1.0
    X = np.linalg.solve(Y[np.ix_(free, free)], E)
    return X[[pos[k] for k in ks]]


MOUTH_MUTUAL = _os.environ.get("SOLIDWAVES_T1_MOUTH_MUTUAL", "1") != "0"   # block 4: two or more branches joining one main
#                                      line near one mouth (COMPOUND5's two rear lines) get their static mutual mass from
#                                      the solves with the mouth as a piston, not only the 1D line's (junction_mutuals).
#                                      The piston mouth makes one branch's flow cross the other's side: COMPOUND5 -0.73
#                                      against the 1D line's +0.32 kg/m^4; without it level 2 moved COMPOUND5 away from its FEM


def junction_mutuals(lines: dict, regions: dict, flows: dict, air: Air = AIR) -> list:
    """Block 4: the static mutual masses of branches joining one main line near one mouth. Each branch's solve
    (mouth_flow, rule "piston") gives its self mass M_ii = rho / Q_i with the others closed, and each other cut's mean
    potential phi_j: M_ji = M_ii (1 - phi_j). The mutual of a pair is the mean of its two solves (reciprocity: they
    differ by the cut's condition, a wall in one and an equipotential in the other). junction_corrections puts
    M_ii less the 1D line's own share on each branch's end. The network's mutual is the 1D line's alone
    (line_static_matrix): X = M - M_1D off the diagonal, a mass N-port between the branch ends and their taps
    (junction_couplings). Returns [dict(main, mouth, cuts, ends [(branch, end)], X, M, M_1D)]; each branch's
    info["junction"][cut]["mutual"] holds its row as lengths on the branch's end area {other cut: m}."""
    groups = {}
    for (mn, srf), fl in (flows or {}).items():
        if fl.get("rule") == "piston" and fl.get("sib") is not None and fl.get("Q"):
            groups.setdefault((mn, fl["mouth"]), []).append(srf)
    out = []
    for (mn, mo), cuts in groups.items():
        md = lines.get(mn)
        if md is None:
            continue
        ends = {}
        for ln, d in lines.items():                      # each cut's branch end, where its junction mass was applied
            for c in cuts:
                j = (regions[ln].info.get("junction") or {}).get(c) if ln in regions else None
                if j and j.get("main") == mn and "as a piston" in j.get("rule", ""):
                    ends[c] = (ln, j["end"])
        cuts = sorted(c for c in cuts if c in ends and c in md.get("taps", {}))
        if len(cuts) < 2:
            continue
        n = len(cuts)
        Mii = np.array([air.rho / float(flows[(mn, c)]["Q"]) for c in cuts])
        M = np.diag(Mii)
        for i, ci in enumerate(cuts):
            for j, cj in enumerate(cuts):
                if i < j:
                    vals = [Mii[a] * (1.0 - float(flows[(mn, ca)]["sib"][cb]))
                            for a, ca, cb in ((i, ci, cj), (j, cj, ci)) if cb in flows[(mn, ca)].get("sib", {})]
                    if vals:
                        M[i, j] = M[j, i] = float(np.mean(vals))
        M1 = line_static_matrix(md, [md["taps"][c] for c in cuts], mo)
        X = M - M1
        np.fill_diagonal(X, 0.0)
        if not np.any(X):
            continue
        for i, c in enumerate(cuts):
            ln, end = ends[c]
            S_b = float(lines[ln]["profile"].S[0 if end == "a" else -1])
            regions[ln].info["junction"][c]["mutual"] = {cuts[j]: round(float(X[i, j]) * S_b / air.rho, 5)
                                                         for j in range(n) if j != i}
        out.append(dict(main=mn, mouth=mo, cuts=cuts, ends=[ends[c] for c in cuts], X=X.tolist(), M=M.tolist(),
                        M_1D=M1.tolist()))
    return out


def junction_couplings(model, net, line_tp: dict) -> list[str]:
    """Block 4: the branches' mutual masses at one mouth (junction_mutuals, model.junction_mutuals) in the network.
    Each branch's end moves from its tap node onto a node of its own, joined to the tap by a mass N-port
    (Network.add_mass_coupling) with X off the diagonal: p_i = p_tap + j w sum_(j != i) X_ij U_j. Left out where the
    main line or a branch is Tier 2 or a branch has an end at a Tier 2 space (the FEM holds the 3D flow there,
    tier2._junction_fem, and finds those lines by their nodes). Sets net.line_alias for the moved ends. Returns notes."""
    notes = []
    if not hasattr(net, "line_alias"):
        net.line_alias = {}
    t2_caps = {x for r in model.regions.values() if r.info.get("tier2") or r.kind == "tier2" for x in r.surfaces}
    for rec in getattr(model, "junction_mutuals", None) or []:
        names = [rec["main"]] + [ln for ln, _ in rec["ends"]]
        if any(model.regions.get(x) is None or model.regions[x].info.get("tier2") or model.regions[x].kind == "tier2"
               for x in names) or any(model.lines[ln].get(e) in t2_caps for ln, _ in rec["ends"] for e in ("a", "b")):
            continue                                     # (a line with an end at a Tier 2 space: tier2 finds it by its
            #                                              nodes, as chamber_couplings)
        hooks = []
        for (ln, end), c in zip(rec["ends"], rec["cuts"]):
            tp = line_tp.get(ln)
            if not tp or (ln, end) in net.line_alias:
                break
            k = tp[0] if end == "a" else tp[-1]
            a_, c_, _ = net.twoports[k]
            hooks.append((k, end, ln, c, a_ if end == "a" else c_))
        if len(hooks) != len(rec["cuts"]):
            continue
        new = []
        for k, end, ln, c, ref in hooks:
            nd = net.node(f"{ref}@junction:{c}")
            a_, c_, T_ = net.twoports[k]
            net.twoports[k] = (nd, c_, T_) if end == "a" else (a_, nd, T_)
            net.line_alias[(ln, end)] = nd
            new.append(nd)
        net.add_mass_coupling([h[4] for h in hooks], new, np.asarray(rec["X"], float))
        X = np.asarray(rec["X"], float)
        notes.append(f"{rec['main']}: mutual air masses at {rec['mouth']} " + ", ".join(  # text-rule: not shown
            f"{rec['cuts'][i]} / {rec['cuts'][j]} {X[i, j]:+.3f} kg/m^4" for i in range(len(X)) for j in range(i + 1, len(X))))
    return notes


def run_estimate(build, definition: Definition, settings: Tier1Settings, extruded: bool = False,
                 rates: dict | None = None, axis: int = 2, plan: dict | None = None) -> dict:
    """Size and time of a Tier 1 run before it starts (no meshing): the jobs (line extractions - on a 2D section
    when the model is a 2.5D extrusion, else 3D - and entry corrections), each timed with the rate measured on
    this machine for its kind (`extract_jobs.load_rates`; defaults until a first run), mirror images and parallel
    processes. plan: assemble(plan_only=True) for `settings` (B-042): the jobs it would run, by the planner's own keys
    against the extraction cache (a cached or mirrored job costs nothing); "cached" in the result counts them.
    B-332: the run's job phases one after the other, as assemble runs them: the lines and entries, then the junction
    flows, then the chambers' mass jobs. Each phase on more than one process starts its processes ("start"). A line's
    near-field solves cost their seconds per driver face ("near"). The run besides the jobs: its ratio to the build."""
    from .extract_jobs import BYTES_PER_CELL, DEFAULT_RATES, JOB_OVERHEAD, LATER_RATES, job_cells, lanes, mirror_maps
    from .extract_jobs import FIRST_RATES, PROCESS_MEMORY, START_S, job_seconds, size_factor, worker_count
    from .extract_jobs import DEFAULT_MEMORY, NEAR_FACE_S, OPEN_PER_BUILD, RUN_PER_OPEN, total_memory
    rates = rates or {}
    rate = {k: rates.get(k, {}).get("rate", r0) for k, r0 in {**FIRST_RATES, **LATER_RATES}.items()}
    bpc = {k: rates.get(k, {}).get("memory", m0) for k, m0 in DEFAULT_MEMORY.items()}
    near_s = float(rates.get("near", {}).get("seconds", NEAR_FACE_S)) if NEAR_FIELD else 0.0
    start_s = float(rates.get("start", {}).get("seconds", START_S))
    from .extract_jobs import RUN_OVERHEAD
    run_s = rates.get("run", {}).get("seconds", RUN_OVERHEAD)
    # B-105: a job that meshes in 3D opens the STEP and builds the air again; the build's own time scales it (FINAL
    # on the VM: 9 s per job, counted 1.5 s before). The user 18.11: a job's build is lean (LEAN_SHARE of the run's),
    # a 2.5D section is meshed on the run's own build. Block L: a job reads the run's build back (READ_SHARE).
    # B-332: the run besides the jobs is its recorded ratio to the run's build, times the build (0.8 of it before:
    # Skhorn on the VM 10.1 s against 15.0 s)
    build_s = float(getattr(build, "seconds", 0.0) or 0.0)
    open_s = OPEN_PER_BUILD * build_s
    if build_s > 0:
        run_s = float(rates.get("overhead", {}).get("ratio", RUN_PER_OPEN)) * build_s
    per_job = open_s * job_build_share()
    net = {k: rates.get(k, {}).get("net", True) for k in DEFAULT_RATES}   # older rates hold the opening
    over = {k: JOB_OVERHEAD + (per_job if net[k] and not (k == "section" and KEEP_MODEL) else 0.0)
            for k in DEFAULT_RATES}
    measured = sum(rates.get(k, {}).get("n", 0) for k in (*DEFAULT_RATES, *LATER_RATES))
    kinds = region_kinds(build, definition)
    lines = [r for r in build.regions if kinds.get(r["name"]) == "line"]
    roles = definition.surface_roles()
    drivers = {d.name for d in definition.driver_like()}
    ps = pocket_sides(build, definition)

    def entry_chambers(r):
        """The chambers at the line's two ends that get an entry correction, as assemble plans them: its ends are
        the openings that are no driver, cap or branch joining on the way; a junction (3+) runs between the two
        farthest apart (a driver's space never ends in a pocket), the others are tapped; a closed line has none.
        Before (B-042) every opening into a chamber counted: COMPOUND1's four pocket interfaces and four caps gave 8
        entry jobs that never run (estimate 95 s, run 41 s here; 6 min against 22 s on the VM)."""
        ends = [x for x in r["caps"] if x not in drivers and roles.get(x) != "cap" and ps.get(x, ("", ""))[1] != r["name"]]
        if len(ends) >= 3:
            fed = any(r["name"] in (bd.get("front"), bd.get("rear")) for bd in build.drivers.values())
            live = [x for x in ends if not (fed and _into_pocket(build, r["name"], x))] or ends
            ends = [] if len(live) < 2 else list(_junction_ends(build, live)) if len(live) > 2 else live
        if len(ends) != 2:
            return []
        out = []
        for cp in ends:
            sd = build.surfaces.get(cp, {})
            other = next((x for x in (sd.get("plus"), sd.get("minus")) if x != r["name"]), None)
            if kinds.get(other) == "chamber" and other not in out:
                out.append(other)
        return out
    faced = sorted({bd.get(k) for bd in build.drivers.values() for k in ("front", "rear")
                    if bd.get(k) and kinds.get(bd.get(k)) == "chamber" and bd.get("front") != bd.get("rear")})
    images = set()                                       # B-202: the lines a mirror image saves, with their entry
    if settings.symmetry and len(lines) > 1:             # jobs: one of each mirrored pair, by the best mirror plane
        for M in mirror_maps(build, [r["name"] for r in lines]):
            sk = set()
            for r in lines:
                p_ = M["map"].get(r["name"])
                if p_ not in (None, r["name"]) and r["name"] not in sk and p_ not in sk:
                    sk.add(p_)
            if len(sk) > len(images):
                images = sk
    pairs = len(images)

    def total(s, plan=None):
        phases = dict(lines=[], branch=[], mass=[])      # B-332: run one after the other, as assemble runs them
        n3 = 0

        def job(sec, c, kind, rc, rk="line3d"):          # (seconds, bytes, the run's own sizing: its cells and kind)
            return (sec, c * bpc[kind] + PROCESS_MEMORY, rc, rk)

        def line_job(kind, c, faces=0, rc=None):         # a line's extraction and its driver faces' near-field solves
            return job(over[kind] + c / rate[kind] * size_factor(c) + faces * near_s, c, kind,
                       c if rc is None else rc, "entry" if kind == "entry" else "line3d")

        def mass_job(V, h):                              # a chamber's static mass matrix (B-083), its own rate
            c = job_cells("entry", V, h)
            return job(JOB_OVERHEAD + c / rate["mass"] * size_factor(c), c, "entry", c, "mass")
        if plan is not None:                             # the planner's jobs: only those not cached / mirrored
            run = set(plan["run"])
            for j in plan["jobs"]:
                if j["key"] not in run:
                    continue
                run.discard(j["key"])                    # (an entry shared by two lines runs once)
                if j["kind"] == "mass":
                    phases["mass"].append(mass_job(j["volume"], j["h"]))
                    continue
                r = build.region(j["line"])
                if j["kind"] in ("line", "branch"):      # a junction's flow (B-088): a line extraction's size
                    kind = "section" if j.get("section", extruded) else "line3d"   # B-206: the line's own 2.5D test
                    n3 += kind == "line3d"
                    bb = np.asarray(r.get("bbox", (0, 0, 0, 0, 0, 0.1)), float)
                    faces = int(j.get("near", 0)) if j["kind"] == "line" else 0
                    run_nc = BRANCH_COST if j["kind"] == "branch" else near_cost(faces)   # B-177: the mesh is
                    nc = 1.0 if kind != "line3d" else run_nc     # coarser with each driver face's solve, a
                    c = job_size(kind, s, r["volume"], float(bb[axis + 3] - bb[axis]), cost=nc)   # junction's solves
                    rc = job_size("line3d", s, r["volume"], cost=run_nc)
                    if j["kind"] == "branch":
                        k_ = "branch" if kind == "line3d" else kind
                        phases["branch"].append(job(over[kind] + c / rate[k_] * size_factor(c), c, kind, rc))
                    else:
                        phases["lines"].append(line_job(kind, c, faces, rc))
                else:                                    # static solve, same mesh
                    c = job_size("entry", s, build.region(j["chamber"])["volume"] + r["volume"])
                    phases["lines"].append(line_job("entry", c))
        for r in (lines if plan is None else []):
            if r["name"] in images:                      # a mirror image: its line's extraction serves it
                continue
            kind = "section" if extruded else "line3d"
            n3 += kind == "line3d"
            bb = np.asarray(r.get("bbox", (0, 0, 0, 0, 0, 0.1)), float)
            faces = sum(1 for bd in build.drivers.values() for k in ("front", "rear") if bd.get(k) == r["name"])
            nc = near_cost(faces) if kind == "line3d" else 1.0   # B-177: the driver faces into it
            c = job_size(kind, s, r["volume"], float(bb[axis + 3] - bb[axis]), cost=nc)
            phases["lines"].append(line_job(kind, c, faces, job_size("line3d", s, r["volume"], cost=near_cost(faces))))
            for ch in entry_chambers(r):
                phases["lines"].append(line_job("entry", job_size("entry", s, build.region(ch)["volume"] + r["volume"])))
        for ch in (faced if plan is None and CHAMBER_MATRIX and s.inside_air_mass == "box" else []):
            V = float(build.region(ch)["volume"])        # B-083: a chamber's static mass matrix
            phases["mass"].append(mass_job(V, float(np.clip(V ** (1 / 3) / MATRIX_H[0], *MATRIX_H[1:]))))
        seconds, workers, memory, jobs = 0.0, 1, 0.0, []
        for ph in phases.values():                       # (B-202: the mirror images left out above; before, the
            if not ph:                                   # largest jobs were dropped instead: PORTED4's four vents
                continue                                 # dropped the 221.5 L box and the front chamber)
            ph.sort(key=lambda x: -x[0])
            # the processes as the run decides them: its own job times, by the default rates (assemble). B-355: a
            # mass job by its own rate. Before, the entry rate gave Skhorn's two 2 s each, and they ran one after the
            # other (VM 5.12: 14.4 and 15.9 s, 8.12: 8.6 and 10.4 s)
            w = worker_count([x[2] for x in ph], s.workers, overhead=JOB_OVERHEAD + per_job,
                             seconds=[job_seconds(x[3], x[2]) + per_job for x in ph])
            seconds += (start_s if w > 1 else 0.0) + lanes([x[0] for x in ph], w)   # greedy, the longest first
            workers = max(workers, w)
            memory = max(memory, float(sum(sorted((x[1] for x in ph), reverse=True)[:w])))
            jobs += ph
        return dict(cells=float(sum(x[1] for x in jobs) / BYTES_PER_CELL), seconds=float(seconds) + run_s,
                    workers=workers, n_3d=n3, memory=memory, jobs=len(jobs),
                    phases={k: len(v) for k, v in phases.items() if v})
    out = total(settings.resolved(), plan)
    cached = sum(1 for j in (plan or {}).get("jobs", []) if j["cached"])
    return dict(out, ram=total_memory(), cached=cached,
                planned=plan is not None,
                memory_measured=sum(rates.get(k, {}).get("n_memory", 0) for k in DEFAULT_RATES), lines=len(lines), mirror_pairs=pairs, measured_runs=measured,
                braces_detected=len((build.check or {}).get("braces", [])), braces_defined=len(definition.of_kind("brace")))
