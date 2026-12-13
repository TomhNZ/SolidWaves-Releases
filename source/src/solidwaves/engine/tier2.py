"""Tier 2 in the Tier 1 network (Phase 4 groundwork): an air space set to "Tier 2 (FEM)" is solved as a 3D FEM
(Helmholtz, P2 by default; with losses by default since step 3: wall boundary layer, stuffing per space as an
equivalent fluid, box loss QB, the port loss QP at the port's outer terminal; Tier2Settings.losses off: lossless air
as in step 2) and reduced to an N-port at its Tier 1 terminals (driver sides, port ends,
interfaces, mouths: every surface Tier 1 connects it by). The N-port replaces that space's chamber / line model; the
rest of the network stays Tier 1. Adjacent spaces set to Tier 2 are one FEM domain (the interface between them is
inside the mesh).

    Z_ij(f)  pressure averaged over terminal i per unit volume velocity out of the air through terminal j
             (engine.fem.Interior.solve)
    Y = -Z^-1  the N-port's nodal admittance (volume velocity leaving each node into the air per node pressure)

In the network the N-port is a shunt per terminal (row sums of Y) plus a series element per pair (-Y_ij), so
network.py needs no new element. Outside the Tier 2 frequency range (and when the FEM failed or was stopped) each
space is its own Tier 1 model: its line (assembled as Tier 1 would, opened at the FEM frequencies) or its lumped
chamber (with its stuffing; its surfaces joined by a negligible link mass).

Results grid: the Tier 1 frequencies outside the Tier 2 range plus the Tier 2 frequencies (`regrid`), so every
plotted point inside the range is an FEM point (no interpolation of lossless resonances).

The top edge (B-066): where Tier 1 runs above the Tier 2 range, the FEM is solved EDGE_OCT further on the same mesh
(Tier2Settings.freqs, the record's "top" the range set) and the result moves from the FEM to Tier 1 over that band
(edge_weights, blend_arrays): the range set stays the FEM's own, and no step is left where Tier 1 takes over.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import time
from dataclasses import dataclass, field

import numpy as np

from .medium import AIR, Air

THIN_PASSES = 2                       # the whole rule's sets of thin-gap spots at most (B-185), found on meshes at the
THIN_REF_SHARE = 0.2                  # reference size: this share of the group's cube root of volume (B-282, the auto
#                                       size's cap of mesh rule 1), the same for every mesh size
THIN_OWN = "own"                      # _mesh_group's thin for a mesh of one fixed size: its spots found on itself
# B-315: a group whose reference mesh, before its last thin-gap pass, already holds more than THIN_HEAVY mesh points is
# mostly thin-gap cells. Below the reference size its spots keep the reference size's cells. Skhorn's Air 3: 139,249
# points on that mesh, 292,131 at 106 mm, 1,151,069 at rule 2's 36 mm with the spots sized for 36 mm (the estimate
# counts no thin-gap cells: 29,694). Skhorn's other groups and TH18: under 63,000 at rule 1
THIN_HEAVY = 75_000
TIER2 = "tier2"                       # the region model value (definition.set_region_model) and the region kind
NO_OPENING = "no driver or opening"   # a Tier 2 group without terminals: nothing couples it to the network
# The auto mesh size (auto_h): per rule, (elements per wavelength at the Tier 2 fmax, at most this share of the space's
# cube root of volume). Rule 2, B-315 (the user, 3.12): a third of rule 1's size. VM uplink 9: every feature within
# about 0.35 % of the converged value on TH18, Othorn and MLTL, against 0.5-0.85 % with rule 1. Rule 1 is kept for the
# keys of results stored with it (Tier2Settings.mesh_rule).
AUTO_RULES = {1: (6.0, 0.2), 2: (18.0, 0.067)}
MESH_RULE = 2
ELEMENTS_PER_WAVELENGTH, GEOMETRY_SHARE = AUTO_RULES[MESH_RULE]
POINTS_CAP = 150_000                  # B-315: mesh points of one FEM group at most with the auto size (capped_h)
CAP_MARGIN = 1.1                      # B-315: a group meshed over the cap is meshed again at h (n / cap)^(1/3) times
CAP_TRIES = 2                         # this, at most this many times, never coarser than rule 1 (_cap_size)
CAP_Q = 0.4                           # B-334, cap_points: the cells the estimate does not count grow as (href / h)^this
CAP_PENDING = 0.25                    # ... and by (1 + spots of the last thin-gap set / spots meshed)^this
CAP_GUESS = 1                         # B-334: the cap's first guess from the reference mesh, in the cache key
H_MIN, H_MAX = 0.004, 0.15            # m: limits of the auto mesh size
FMAX_AUTO = 500.0                     # Hz: default upper end of the Tier 2 range (the Tier 1 range capped)
LINK_MASS = 0.05                      # m^-1: L/S of the link joining the terminals of a lumped (fallback) space
OPEN = 1e30                           # series impedance of an element that is switched off at a frequency
# calibration of the estimate (container, one BLAS thread; FINAL mid chamber 32 / 20 mm, woofer chamber 76 mm, P2)
TETS_PER_H3 = 20.0                    # tetrahedra per (volume / h^3): FINAL mid 20, mid at 20 mm 10, woofer 42
DOFS_PER_TET = {1: 0.2, 2: 1.87}
SECONDS_AT_10K = 0.4                  # seconds per frequency at 10 000 DOFs (one BLAS thread); grows with DOFs^1.5
MESH_SECONDS = 8.0                    # build + mesh (FINAL: 5 s)


POINTS_PER_OCTAVE = 36                 # auto frequencies: 1/36 octave (10-500 Hz: 203; at 40 points two FLH peaks
N_MIN = 20                             # were missed and others moved up to 19 Hz, VM 10.11)
# B-066: the band above the Tier 2 range set where the result moves from the FEM to Tier 1 (only where Tier 1 runs
# above it). Inside the range a blend gave up the FEM's own detail: Sealed_box's box mode at 462 Hz, 11.8 dB under
# Tier 1, came out 2.9 dB off over the top 1/6 octave and 8.8 dB over 1/3 octave; TL_box 5.3 dB. So the FEM is solved
# this much further on the range's own mesh (5.3 elements per wavelength at the band's top, P2) and the blend runs
# there; the step it replaces was +0.79 (Sealed), +0.47 (Ported), -4.28 dB (TL) at 500 Hz (E/b066_measure.py, 21.11)
EDGE_OCT = 1.0 / 6.0
EDGE_POINTS = 3                        # at least this many FEM frequencies in that band


@dataclass
class Tier2Settings:
    fmin: float = 0.0                 # Hz; 0: the Tier 1 fmin
    fmax: float = 0.0                 # Hz; 0: the Tier 1 fmax, at most FMAX_AUTO
    n: int = 0                        # frequencies in the Tier 2 range; 0: auto, POINTS_PER_OCTAVE (10-500 Hz: 203)
    h: float = 0.0                    # m; 0: auto (from fmax and the space's size)
    order: int = 2
    solver: str = "reduced"           # "reduced": the reduced model (tier2_rom, a few factorisations for the band);
    #                                   "direct": one factorisation per frequency. Not in the cache key: both give Z
    #                                   equal to the residual tolerance (test_v92)
    losses: bool = True               # step 3: the FEM with losses (wall boundary layer, stuffing, QB; fem.Interior,
    #                                   loss_spec) and QP at the port's outer terminal (add_to_network); off: lossless
    #                                   air, the step 2 result. In the cache key (cache_key(losses=)) with the spaces'
    #                                   stuffing / QB and the air's viscosity
    mesh_rule: int = MESH_RULE        # B-315: the auto size's rule (AUTO_RULES). Settings stored before it with the
    #                                   auto size read 1 (from_dict): their results keep their keys

    def range(self, t1) -> tuple[float, float]:
        """The Tier 2 range (lo, hi): the f min and f max set, else the Tier 1 f min and the Tier 1 f max at most
        FMAX_AUTO; hi <= lo: empty (no FEM). Not clipped to the Tier 1 range (B-115: 1000 Hz set with Tier 1 at
        10-500 Hz stayed 10-500 Hz without a word): a run with Tier 2 extends its Tier 1 range to cover it (cover)."""
        lo = float(self.fmin) if self.fmin else float(t1.fmin)
        hi = float(self.fmax) if self.fmax else min(float(t1.fmax), FMAX_AUTO)
        return lo, hi

    def empty(self, t1) -> bool:
        lo, hi = self.range(t1)
        return hi <= lo

    def count(self, t1) -> int:
        """FEM frequencies: the set number, or auto, log-spaced at POINTS_PER_OCTAVE (at least N_MIN), so the step
        stays a fixed fraction of the frequency and a resonance is resolved alike at 50 and at 500 Hz."""
        if int(self.n) > 0:
            return max(int(self.n), 2)
        lo, hi = self.range(t1)
        return max(N_MIN, int(round(POINTS_PER_OCTAVE * np.log2(hi / lo)))) if hi > lo else 0

    def freqs(self, t1) -> np.ndarray:
        """The FEM frequencies: the range set at count(t1), and above it, where Tier 1 runs higher (t1.fmax), the
        edge band (B-066) at the same spacing, at least EDGE_POINTS: EDGE_OCT, or to Tier 1's top where that is
        nearer."""
        lo, hi = self.range(t1)
        if hi <= lo:
            return np.array([])
        f = np.geomspace(lo, hi, self.count(t1))
        end = min(hi * 2 ** EDGE_OCT, float(getattr(t1, "fmax", hi)))
        if end <= hi * (1 + 1e-9) or len(f) < 2:
            return f
        k = max(int(np.ceil(np.log(end / hi) / np.log(f[-1] / f[-2]) - 1e-9)), EDGE_POINTS)
        return np.concatenate([f, hi * (end / hi) ** (np.arange(1, k + 1) / k)])

    def top(self, t1) -> float:
        """The top of the FEM range as set (the record's "top" when freqs runs on above it): the result is the FEM's
        up to it and moves to Tier 1 over the band above (edge_weights)."""
        return self.range(t1)[1]

    def mesh_cap(self, volume: float, t1, air: Air = AIR):
        """B-315: (POINTS_CAP, rule 1's size) for the auto size of rule 2, the measured mesh's cap (_cap_size); None
        for a size typed or rule 1."""
        if self.h or self.mesh_rule < 2:
            return None
        return (POINTS_CAP, auto_h(volume, self.range(t1)[1], air.c, 1))

    def mesh_size(self, volume: float, t1, air: Air = AIR, points=None) -> float:
        """The mesh size set, else the auto size of the space (auto_h); points(h), the group's estimated mesh points:
        the auto size coarsened to POINTS_CAP (capped_h, rule 2), never coarser than rule 1's size. A group above the
        cap at rule 1 keeps rule 1's size (VM uplink 9: Skhorn's Air 3, 303,182 mesh points)."""
        if self.h:
            return float(self.h)
        fmax = self.range(t1)[1]
        h = auto_h(volume, fmax, air.c, self.mesh_rule)
        if points is None or self.mesh_rule < 2:
            return h
        return min(capped_h(h, points), max(h, auto_h(volume, fmax, air.c, 1)))

    def to_dict(self) -> dict:
        return dict(self.__dict__)

    @classmethod
    def from_dict(cls, d: dict | None) -> "Tier2Settings":
        """Settings stored before B-315 with the auto size read mesh rule 1: their keys, so their results stay theirs.
        A mesh size set does not depend on the rule: the current one."""
        known = cls().__dict__
        v = {k: x for k, x in (d or {}).items() if k in known}
        if d is not None and "mesh_rule" not in d:
            v["mesh_rule"] = 1 if not v.get("h") else MESH_RULE
        return cls(**v)


def cover(t1, s2: Tier2Settings):
    """B-115: the Tier 1 settings of a run with Tier 2, their range extended to cover the Tier 2 range (s2.range) and
    the frequency count kept per octave; t1 unchanged when it covers it already or the Tier 2 range is empty. The
    project's Tier 1 settings are not changed: this is the run's copy (dataclasses.replace)."""
    from dataclasses import replace
    lo, hi = s2.range(t1)
    a, b = float(t1.fmin), float(t1.fmax)
    if hi <= lo or (lo >= a and hi <= b):
        return t1
    a2, b2 = min(a, lo), max(b, hi)
    n = int(t1.n)
    if b > a and n > 1:
        n = max(n, int(round(n * np.log(b2 / a2) / np.log(b / a))))
    return replace(t1, fmin=a2, fmax=b2, n=n)


def cover_whole(t1, s2: Tier2Settings):
    """B-189: the Tier 1 settings of a whole-interior run (Analysis > Tier 2): its range is the Tier 2 range, so the FEM
    covers every frequency of the result and Tier 1 builds only the network, the drivers and the radiation outside
    (tier1.fem_covered). The frequency count kept per octave. t1 unchanged when the Tier 2 range is empty."""
    from dataclasses import replace
    lo, hi = s2.range(t1)
    a, b = float(t1.fmin), float(t1.fmax)
    if hi <= lo or (lo == a and hi == b):
        return t1
    n = int(t1.n)
    if b > a and n > 1:
        n = max(N_MIN, int(round(n * np.log(hi / lo) / np.log(b / a))))
    return replace(t1, fmin=lo, fmax=hi, n=n)


def auto_h(volume: float, fmax: float, c: float = 343.0, rule: int = MESH_RULE) -> float:
    """Mesh size of a rule (AUTO_RULES): its elements per wavelength at fmax, at most its share of the space's size;
    whole mm (the same size from builds whose volumes differ in the last digits)."""
    epw, share = AUTO_RULES.get(int(rule), AUTO_RULES[MESH_RULE])
    h = min(c / (epw * max(fmax, 1.0)), share * max(volume, 1e-9) ** (1 / 3))
    return float(np.round(np.clip(h, H_MIN, H_MAX), 3))


def capped_h(h: float, points, cap: float = POINTS_CAP) -> float:
    """B-315: the auto size h coarsened just enough that points(h), the FEM group's estimated mesh points (estimate,
    estimate_whole: the popup's), stays within cap. Whole mm, the smallest that fits. h itself when it fits."""
    if points(h) <= cap:
        return h
    lo, hi = int(round(h * 1e3)), int(round(h * 1e3)) + 1
    while points(hi * 1e-3) > cap and hi < 2000:
        lo, hi = hi, hi * 2
    while hi - lo > 1:                                   # points fall as h grows: the first whole mm within cap
        mid = (lo + hi) // 2
        if points(mid * 1e-3) <= cap:
            hi = mid
        else:
            lo = mid
    return round(hi * 1e-3, 3)


def estimate(volume: float, h: float, order: int, n: int) -> dict:
    """DOFs and run time of one Tier 2 space before meshing (calibrated formula, see the constants)."""
    tets = TETS_PER_H3 * volume / h ** 3
    dofs = max(DOFS_PER_TET.get(order, 1.8) * tets, 50.0)
    per_f = SECONDS_AT_10K * (dofs / 1e4) ** 1.5
    return dict(tets=float(tets), dofs=float(dofs), per_f=float(per_f), seconds=float(MESH_SECONDS + n * per_f),
                memory=float(dofs * 6e3))       # bytes, LU of a P2 Helmholtz matrix (rough)


# ---- the spaces and their terminals ------------------------------------------------------------------------
SIDES = ("front", "rear")                 # the two faces of a split diaphragm (terminal ids "Driver 1:front")


def terminal_id(surface: str, side: str | None = None) -> str:
    """The FEM terminal of a surface: "Driver 1:front" / "Driver 1:rear" for one face of a driver or passive radiator
    with both sides in the group (split there); the plain surface name otherwise (stored records and keys stay
    valid)."""
    return f"{surface}:{side}" if side else surface


def terminal_cap(term: str) -> tuple[str, str | None]:
    """(surface, side or None) of a terminal id: the inverse of terminal_id."""
    s, sep, side = term.rpartition(":")
    return (s, side) if sep and side in SIDES else (term, None)


def groups(regions: dict, kinds: dict, drivers=(), walls=()) -> list[tuple[str, ...]]:
    """Connected sets of Tier 2 spaces: {name: caps}, {name: kind}; two spaces join when they share a surface that is
    neither a driver / passive radiator (`drivers`) nor a cap (`walls`: role "cap", the air on its two sides is not
    joined). Sorted names per group, groups in the order of their first space. A sub-surface of a cap cut into pieces
    (B-119, "Cap 1b") is a wall as its cap is; one of an interface joins its two spaces as the interface does."""
    from .geometry import sub_surface_parent
    t2 = [n for n in regions if kinds.get(n) == TIER2]
    parent = {n: n for n in t2}
    skip = set(drivers) | set(walls)
    skip |= {s for n in t2 for s in regions[n] if sub_surface_parent(s, set(walls)) is not None}

    def find(x):
        while parent[x] != x:
            x = parent[x]
        return x
    for i, a in enumerate(t2):
        for b in t2[i + 1:]:
            if set(regions[a]) & set(regions[b]) - skip:
                parent[find(a)] = find(b)
    out = {}
    for n in t2:
        out.setdefault(find(n), []).append(n)
    return [tuple(sorted(v)) for v in out.values()]


def cap_walls(roles: dict) -> set:
    """The surfaces with role "cap" (walls between spaces) of definition.surface_roles()."""
    return {s for s, r in roles.items() if r == "cap"}


def group_name(group) -> str:
    return " + ".join(group)


def is_tier2(region) -> bool:
    """A Tier1Model region set to Tier 2: kind "tier2" (its Tier 1 kind a chamber) or a line flagged "tier2"."""
    return region.kind == TIER2 or bool(region.info.get(TIER2))


def model_kinds(model) -> dict:
    return {n: TIER2 if is_tier2(r) else r.kind for n, r in model.regions.items()}


def tier1_choices(definition):
    """A copy of the definition with each Tier 2 space set back to its Tier 1 choice: the hand choice before Tier 2
    ("prev": chamber / line; a whole-interior run keeps the user's Model > Chamber there, B-081), else Automatic.
    What the Tier 1 fallback (outside the FEM range, Stop, a failed FEM) and Check paths' reason use."""
    d0 = definition.copy()
    d0.region_models = [dict(r, model=r.get("prev") if r.get("prev") in ("chamber", "line") else None)
                        if r.get("model") == TIER2 else r for r in d0.region_models]
    return d0


def tier1_kinds(kinds: dict, kinds_of, definition) -> tuple[dict, dict]:
    """assemble: the kinds a Tier 1 model is built with, and {space: its Tier 1 kind} of the spaces set to Tier 2 (the
    user's earlier Chamber / 1D line choice, else the automatic kind: tier1_choices). A space whose Tier 1 kind is a line is assembled as that line (used outside the Tier 2 range and when the
    FEM fails); one whose kind is a chamber keeps kind "tier2" (a node per surface, the lumped chamber added here).
    kinds_of(definition) -> kinds (tier1.kinds_on on the same builds)."""
    auto = kinds_of(tier1_choices(definition))
    out, t1 = dict(kinds), {}
    for n, k in kinds.items():
        if k == TIER2:
            t1[n] = auto.get(n, "chamber")
            out[n] = "line" if t1[n] == "line" else TIER2
    return out, t1


def fallback_text(model, group) -> str:
    """What a Tier 2 group runs as outside the FEM: "Tier 1 line", "Tier 1 chamber" or "Tier 1 line + chamber"."""
    ks = sorted({"line" if model.regions[n].kind == "line" else "chamber" for n in group})
    return "Tier 1 " + " + ".join(ks)


def with_inner_drivers(surfaces, drivers: dict, name: str) -> list:
    """A space's surfaces plus the drivers / passive radiators with both sides in it: such a diaphragm does not
    separate the air, so the build does not list it among the space's caps (a tapped horn's cut-out in a divider)."""
    out = list(surfaces)
    out += [dn for dn, dd in drivers.items() if dn not in out and dd.get("front") == dd.get("rear") == name]
    return out


def group_terminals(model, group, roles: dict) -> list[dict]:
    """[{surface, node}] of a Tier 2 group in an assembled Tier1Model: each surface of its spaces that couples it
    (a driver side, port end, interface or mouth); caps, sealed driver rears and surfaces between two of its spaces
    are walls / inside the mesh. A driver or passive radiator with both sides in the group gives two terminals,
    terminal_id(s, "front") and terminal_id(s, "rear") (the diaphragm is split in the mesh), each on its side's node.
    "surface" holds the terminal id."""
    out, seen = [], set()
    caps = {n: with_inner_drivers(model.regions[n].surfaces, model.drivers, n) for n in group}
    count = {}
    for n in group:
        for s in caps[n]:
            count[s] = count.get(s, 0) + 1
    for n in group:
        nodes = model.regions[n].info.get("nodes", {})
        for s in caps[n]:
            if s in seen or roles.get(s) == "cap":
                continue
            dd = model.drivers.get(s)
            if dd is not None:
                sides = [k for k in SIDES if dd.get(k) in group and dd.get(f"{k}_node") is not None]
                seen.add(s)
                if len(sides) == 2:
                    out += [dict(surface=terminal_id(s, k), node=dd[f"{k}_node"]) for k in sides]
                elif sides:
                    out.append(dict(surface=s, node=dd[f"{sides[0]}_node"]))
                continue                                  # no side: a sealed rear, a wall of the space
            if count[s] > 1:                              # between two of the group's spaces: inside the mesh
                continue
            if s in nodes:
                out.append(dict(surface=s, node=nodes[s]))
                seen.add(s)
    return sorted(out, key=lambda t: t["surface"])


def build_terminals(build, definition, group) -> list[str]:
    """The terminal ids of a Tier 2 group from a build (before Tier 1 assembles): the rule of group_terminals (a driver
    or passive radiator with both sides in the group gives "<name>:front" and "<name>:rear")."""
    roles = definition.surface_roles()
    caps = {r["name"]: with_inner_drivers(r["caps"], build.drivers, r["name"]) for r in build.regions
            if r["name"] in group}
    count = {}
    for n in group:
        for s in caps.get(n, []):
            count[s] = count.get(s, 0) + 1
    out = set()
    for n in group:
        for s in caps.get(n, []):
            if roles.get(s) == "cap" or s in out:
                continue
            dd = build.drivers.get(s)
            if dd is not None:
                sides = [k for k in SIDES if dd.get(k) in group]
                if len(sides) == 2:
                    out |= {terminal_id(s, k) for k in sides}
                elif sides:
                    out.add(s)
                continue
            if count[s] == 1:
                out.add(s)
    return sorted(out)


def _stored_tier2(build, definition) -> dict:
    """{space: TIER2} of the build's inside spaces stored as Tier 2 (by their surfaces)."""
    return {r["name"]: TIER2 for r in build.regions if not r["exterior"] and definition.model_of(r) == TIER2}


def refused_groups(build, definition, extra=()) -> dict:
    """{group: reason} of the stored Tier 2 groups the FEM cannot take, known from the build before a run: a group
    with no terminal (not coupled to the network). A driver with both sides in a group is split, not refused. Such a
    group runs as plain Tier 1 (without_refused). extra: spaces counted as Tier 2 besides the stored ones."""
    regs = {r["name"]: r["caps"] for r in build.regions if not r["exterior"]}
    kinds = dict(_stored_tier2(build, definition), **{n: TIER2 for n in extra if n in regs})
    out = {}
    for g in groups(regs, kinds, set(build.drivers), cap_walls(definition.surface_roles())):
        if not build_terminals(build, definition, g):
            out[g] = f"{group_name(g)} has {NO_OPENING}"
    return out


def refusal_if_set(build, definition, name: str) -> str:
    """Why the space `name` cannot be set to Tier 2 (with the Tier 2 spaces it would join), or ""."""
    return next((why for g, why in refused_groups(build, definition, extra=(name,)).items() if name in g), "")


def without_refused(build, definition):
    """(definition, {space: reason}): the spaces of refused Tier 2 groups set back to the user's previous choice (the
    entry's "prev": chamber / line) or Automatic, so Tier 1 assembles them exactly as without Tier 2 (no lumped
    centre, the entry corrections of a chamber). The definition is a copy when something changed."""
    rg = refused_groups(build, definition)
    if not rg:
        return definition, {}
    d = definition.copy()
    from .definition import region_key, same_key
    caps = {r["name"]: region_key(r) for r in build.regions}   # B-121: a sealed space by its own key
    out = {}
    for g, why in rg.items():
        for n in g:
            out[n] = why
            if not caps.get(n):
                continue
            prev = next((e.get("prev") for e in d.region_models if same_key(e["caps"], caps[n])), None)
            d.set_region_model(caps[n], prev if prev in ("chamber", "line") else None)
    return d, out


def geometry_signature(path) -> str:
    h = hashlib.sha1()
    try:
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
    except OSError:
        h.update(str(path).encode())
    return h.hexdigest()[:16]


LOSS_VERSION = 2                          # hashed with losses on (cache_key): the step 3 loss formulation. 2: the
#                                           viscous layer on the walls' tangential gradient (fem.Interior)
SPACE_PISTON_VERSION = 1                  # hashed with Sd pistons in the "space" rule (B-057, 21.11: every driver
#                                           terminal in a larger cut-out, its edge refined; a split driver's record of
#                                           the uniform mesh before is not reused)


def cache_key(geometry_sig: str, definition, group_caps, terminals, h: float, order: int, f, air: Air,
              rule: str = "space", cuts=None, pistons=None, losses: bool = False, solver: str | None = None,
              faces=None, mesh_cap=None) -> str:
    """What one group's N-port depends on: the geometry file, the definition's geometric part, the spaces (by their
    surfaces), terminal ids (a split diaphragm, "Driver 1:front", is another key than a one-sided "Driver 1"), mesh
    size, element order, frequencies, the air, the mesh / terminal rule (RULES), the group's cuts (diaphragm_cuts:
    a cap embedded and split as a wall changes the mesh) and the piston areas {terminal: Sd} (rule_pistons, both rules;
    T/S values are otherwise not in the key). The defaults (rule "space", no cuts, no pistons) are not hashed: the key
    of a per-space record without cuts and pistons is the key it had before step 2, and its mesh and N-port are the
    same; a per-space group with a driver in a cut-out larger than Sd has pistons since B-057 (21.11), so its key is new
    and a record of the cut-out rule is not reused. losses (Tier2Settings.losses): LOSS_VERSION, the group's
    spaces' losses (stuffing, fill, stretch, QB) and the air's viscosity are hashed; off, the key is step 2's (QP is
    not in it: the network applies it, add_to_network). solver (Tier2Settings.solver, B-142, the user 20.11: a direct
    run to compare): "direct" is hashed, so a switch from the reduced model solves again and a switch back reuses the
    reduced record; "reduced" (the default) and None are not, the reduced records keep the key they had before.
    faces {terminal: Sd} (faces_scaled_terms, B-155): a "faces" cone larger than Sd has weights scaled to Sd, so Sd
    and FACES_SCALE are hashed; a cone within Sd has none and keeps its key."""
    from .tier1 import Tier1Settings, geometry_key
    d = json.loads(geometry_key(definition, Tier1Settings()))["d"]   # surfaces, motors, braces: not T/S, not models
    d.pop("region_models", None)
    d.pop("band", None)                                  # the kind rule's band (B-013): not the FEM's
    extra = {}
    if rule != "space":
        extra["rule"] = rule if rule != "whole" else [rule, WHOLE_VERSION]
    if cuts:
        extra["cuts"] = sorted([n, c.kind, list(c.front_regions)] for n, c in cuts.items())
    if pistons:
        extra["pistons"] = {t: round(float(x), 9) for t, x in sorted(pistons.items())}
        if rule == "space":                               # B-057: refined at the piston's edge (space_refine)
            extra["space_pistons"] = SPACE_PISTON_VERSION
    if solver and solver != "reduced":
        extra["solver"] = str(solver)
    if faces:
        extra["faces_sd"] = [FACES_SCALE, {t: round(float(x), 9) for t, x in sorted(faces.items())}]
    if mesh_cap is not None:                             # B-315: the auto size meshed coarser over the cap
        extra["mesh_cap"] = [int(mesh_cap[0]), round(float(mesh_cap[1]), 6), CAP_MARGIN, CAP_TRIES, CAP_GUESS]
    if losses:
        from .fem import VISCOUS_TANGENTIAL
        extra["losses"] = [LOSS_VERSION if VISCOUS_TANGENTIAL else 1, [definition.region_losses(list(c)) if c else definition.sealed_losses()
                                          for c in group_caps],
                           [round(air.nu, 12), round(air.gamma, 6), round(air.Pr, 6)]]
    blob = json.dumps(dict(g=geometry_sig, d=d, caps=[sorted(c) for c in group_caps], t=list(terminals),
                           h=round(float(h), 6), o=int(order), f=[round(float(x), 6) for x in f],
                           air=[round(air.rho, 6), round(air.c, 4)], **extra),
                      sort_keys=True, default=float)
    return hashlib.sha1(blob.encode()).hexdigest()


def key_parts(build, definition, group, terminals, rule: str = "space") -> dict:
    """The rule-dependent arguments of cache_key for a group of a build: {rule, cuts, pistons, faces} (pistons:
    rule_pistons, faces: faces_scaled_terms, the terminals whose weights depend on Sd)."""
    return dict(rule=rule, cuts=diaphragm_cuts(build, definition, group),
                pistons=rule_pistons(build, terminals, rule) or None,
                faces=faces_scaled_terms(build, terminals) or None)


# ---- the FEM ----------------------------------------------------------------------------------------------
def lossless(air: Air = AIR) -> Air:
    return Air(rho=air.rho, c=air.c, nu=1e-30, gamma=air.gamma, Pr=air.Pr)


# ---- step 3: the losses of a group (docs/engine/tier2_step3.md) ----------------------------------------------------------
def loss_spec(definition, group_caps, model=None, names=None) -> list[dict]:
    """The losses of a group's spaces as the FEM takes them: [{caps, stuffing (dict), fill, QB, stretch, centre}], one
    entry per space with stuffing or QB (definition.region_losses). With the assembled Tier 1 model and the spaces'
    names (in group_caps' order): QB only where Tier 1 applies it (a chamber; Tier 1 ignores a QB on a line), a line's
    stuffed stretch (start, end as shares of its length from the end "from") with its centreline (the extraction's
    centre of volume per slab, a -> b; reversed when measured from b) so the FEM stuffs the elements whose nearest
    centreline point lies in the stretch (resolve_losses). A Tier 1 line without a stored stretch is stuffed over its
    whole length and a stored fill is left out, as Tier 1 does (B-297). Without them a stretch is homogenised over
    the space."""
    out = []
    for i, caps in enumerate(group_caps):
        key = list(caps)                                 # B-121: a sealed space (no caps) by its own key
        if not key and model is not None and names is not None and names[i] in model.regions:
            key = model.regions[names[i]].info.get("key") or key
        lo = definition.region_losses(key)
        st, qb = (lo.get("stuffing") or None), lo.get("QB")
        if not (st and st.get("density")) and not qb:
            continue
        e = dict(caps=sorted(caps), stuffing=st if st and st.get("density") else None, fill=float(lo.get("fill", 1.0)),
                 QB=float(qb) if qb else None, stretch=None, centre=None)
        r = model.regions.get(names[i]) if model is not None and names is not None else None
        kind = r.info.get("tier1_kind", r.kind) if r is not None else None
        # B-297: a space Tier 1 runs as a line is stuffed by its stretch, the whole length by default, as Tier 1 does.
        # A chamber's fill stored on it (the dialog opened as a chamber) is left out in both tiers.
        line = "start" in lo or "end" in lo or "from" in lo or kind == "line"
        if line:
            e["fill"] = 1.0
            e["stretch"] = [float(lo.get("start", 0.0)), float(lo.get("end", 1.0))]
        if r is not None:
            if kind != "chamber":
                e["QB"] = None
            d = model.lines.get(r.name)
            cen = r.info.get("centre")
            if line and d is not None and cen is not None and len(cen) >= 2:
                cen = np.asarray(cen, float)
                e["centre"] = (cen[::-1] if lo.get("from") == d.get("b") else cen).tolist()
        if e["stuffing"] is None and not e["QB"]:
            continue
        out.append(e)
    return out


def _element_share(md, el, centre) -> np.ndarray:
    """Per element of `el`: its position along the centreline (0 at the first point, 1 at the last): the arc length of
    its centroid's projection onto the nearer of the two centreline segments at the nearest centreline point."""
    from scipy.spatial import cKDTree
    m = md.mesh
    nv = m.dim() + 1
    xc = m.p[:, m.t[:nv, el]].mean(axis=1).T
    c = np.asarray(centre, float)[:, :xc.shape[1]]
    seg = np.diff(c, axis=0)
    ln = np.linalg.norm(seg, axis=1)
    arc = np.concatenate([[0.0], np.cumsum(ln)])
    _, k = cKDTree(c).query(xc)
    best_d, best_s = np.full(len(xc), np.inf), arc[k].astype(float)
    for j in (k - 1, k):                                  # the segments j -> j + 1 on both sides of the nearest point
        ok = (j >= 0) & (j < len(seg))
        jj = np.clip(j, 0, len(seg) - 1)
        t = np.clip(np.einsum("ij,ij->i", xc - c[jj], seg[jj]) / np.maximum(ln[jj] ** 2, 1e-30), 0.0, 1.0)
        d = np.linalg.norm(xc - (c[jj] + t[:, None] * seg[jj]), axis=1)
        better = ok & (d < best_d)
        best_d[better], best_s[better] = d[better], (arc[jj] + t * ln[jj])[better]
    return best_s / max(arc[-1], 1e-12)


def resolve_losses(md, spec: list, regions: list, group_caps) -> tuple[list, list[str]]:
    """fem.Interior's lossy regions from a loss_spec on a mesh: ([{name, elements, stuffing, fill, QB}], texts for the
    Log). regions: the meshed spaces' names in group_caps' order (md.elements keys)."""
    from .losses import Stuffing
    out, texts = [], []
    keys = [sorted(c) for c in group_caps]
    for e in spec or ():
        if e["caps"] not in keys:
            continue
        name = regions[keys.index(e["caps"])]
        el = np.asarray(md.elements.get(name, ()), int)
        if not len(el):
            texts.append(f"{name}: no elements, losses left out")
            continue
        st = Stuffing.from_dict(e.get("stuffing"))
        qb = e.get("QB")
        bits = []
        if st is not None:
            fill, sub = float(e.get("fill", 1.0)), el
            a, b = (e.get("stretch") or [0.0, 1.0])
            what = f"stuffing {st.density:g} g/L {st.material}"
            if a > 1e-9 or b < 1 - 1e-9:
                if e.get("centre") is not None:
                    x = _element_share(md, el, e["centre"])
                    sub = el[(x >= a) & (x <= b)]
                    what += f" over {a * 100:.0f}-{b * 100:.0f} % of the line, {len(sub)} of {len(el)} elements"
                else:
                    fill = max(b - a, 0.0)
                    what += f", stretch {a * 100:.0f}-{b * 100:.0f} % averaged over the space without a centreline"
            elif fill < 1:
                what += f", fill {fill * 100:.0f} % averaged over the space"
            bits.append(what)
            if len(sub) == len(el):
                out.append(dict(name=name, elements=el, stuffing=st, fill=fill, QB=qb))
                qb = None                                 # (in the same entry)
            elif len(sub):
                out.append(dict(name=name, elements=sub, stuffing=st, fill=fill, QB=None))
        if qb:
            out.append(dict(name=name, elements=el, stuffing=None, fill=1.0, QB=qb))
        if e.get("QB"):
            bits.append(f"QB {e['QB']:g}")
        texts.append(f"{name}: {', '.join(bits)}")
    return out, texts


def spec_texts(spec: list, group_caps, names) -> list[str]:
    """The losses a run will apply, before meshing (the confirm popup): resolve_losses' texts without the element
    counts, e.g. 'Air 1: stuffing 8 g/L Polyester fibre, fill 50 % homogenised, QB 7'. names: the spaces in
    group_caps' order."""
    from .losses import Stuffing
    keys = [sorted(c) for c in group_caps]
    out = []
    for e in spec or ():
        if e["caps"] not in keys:
            continue
        bits = []
        st = Stuffing.from_dict(e.get("stuffing"))
        if st is not None:
            what = f"stuffing {st.density:g} g/L {st.material}"
            a, b = (e.get("stretch") or [0.0, 1.0])
            if a > 1e-9 or b < 1 - 1e-9:
                what += (f" over {a * 100:.0f}-{b * 100:.0f} % of the line" if e.get("centre") is not None else
                         f", stretch {a * 100:.0f}-{b * 100:.0f} % averaged over the space")
            elif float(e.get("fill", 1.0)) < 1:
                what += f", fill {float(e['fill']) * 100:.0f} % averaged over the space"
            bits.append(what)
        if e.get("QB"):
            bits.append(f"QB {e['QB']:g}")
        out.append(f"{names[keys.index(e['caps'])]}: {', '.join(bits)}")
    return out


def loss_line(texts: list[str]) -> str:
    """The record's losses, for the Log: 'wall boundary layer loss. Air 2: stuffing 8 g/L Polyester fibre, fill 50 %
    averaged over the space' (a record saved before 16.11 has 'losses: wall boundary layer; Air 2: ...')."""
    return "wall boundary layer loss" + "".join(f". {t}" for t in texts)


def loss_note(text: str) -> str:
    """A record's loss text as the Log's sentences after 'FEM with ', also for a record saved before 16.11."""
    if text.startswith("losses: "):
        return loss_line([t for t in text.split("; ")[1:] if t])
    return text


class blas_threads:
    """BLAS (OpenBLAS of numpy / scipy) on n threads inside the block: SuperLU's small dense updates are 100 x slower
    with several threads on a loaded machine (0.04 s against 4-13 s per frequency at 2000 DOFs, 4 busy cores)."""
    SET = ("openblas_set_num_threads", "scipy_openblas_set_num_threads64_", "scipy_openblas_set_num_threads")
    GET = ("openblas_get_num_threads", "scipy_openblas_get_num_threads64_", "scipy_openblas_get_num_threads")

    def __init__(self, n: int = 1):
        self.n, self.libs = n, []

    def __enter__(self):
        import ctypes
        import glob
        import os
        dirs = []
        for mod in ("numpy", "scipy"):
            try:
                m = __import__(mod)
                dirs.append(os.path.join(os.path.dirname(os.path.dirname(m.__file__)), f"{mod}.libs"))
                dirs.append(os.path.join(os.path.dirname(m.__file__), ".libs"))
            except Exception:                            # noqa: BLE001 - no such package layout
                pass
        for d in dirs:
            for f in glob.glob(os.path.join(d, "*openblas*")):
                try:
                    lib = ctypes.CDLL(f)
                except OSError:
                    continue
                for sn, gn in zip(self.SET, self.GET):
                    if hasattr(lib, sn) and hasattr(lib, gn):
                        old = int(getattr(lib, gn)())
                        getattr(lib, sn)(ctypes.c_int(self.n))
                        self.libs.append((getattr(lib, sn), old))
                        break
        return self

    def __exit__(self, *exc):
        import ctypes
        for fn, old in self.libs:
            fn(ctypes.c_int(old))
        return False


SOLVERS = ("reduced", "direct")          # Tier2Settings.solver: the reduced model (tier2_rom) or one factorisation per
                                         # frequency; a lossy run (step 3) and a run of 1-2 frequencies solve directly


def nport_from_mesh(md, terminals: list[str], f, order: int = 2, air: Air = AIR, progress=None, stop=None,
                    keep_field=None, weights=None, log=None, method: str = "direct", tol: float | None = None,
                    losses: list | None = None, cores: int | None = None, requested: int = 0,
                    free: float | None = None, need: float = 0.0) -> dict:
    """The N-port of a meshed air space: Z (n_f, k, k) per frequency; progress(i, n, f, rate) after each frequency
    (rate: the measured seconds per frequency so far); stop() True ends the sweep early (the record then holds the
    frequencies done). keep_field: None, or {"budget": bytes, "points": (n, 3) m or None, "store": path or None}: the
    record's "field" then holds the FEM field (tier2_field.Keeper) or "field_note" why not. weights: {terminal: w(x, n)}
    (a 3D-modelled cone, fem.Interior). log(text): a nudged frequency is said. method "reduced": the reduced model
    (tier2_rom, tolerance tol, default ROM_TOL); progress is then called as progress(i, n, f, None, note=text,
    left=seconds) while it builds (i: the share of the expected work done, in frequencies) and progress(n, n, f, rate)
    at the end; stop() ends it with no frequency (the reduced model is all or nothing). losses: None, lossless air (step
    2); a list (empty: the wall boundary layer only), the lossy regions of fem.Interior (resolve_losses) with the wall
    loss of `air`: complex operator, the reduced model tier2_rom.ReducedLossy. cores: the cores this sweep may use (a
    direct sweep's frequencies then go over several processes, tier2_sweep; None: every core but one); requested > 0:
    Settings > Parallel processes. free, need: the run's memory check (B-343, check_memory): the free memory when the
    run was planned and the group's need as planned (solver_memory); the check takes the larger of need and the
    assembled mesh's own."""
    if not len(terminals):
        raise ValueError(f"{NO_OPENING} in the FEM group")
    empty = [t for t in terminals if len(md.facets.get(t, ())) == 0]
    if empty:
        raise ValueError(f"no mesh facets on {', '.join(empty)}")
    with blas_threads(1):
        return _sweep(md, terminals, f, order, air, progress, stop, keep_field, weights, log, method, tol, losses,
                      cores, requested, free, need)


def solver_info(I) -> dict:
    """A record's solver keys from its fem.Interior: solver ("PARDISO", "SuperLU", "PARDISO, SuperLU at 2"),
    superlu_solves (the factorisations SuperLU did: PARDISO not loaded or failed, or near a cavity mode), solver_note
    (why PARDISO stopped, if it did)."""
    from .sparse_solve import SUPERLU
    out = dict(solver=I.solver, superlu_solves=int((getattr(I, "solves", None) or {}).get(SUPERLU, 0)))
    if getattr(I, "solver_note", ""):
        out["solver_note"] = I.solver_note
    return out


def _factor_peak(I) -> float:
    """Bytes of one factorisation of I in another process: PARDISO's peak report once it has factorised, else an
    estimate from the mesh points (FINAL 4.1 kB, 6x6.5 5.7 kB per mesh point lossless; twice for complex)."""
    ops = (getattr(I, "__dict__", {}) or {}).get("_ops") or {}
    peak = max((float(getattr(o, "peak", 0) or 0) for o in ops.values()), default=0.0)
    if peak > 0:
        return peak
    return float(I.ib.N) * 8e3 * (1 if I.real else 2)


def _sweep(md, terminals, f, order, air, progress, stop, keep_field=None, weights=None, log=None, method="direct",
           tol=None, losses=None, cores=None, requested=0, free=None, need=0.0) -> dict:
    from .fem import NUDGE, Interior
    t_start = time.time()
    if losses is None:
        I = Interior(md, terminals, order=order, air=lossless(air), weights=weights)
    else:
        I = Interior(md, terminals, order=order, air=air, weights=weights, regions=losses, wall=True)
    ndof = int(I.ib.N)
    check_memory(max(solver_memory(ndof, I.real), float(need or 0.0)), free)   # B-343: the plan's free memory
    f = np.asarray(f, float)
    keep = None
    rom = method == "reduced" and len(f) > 2
    if keep_field is not None:
        from .tier2_field import Keeper
        keep = Keeper(I, len(f), order, keep_field.get("points"), keep_field.get("budget", 0),
                      store=keep_field.get("store"), defer=rom)
    if rom:
        return _sweep_reduced(I, md, terminals, f, order, progress, stop, keep, log, tol, t_start, cores, requested,
                              free=free)
    Z, fs, secs, nudged = [], [], [], []
    sweep_workers, sweep_threads = 1, 0
    for i, fi in enumerate(f):
        if stop is not None and stop():
            break
        if i == 1 and len(f) > 2:                         # the rest over several processes when it saves time (block 3)
            from . import tier2_sweep as TS
            nc = group_cores(cores)
            w = TS.workers(len(f) - 1, secs[0], _factor_peak(I), cores=nc, requested=requested)
            if w > 1:
                th = TS.threads_each(w, nc)                  # B-324: memory capped the processes below the cores
                if log is not None:
                    log(f"direct sweep in {w} processes, {th} threads each")   # text-rule: not shown (debug)
                Zp, fp, sp_, nd, counts, note = TS.run(I, f, secs[0], w, keep=keep, progress=progress, stop=stop,
                                                       log=log, threads=th)
                sweep_threads = int(counts.pop("threads", th))
                Z += Zp
                fs += fp
                secs += sp_
                nudged += nd
                I.__dict__["solves"] = counts
                if note:
                    I.solver_note = note
                sweep_workers = w
                break
        t0 = time.time()
        try:
            Zi, Pi, fu = I.solve(float(fi), keep=True, with_f=True)
        except RuntimeError as ex:                        # SuperLU: "Factor is exactly singular", also at f (1 + 1e-5)
            raise ArithmeticError(f"singular FEM matrix at {fi:.1f} Hz. {ex}") from ex
        if fu != float(fi):                               # a closed-cavity mode hit exactly: solved just above it
            nudged.append((float(fi), fu))
            if log is not None:
                log(f"{fi:.2f} Hz: f nudged by {NUDGE:g} (cavity mode)")   # text-rule: not shown
        if not np.all(np.isfinite(Zi)):
            raise ArithmeticError(f"no finite FEM solution at {fi:.1f} Hz")
        Z.append(Zi)
        fs.append(float(fi))
        if keep is not None:
            keep.add(Pi)
        secs.append(time.time() - t0)
        if progress is not None:                          # the rate measured on this machine from the first frequency
            progress(i + 1, len(f), float(fi), float(np.mean(secs)))   # on (B-015: not the formula's estimate)
    rec = dict(f=np.asarray(fs), Z=np.asarray(Z, complex).reshape(len(fs), len(terminals), len(terminals)),
               terminals=list(terminals), areas={t: float(I.A[t]) for t in terminals}, volume=float(I.V), ndof=ndof,
               tets=int(md.mesh.nelements), per_f=float(np.mean(secs)) if secs else 0.0, order=int(order),
               qmin=float(md.stats.get("qmin", np.nan)), nudged=nudged, method="direct", factorisations=len(fs),
               sweep_s=float(time.time() - t_start), lossy=not I.real, sweep_workers=sweep_workers,
               **solver_info(I))
    if sweep_threads:
        rec["sweep_threads"] = sweep_threads
    if sweep_workers > 1:                                 # (per_f: the wall clock per frequency, what a run costs)
        rec["per_f"] = float(rec["sweep_s"]) / max(len(fs), 1)
    if keep is not None:
        fld, why = keep.result(fs)
        if fld is not None:
            rec["field"] = fld
        else:
            rec["field_note"] = why
    return rec


def _rom_run(R, prog_fact, stop, expected, log, progress, n, cores=None, requested=0):
    """The reduced model's greedy, then the direct fallback for the frequencies still above the tolerance, over
    several processes when there are enough of them (tier2_sweep.rom_workers)."""
    R.build(progress=prog_fact, stop=stop, expected=expected)
    if R.stopped or not np.any(~(R.eta <= R.tol)):
        return 1
    nb = int(np.sum(~(R.eta <= R.tol)))
    if log is not None:
        log(f"reduced model: {nb} frequenc{'ies' if nb != 1 else 'y'} above the residual tolerance {R.tol:.0e} "
            f"after {len(R.points)} factorisations: solved directly")      # text-rule: not shown (debug)

    def prog_direct(k, m, fi, tf):
        if progress is not None:
            progress(min(n - 1, n - m + k), n, float(fi), None,
                     note=f"reduced model, direct fallback {k} of {m}, {tf:.2f} s each", left=float((m - k) * tf))
    from . import tier2_sweep as TS
    nc = group_cores(cores)
    w = TS.rom_workers(int(R.I.ib.N), _factor_peak(R.I), nb, cores=nc, requested=requested)
    if w > 1:
        try:
            R.pool = TS.RomPool(R.I, R.f, w, threads=TS.threads_each(w, nc))   # (B-324)
        except Exception:                                # noqa: BLE001 - no processes: one after the other
            R.pool, w = None, 1
    try:
        R.solve_rest(stop=stop, progress=prog_direct)
    finally:
        if R.pool is not None:
            R.pool.close()
            R.pool = None
    return w


def _measured_peak(I) -> float:
    """PARDISO's peak report of I's factorisations so far, 0 before the first (or with SuperLU)."""
    ops = (getattr(I, "__dict__", {}) or {}).get("_ops") or {}
    return max((float(getattr(o, "peak", 0) or 0) for o in ops.values()), default=0.0)


def check_room(dofs: float, real: bool = True, lib: str | None = None, lu: float = 0.0, basis: float = 0.0,
               budget: float = 0.0) -> float:
    """B-353: the bytes the reduced model's accuracy check may take for its factor (tier2_rom.check_peak) by the group
    memory rule: solver_memory with basis + check, the solver, GROUP_MEMORY and the larger of point_memory and basis +
    check, within budget. basis: the reduced basis V's bytes. 0 when the group without the check is above it."""
    base = solver_memory(dofs, real, lib, lu=lu) - point_memory(dofs, real)      # the solver and GROUP_MEMORY
    if base + point_memory(dofs, real, basis) > budget:
        return 0.0
    return float(max(budget - base - float(basis), 0.0))


def _sweep_reduced(I, md, terminals, f, order, progress, stop, keep, log, tol, t_start, cores=None,
                   requested=0, free=None) -> dict:
    """The reduced-model sweep (tier2_rom.Reduced): the greedy's factorisations, the residual check at every frequency,
    the direct fallback, Z and the field as V y. The record has per_f = the sweep's seconds / frequencies, method,
    factorisations, points, basis, residual_max, direct_f, t_factor, t_check. B-353: the check's factor within the
    run's memory budget (free: the plan's free memory, run_free) by the group memory rule (check_room) and within the
    budget of the memory free at the check (tier2_rom.default_room); above either, the full check."""
    from .compute import memory_budget
    from .extract_jobs import available_memory
    from .tier2_rom import (ROM_BASIS_BYTES, ROM_MEM_SHARE, ROM_TOL, Reduced, ReducedLossy, default_room,
                            expected_factorisations, log_line)
    cap = min(ROM_BASIS_BYTES, ROM_MEM_SHARE * available_memory())      # V's bytes at most (the LU lives beside it)
    budget = memory_budget(run_free(free))
    lib = lib_of(solver_info(I))
    box = {}

    def room(held: float) -> float:
        R = box["R"]
        plan = check_room(R.ndof, I.real, lib, lu=_measured_peak(I), basis=float(R._buf.nbytes), budget=budget)
        return min(plan, default_room(held))
    R = (Reduced if I.real else ReducedLossy)(I, f, tol=ROM_TOL if tol is None else tol, basis_bytes=cap,
                                              check_room=room)
    box["R"] = R
    n = len(f)
    expected = expected_factorisations(float(I.V), float(f[0]), float(f[-1]), len(terminals), I.air.c)
    t0 = time.time()

    def prog_fact(done, expected, fi, tf):
        if progress is None:
            return
        checks = max(expected - 2, 1)                     # the residual check after the first three and each later one
        per_check = R.t_check / max(len(R.points) - 2, 1) if R.t_check else 0.1 * tf
        left = max(expected - done, 0) * tf + max(checks - max(done - 2, 0), 0) * per_check
        el = time.time() - t0
        progress(max(1, min(int(n * el / max(el + left, 1e-9)), n - 1)), n, float(fi), None,
                 note=f"reduced model, solve {done} of about {expected}, {tf:.2f} s each", left=float(left))

    w = _rom_run(R, prog_fact, stop, expected, log, progress, n, cores, requested)
    nt = len(terminals)
    base = dict(terminals=list(terminals), areas={t: float(I.A[t]) for t in terminals}, volume=float(I.V),
                ndof=int(I.ib.N), tets=int(md.mesh.nelements), order=int(order),
                qmin=float(md.stats.get("qmin", np.nan)), lossy=not I.real, **solver_info(I))
    if R.stopped:
        return dict(base, f=np.zeros(0), Z=np.zeros((0, nt, nt), complex), per_f=0.0, nudged=[], method="reduced",
                    sweep_s=float(time.time() - t_start))
    Z = R.Z()
    if not np.all(np.isfinite(Z)):
        bad = f[~np.isfinite(Z).all(axis=(1, 2))]
        raise ArithmeticError(f"no finite FEM solution at {bad[0]:.1f} Hz")
    summ = R.summary()
    if log is not None:
        for fi, fu in R.nudged:
            log(f"{fi:.2f} Hz: f nudged by {fu / fi - 1:.0e} (cavity mode)")   # text-rule: not shown
        for fi, fu in R.points:
            if fu != fi:
                log(f"reduced model: expansion point {fi:.2f} Hz nudged by "      # text-rule: not shown (debug)
                    f"{fu / fi - 1:.0e} (cavity mode)")
        log(log_line(summ))
    sweep = float(time.time() - t_start)
    if progress is not None:
        progress(n, n, float(f[-1]), sweep / n)
    rec = dict(base, f=np.asarray(f, float), Z=Z, per_f=sweep / n, nudged=list(R.nudged), sweep_s=sweep,
               sweep_workers=int(w), **summ)
    if keep is not None:
        Vf, Yf = R.field()
        keep.rom(Vf, Yf)
        fld, why = keep.result(list(f))
        if fld is not None:
            rec["field"] = fld
        else:
            rec["field_note"] = why
    return rec


# ---- the whole interior: cuts, refinement, kinds (design sections 2 and 3, step 6) ------------------------------
PORT_SIZE, PORT_REACH = 1 / 3, 2.0       # straight whole rule (E1-E7): round port ends d/3 within 2 d
PORT_RIM = 0.1                            # curved whole rule: cells d/10 within d/10 of a round port end's rim
PORT_RIM_FLAT = 1 / 6                     # both geometry orders: cells d/6 within d/6 of a slot's or rectangular
                                          # end's rim, d its equivalent diameter (B-058b, design 1.8)
# Mesh and terminal rules. "space": the per-space Tier 2 of the Model menu, the mesh unchanged since step 1 (uniform h,
# 12 elements per circle, straight tetrahedra), so a group without an Sd piston keeps its stored records and cache
# key; a driver or passive radiator terminal moves as an Sd piston in both rules (rule_pistons; B-057, 21.11: before,
# a one-sided per-space terminal was the whole cut-out, Sealed_box's rear air mass -14 %), its edge refined as in the
# whole rule (space_refine); the pistons and SPACE_PISTON_VERSION are in the key, so such a group is solved again.
# "whole": the whole-interior run (design 1.4, 1.8): curved (second-order, isoparametric) tetrahedra
# at 12 per circle, so a round port bore keeps its area with coarse cells (B-058: the straight 12-gon is 4.5 % low,
# a ported box's Helmholtz zero -1.42 %; the E7 fix, bore walls at 32 per circle, cost a ported design's group 105277
# DOFs), drivers a/2 (refine_plan), port and slot ends refined at their rim only (port_end_refine: the sharp mouth
# edge, d/10 on a round end, d_eq/6 on a slot or rectangle; cells d/3 within 2 d of a round end moved the zero by
# 0.05 % only), and a driver or passive radiator terminal
# moves as a piston of area Sd (piston_weights) instead of the whole cut-out (the near-field mass of a uniform
# piston scales as 1/a: the cut-out gave 14 % too little rear air mass on Sealed_box).
# GEOMETRY_ORDER["whole"] = 1 restores the straight E7 rule (bore_plan, round ends d/3 within 2 d) for comparisons;
# slot and rectangular ends keep their rim rule there (flat walls: the geometry order changes nothing on them).
RULES = ("space", "whole")
CURVATURE = {"space": 12, "whole": 12}    # gmsh's elements per circle on every curved face
GEOMETRY_ORDER = {"space": 1, "whole": 2}  # tetrahedra: 1 straight, 2 curved (mid-edge nodes on the CAD)
BORE_CIRCLE = 32                          # straight whole rule: elements per circle on a round port bore (bore_plan)
HMIN_WHOLE = 0.003                        # m: the smallest cell of the straight whole rule (a 25 mm bore: 32-gon)
WHOLE_VERSION = 7                         # hashed with rule "whole": 1 = global 32 per circle (E1-E6), 2 = bore_plan
                                          # (E7), 3 = curved tetrahedra, rim-refined port ends, 4 = slot and
                                          # rectangular ends at d/3 of the narrow side on the rim (B-058b), folded
                                          # curved tetrahedra made less curved (meshing.straighten_inverted), 5 =
                                          # slot and rectangular ends d_eq/6 on the rim in both geometry orders,
                                          # 6 = finer cells at thin gaps (meshing.thin_spots, B-185), 7 = the
                                          # thin-gap spots found at one reference size for every mesh size (B-282)
AREA_TERMINAL_WARN = 0.01                 # |A_mesh / A_CAD - 1| of a port end, slot or opening above this: a warning
PISTON_AREA_WARN = 0.01                   # |integral w / Sd - 1| of a piston-weighted terminal above this: a warning
FACES_AREA_WARN = 0.01                    # |integral (n_in . a) dS / Sd - 1| of a "faces" driver: a warning above this
FACES_AREA_REFUSE = 0.30                  # a CAD cone larger than Sd by more than this: refused (B-155, the user 21.11:
#                                           up to 30 % a warning and the run goes on, its volume velocity Sd u)
FACES_SMALL_REFUSE = 0.05                 # a CAD cone smaller than Sd by more than this: refused (design 1.6: the
#                                           picked faces are not the cone)
FACES_SCALE = "taper"                     # B-155: a cone larger than Sd (above FACES_AREA_WARN) moves as Sd. "taper":
#                                           full velocity inside, falling linearly to the face's edge over a ring sized
#                                           so the integral is Sd, as a surround (a datasheet Sd counts the cone and
#                                           half the surround); "uniform": the weights times Sd / A_t, which leaves the
#                                           FEM as it was (b_t / A_t). The L probe's disk +15 / +28 % larger than Sd,
#                                           against the same disk with its inner Sd picked (h 20 mm, 41,000 mesh
#                                           points): the face's air mass taper -0.18 / -0.59 %, uniform -2.5 / -4.6 %;
#                                           the driver resonance +0.02 / +0.06 % against +0.25 / +0.46 %
#                                           (docs/bug_reports/batches/2026-11-21_block4/B)


def whole_interior_kinds(build, definition) -> dict:
    """{space: TIER2} for a whole-interior run: every inside space is Tier 2 (a port's bore is air in the FEM; its
    "Tier 1 line" choice was removed 28.11). The definition's stored models are not changed (whole_interior_definition
    makes the run's copy)."""
    return {r["name"]: TIER2 for r in build.regions if not r["exterior"] and r["volume"] >= 1e-5}


def whole_interior_definition(build, definition):
    """A copy of the definition with every inside space Tier 2 (whole_interior_kinds); losses kept."""
    from .definition import region_key
    d = definition.copy()
    keys = {r["name"]: region_key(r) for r in build.regions}   # B-121: a sealed space by its own key
    for n, k in whole_interior_kinds(build, definition).items():
        if keys.get(n):
            d.set_region_model(keys[n], k)
    return d


def _front_sign(definition, name: str) -> float:
    e = definition.get(name)
    return float((e.params if e is not None else {}).get("front_sign", 1) or 1)


def _group_caps(build, g: set) -> list:
    """The surfaces of a group's spaces, and those lying inside one of them (a cap that does not separate)."""
    return sorted({s for r in build.regions if r["name"] in g for s in r["caps"]}
                  | {s for s, c in build.surfaces.items() if c.get("plus") in g and c.get("plus") == c.get("minus")})


def diaphragm_cuts(build, definition, group) -> dict:
    """{cap: fem_split.Cut} of a Tier 2 group (design 2.3): a driver or passive radiator with both sides in the group
    is "labels" (front and rear in two of its spaces), "orient" (both in one space: split by its front normal) or
    "faces" (3D-modelled: its face groups, no split); a cap with role "cap" inside the group is a "wall" (split, no
    terminal), labelled by its two spaces or, inside one space, by its normal."""
    from .fem_split import Cut
    roles = definition.surface_roles()
    g = set(group)
    out = {}
    for s in _group_caps(build, g):
        c = build.surfaces.get(s, {})
        dd = build.drivers.get(s)
        if dd is not None:
            if not (dd.get("front") in g and dd.get("rear") in g):
                continue
            if c.get("method") == "faces":
                out[s] = Cut(s, "faces", (dd["front"],))
                continue
            n = tuple(float(x) * _front_sign(definition, s) for x in np.asarray(c["normal"], float))
            kind = "labels" if dd["front"] != dd["rear"] else "orient"
            out[s] = Cut(s, kind, (dd["front"],) if kind == "labels" else (),
                         tuple(float(x) for x in np.asarray(c["centre"], float)), n)
        elif roles.get(s) == "cap" and c.get("plus") in g and c.get("minus") in g:
            same = c["plus"] == c["minus"]
            out[s] = Cut(s, "wall", () if same else (c["plus"],), tuple(float(x) for x in np.asarray(c["centre"], float)),
                         tuple(float(x) for x in np.asarray(c["normal"], float)))
    return out


def refine_plan(build, definition, group, h: float, geometry_order: int | None = None) -> list:
    """[(cap, size, reach)] for mesh_regions(refine=...) of the "whole" rule: driver and passive radiator caps that
    are terminals of the group a/2 within 1.5 a (design 1.4, a = sqrt(A / pi), of Sd for an Sd piston; a sealed rear
    is a wall, not refined), port ends by port_end_refine (their rim: cells d/10 on a round end in curved geometry,
    d/6 on a slot or rectangular end in either; d: end_size, the (equivalent) diameter). Mouths and interfaces are not
    refined (E1-E7 meant to refine slot-shaped ones, but that test read "width", the largest extent, as the narrow
    side and was never true; turned on, it added 59 % DOFs to 6x6.5's group, unmeasured for accuracy, design 1.8).
    Only entries finer than h."""
    from .meshing import DIAPHRAGM_REACH, DIAPHRAGM_SIZE
    roles = definition.surface_roles()
    terms = {terminal_cap(t)[0] for t in build_terminals(build, definition, group)}
    out = []
    for s in _group_caps(build, set(group)):
        c = build.surfaces.get(s)
        if c is None or c.get("method") == "faces" or not c.get("area"):
            continue
        A = float(c["area"])
        if s in build.drivers:
            if s not in terms:                            # a sealed rear or a driver outside the group: a wall here
                continue
            sd = float(build.drivers[s].get("Sd") or 0)   # an Sd piston in a larger cut-out: a of the piston (its
            a = float(np.sqrt((sd if 0 < sd < 0.995 * A else A) / np.pi))   # edge is where the near field is)
            size, reach = DIAPHRAGM_SIZE * a, DIAPHRAGM_REACH * a
        elif roles.get(s) == "port end":                 # (mouths and interfaces: not refined, design 1.8)
            d, rnd = end_size(c)
            out += port_end_refine(s, d, h, geometry_order, rnd)
            continue
        else:
            continue
        if size < h:
            out.append((s, float(size), float(reach)))
    return out


def port_end_refine(cap: str, d: float, h: float, geometry_order: int | None = None, round_end: bool = True) -> list:
    """The refine entries of a port end or slot of (equivalent) diameter d (end_size) in the "whole" rule. The rim
    only, growing to h at a slope of 1/2 (meshing.RIM): the mouth's sharp edge carries the end correction's error. A
    slot or rectangular end (round_end False), in either geometry order (its walls are flat: curved cells change
    nothing there): cells PORT_RIM_FLAT d within PORT_RIM_FLAT d of the rim (B-058b; slot box, 300 mm slots 40 / 25 /
    15 / 8 mm wide, h 50 mm, P2, against 2D mode matching: zero +0.17 / +0.15 / +0.12 / +0.11 % at 8572 / 9769 /
    11972 / 15897 DOFs; E7's d/3 within 2 d +0.30 / +0.29 / +0.25 / +0.19 % at 7585 / 10624 / 14321 / 20823; design
    1.8). A round end in curved geometry (GEOMETRY_ORDER 2): cells PORT_RIM d within PORT_RIM d of the rim (the bore's
    area is right with the curved cells); in straight geometry d/3 within 2 d (E1-E7, with bore_plan)."""
    from .meshing import RIM
    order = GEOMETRY_ORDER["whole"] if geometry_order is None else geometry_order
    if order == 2 or not round_end:
        size = (PORT_RIM if round_end else PORT_RIM_FLAT) * d
        return [(cap, float(size), float(size), RIM)] if size < h else []
    size = PORT_SIZE * d
    return [(cap, float(size), float(PORT_REACH * d))] if size < h else []


def _dims(c: dict) -> tuple[float, float, float]:
    """(area, long, short) of a surface (m^2, m): its in-plane extents (build.surfaces "shape", along and across its
    principal axis; orientation-free). Without a shape: "width" (the largest extent of its bounding box) as long and
    area / width as short; without either, the equivalent diameter for both."""
    A = float(c.get("area") or 0)
    sh = c.get("shape") or {}
    lo, sh_ = float(sh.get("long") or 0), float(sh.get("short") or 0)
    if lo > 0 and sh_ > 0:
        return A, lo, sh_
    w = float(c.get("width") or 0)
    deq = 2 * float(np.sqrt(A / np.pi))
    if w > 0 and A > 0 and abs(w / deq - 1) >= 0.02:       # (a width equal to the equivalent diameter: a circle)
        return A, w, min(A / w, w)
    return A, deq, deq


def _round(c: dict) -> bool:
    """A round opening: equal extents and the area of their ellipse (_dims; a square of side s has 1.27 times it; a
    circle on a tilted plane has a smaller bounding box than its diameter, so the shape is used, not the box)."""
    A, lo, sh_ = _dims(c)
    return bool(A) and abs(lo / sh_ - 1) < 0.02 and abs(A / (np.pi / 4 * lo * sh_) - 1) < 0.02


def end_size(c: dict) -> tuple[float, bool]:
    """(d, round) of a port end, slot or opening for port_end_refine: d its equivalent diameter (a round end's
    diameter), round by its shape (_round). This is the size every measured rule ran with: E7 and t2p/curved took
    min(equivalent diameter, "width"), and "width" is the largest extent, so a slot got its equivalent diameter. The
    narrow side (t2p/curved-r2) made narrow slots dearer (300 x 15 mm: 37106 DOFs against E7's 14321) for an
    accuracy the equivalent diameter at d/6 reaches within 0.2 % (design 1.8)."""
    A = float(c.get("area") or 0)
    return 2 * float(np.sqrt(A / np.pi)), _round(c)


def bore_plan(build, definition, group, h: float) -> list:
    """[(region, size, grow)] for mesh_regions(wall_refine=...) of the "whole" rule: the bore of a round port (a space
    of the group bounded by both its ends) gets cells 2 pi r / BORE_CIRCLE (at least HMIN_WHOLE) on its tube wall, r
    from the smaller end, growing to h within r. The bore's area is then right to 0.64 % all along (the port mass is
    rho t / S), without refining every curved face of the model. A round port end that is a terminal of the group
    while its bore is not (a port kept as a Tier 1 line) gets the same cells on its rim: (cap, size, grow). Only
    entries finer than h."""
    from .definition import PORT_ENDS, port_end
    g = set(group)
    out = []
    terms = None
    for e in definition.of_kind("port"):
        ends = [port_end(e.name, k) for k in PORT_ENDS]
        cs = [build.surfaces.get(x) or {} for x in ends]
        bore = [r["name"] for r in build.regions
                if r["name"] in g and not r["exterior"] and set(ends) <= set(r["caps"])]
        if bore:
            if all(c.get("area") for c in cs) and all(_round(c) for c in cs):
                rad = float(np.sqrt(min(float(c["area"]) for c in cs) / np.pi))
                out += [(n, float(max(2 * np.pi * rad / BORE_CIRCLE, HMIN_WHOLE)), rad) for n in bore]
            continue
        if terms is None:
            terms = {terminal_cap(t)[0] for t in build_terminals(build, definition, group)}
        for x, c in zip(ends, cs):
            if x in terms and c.get("area") and _round(c):
                rad = float(np.sqrt(float(c["area"]) / np.pi))
                out.append((x, float(max(2 * np.pi * rad / BORE_CIRCLE, HMIN_WHOLE)), rad))
    return [x for x in out if x[1] < h]


def piston_weights(centre, Sd: float):
    """w(x, n) of a driver or passive radiator terminal moving as a flat piston of area Sd centred on its cap: 1
    within the radius sqrt(Sd / pi) of the centre, 0 outside (the rest of the cut-out, the surround and the frame,
    is rigid). b_t / A_t keeps the volume velocity exact whatever the mesh does at the edge."""
    return _Piston(np.asarray(centre, float), float(Sd) / np.pi)


class _Piston:
    """piston_weights' w(x, n): a class, so a group's mesh with its weights can be kept (_mesh_memo)."""

    def __init__(self, c, r2):
        self.c, self.r2 = c, r2

    def __call__(self, x, n):
        c = self.c
        d2 = (x[0] - c[0]) ** 2 + (x[1] - c[1]) ** 2 + (x[2] - c[2]) ** 2
        return (d2 <= self.r2).astype(float)


class _Along:
    """w(x, n) = -n . a of a 3D-modelled diaphragm's faces (a: into this side's air)."""

    def __init__(self, a):
        self.a = a

    def __call__(self, x, n):
        a = self.a
        return -(n[0] * a[0] + n[1] * a[1] + n[2] * a[2])


class _Scaled:
    """k w0(x, n) (faces_weights, "uniform")."""

    def __init__(self, f, k):
        self.f, self.k = f, k

    def __call__(self, x, n):
        return self.k * self.f(x, n)


class _Taper:
    """w0(x, n) times 1 within r1 of the axis, falling linearly to 0 at R (faces_weights, "taper")."""

    def __init__(self, f, a, c, r1, R):
        self.f, self.a, self.c, self.r1, self.R = f, a, c, r1, R

    def __call__(self, x_, n_):
        d = x_ - self.c.reshape((3,) + (1,) * (x_.ndim - 1))
        along = np.tensordot(self.a, d, axes=1)
        rr = np.sqrt(np.maximum(np.sum(d * d, axis=0) - along ** 2, 0.0))
        return self.f(x_, n_) * np.clip((self.R - rr) / max(self.R - self.r1, 1e-12), 0.0, 1.0)


def rule_pistons(build, terminals, rule: str) -> dict:
    """The Sd-piston terminals of a rule: every terminal of piston_terms, in both rules (B-057, 21.11). Before, the
    "space" rule kept a one-sided terminal as the whole cut-out (Sealed_box's rear air mass 2.51 against the closed
    form's 2.91 g, -14 %; fc +0.31 % against the whole rule) so that stored records kept their key; now the pistons are
    in the key (cache_key), so such a group gets a new key and is solved again, and a stored record of the cut-out rule
    is not mixed in. A group without such a terminal keeps its key and its stored records."""
    return piston_terms(build, terminals)


def space_refine(build, definition, group, h: float, pistons) -> list:
    """B-057: the refine entries of the "space" rule: the whole rule's driver cells (refine_plan, a/2 within 1.5 a of
    the Sd piston) on the caps of its Sd-piston terminals only; nothing else is refined (the mesh of a group without
    an Sd piston is the one it always had). The piston's edge needs them: on Sealed_box's uniform 79 mm cells the rear
    air mass is -1.6 % from the closed form, -1.4 % refined; a coarse cell across the edge carries the step of the
    piston's velocity as a slope (FLH_basic's front, 2 mm in front of the cone: the flux 8 % off)."""
    caps = {terminal_cap(t)[0] for t in pistons or {}}
    if not caps:
        return []
    return [x for x in refine_plan(build, definition, group, h, GEOMETRY_ORDER["space"]) if x[0] in caps]


def faces_scaled_terms(build, terminals) -> dict:
    """{terminal: Sd} of the "faces" driver terminals whose CAD faces exceed Sd by more than FACES_AREA_WARN (B-155):
    their weights are scaled to Sd (faces_weights), so Sd is in the cache key (key_parts). The faces' own area is at
    least their projected area, so a cone drawn within Sd keeps its key and its weights."""
    out = {}
    for t in terminals:
        s, side = terminal_cap(t)
        dd, c = build.drivers.get(s), build.surfaces.get(s, {})
        if dd is None or c.get("method") != "faces":
            continue
        sd = float(dd.get("Sd") or 0)
        areas = {"front": c.get("area"), "rear": c.get("rear_area", c.get("area"))}
        A = float(areas[side] if side else max(float(v or 0) for v in areas.values()) or 0)
        if sd > 0 and A > sd * (1 + FACES_AREA_WARN):
            out[t] = sd
    return out


def _face_radii(md, term, axis, centre):
    """(r at the facet quadrature points (n_facets, n_points), x, n, dS, the face's edge radius): distances from the
    axis line through `centre` along `axis`, on a terminal's facets at fem.WEIGHT_INTORDER (Interior's quadrature)."""
    from skfem import ElementTetP1, FacetBasis
    from .fem import WEIGHT_INTORDER
    from .meshing import facet_mapping
    fac = np.asarray(md.facets.get(term, []), int)
    fb = FacetBasis(md.mesh, ElementTetP1(), facets=fac, intorder=WEIGHT_INTORDER, mapping=facet_mapping(md.mesh))
    x, n, dx = fb.global_coordinates().value, fb.normals.value, fb.dx
    a = np.asarray(axis, float) / (np.linalg.norm(axis) or 1.0)
    c = np.asarray(centre, float)

    def rad(p):
        d = p - c.reshape((3,) + (1,) * (p.ndim - 1))
        along = np.tensordot(a, d, axes=1)
        return np.sqrt(np.maximum(np.sum(d * d, axis=0) - along ** 2, 0.0))
    v = md.mesh.p[:, np.unique(md.mesh.facets[:, fac])]
    return rad(x), x, n, dx, float(max(rad(v).max(), rad(x).max()))


def faces_weights(md, term, w0, axis, centre, sd: float, how: str | None = None):
    """B-155: the weights of a "faces" driver terminal whose projected area A_t = integral w0 dS exceeds Sd, scaled so
    their integral is Sd (the FEM's volume velocity stays Sd u): (w, info {area: A_t, r1, R, how}). how (FACES_SCALE):
    "taper", w0 times 1 within r1 of the axis, falling linearly to 0 at the face's edge radius R, r1 found on the mesh
    (bisection on Interior's quadrature) so the integral is Sd; "uniform", w0 times Sd / A_t. A_t within Sd: w0."""
    how = how or FACES_SCALE
    r, x, n, dx, R = _face_radii(md, term, axis, centre)
    base = w0(x, n)
    at = float(np.sum(base * dx))
    info = dict(area=at, r1=R, R=R, how="none")
    if not (sd > 0 and at > sd):
        return w0, info
    if how == "uniform":
        k = sd / at
        return _Scaled(w0, k), dict(info, how="uniform")

    def ramp(rr, r1):
        return np.clip((R - rr) / max(R - r1, 1e-12), 0.0, 1.0)

    lo, hi = 0.0, R                                       # integral (w0 ramp) dS rises with r1: A_t / 3 (a disk) at 0
    if float(np.sum(base * ramp(r, lo) * dx)) > sd:       # (Sd below what a ring over the whole face gives)
        hi = lo
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if float(np.sum(base * ramp(r, mid) * dx)) < sd:
            lo = mid
        else:
            hi = mid
    r1 = 0.5 * (lo + hi)
    a = np.asarray(axis, float) / (np.linalg.norm(axis) or 1.0)
    c = np.asarray(centre, float)

    return _Taper(w0, a, c, float(r1), R), dict(info, r1=float(r1), how="taper")


def piston_terms(build, terminals) -> dict:
    """{terminal: Sd} of the driver and passive radiator terminals that move as an Sd piston (rule_pistons, both
    rules): a cut-out (not "faces") whose CAD area exceeds Sd by more than 0.5 %."""
    out = {}
    for t in terminals:
        s = terminal_cap(t)[0]
        dd, c = build.drivers.get(s), build.surfaces.get(s, {})
        if dd is None or c.get("method") == "faces":
            continue
        sd, A = float(dd.get("Sd") or 0), float(c.get("area") or 0)
        if 0 < sd < 0.995 * A:
            out[t] = sd
    return out


def weighted_area(md, term: str, w=None) -> float:
    """integral w dS over a terminal's facets (P1 partition of unity, the quadrature of fem.Interior), m^2."""
    from skfem import ElementTetP1, FacetBasis, LinearForm, asm
    fac = np.asarray(md.facets.get(term, []), int)
    if not len(fac):
        return 0.0
    from .fem import WEIGHT_INTORDER
    from .meshing import facet_mapping
    fb = FacetBasis(md.mesh, ElementTetP1(), facets=fac, intorder=6 if w is None else WEIGHT_INTORDER,
                    mapping=facet_mapping(md.mesh))
    if w is None:
        return float(asm(LinearForm(lambda v, w_: v), fb).sum())
    return float(asm(LinearForm(lambda v, w_, f=w: f(w_.x, w_.n) * v), fb).sum())


def _term_text(t: str) -> str:
    """A terminal as the user names it: "Driver 1", "Driver 1 front"."""
    s, side = terminal_cap(t)
    return f"{s} {side}" if side else s


def faces_area_text(t: str, at: float, sd: float) -> str | None:
    """B-155: a "faces" driver's projected cone area A_t against Sd. Within FACES_AREA_WARN: None. Larger by up to
    FACES_AREA_REFUSE: the warning (the run goes on, the weights scaled to Sd, faces_weights). Smaller within
    FACES_SMALL_REFUSE: a warning. Beyond either limit: ValueError (the picked faces are not the cone)."""
    if not sd:
        return None
    e = at / sd - 1
    name = _term_text(t)
    lim = FACES_AREA_REFUSE if e > 0 else FACES_SMALL_REFUSE
    if abs(e) > lim:
        raise ValueError(f"The picked faces of {name} are not the cone. {name} cone area {at * 1e4:.1f} cm² against "
                         f"Sd {sd * 1e4:.1f} cm², {e * 100:+.1f} %, limit {lim * 100:.0f} %")
    if e > FACES_AREA_WARN:
        return (f"{name} cone is {e * 100:.1f} % larger than Sd. A CAD cone drawn to Sd, the cone and half the "
                "surround, is the most accurate input")
    if e < -FACES_AREA_WARN:
        return f"{name} cone is {-e * 100:.1f} % smaller than Sd. Check the picked faces"
    return None


def _terminal_area_checks(md, b, terminals, weights, faces=None) -> list[str]:
    """Design 5.1, area rows: a port end, slot, interface or opening against its CAD area (a polygonal bore biases the
    port mass: fb moves by about half the area error), a piston-weighted terminal's integral w against Sd, and
    (design 1.6) a "faces" driver's projected cone area A_t = integral (n_in . a) dS against Sd (faces_area_text: a
    warning, a refusal beyond its limits). faces: {terminal: faces_weights info}, whose "area" is A_t of the
    unscaled weights (the given weights may be scaled to Sd)."""
    out = []
    for t in terminals:
        s, _ = terminal_cap(t)
        c = b.surfaces.get(s, {})
        dd = b.drivers.get(s)
        if dd is not None and c.get("method") == "faces" and t in (weights or {}):
            sd = float(dd.get("Sd") or 0)
            at = float(faces[t]["area"]) if t in (faces or {}) else weighted_area(md, t, weights[t])
            text = faces_area_text(t, at, sd)
            if text:
                out.append(text)
            continue
        if t in (weights or {}) and dd is not None and c.get("method") != "faces":
            sd = float(dd.get("Sd") or 0)
            at = weighted_area(md, t, weights[t])
            if sd and abs(at / sd - 1) > PISTON_AREA_WARN:
                out.append(f"{t} piston area {at * 1e4:.1f} cm² against Sd {sd * 1e4:.1f} cm², "
                           f"{(at / sd - 1) * 100:+.1f} %")
            continue
        if dd is not None or not c.get("area"):
            continue
        a0 = float(c["area"])
        am = weighted_area(md, t)
        if abs(am / a0 - 1) > AREA_TERMINAL_WARN:
            out.append(f"{t} mesh area {am * 1e4:.1f} cm² against {a0 * 1e4:.1f} cm² in the CAD, "
                       f"{(am / a0 - 1) * 100:+.1f} %. A port's fb moves by about half of that")
    return out


class _InvertedMesh(ValueError):
    """A curved mesh with an inverted tetrahedron (det J <= 0 somewhere, or a point not found in its tetrahedron):
    _mesh_group meshes straight instead."""


class _FlatMesh(_InvertedMesh):
    """A mesh with a flat tetrahedron, four points in one plane (meshing.flat_mask): _mesh_group meshes straight, then
    at FLAT_RETRY times the size, where gmsh places other points."""


FLAT_RETRY = 0.97     # VM 21.11, 6x6.5 on Windows: "Tier 2 not applied ... Zero Jacobian determinant". A flat tetrahedron
                      # passed the checks (its det J ratio 0 / 0) and stopped the assembly


def _degenerate(ex) -> bool:
    """An error a remesh can cure: an inverted or flat tetrahedron, as SolidWaves's checks or skfem report it; or
    two edges of the model on one line, which a curved mesh cannot follow and straight elements can (B-286: BANDPASS2,
    a brace's edge lying in the corner of a 0.5 mm groove of the same body, at every size)."""
    from .meshing import TWIN_EDGES, CurvedMapError
    return (isinstance(ex, (_InvertedMesh, CurvedMapError)) or "Zero Jacobian determinant" in str(ex)
            or TWIN_EDGES in str(ex))


def mesh_why(ex) -> str:
    """An error of meshing or assembly in the user's words: skfem's "Zero Jacobian determinant" is a flat element,
    gmsh's twin edges are two edges of the model on one line."""
    from .meshing import TWIN_EDGES
    t = str(ex)
    if TWIN_EDGES in t:
        return "Two edges of the model lie on one line, which curved elements cannot follow"
    return "Mesh with a flat element" if "Zero Jacobian determinant" in t else t or type(ex).__name__


def mesh_stages(rule: str, h: float) -> list[tuple[int, float]]:
    """The fallback stages of _mesh_group, (geometry order, mesh size): the rule's order at h, then straight at h (a
    curved rule only), then straight at FLAT_RETRY times h."""
    order = GEOMETRY_ORDER.get(rule, 1)
    return [(order, h)] + ([(1, h)] if order != 1 else []) + [(1, h * FLAT_RETRY)]


class _CapFirst(Exception):
    """B-334: the cap's first guess (_mesh_group_at's first): mesh at h instead, nothing meshed at the size asked."""

    def __init__(self, h: float):
        super().__init__(f"cap's first guess {h * 1e3:.0f} mm")   # text-rule: not shown
        self.h = float(h)


def cap_points(est, href: float, n_ref: float, thin: list):
    """B-334: points(h) of a whole-rule group for the cap's first guess. The estimate est(h) (estimate_whole: the
    uniform cells, drivers, rims) plus the cells it does not count, at curves, small features and thin gaps, measured
    on the group's reference mesh at href (_thin_reference): its points n_ref less est(href), grown by
    (href / h)^CAP_Q. A last set of thin-gap spots that no reference mesh holds yet (THIN_PASSES sets) scales them by
    (1 + its spots / the meshed spots)^CAP_PENDING. Fitted on 22 meshes of 13 groups, 4.12: the meshed points within
    -30 % to +24 %, median -4 %. The estimate alone: -99 % to +6 %."""
    extra = max(float(n_ref) - float(est(href)), 0.0)
    if len(thin) >= THIN_PASSES:
        meshed = sum(len(s) for s in thin[:-1])
        if meshed:
            extra *= (1.0 + len(thin[-1]) / meshed) ** CAP_PENDING
    return lambda h: float(est(h)) + extra * max(href / h, 1.0) ** CAP_Q


def _cap_size(step_path, definition, group_caps, terminals, h: float, cuts, refine, say, rule: str, thin,
              cap) -> tuple[float, float]:
    """B-315: the auto size of a group on its measured mesh points. cap (points, h_max): a group meshed at h with more
    than `points` mesh points is meshed again at h (n / points)^(1/3) CAP_MARGIN, whole mm, then with the slope of
    points against h measured on the two meshes, at most CAP_TRIES times and never coarser than h_max (rule 1's
    size). The estimate behind the auto size counts no thin-gap cells (Skhorn's
    Air 3: 29,694 estimated, 435,725 meshed at 36 mm). B-334: before the first mesh, cap_points on the group's
    reference mesh may name a coarser first size (_CapFirst), so the first mesh is rarely over. Each mesh is kept in
    the memo, so the popup and the run reach the same size and mesh. Returns (h, seconds of the meshes before the
    last, the meshes over the cap, (md, info) of the mesh at h when it was made or read here, else None). A mesh that
    fails keeps the size."""
    points, h_max = int(cap[0]), float(cap[1])
    order = mesh_stages(rule, h)[0][0]
    spent, seen, guess = 0.0, [], (points, h_max)
    tries = 0
    while tries < CAP_TRIES:
        if h >= h_max:
            break
        try:
            md, info = _mesh_memo(step_path, definition, group_caps, terminals, h, cuts, refine, say, rule, order,
                                  thin, first=guess)
        except _CapFirst as c:                           # B-334: the reference mesh's count puts it over the cap
            h, guess = c.h, None
            continue
        except Exception:                                # noqa: BLE001 - the regular stages meet it again
            break
        guess = None
        tries += 1
        n = p2_dofs(md)
        if n <= points:
            return h, spent, len(seen), (md, info)
        spent += float(info.get("t_mesh", 0.0))
        e = 1 / 3                                        # points ~ h^-3; after a second mesh the slope measured
        if seen and seen[-1][1] > n and h > seen[-1][0]:     # between the two (Ported_Box 1.75, Air 3 1.3)
            e = 1 / max(float(np.log(seen[-1][1] / n) / np.log(h / seen[-1][0])), 0.5)
        seen.append((h, n))
        h = min(max(round(h * (n / points) ** e * CAP_MARGIN, 3), h + 0.001), h_max)
    return h, spent, len(seen), None


def _mesh_group(step_path, definition, group_caps: list, terminals: list[str], h: float, cuts=None, refine=None,
                say=None, rule: str = "space", then=None, start: int = 0, before=None, thin=None, cap=None):
    """_mesh_group_at with the rule's geometry order; a curved mesh with an inverted tetrahedron (a coarse cell on a
    tight curve: det J <= 0 at a node or an assembly quadrature point, or a facet point the inverse map does not find,
    meshing.CurvedMapError) is meshed again with straight tetrahedra and the E7 cells (round bores at BORE_CIRCLE per
    circle, ends d/3), and the checks say so; a flat tetrahedron then at FLAT_RETRY times the size (mesh_stages).
    then(md, info): the caller's next stage (the assembly: its FacetBases map points through the curved cells too),
    run inside the fallback; its result is returned third when given. start: the first stage tried (the popup's
    timed solve failed on the stage before, info["stage"]), before: the error that ended that stage (its note). thin:
    as _mesh_group_at's (THIN_OWN for a mesh of one fixed size). cap: (points, h_max) for the auto size (_cap_size,
    B-315): info["h"] is the size meshed, info["h_asked"] h when the cap changed it."""
    say_ = say or (lambda t: None)
    asked, spent, over, kept = h, 0.0, 0, None
    if cap is not None:
        h, spent, over, kept = _cap_size(step_path, definition, group_caps, terminals, h, cuts, refine, say, rule,
                                         thin, cap)
    stages = mesh_stages(rule, h)

    def go(k, note=None):
        o, hh = stages[k]
        if k == 0 and kept is not None:                  # (the cap's last mesh: not read again, its checks said once)
            md, info = kept
        else:
            md, info = _mesh_memo(step_path, definition, group_caps, terminals, hh, cuts, refine, say, rule, o, thin)
        if note:
            info["warnings"].insert(0, note)
        info["stage"] = k
        info["h"] = hh
        info.pop("h_asked", None)
        info.pop("cap_over", None)
        if h != asked:
            info.update(h_asked=asked, t_cap=spent, cap_over=over)
        return (md, info) if then is None else (md, info, then(md, info))

    last = before
    for k in range(int(start), len(stages)):
        text = None
        if k:
            hh = stages[k][1]
            text = (f"{mesh_why(last)}. Meshed again with straight elements"
                    + (f" at {hh * 1e3:.0f} mm" if hh != h else ""))
            say_(f"check: {text}")
        try:
            return go(k, text)
        except Exception as ex:                           # (skfem's det J = 0 is a plain Exception)
            if not _degenerate(ex) or k == len(stages) - 1:
                raise
            last = ex
    raise ValueError(f"no mesh stage left after stage {start}")   # text-rule: not shown


MESH_MEMO_VERSION = 2                   # hashed with a group's mesh in the memo (_mesh_memo)


def _mesh_memo(step_path, definition, group_caps: list, terminals: list[str], h: float, cuts=None, refine=None,
               say=None, rule: str = "space", geometry_order: int = 1, thin=None, first=None):
    """_mesh_group_at once per STEP file, definition, group, terminals, size, rule and geometry order while the memo is
    on (the app's session, the test run): the popup's measurement meshes a group, the run and a second run read that
    mesh (A2). The mesh checks go to say again when it is read. Cuts, a refinement or thin given by the caller: meshed.
    first: _mesh_group_at's (the cap's first guess, B-334), used only when the mesh at h is not kept."""
    from .memo import MISSING, count, memo_get, memo_key, memo_put
    path = None
    if cuts is None and refine is None and thin is None:
        try:                                             # a STEP or definition without a key: meshed, not kept
            d = definition.to_dict()
            d.pop("signal", None)
            parts = (json.dumps(d, sort_keys=True, default=float), [sorted(c) for c in group_caps], list(terminals),
                     round(float(h), 9), rule, int(geometry_order), MESH_MEMO_VERSION, WHOLE_VERSION, THIN_PASSES,
                     sorted(CURVATURE.items()), HMIN_WHOLE)
            from .built_air import step_of
            path = memo_key("tier2-mesh", step_of(step_path), parts)
        except Exception:                                # noqa: BLE001 - meshed, not kept
            path = None
    got = memo_get(path, MISSING) if path is not None else MISSING
    if got is not MISSING:
        count("tier2 mesh read")
        md, info = got
        _mesh_notes(say or (lambda t: None), info["warnings"], info["dropped"])
        return md, dict(info, kept=True, read=True)      # B-352: read from the memo, its meshing time not spent again
    md, info = _mesh_group_at(step_path, definition, group_caps, terminals, h, cuts, refine, say, rule, geometry_order,
                              thin, first)
    memo_put(path, (md, info))
    if path is not None and os.path.exists(path):        # B-283: the run reads this mesh, its meshing time is not
        info = dict(info, kept=True)                     # spent again (run_mesh_seconds)
    return md, info


def _mesh_notes(say, warn, dropped) -> None:
    """A group mesh's checks, as Log lines through say ("check: ...")."""
    for w in warn:
        say(f"check: {w}")
    if dropped:
        say(f"check: {len(dropped)} sealed piece{'s' if len(dropped) != 1 else ''} of {sum(dropped) * 1e6:.0f} cm³ "
            "left out")


def _thin_reference(step_path, definition, group_caps, terminals, m, b, regs, volume: float, plan: bool, refine,
                    geometry_order: int, hmin: float, kw: dict, again: list) -> list:
    """(spots, points): the thin-gap spots of a whole-rule group (B-185), raw sizes: up to THIN_PASSES sets, each found on a mesh at
    the reference size THIN_REF_SHARE V^(1/3) with the sets before (meshing.thin_spots). B-282: found at each mesh
    size, the spots changed with it and BANDPASS4's horn meshed to 142,000-149,000 points from 155 to 120 mm, 417,000 at
    100 mm and 137,000 at 80 mm. With one spot set for every size and each spot's cells growing with h, the cells
    everywhere grow with h. points: the P2 mesh points of the last reference mesh (B-315, THIN_HEAVY). Kept in the
    session memo for the group, so another mesh size meshes once."""
    from .meshing import mesh_regions, thin_sized, thin_spots
    from .memo import MISSING, count, memo_get, memo_key, memo_put
    href = THIN_REF_SHARE * max(float(volume), 1e-12) ** (1 / 3)
    path = None
    try:
        d = definition.to_dict()
        d.pop("signal", None)
        from .built_air import step_of
        path = memo_key("tier2-thin", step_of(step_path), (json.dumps(d, sort_keys=True, default=float),
                        [sorted(c) for c in group_caps], list(terminals), int(geometry_order), WHOLE_VERSION,
                        THIN_PASSES, round(href, 9), sorted(CURVATURE.items()), None if plan else repr(refine),
                        "points"))
    except Exception:                                    # noqa: BLE001 - found, not kept
        path = None
    got = memo_get(path, MISSING) if path is not None else MISSING
    if got is not MISSING:
        return got
    ref = refine_plan(b, definition, regs, href, geometry_order) if plan else refine
    thin, md = [], None
    while len(thin) < THIN_PASSES:
        count("tier2 mesh")
        md = mesh_regions(m, regs, href, hmin=hmin, refine=ref, again=again[0],
                          thin=[x for sp in thin for x in thin_sized(sp, href)] or None, **kw)
        again[0] = True
        spots = thin_spots(md.mesh, href, raw=True)
        if not spots:
            break
        thin.append(spots)
    out = (thin, p2_dofs(md) if md is not None else 0)
    memo_put(path, out)
    return out


def _mesh_group_at(step_path, definition, group_caps: list, terminals: list[str], h: float, cuts=None, refine=None,
                   say=None, rule: str = "space", geometry_order: int = 1, thin=None, first=None):
    """Mesh a Tier 2 group and split its diaphragms: (MeshData, info) with info {regions, cuts, weights, warnings,
    dropped, t_mesh, volume_cad, refine, rule}. Steps (design 2.4-2.7): mesh with the terminal caps (caps inside one
    space embedded), split the labels / orient / wall cuts, drop pieces without a terminal, check. rule (RULES):
    "space" meshes as the per-space Tier 2 always did (refine None: its Sd pistons' edges only, space_refine); "whole"
    meshes curved tetrahedra
    (GEOMETRY_ORDER; straight: round port bores at BORE_CIRCLE elements per circle, bore_plan), refines by
    refine_plan (refine None). A driver terminal in a cut-out larger than Sd is an Sd piston in both rules
    (rule_pistons, B-057). The "whole" rule meshes with finer cells at thin gaps (B-185): the spots are the long slivers
    across a gap of up to THIN_PASSES meshes at the group's reference size (_thin_reference, B-282), sized for h
    (meshing.thin_sized), all on one build of the air. thin: the spots (raw sizes) given, no reference meshed;
    THIN_OWN: the spots found on the meshes at h itself, as before B-282, for a mesh of one fixed size (Tier 1's
    chamber mass job): no reference mesh, one mesh when the group has no thin gap. first (points, h_max): the cap's
    first guess (B-334, _cap_size): when cap_points, the estimate with the reference mesh's own count, puts the mesh
    at h over `points`, _CapFirst names the size whose count is within points / CAP_MARGIN, and nothing is meshed
    at h."""
    if rule not in RULES:
        raise ValueError(f"unknown Tier 2 mesh rule {rule!r}")
    from .built_air import opened
    from .fem_split import check_split, drop_isolated, split_diaphragms
    from .memo import count
    from .meshing import CurvedMapError, mesh_regions, thin_sized, thin_spots
    say = say or (lambda t: None)
    t0 = time.time()
    with opened(step_path, definition) as (m, b):        # block L: a Tier 1 run's build read back, else built
        by_caps = {}                                      # (two spaces can have the same surfaces: two sealed
        for r in b.regions:                               # chambers on the two sides of one driver)
            if not r["exterior"]:
                by_caps.setdefault(tuple(sorted(r["caps"])), []).append(r["name"])
        regs = []
        for caps in group_caps:
            k = tuple(sorted(caps))
            names_ = by_caps.get(k)
            if not names_:
                raise ValueError(f"no air space bounded by {', '.join(caps)} in the FEM build")
            if len(names_) > sum(tuple(sorted(c)) == k for c in group_caps):
                raise ValueError(f"air spaces {', '.join(names_)} are all bounded by {', '.join(caps)} only. Set them "
                                 "to Tier 2 together")
            regs.append(names_[sum(tuple(sorted(c)) == k for c in group_caps[:len(regs)])])
        if cuts is None:
            cuts = diaphragm_cuts(b, definition, regs)
        pistons = rule_pistons(b, terminals, rule)        # a cone of area Sd in a larger cut-out: an Sd piston
        planned = refine is None
        if refine is None:                                # (the space rule: its Sd pistons' edges only, B-057)
            refine = (refine_plan(b, definition, regs, h, geometry_order) if rule == "whole" else
                      space_refine(b, definition, regs, h, pistons))
        names = list(dict.fromkeys(terminal_cap(t)[0] for t in terminals))
        face_terms = [t for t in terminals if b.surfaces.get(terminal_cap(t)[0], {}).get("method") == "faces"]
        face_names = {terminal_cap(t)[0] for t in face_terms}
        face_names_t = set(face_terms)
        missing = [n for n in names if n not in m.caps and n not in face_names]
        if missing:
            raise ValueError(f"no surface {', '.join(missing)} to mesh")
        caps = [n for n in names if n in m.caps]
        inner = [n for n, c in cuts.items() if c.kind != "faces" and n in m.caps
                 and b.surfaces.get(n, {}).get("plus") == b.surfaces.get(n, {}).get("minus")]
        caps = [n for n in caps if n not in inner]
        caps += [n for n, c in cuts.items() if c.kind == "wall" and n in m.caps and n not in caps and n not in inner]
        fg, weights, face_axes = {}, {}, {}
        for t in face_terms:                              # a 3D-modelled diaphragm: its faces, weighted n_in . axis
            s, side = terminal_cap(t)
            e = definition.get(s)
            sp = (e.params.get("surface") or {}) if e is not None else {}
            if side is None:
                side = "front" if b.drivers.get(s, {}).get("front") in regs else "rear"
            fs_ = m.faces_side(sp[side])
            fg[t] = list(fs_["tags"])
            axis = np.asarray(fs_["normal"], float)       # into this side's air: the direction of its volume velocity
            weights[t] = _Along(axis)
            face_axes[t] = (axis, np.asarray(fs_["centre"], float))
        scaled = faces_scaled_terms(b, face_terms)       # B-155: a cone larger than Sd moves as Sd (faces_weights)
        for t, sd in pistons.items():
            weights[t] = piston_weights(b.surfaces[terminal_cap(t)[0]]["centre"], sd)
        hmin = max(min(h / 3, 0.006), 0.0015)
        bores = []
        if rule == "whole" and geometry_order == 1:       # straight cells: the bore's polygon must be fine
            hmin = min(hmin, HMIN_WHOLE)
            bores = bore_plan(b, definition, regs, h)
        kw = dict(curvature=CURVATURE[rule], caps=caps, walls=inner, face_groups=fg or None,
                  wall_refine=bores or None, geometry_order=geometry_order)
        again = [False]
        own = thin == THIN_OWN and rule == "whole"
        h_thin = h
        if thin is None and rule == "whole":              # B-185 / B-282: the thin-gap spots of the reference size
            vol_g = sum(r["volume"] for r in b.regions if r["name"] in regs)
            thin, n_ref = _thin_reference(step_path, definition, group_caps, terminals, m, b, regs, vol_g, planned,
                                          refine, geometry_order, hmin, kw, again)
            if n_ref > THIN_HEAVY:                        # B-315: mostly thin-gap cells, sized no finer than at the
                h_thin = max(h, THIN_REF_SHARE * max(vol_g, 1e-12) ** (1 / 3))   # reference size
            if first is not None:                         # B-334: the cap's first guess, before meshing at h
                href = THIN_REF_SHARE * max(vol_g, 1e-12) ** (1 / 3)

                def est(x):
                    return estimate_whole(b, definition, regs, x, 2, 0, geometry_order=geometry_order)["dofs"]
                pts = cap_points(est, href, n_ref, thin)
                if pts(h) > first[0]:
                    raise _CapFirst(min(capped_h(h, pts, first[0] / CAP_MARGIN), float(first[1])))
        thin = [] if thin == THIN_OWN else list(thin or [])
        while True:                                       # THIN_OWN: the spots found on this size's own mesh
            count("tier2 mesh")
            md = mesh_regions(m, regs, h, hmin=hmin, refine=refine, again=again[0],
                              thin=[(x, y, z, min(sz, h / 2)) for sp in thin for x, y, z, sz in thin_sized(sp, h_thin)]
                              or None, **kw)
            again[0] = True
            if not own or len(thin) >= THIN_PASSES:
                break
            spots = thin_spots(md.mesh, h, raw=True)
            if not spots:
                break
            thin.append(spots)
    if md.stats.get("flat", 0):
        n = int(md.stats["flat"])
        raise _FlatMesh(f"Mesh with {n} flat element{'s' if n != 1 else ''}")
    if md.stats.get("min_detj", 1.0) <= 0:
        raise _InvertedMesh("Curved mesh with inverted elements")
    t_mesh = time.time() - t0
    empty = [t for t in terminals if len(md.facets.get(t if t in face_names_t else terminal_cap(t)[0], ())) == 0]
    if empty or not terminals:                            # (before drop_isolated, which would drop the whole mesh)
        raise ValueError(f"no mesh facets on {', '.join(empty)}" if empty else f"{NO_OPENING} in the FEM group")
    split = {n: c for n, c in cuts.items() if c.kind in ("labels", "orient", "wall")}
    try:
        if split:
            md = split_diaphragms(md, split)
        md, dropped = drop_isolated(md, terminals)
        vol = sum(r["volume"] for r in b.regions if r["name"] in regs)
        warn = check_split(md, cuts, {n: b.surfaces[n]["area"] for n in split if n in b.surfaces}, vol)
        faces = {}
        for t, (axis, ctr) in face_axes.items():
            sd = float(b.drivers[terminal_cap(t)[0]].get("Sd") or 0)
            w_, faces[t] = faces_weights(md, t, weights[t], axis, ctr, sd if t in scaled else 0.0)
            if sd and t in scaled and FACES_AREA_WARN < faces[t]["area"] / sd - 1 <= FACES_AREA_REFUSE:
                weights[t] = w_
            else:
                faces[t]["how"] = "none"
        warn += _terminal_area_checks(md, b, terminals, weights, faces)
    except CurvedMapError as ex:                          # (the facet areas map points through the curved cells)
        raise _InvertedMesh(str(ex)) from ex
    _mesh_notes(say, warn, dropped)
    return md, dict(regions=regs, cuts=cuts, weights=weights or None, warnings=warn, dropped=dropped, t_mesh=t_mesh,
                    volume_cad=vol, refine=list(refine or []) + [("bore", *x) for x in bores]
                    + [("thin", len(sp), round(min(x[3] for x in sp), 6)) for sp in thin or []], rule=rule,
                    geometry_order=int(geometry_order), faces=faces or None)


def mesh_key(step_path, group_caps, terminals, h: float, refine=None, rule: str = "space",
             geometry_order: int | None = None) -> str:
    """The file name key of a group's pickled mesh: geometry, spaces, terminals, mesh size, refinement and rule; for
    the "whole" rule also WHOLE_VERSION and the geometry order meshed (a straight fallback is another mesh than the
    curved one with the same refinement)."""
    d = dict(g=geometry_signature(step_path), caps=[sorted(c) for c in group_caps], t=list(terminals),
             h=round(float(h), 6), r=[list(x) for x in refine or []], rule=rule)
    if rule == "whole":
        d.update(v=WHOLE_VERSION, o=int(GEOMETRY_ORDER["whole"] if geometry_order is None else geometry_order))
    blob = json.dumps(d, sort_keys=True, default=float)
    return hashlib.sha1(blob.encode()).hexdigest()[:20]


def solve_group(step_path, definition, group_caps: list, terminals: list[str], h: float, f, order: int = 2,
                air: Air = AIR, progress=None, stop=None, log=None, keep_field=None, cuts=None, refine=None,
                mesh_dir=None, rule: str = "space", method: str = "direct", tol: float | None = None,
                losses=None, cores: int | None = None, requested: int = 0, top: float | None = None,
                cap=None, free: float | None = None, need: float = 0.0) -> dict:
    """Mesh the spaces bounded by `group_caps` (each a list of surfaces, as Tier 1 names them), split the diaphragms
    with both sides inside (cuts: diaphragm_cuts by default) and sweep the FEM. rule: "space" (the per-space Tier 2:
    the mesh of step 1, refine None = space_refine) or "whole" (the whole-interior run: refine None = refine_plan,
    curved tetrahedra); Sd pistons in both (rule_pistons); a "whole" record has another cache key (cache_key(rule=)).
    mesh_dir: the split MeshData is pickled there as <mesh_key>.pkl (the measured mesh reused by the run and slices;
    rec["mesh_file"]). method / tol: nport_from_mesh's (SOLVERS; the app passes Tier2Settings.solver). losses: None
    (lossless, step 2), True (the definition's losses of the group, loss_spec without the Tier 1 model) or a loss_spec
    list; the record's "losses" is then the Log's line (loss_line). A component of several spaces: the record's
    "static_end_mass" {opening: kg/m^4} (static_end_masses, B-087), for the entry rule's case 5. top: the top of the
    range set when f runs on above it into the edge band (Tier2Settings.freqs / top, B-066), kept as the record's
    "top"; None: f's own top, no edge band. free, need: nport_from_mesh's memory check (B-343). The record's
    "mesh_read": the mesh was read from the memo, not made (B-353)."""
    say = log or (lambda t: None)
    if losses is True:
        losses = loss_spec(definition, group_caps)
    t0, h0 = time.time(), h

    def run(md, info):
        h = info.get("h", h0)                            # B-315: the size meshed (the cap's, _cap_size)
        ns = md.stats.get("straightened", 0)
        curved = (f", curved (det J ratio min {md.stats['min_detj']:.2f}"   # text-rule: not shown
                  + (f", {ns} folded tetrahedra made less curved" if ns else "") + ")") if "min_detj" in md.stats else ""
        say(f"mesh {h * 1e3:.0f} mm: {md.mesh.nelements} tetrahedra{curved}, quality min "
            f"{md.stats.get('qmin', 0):.2f} ({info['t_mesh']:.0f} s)")                # text-rule: not shown (debug)
        mesh_file = None
        if mesh_dir is not None:
            import os
            import pickle
            os.makedirs(mesh_dir, exist_ok=True)
            mesh_file = os.path.join(str(mesh_dir), mesh_key(step_path, group_caps, terminals, h, info["refine"], rule,
                                                             info.get("geometry_order")) + ".pkl")
            with open(mesh_file, "wb") as fh:
                pickle.dump(md, fh, protocol=pickle.HIGHEST_PROTOCOL)
        regs, text = None, None
        if losses is not None and losses is not False:
            regs, texts = resolve_losses(md, losses, info["regions"], group_caps)
            text = loss_line(texts)
            say(text)
        rec = nport_from_mesh(md, terminals, f, order, air, progress, stop, keep_field, info["weights"], say,
                              method=method, tol=tol, losses=regs, cores=cores, requested=requested, free=free,
                              need=need)
        if mesh_file:
            rec["mesh_file"] = mesh_file
        if text is not None:
            rec["losses"] = text
        if len(info["regions"]) > 1 and len(rec["f"]):  # B-087: the openings' static end masses, each space alone
            drv = {x.name for x in definition.driver_like()}   # (not drivers, not mouths: no Tier 1 line ends
            roles = definition.surface_roles()                 # there)
            ends = [t for t in terminals if terminal_cap(t)[0] not in drv and roles.get(terminal_cap(t)[0]) != "mouth"]
            if ends:
                rec["static_end_mass"] = static_end_masses(md, ends, order, air)
        return rec
    md, info, rec = _mesh_group(step_path, definition, group_caps, terminals, h, cuts, refine, say, rule, then=run,
                                cap=cap)
    if "h_asked" in info:                                # B-315: meshed coarser to stay under the cap
        rec.update(h_asked=float(info["h_asked"]), cap=int(cap[0]), cap_over=int(info.get("cap_over", 0)))
    rec.update(h=float(info.get("h", h)), t_mesh=float(info["t_mesh"]) + float(info.get("t_cap", 0.0)), seconds=float(time.time() - t0), complete=len(rec["f"]) == len(f),
               checks=list(info["warnings"]), dropped=[float(x) for x in info["dropped"]],
               cuts={n: c.kind for n, c in info["cuts"].items()}, rule=rule, mesh_read=bool(info.get("read")))
    if top is not None and len(rec["f"]) and float(top) < float(np.max(rec["f"])) * (1 - 1e-9):
        rec["top"] = float(top)
    return rec


# The confirm popup's measurement (design 7) in two steps, so the popup has the meshed DOFs within seconds and a large
# component never runs a long or memory-heavy factorisation before Run. Step 1 (measure_mesh): mesh and split as the run
# will, the P2 DOFs, and the P1 factorisation of the same mesh as a proxy of the P2 fill (P1 has about 1/8 of the DOFs:
# Bandpass_box whole rule 12759 P1 DOFs, 0.46 s). Step 2 (measure_factor): the real P2 factorisation, only when the
# predicted time is within the budget and the predicted LU memory within the limit. Container, one BLAS thread, whole
# rule, Sealed_box / TH_box / Bandpass_box (ports as air and as Tier 1 lines), P2 3271-92240 DOFs at load 4-9:
# LU(P2) / LU(P1) 18.2-24.6. Time model refitted (13.11, test_v92 T1) on the curved whole-rule meshes with the real
# factorisation of the lossless operator (fem.Interior.real; LU bytes 12 per entry): FINAL Air 1+4+5 (36032 DOFs, 149 MB,
# 2.22 s), FINAL Air 2+3 (14 MB, 0.24 s), PHstandard (281 MB, 12.1 s), 6x6.5 (230 MB, 6.5 s), 12x8porthorn (39 / 45 MB,
# 0.43 / 0.90 s), COMPOUND1 (16 MB, 0.14 s): seconds = k (LU MB)^e, free fit e 1.34, k 0.0043, every case within 0.55-1.6x.
# (Before: k 0.004, e 1.5, complex, fitted on straight meshes with dense bores: 2.3-3.3x too pessimistic on curved ones.)
LU_P2_PER_P1 = 22.0                    # LU bytes of P2 over P1 on the same mesh
FACTOR_K = 0.0042                      # s per (LU MB)^FACTOR_EXP, this container (the window refits it per computer)
FACTOR_EXP = 1.35
P1_PROXY_MAX = 150_000                 # P1 DOFs above this: no proxy factorisation; LU from the DOFs (lu_from_dofs)
P1_PROXY_BUDGET = 4.0                  # the proxy only when its own factorisation is predicted within this x the
#                                        popup's budget (factor_seconds of lu_from_dofs / LU_P2_PER_P1: conservative,
#                                        Bandpass_box P1 0.46 s measured against 2.8 s predicted) and its LU within
#                                        the memory limit; else LU and time from the DOFs alone
# A lossy run (Tier2Settings.losses, step 3) factorises the complex operator: the same fill, 20 against 12 bytes per
# entry, and about 1.9x the time (container, one BLAS thread, P2, factorisation at 300 Hz, 16.11: box with a wall patch
# 5125 DOFs 0.212 / 0.410 s 1.93x, two chambers 11976 DOFs 0.816 / 1.562 s 1.91x). The popup times the complex
# factorisation itself (measure_factor(lossy=True)); these factors scale only the predicted values (the P1 proxy, the
# formula before meshing).
COMPLEX_LU = 20.0 / 12.0
COMPLEX_TIME = 1.9
LU_BYTES_PER_DOF = 12e3                # P2 whole rule at 1e5 DOFs, real LU (Bandpass_box straight 11.3 kB at 92k), growing
#                                        as DOFs^(1/3); conservative for the curved rule (FINAL 4.1 kB at 36k)


def p2_dofs(md) -> int:
    """P2 DOFs of a tetrahedral mesh without building the basis: vertices + edges (a curved MeshTet2 holds its mid-edge
    nodes in p too: its vertices are nvertices)."""
    m = md.mesh
    return int(m.nvertices + m.edges.shape[1]) if m.dim() == 3 else int(m.nvertices + m.facets.shape[1])


def factor_seconds(lu_bytes: float, k: float | None = None, lib: str | None = None) -> float:
    """Predicted seconds of one factorisation with this solver memory (k: this computer's, the solver's own by default;
    lib: "PARDISO" / "SuperLU", default the solver this process expects, solver_model)."""
    m = solver_model(lib)
    return float((k or m["k"]) * (max(lu_bytes, 0.0) / 1e6) ** m["exp"])


def lu_from_dofs(dofs: float, lib: str | None = None) -> float:
    """Solver memory of a P2 whole-rule mesh from its DOFs alone (no mesh): bytes_per_dof x DOFs x (DOFs / 1e5)^(1/3)
    (SuperLU, its L + U: Bandpass_box 20178 / 50729 / 92240 DOFs: 304 / 991 / 1744 MB measured, 234 / 794 / 1798 MB
    here; PARDISO: its peak report, solver_model)."""
    return float(solver_model(lib)["bytes_per_dof"] * dofs * (max(dofs, 1.0) / 1e5) ** (1 / 3))


BORE_TETS = 13.0                       # tetrahedra per (bore volume / cell^3) in a bore_plan bore (Bandpass_box: 13.2)
RIM_TETS = 80.0                        # tetrahedra per (r / cell)^3 round a refined rim, or both ends of a bore together
DOFS_PER_TET_GRADED = 1.5              # P2 DOFs per tetrahedron of a graded mesh (measured 1.51-1.54; uniform 1.87)
# Curved geometry (the rule), B-076 recalibrated 18.11 on the public models' curved P2 meshes (Sealed_box, Ported_Box,
# TL_box, Bandpass_box, FLH_basic, TH_box, Two_driver_line; auto h at 500, 1000 and 2000 Hz: 26 meshes, h 29-98 mm).
# The old count (20 tets per V / h^3, drivers left out) was 0.6-1.55x the meshed DOFs at h = V^(1/3) / 5 and 3-4x high
# at 1000-2000 Hz; TH3 (a tapped horn, the driver split) 2.4x low. Now, tetrahedra:
# - the uniform part WHOLE_TETS_V V / h^3 + WHOLE_TETS_S V^(2/3) / h^2 (a space a few cells across is mostly its
#   wall layer);
# - each driver side refined (a/2 within 1.5 a, growing to h over 4 h, meshing._refine): DRIVER_TETS x the integral of
#   (1 / cell^3 - 1 / h^3) over the air within reach of that side of the diaphragm (driver_tets);
# - the rims of refine_plan (port_end_refine, cells s within s of the rim, growing to h at a slope of 1/2: about
#   K L (1 - s/h)^2 / s tetrahedra): K RIM_TETS_BORE for a round port end whose bore is air in the component (air on
#   both sides of the rim), RIM_TETS_OPEN for the end of a bore run as a Tier 1 line, RIM_TETS_FLAT for a slot or a
#   rectangular end.
# Fitted on the tetrahedra by relative least squares: all 26 within -24 / +23 %.
WHOLE_TETS_V = 3.1                     # tetrahedra per V / h^3 of a curved whole-rule component
WHOLE_TETS_S = 30.0                    # ... and per V^(2/3) / h^2
DRIVER_TETS = 2.5                      # x the refined integral of a driver side (driver_tets)
RIM_TETS_BORE = 210.0                  # K of a round port end whose bore is air in the component
RIM_TETS_OPEN = 150.0                  # K of a round port end whose bore is not in the component (a Tier 1 line's end)
RIM_TETS_FLAT = 100.0                  # K of a slot or rectangular port end
DOFS_PER_TET_WHOLE = 1.8               # P2 DOFs per tetrahedron of the uniform part and the drivers (measured 1.73-1.91)
DOFS_PER_TET_RIM = 1.6                 # P2 DOFs per tetrahedron of the refined rims (curved meshes: 1.57-1.70)
PER_F_PER_FACTOR = 1.1                 # seconds per frequency = this x one factorisation (the solves, the field kept)
# The reduced model's time (tier2_rom): expected_factorisations (ROM_EXPECTED, more for a band with many cavity modes),
# each with its Krylov solves (ROM_PER_FACTOR x the factorisation), plus the residual checks at every frequency
# (sparse products and V y: about ROM_CHECK_S per frequency, DOF and terminal, per check; checks = factorisations - 2).
# Calibrated in test_v92 F1 on FINAL Air 1 + 4 + 5 (36032 DOFs, 3 terminals, 203 frequencies): 2.59 s per factorisation with its
# Krylov solves against 2.2-2.5 s for the factorisation alone; residual checks 1.9 s for 2 checks (4.3e-8; the mid
# chamber 8e-8).
ROM_PER_FACTOR = 1.15
ROM_CHECK_S = 1.4e-7               # (the explicit check's, SOLIDWAVES_ROM_CHECK=full or a factor too large for its memory;
#                                    B-332, VM uplink 9: TH18 at 20 and 15 mm, 1.38e-7 and 1.47e-7, before 6e-8)
# 2c (19.11): the check in the reduced space (tier2_rom.Residual) costs a QR of its columns, grown over the greedy.
# B-332, VM uplink 10 (7.12): ROM_QR_S x mesh points x columns x (columns + ROM_QR_KNEE), columns = terminals + operator
# matrices x the expected basis columns (2 lossless; lossy 2 + the loss terms, loss_terms: the walls' thermal and viscous
# terms, a stuffed space's density and compliance). Fitted on the VM's 15 groups with the fast check: 6x6.5's 1983
# columns 17.7 s (17.6 s), the linear rule before 6.0 s. Before, the estimate counted 3 matrices lossy, not 4.
# B-332, VM uplink 10, 8.12 (the fast check on every group, B-353): fitted again on one group alone, ROM_QR_S 4.7e-11
# (TH18, Othorn, C2E and Skhorn's Air 3 at 28 threads: 3.7e-11-5.5e-11); with several groups at once the check and the
# rest of the sweep take longer, ROM_SHARED (Skhorn's ports groups, 3 at once: 7.8e-11-8.5e-11). 7.0e-11 before, both
# mixed in one rate.
ROM_QR_S = 4.7e-11
ROM_QR_KNEE = 490.0
ROM_KEPT = 0.82                        # the basis columns kept against blocks x terminals x the expected points:
#                                        deflation drops the rest (VM uplink 10, 7.12 and 8.12, 26 groups: 0.46-1.26
#                                        of the expected points' columns, median 0.83; 0.65 before, against the run's
#                                        own points). The check's time only: its memory and V's count every column
ROM_POINT_S = 4.5e-5                   # B-332, 8.12: the reduced sweep's seconds per mesh point besides its
#                                        expansion points and check (assembly, set-up, projection, the field), one
#                                        group alone (VM: 3.8e-5-4.7e-5 on 5 groups; ASSEMBLY_S 4e-5 before)
ROM_SOLVE_S = 7.7e-11                  # B-332, 8.12: an expansion point's Krylov solves besides its factorisation,
#                                        s per byte of the solver's memory and Krylov column (rom_blocks x
#                                        terminals), times the share (run_share). The solves stream the factor: 3
#                                        groups at once on 9 threads each took 3 times one group's on 28 (VM, 9
#                                        groups: 6.5e-11-8.1e-11). PARDISO; before, rom_per (2.6) x the
#                                        factorisation: on 28 threads the factorisation is fast, the solves are not
#                                        (Skhorn's Air 1 9 s against 20 s)
ROM_SHARED = 0.33                      # B-332, 8.12: the point and check time x (1 + ROM_SHARED (share - 1)) with
#                                        several groups at once (Skhorn's ports groups, share 3: 1.6 and 1.8 times)
# B-332, VM uplink 10: the full check (a factor above its memory, B-353) costs ROM_FULL_S per check, frequency, mesh point
# and operator matrix, lossy (half lossless): Skhorn's Air 3 1.07e-7 and 1.05e-7, TH18 at 20 mm 1.78e-7, C2E with
# stuffing, 13 matrices, 1.82e-7. Before, the popup priced it only when the estimate's own count of 3 matrices put the
# factor above 1 GB: on the VM the estimate said the fast check, the run took the full one, 37-47 s unpriced.
ROM_FULL_S = 1.4e-7
# PARDISO (engine/sparse_solve.py, 19.11): memory = PARDISO's own peak report (iparm 15-17), time = one numerical
# factorisation (the analysis is done once per mesh: 0.4-0.5 s on 37k DOFs, in the measurement's analysis_s). MKL
# 2026.0, one thread, P2 whole rule, auto h for 500 Hz, this container at load 2-3; fitted on Sealed_box, TL_box,
# Ported_Box, Bandpass_box, FINAL_161126's two groups and 6x6.5 (3271-40649 DOFs, 5.9-98 MB): seconds = k MB^exp
# within 0.9-1.1x (SuperLU on the same matrices: 12-21x slower, 1.5-2.4x the memory).
PARDISO_K = 7.1e-4                     # s per (peak MB)^PARDISO_EXP
PARDISO_EXP = 1.25
PARDISO_P2_PER_P1 = 12.0               # PARDISO's peak of P2 over the P1 proxy's on the same mesh (9.2-13.4, more on
#                                        larger meshes)
PARDISO_BYTES_PER_DOF = 3.5e3          # peak bytes per P2 DOF at 1e5 DOFs (lu_from_dofs; FINAL 3.0, Bandpass 3.7 kB)
PARDISO_COMPLEX_MEM = 1.7              # complex symmetric (lossy) against real symmetric: peak memory (1.64-1.75) ...
PARDISO_COMPLEX_TIME = 2.1             # ... and time (1.9-2.3)
PARDISO_PER_F = 1.2                    # the direct sweep's seconds per frequency over one factorisation (1.14-1.34)
PARDISO_ROM_PER = 2.6                  # the reduced model's seconds per expansion point with its Krylov solves over one
#                                        factorisation (2.2-2.6 from 37k DOFs; 3-4.4 on the small ones, under 0.1 s)
PARDISO_MIN_MB = 5.0                   # timings below this peak are overhead: not kept per computer
ASSEMBLY_S = 4e-5                      # s per DOF to assemble K, M and the terminals (fem.Interior) before the sweep:
#                                        2c (19.11, facet points from their facet coordinates): 31-38 us on the public
#                                        models, 40 us on FINAL, 54 us on 6x6.5 (before 38-53, 84, 71); next to PARDISO
#                                        it counts
SOLVER_MODEL = {
    "SuperLU": dict(k=FACTOR_K, exp=FACTOR_EXP, p2_per_p1=LU_P2_PER_P1, bytes_per_dof=LU_BYTES_PER_DOF,
                    complex_lu=COMPLEX_LU, complex_time=COMPLEX_TIME, per_f=PER_F_PER_FACTOR, rom_per=ROM_PER_FACTOR,
                    min_mb=20.0),
    "PARDISO": dict(k=PARDISO_K, exp=PARDISO_EXP, p2_per_p1=PARDISO_P2_PER_P1, bytes_per_dof=PARDISO_BYTES_PER_DOF,
                    complex_lu=PARDISO_COMPLEX_MEM, complex_time=PARDISO_COMPLEX_TIME, per_f=PARDISO_PER_F,
                    rom_per=PARDISO_ROM_PER, min_mb=PARDISO_MIN_MB),
}


def solver_model(lib: str | None = None) -> dict:
    """The cost model of a sparse solver ("PARDISO" / "SuperLU"; None: the one this process expects,
    sparse_solve.expected_solver, without loading MKL): k, exp (seconds = k MB^exp), p2_per_p1 (P2 over the P1 proxy's
    memory), bytes_per_dof (lu_from_dofs), complex_lu / complex_time (a lossy run against a lossless one), per_f
    (seconds per frequency of the direct sweep over one factorisation), rom_per (the reduced model's per expansion
    point with its Krylov solves), min_mb (smaller timings are overhead: not kept per computer)."""
    from .sparse_solve import expected_solver
    return SOLVER_MODEL.get(lib or expected_solver(), SOLVER_MODEL["SuperLU"])


def sweep_seconds(factor_s: float, n: int, solver: str = "direct", dofs: float = 0.0, nterm: int = 1,
                  volume: float = 0.0, f_lo: float = 0.0, f_hi: float = 0.0, c: float | None = None,
                  lossy: bool = False, lib: str | None = None, lu_bytes: float = 0.0, cores: int | None = None,
                  free: float | None = None, rom: dict | None = None, terms: int | None = None,
                  check_room: float | None = None, share: float = 1.0) -> dict:
    """Predicted seconds of one component's FEM sweep after meshing, from the seconds of one factorisation: the
    assembly (ASSEMBLY_S x DOFs), then "direct" n x per_f x factor_s; "reduced" (n > 2)
    tier2_rom.expected_factorisations (the volume m^3 and the band f_lo-f_hi give the cavity modes to resolve) with
    their Krylov solves plus the residual checks. {seconds, per_f
    (seconds / n), factorisations, basis_bytes (the reduced model's V: 8 B x DOFs x the columns of the expected points;
    0 for direct)}. lossy: factor_s is the complex factorisation's; the reduced basis holds the real and imaginary
    parts of each complex Krylov block (twice the columns, tier2_rom.ReducedLossy), the residual checks are complex
    (2x). lib: the sparse solver (solver_model: per_f and rom_per; PARDISO's solves weigh more against its fast
    factorisation than SuperLU's). A direct sweep goes over several processes when it saves time (tier2_sweep.workers:
    cores, the free memory, the factor's lu_bytes, or the estimate from the mesh points): "processes" says how many,
    and each holds its own factor (the popup's peak memory). rom: this computer's reduced-model rates learned from its
    runs (rom_rates, ROM_RATES: "point_one", "qr_one", "full", "solve"), each replacing the default it names (B-332).
    terms: a lossy group's loss terms (loss_terms; None: the walls' WALL_TERMS). check_room: the bytes the check's
    factor may take (check_room, reduced_check_room); a factor above it takes the full check (B-353), "check_kind" says
    which. share: the run's cores over the group's threads (run_share), the groups that run at once: the Krylov solves
    x share (ROM_SOLVE_S), the rest and the fast check x (1 + ROM_SHARED (share - 1))."""
    from .tier2_rom import expected_factorisations, rom_blocks
    n = max(int(n), 1)
    m = solver_model(lib)
    asm = ASSEMBLY_S * float(dofs)
    if solver != "reduced" or n <= 2:
        from . import tier2_sweep as TS
        per = m["per_f"] * factor_s
        peak = float(lu_bytes) or float(dofs) * 8e3 * (2 if lossy else 1)
        w = TS.workers(n - 1, per, peak, cores=cores, free=free) if n > 2 else 1
        sweep = per + (n - 1) * per / w + (TS.SWEEP_START if w > 1 else 0.0)
        s = asm + sweep
        return dict(seconds=float(s), per_f=float(s / n), factorisations=n, basis_bytes=0.0, check_bytes=0.0,
                    processes=int(w))
    from .tier2_rom import check_peak
    nt = max(int(nterm), 1)
    k = expected_factorisations(volume, f_lo, f_hi, nt, AIR.c if c is None else c)
    x = 2.0 if lossy else 1.0
    cols = int(x * rom_blocks(nt) * nt * k)
    nm = 2 + (int(terms if terms is not None else WALL_TERMS) if lossy else 0)   # the operator's matrices
    qc = nt + nm * cols                                  # the check's columns (tier2_rom.Residual)
    q_bytes = check_peak(dofs, nt, nm, cols, int(math.ceil(cols / k)))
    rom = rom or {}
    sh = max(float(share or 1.0), 1.0)
    g = 1.0 + ROM_SHARED * (sh - 1.0)                    # B-332: several groups at once
    kind = "fast" if check_room is None or q_bytes <= float(check_room) else "full"
    if kind == "fast":
        qk = nt + nm * cols * ROM_KEPT
        check = float(rom.get("qr_one") or ROM_QR_S) * dofs * qk * (qk + ROM_QR_KNEE) * g
    else:                                                # B-353: the factor above its memory, the full check
        check, q_bytes = float(rom.get("full") or ROM_FULL_S) * full_cells(max(k - 2, 1), n, dofs, nm, lossy), 0.0
    asm = float(rom.get("point_one") or ROM_POINT_S) * float(dofs) * g   # B-332: besides its solves and check
    if rom.get("solve") or m is SOLVER_MODEL["PARDISO"]:   # B-332: the Krylov solves stream the factor (its bytes)
        lu = float(lu_bytes) or lu_from_dofs(dofs, lib) * (m["complex_lu"] if lossy else 1.0)
        per = factor_s + float(rom.get("solve") or ROM_SOLVE_S) * lu * rom_blocks(nt) * nt * sh
    else:
        per = m["rom_per"] * factor_s
    s = asm + k * per + check
    return dict(seconds=float(s), per_f=float(s / n), factorisations=k, basis_bytes=float(8.0 * dofs * cols),
                check_bytes=float(q_bytes), processes=1, check_kind=kind, check_s=float(check))


WALL_TERMS = 2                         # a lossy group's wall terms: thermal and viscous (fem.Interior.affine_terms)


def full_cells(checks: int, n: int, dofs: float, nmats: int, lossy: bool = True) -> float:
    """The full check's size, ROM_FULL_S's cells: checks x frequencies x mesh points x operator matrices, half
    lossless (real vectors)."""
    return float(checks) * float(n) * float(dofs) * float(nmats) * (1.0 if lossy else 0.5)


def loss_terms(definition, group_caps) -> int:
    """B-332: the loss terms of a lossy group's operator (fem.Interior.affine_terms) from its losses (loss_spec): the
    walls' WALL_TERMS, a stuffed space's compliance and, filled, its density, a QB space's one. C2E with five spaces
    stuffed on the VM: 11."""
    n = WALL_TERMS
    for e in loss_spec(definition, group_caps):
        if e.get("stuffing"):
            n += 1 + int(float(e.get("fill", 1.0)) >= 1.0)
        elif e.get("QB"):
            n += 1
    return int(n)


def reduced_check_room(dofs: float, lossy: bool, lib: str | None, lu: float, basis: float,
                       free: float | None = None) -> float:
    """B-353: the popup's check_room of a group: the run's memory budget of the free memory (free: the plan's, else
    now), by the group memory rule."""
    from .compute import memory_budget
    if not free:
        from .extract_jobs import available_memory
        free = available_memory()
    return check_room(dofs, not lossy, lib, lu=lu, basis=basis, budget=memory_budget(free))


# B-332 (VM uplink 9, 5.12): the reduced model's time besides its factorisations does not scale with the solver's
# threads (its Krylov solves, projection, QR and check run on one BLAS thread). rom_per, fitted on one thread, scaled a
# factorisation timed on 28 threads: Skhorn's groups read 2-3 times low. Each run record holds t_factor (the mean
# seconds per expansion point with its Krylov solves), t_check, check_cols and sweep_s, so a computer learns its rates
# from its own runs (rom_samples, into its timing file; rom_rates reads them), each as one group alone (the share
# taken out, run_share): "point_one", the sweep's seconds per mesh point besides its expansion points and check
# (assembly, set-up, the field); "qr_one", the fast check's (ROM_QR_S's cells); "full", the full check's (full_cells);
# "solve", seconds per byte of the solver's memory and Krylov column besides the factorisation (ROM_SOLVE_S), from a run
# whose popup timed its factorisation on the run's threads (measure_threads).
ROM_RATES = ("point_one", "qr_one", "full", "solve")   # B-332, 8.12: "point", "qr" and "krylov" before, with the
#                                                        groups at once mixed in: a timing file's old samples are left


def run_share(threads, cores: float | None = None) -> float:
    """B-332: the groups a run solves at once, as one group's solver threads give it: the run's cores (cores, else
    compute.cores) over the threads, at least 1; 1 without threads."""
    th = int(threads) if isinstance(threads, (int, float)) else _run_threads(dict(threads=threads))
    if not th:
        return 1.0
    if not cores:
        from .compute import cores as run_cores
        cores = run_cores()
    return max(float(cores) / float(th), 1.0)


def rom_kind(part: str, lib: str | None = None) -> str:
    """The timing file's kind of a learned reduced-model rate (ROM_RATES) for the solver lib."""
    return f"tier2_{'superlu' if (lib or 'PARDISO') == 'SuperLU' else 'pardiso'}_rom_{part}"


def _run_threads(rec: dict) -> int:
    th = rec.get("threads") or []
    th = [int(x) for x in (th if isinstance(th, (list, tuple)) else [th]) if x]
    return min(th) if th else 0


def rom_samples(rec: dict, mrec: dict | None = None, cores: float | None = None) -> list[dict]:
    """A reduced-model run record's learned rates as timing samples [dict(kind, cells, seconds)] (rate = seconds /
    cells), each as one group alone: the run's share (run_share of the record's threads over cores, else mrec's
    "cores", else compute.cores) taken out of its cells. point_one and the check from the record alone, solve when the
    popup's measurement mrec timed the factorisation on the run's threads (its "threads" the record's fewest), per
    byte of its solver memory and Krylov column. [] for a direct or stopped run."""
    if rec.get("method") != "reduced" or not rec.get("t_factor") or not rec.get("ndof"):
        return []
    n, k = float(rec["ndof"]), int(rec.get("factorisations") or len(rec.get("points") or []))
    lib = lib_of(rec)
    tf, tc, sw = float(rec["t_factor"]), float(rec.get("t_check", 0.0) or 0.0), float(rec.get("sweep_s", 0.0) or 0.0)
    m = mrec or {}
    th = _run_threads(rec)
    sh = run_share(th, cores or m.get("cores")) if th else 1.0
    g = 1.0 + ROM_SHARED * (sh - 1.0)
    out = []
    rest = sw - k * tf - tc
    if k > 0 and rest > 0:
        out.append(dict(kind=rom_kind("point_one", lib), cells=n * g, seconds=rest))
    cc = float(rec.get("check_cols") or 0)
    if tc > 0 and cc > 0:
        out.append(dict(kind=rom_kind("qr_one", lib), cells=n * cc * (cc + ROM_QR_KNEE) * g, seconds=tc))
    elif tc > 0 and len(rec.get("f", [])):              # B-332: the full check (B-353), learned too
        lossy = bool(rec.get("lossy"))
        nm = int(rec.get("check_mats") or (2 + len(rec.get("terms") or []) if lossy else 2))
        runs = int(rec.get("check_runs") or max(len(rec.get("points") or []) - 2, 1))
        out.append(dict(kind=rom_kind("full", lib), cells=full_cells(runs, len(rec["f"]), n, nm, lossy), seconds=tc))
    if (m.get("factored") and th and int(m.get("threads") or 0) == th and bool(m.get("lossy")) == bool(rec.get("lossy"))
            and float(m.get("factor_s", 0.0)) < tf and float(m.get("lu_bytes", 0) or 0) > 0):
        from .tier2_rom import rom_blocks
        nt = max(len(rec.get("terminals") or []), 1)
        out.append(dict(kind=rom_kind("solve", lib), cells=float(m["lu_bytes"]) * rom_blocks(nt) * nt * sh,
                        seconds=tf - float(m["factor_s"])))
    return out


def rom_rates(data: dict, lib: str | None = None) -> dict:
    """This computer's learned reduced-model rates from its timing file's data (rom_samples): the median of seconds /
    cells per rate of ROM_RATES that has samples; {} before the first run."""
    out = {}
    for part in ROM_RATES:
        r = [x["seconds"] / x["cells"] for x in data.get(rom_kind(part, lib), [])
             if x.get("cells", 0) > 0 and x.get("seconds", 0) > 0]
        if r:
            out[part] = float(np.median(r))
    return out


def planned_sweep(factor_s: float, n: int, solver: str, dofs: float, nterm: int, volume: float, f_lo: float,
                  f_hi: float, lossy: bool = False, lib: str | None = None, lu_bytes: float = 0.0,
                  free: float | None = None, rom: dict | None = None, terms: int | None = None,
                  share: float = 1.0) -> dict:
    """sweep_seconds with the check the run will take (B-353, B-332): the fast check when its factor fits the group's
    check_room of the run's memory budget (free: the plan's free memory, else now), else the full check, priced.
    share: the groups at once (run_share)."""
    a = (factor_s, n, solver, dofs, nterm, volume, f_lo, f_hi)
    k = dict(lossy=lossy, lib=lib, lu_bytes=lu_bytes, free=free, rom=rom, terms=terms, share=share)
    sw = sweep_seconds(*a, **k)
    if sw.get("check_bytes"):
        room = reduced_check_room(dofs, lossy, lib, lu_bytes, float(sw["basis_bytes"]), free)
        if sw["check_bytes"] > room:
            sw = sweep_seconds(*a, check_room=room, **k)
    return sw


def group_estimate(rec: dict, n: int, solver: str = "direct", nterm: int = 1, volume: float = 0.0,
                   f_lo: float = 0.0, f_hi: float = 0.0, lossy: bool | None = None, rom: dict | None = None,
                   free: float | None = None, terms: int | None = None) -> dict:
    """B-332, B-343: a measured group's run as the popup row, the run's schedule, the Log's "Est. time was" and the
    popup's thread count all count it. rec: the popup's measurement (dofs, lu_bytes, factor_s, or per_f = factor_s x
    PER_F_PER_FACTOR as the window keeps it, analysis_s, mesh_s, mesh_kept, solver). {seconds: meshing as the run
    spends it, the analysis and the sweep (sweep_seconds); per_f; factorisations; basis and check (the reduced model's
    bytes); memory: the group's need, solver_memory; processes; check_kind: "fast" or "full" (planned_sweep)}. terms:
    the group's loss terms (loss_terms). B-332: the groups at once from the threads the popup timed the solve on
    (rec's "threads" and "cores", run_share)."""
    lossy = bool(rec.get("lossy")) if lossy is None else bool(lossy)
    fs = float(rec["per_f"]) / PER_F_PER_FACTOR if rec.get("per_f") else float(rec.get("factor_s", 0.0) or 0.0)
    lib = lib_of(rec)
    dofs = float(rec.get("dofs", 0) or 0)
    lu = float(rec.get("lu_bytes", 0) or 0)
    sh = run_share(rec.get("threads"), rec.get("cores")) if rec.get("threads") else 1.0
    sw = planned_sweep(fs, n, solver, dofs, nterm, volume, f_lo, f_hi, lossy=lossy, lib=lib, lu_bytes=lu, free=free,
                       rom=rom, terms=terms, share=sh)
    basis = float(sw["basis_bytes"]) + float(sw["check_bytes"])
    return dict(seconds=run_mesh_seconds(rec) + float(rec.get("analysis_s", 0.0) or 0.0) + float(sw["seconds"]),
                per_f=float(sw["per_f"]), factorisations=int(sw["factorisations"]), basis=float(sw["basis_bytes"]),
                check=float(sw["check_bytes"]), processes=int(sw.get("processes", 1)),
                memory=solver_memory(dofs, not lossy, lib, lu=lu, basis=basis), check_kind=sw.get("check_kind", ""),
                sweep=float(sw["seconds"]))


def measure_threads(jobs: list, recs: dict, others: list | None = None) -> int:
    """B-332: the solver threads the run will give each FEM group, for the popup's timed solve: the run's cores
    (compute.cores, Settings > Parallel processes) over the groups it runs at once (group_schedule of each measured
    group's group_estimate, jobs' "n", "solver", "volume", "f_lo", "f_hi", "free", "workers"; others: [seconds,
    memory] of groups measured before). The worker gives each group total // workers (worker)."""
    from .compute import cores as run_cores
    times, mems = [], []
    for j in jobs:
        r = recs.get(j["key"]) or {}
        if not r or "error" in r or not r.get("dofs"):
            continue
        e = group_estimate(r, int(j.get("n") or len(j.get("f", [])) or 1), j.get("solver", "direct"),
                           len(j.get("terminals", [])) or 1, float(j.get("volume", 0.0) or 0.0),
                           float(j.get("f_lo", 0.0) or 0.0), float(j.get("f_hi", 0.0) or 0.0), rom=j.get("rom"),
                           free=j.get("free"), terms=j.get("loss_terms"))
        times.append(e["seconds"])
        mems.append(e["memory"] - GROUP_MEMORY)
    for t, m in (others or []):
        times.append(float(t))
        mems.append(float(m) - GROUP_MEMORY)
    req = max((int(j.get("workers", 0) or 0) for j in jobs), default=0)
    free = next((j.get("free") for j in jobs if j.get("free")), None)
    w = int(group_schedule(times, mems, requested=req, free=free)["workers"]) if times else 1
    return max(run_cores(req) // max(w, 1), 1)


def rim_length(c: dict) -> float:
    """The rim length (m) of a port end, slot or opening: pi d of a round one (end_size), else its perimeter from
    _dims (2 (long + short))."""
    d, rnd = end_size(c)
    if rnd:
        return float(np.pi * d)
    _A, lo, sh = _dims(c)
    return float(2 * (lo + sh))


def _bore_ends(build, definition, group) -> set:
    """The port ends of a group whose bore (the space bounded by both ends) is in the group."""
    from .definition import PORT_ENDS, port_end
    g = set(group)
    out = set()
    for e in definition.of_kind("port"):
        ends = {port_end(e.name, k) for k in PORT_ENDS}
        if any(r["name"] in g and not r["exterior"] and ends <= set(r["caps"]) for r in build.regions):
            out |= ends
    return out


def rim_tets(build, definition, group, h: float) -> float:
    """The refined tetrahedra of a curved whole-rule component above its uniform count: K L (1 - s/h)^2 / s per rim
    entry of refine_plan (RIM_TETS_BORE, RIM_TETS_OPEN or RIM_TETS_FLAT by its shape and where its bore is)."""
    bores = None
    n = 0.0
    for x in refine_plan(build, definition, group, h, 2):
        if len(x) < 4:                                   # (a driver: driver_tets)
            continue
        if bores is None:
            bores = _bore_ends(build, definition, group)
        s = float(x[1])
        c = build.surfaces[x[0]]
        k = RIM_TETS_FLAT if not end_size(c)[1] else RIM_TETS_BORE if x[0] in bores else RIM_TETS_OPEN
        n += k * rim_length(c) * (1 - s / h) ** 2 / s
    return n


def side_integral(a: float, s: float, reach: float, h: float, vmax: float, grow: float = 4.0) -> float:
    """The integral of (1 / cell^3 - 1 / h^3) (m^-3 x m^3) over the air on one side of a diaphragm of equivalent radius
    a refined as meshing._refine does it: cells s within `reach` of the disc, growing linearly to h over grow x h. The
    shells of the one-sided neighbourhood of a disc (Steiner: pi a^2 + pi^2 a r + 2 pi r^2 per unit r) are summed until
    their volume reaches vmax (the space's air on that side)."""
    if s >= h or vmax <= 0:
        return 0.0
    r = np.linspace(0.0, reach + grow * h, 800)
    dr = r[1] - r[0]
    dV = (np.pi * a * a + np.pi ** 2 * a * r + 2 * np.pi * r * r) * dr
    size = np.where(r < reach, s, s + (h - s) * np.clip((r - reach) / (grow * h), 0.0, 1.0))
    inside = np.cumsum(dV) <= vmax
    return float(np.sum((1 / size ** 3 - 1 / h ** 3) * dV * inside))


def driver_tets(build, definition, group, h: float) -> float:
    """The refined tetrahedra round the driver and passive radiator terminals of a curved whole-rule component:
    DRIVER_TETS x side_integral per side in the group (a split diaphragm: both sides, each with half the air)."""
    from .meshing import DIAPHRAGM_REACH
    vol = {r["name"]: r["volume"] for r in build.regions}
    V = sum(vol.get(x, 0.0) for x in group)
    g = set(group)
    n = 0.0
    for x in refine_plan(build, definition, group, h, 2):
        if len(x) >= 4 or x[0] not in build.drivers:
            continue
        dd = build.drivers[x[0]]
        sides = max(sum(dd.get(k) in g for k in SIDES), 1)
        s, reach = float(x[1]), float(x[2])
        a = reach / DIAPHRAGM_REACH
        n += DRIVER_TETS * sides * side_integral(a, s, reach, h, V / sides)
    return n


def estimate_whole(build, definition, group, h: float, order: int, n: int, factor_k: float | None = None,
                   geometry_order: int | None = None, lib: str | None = None) -> dict:
    """estimate() for a component of the whole rule (geometry_order: GEOMETRY_ORDER["whole"] by default). Curved:
    the uniform part WHOLE_TETS_V V / h^3 + WHOLE_TETS_S V^(2/3) / h^2, the refined cells round the drivers
    (driver_tets) and the port rims (rim_tets). Straight (E7): estimate()'s uniform part plus the cells of bore_plan (a
    bore filled at its cell size; a rim of a port end whose bore is a Tier 1 line). The time follows the solver's
    model (lib, solver_model: lu_from_dofs, factor_seconds; "lu_model" True), for a straight mesh without refined
    cells estimate()'s formula."""
    vol = {r["name"]: r["volume"] for r in build.regions}
    V = sum(vol.get(x, 0.0) for x in group)
    e = estimate(V, h, order, n)
    go = GEOMETRY_ORDER["whole"] if geometry_order is None else int(geometry_order)
    p2 = int(order) == 2
    if go == 2:
        uniform = WHOLE_TETS_V * V / h ** 3 + WHOLE_TETS_S * max(V, 1e-12) ** (2 / 3) / h ** 2
        drivers = driver_tets(build, definition, group, h)
        extra = rim_tets(build, definition, group, h)
        tets = uniform + drivers + extra
        dofs = ((DOFS_PER_TET_WHOLE * (uniform + drivers) + DOFS_PER_TET_RIM * extra) if p2
                else DOFS_PER_TET.get(int(order), 0.2) * tets)
        extra += drivers
    else:
        extra = 0.0
        for x, size, grow in bore_plan(build, definition, group, h):
            rim = RIM_TETS * (grow / size) ** 3
            extra += BORE_TETS * vol[x] / size ** 3 + rim if x in vol else rim
        if not extra:
            return dict(e, lu_model=False, refined_tets=0.0, geometry_order=go)
        tets = e["tets"] + extra
        dofs = DOFS_PER_TET.get(order, 1.8) * e["tets"] + DOFS_PER_TET_GRADED * extra
    dofs = max(float(dofs), 50.0)
    m = solver_model(lib)
    lu = lu_from_dofs(dofs, lib)
    per_f = m["per_f"] * factor_seconds(lu, factor_k, lib)
    return dict(tets=float(tets), dofs=float(dofs), per_f=float(per_f), seconds=float(MESH_SECONDS + n * per_f),
                memory=float(lu), lu_model=True, refined_tets=float(extra), geometry_order=go)


def proxy_ok(dofs: int, n1: int, budget_s: float | None = None, mem_limit: float | None = None,
             factor_k: float | None = None, lib: str | None = None) -> bool:
    """Whether the P1 proxy factorisation of a mesh with these P2 / P1 DOFs is cheap enough for the popup (its own
    time and memory predicted from the P2 DOFs, lu_from_dofs / p2_per_p1 of the solver lib)."""
    if n1 > P1_PROXY_MAX:
        return False
    lu1 = lu_from_dofs(dofs, lib) / solver_model(lib)["p2_per_p1"]
    if mem_limit is not None and lu1 > mem_limit:
        return False
    return budget_s is None or factor_seconds(lu1, factor_k, lib) <= P1_PROXY_BUDGET * budget_s


def _memory(r: dict) -> int:
    """The memory of a factor_info: the solver's own peak report (PARDISO), else the L + U bytes (SuperLU)."""
    return int(r["peak"] or r["bytes"])


def measure_mesh(step_path, definition, caps: list, terminals: list[str], h: float, order: int = 2, f_probe=500.0,
                 air: Air = AIR, rule: str = "whole", factor_k: float | None = None, budget_s: float | None = None,
                 mem_limit: float | None = None, lossy: bool = False, lib: str | None = None, start: int = 0,
                 before=None, cap=None):
    """Step 1 of the popup's measurement: (md, info, rec) with rec {tets, dofs, mesh_s, p1_dofs, p1_s, p1_lu, lu_bytes and
    factor_s predicted (P1 proxy), factored False, dropped, checks, volume, areas, geometry_order (1: straight, also
    the fallback), straightened (folded curved tetrahedra made less curved), solver (the sparse solver of this process:
    PARDISO, SuperLU)}. lu_bytes is the solver's memory: PARDISO's peak report, SuperLU's L + U. The mesh is the run's
    (_mesh_group with the rule's geometry order, refine_plan, the straight fallback); the P1 assembly runs inside the
    fallback like the run's (a facet point the inverse map does not find meshes again straight). For order 1 the proxy
    is the real factorisation (factored True). lossy (Tier2Settings.losses): the run factorises the complex operator;
    the predicted memory and time are the real proxy's times the solver's complex_lu and complex_time, and an order-1
    proxy counts as not factored (step 2 times the complex one). factor_k: this computer's k for the solver lib the
    window expected; ignored when this process runs another solver. start, before: _mesh_group's (measure_timed: the
    timed solve failed on the stage before)."""
    from .fem import Interior
    from .sparse_solve import solver_name
    sv = {}

    def proxy(md, info):
        sv["run"] = run = solver_name()                  # (after the mesh: PARDISO loads meanwhile, preload)
        fk = None if lib is not None and lib != run else factor_k
        sv["factor_k"] = fk
        with blas_threads(1):
            I1 = Interior(md, terminals, order=1, air=lossless(air), weights=info["weights"])
            n1 = int(I1.ib.N)
            dofs = p2_dofs(md) if order == 2 else n1
            ok = proxy_ok(dofs, n1, budget_s, mem_limit, fk, run)
            r1 = I1.factor_info(float(f_probe)) if ok else None
            s1, lu1 = (r1["seconds"], _memory(r1)) if r1 else (0.0, 0)
            return dict(n1=n1, dofs=dofs, ok=ok, s1=s1, lu1=lu1, V=float(I1.V),
                        A={t: float(I1.A[t]) for t in terminals})
    md, info, p = _mesh_group(step_path, definition, caps, terminals, h, rule=rule, then=proxy, start=start,
                              before=before, cap=cap)
    run, factor_k = sv["run"], sv["factor_k"]
    m = solver_model(run)
    n1, dofs, ok, s1, lu1 = p["n1"], p["dofs"], p["ok"], p["s1"], p["lu1"]
    if order != 2:
        lu, fs, factored = (float(lu1), float(s1), True) if ok else (lu_from_dofs(dofs, run), 0.0, False)
        fs = fs if ok else factor_seconds(lu, factor_k, run)
    else:
        lu = m["p2_per_p1"] * lu1 if lu1 else lu_from_dofs(dofs, run)
        fs, factored = factor_seconds(lu, factor_k, run), False
    if lossy:                                            # (the complex operator: scaled, timed in step 2)
        lu, fs, factored = lu * m["complex_lu"], fs * m["complex_time"], False
    rec = dict(tets=int(md.mesh.nelements), dofs=int(dofs), mesh_s=float(info["t_mesh"]) + float(info.get("t_cap", 0.0)),
               h=float(info.get("h", h)), p1_dofs=n1, p1_s=float(s1),
               p1_lu=int(lu1), lu_bytes=int(lu), factor_s=float(fs), factored=factored,
               dropped=[float(x) for x in info["dropped"]], checks=list(info["warnings"]), volume=p["V"],
               areas=p["A"], geometry_order=int(info.get("geometry_order", 1)),
               straightened=int(md.stats.get("straightened", 0)), lossy=bool(lossy), solver=run,
               mesh_kept=bool(info.get("kept")))
    if "h_asked" in info:
        rec.update(h_asked=float(info["h_asked"]), cap=int(cap[0]), cap_over=int(info.get("cap_over", 0)))
    return md, info, rec


def run_mesh_seconds(rec: dict) -> float:
    """The meshing seconds a run spends on a group measured by the popup: none when the measurement's mesh is kept for
    the run (the session memo, _mesh_memo), else the measurement's. B-283: BANDPASS4 on the VM, 30.11, estimated 63 s
    with Air 3's meshing counted again, ran in 22 s."""
    return 0.0 if rec.get("mesh_kept") else float(rec.get("mesh_s", 0.0) or 0.0)


def measure_factor_info(md, info, terminals: list[str], order: int = 2, f_probe=500.0, air: Air = AIR,
                        lossy: bool = False) -> dict:
    """Step 2: one factorisation of the run's matrix at f_probe, timed (fem.Interior.factor_info: seconds, analysis_s,
    bytes, peak, solver; memory: the solver's own, _memory): real (lossless air), or with lossy the complex one (the
    wall boundary layer of `air`; stuffing and QB add terms on the same sparsity, the same fill and cost)."""
    from .fem import Interior
    with blas_threads(1):
        I = Interior(md, terminals, order=order, air=air if lossy else lossless(air), weights=info["weights"])
        r = I.factor_info(float(f_probe))
        if r["analysis_s"] > 0:                          # PARDISO: the first numerical factorisation after the
            r = dict(I.factor_info(float(f_probe) * 0.999), analysis_s=r["analysis_s"])   # analysis is slower: the
        return dict(r, memory=_memory(r))                # run's per-frequency cost is a second one (cheap)


def measure_factor(md, info, terminals: list[str], order: int = 2, f_probe=500.0, air: Air = AIR,
                   lossy: bool = False) -> tuple[float, int]:
    """Step 2 as (seconds, memory bytes): measure_factor_info's factorisation seconds and the solver's memory."""
    r = measure_factor_info(md, info, terminals, order, f_probe, air, lossy)
    return r["seconds"], r["memory"]


# B-340 (4.12): a group's process holds more than its solver's memory: the mesh, the matrices and their assembly, the
# reduced basis and its check, the field kept. Before, the rule counted the solver and GROUP_MEMORY: Skhorn's Air 3,
# 298,834 mesh points lossy, 3.06 GB against a 5.56 GB peak. Measured through the app's group job (tier2._group_process,
# one fresh process per group, peak resident memory) on 12 groups of 3,271-162,428 mesh points, reduced model and direct,
# lossless and lossy (validation/reference_suite/studies/2026-12-04_b340_memory): the rest of the peak is 6-8 kB per
# mesh point lossless and 8-15 kB lossy over a 0.15 GB process. With the solver from lu_from_dofs and GROUP_MEMORY, the
# terms below put every group from 4 % under to 35 % over its peak, the reduced model lossy within -4 / +9 %
# (tests/engine/test_tier2_memory_rule.py). Direct lossy groups under 100,000 points read 35-71 % over.
POINT_MEMORY = 5e3                     # bytes per mesh point besides the solver and GROUP_MEMORY, lossless
POINT_MEMORY_LOSSY = 10e3              # ... lossy: complex vectors, the loss terms' matrices, a basis twice as wide


def point_memory(dofs: float, real: bool = True, basis: float = 0.0) -> float:
    """A group's memory besides its solver and GROUP_MEMORY: POINT_MEMORY (lossy: POINT_MEMORY_LOSSY) per mesh point,
    or basis, the reduced model's basis and check as sweep_seconds expects them, when that is more (B-340)."""
    return float(max(float(dofs) * (POINT_MEMORY if real else POINT_MEMORY_LOSSY), float(basis or 0.0)))


def solver_memory(dofs: float, real: bool = True, lib: str | None = None, lu: float = 0.0, basis: float = 0.0) -> float:
    """The peak memory of a group's process from its P2 mesh points: the solver's (lu_from_dofs, complex for a lossy
    run, or lu when that is more: a measured or proxy-scaled solve) plus GROUP_MEMORY plus point_memory (basis: the
    reduced model's basis and check, sweep_seconds). B-343: the one rule for a group's memory, the popup's row, its red
    check, the run's schedule (group_schedule takes it less GROUP_MEMORY), measure_skip and the run's check."""
    need = lu_from_dofs(dofs, lib)
    if not real:
        need *= solver_model(lib)["complex_lu"]
    return float(max(need, float(lu or 0.0)) + GROUP_MEMORY + point_memory(dofs, real, basis))


class MemoryRefusal(MemoryError):
    """The run's memory check refused a group (B-343): need and budget in bytes, the text is compute.memory_text."""

    def __init__(self, need: float, budget: float):
        from .compute import memory_text
        super().__init__(memory_text(need, budget))
        self.need, self.budget = float(need), float(budget)


def memory_refusal(need: float, free: float | None = None) -> str:
    """The refusal of a mesh whose solver memory is above the run's memory budget (compute.memory_budget), "" when it
    fits (B-281: this replaced a fixed limit of 400,000 mesh points)."""
    from .compute import memory_budget, memory_text
    budget = memory_budget(free)
    return memory_text(need, budget) if need > budget else ""


def run_free(free: float | None = None) -> float:
    """B-343: the free memory the run's check compares with: the free memory when the run was planned (the popup's,
    passed in the job), else the free memory now plus what this process holds already (its mesh and matrices are part
    of the need, not taken from the free memory)."""
    if free:
        return float(free)
    from .extract_jobs import available_memory, rss_memory
    return float(available_memory() + rss_memory())


def check_memory(need: float, free: float | None = None) -> None:
    """Raise MemoryRefusal when need is above the run's memory budget of run_free(free)."""
    from .compute import memory_budget
    budget = memory_budget(run_free(free))
    if need > budget:
        raise MemoryRefusal(need, budget)


def lib_of(rec: dict) -> str | None:
    """The sparse solver of a record ("PARDISO", "SuperLU"; None: not named, the one this process expects)."""
    lib = str(rec.get("solver") or "")
    return "PARDISO" if lib.startswith("PARDISO") else "SuperLU" if lib.startswith("SuperLU") else None


def measure_skip(rec: dict, budget_s: float | None = None, mem_limit: float | None = None,
                 free: float | None = None) -> str:
    """Why step 2 is not run for this record ("" when it is): the predicted time above the budget, the predicted LU
    above the memory limit, or the solver memory above the run's memory budget (memory_refusal: the run refuses it).
    free: the popup's free memory (B-343: the run checks against it too)."""
    if rec.get("factored"):
        return ""
    why = memory_refusal(solver_memory(rec["dofs"], not rec.get("lossy"), lib=lib_of(rec),
                                       lu=float(rec.get("lu_bytes", 0) or 0)), free)
    if why:
        return why
    if mem_limit is not None and rec["lu_bytes"] > mem_limit:
        return f"memory {rec['lu_bytes'] / 1e9:.1f} GB is above the limit of {mem_limit / 1e9:.1f} GB"
    if budget_s is not None and rec["factor_s"] > budget_s:
        return f"one solve takes {rec['factor_s']:.0f} s, above the {budget_s:.0f} s budget"
    return ""


def measure_group(step_path, definition, caps: list, terminals: list[str], h: float, order: int = 2, f_probe=500.0,
                  air: Air = AIR, rule: str = "whole", budget_s: float | None = None, mem_limit: float | None = None,
                  factor_k: float | None = None, lossy: bool = False) -> dict:
    """The confirm popup's measurement of one group (design 7): measure_mesh, then measure_factor unless measure_skip
    says why not (no budget and no limit: always). {tets, dofs, mesh_s, factor_s, lu_bytes, factored (True: measured,
    False: predicted from the P1 proxy), skipped (the reason), p1_dofs, p1_s, p1_lu, dropped, checks, volume, areas}."""
    md, info, rec = measure_mesh(step_path, definition, caps, terminals, h, order, f_probe, air, rule, factor_k,
                                 budget_s, mem_limit, lossy)
    why = measure_skip(rec, budget_s, mem_limit)
    if why:
        rec["skipped"] = why
    elif not rec["factored"]:
        rec = measure_timed(step_path, definition, caps, terminals, h, md, info, rec, order, f_probe, air, rule,
                            lossy, factor_k=factor_k, budget_s=budget_s, mem_limit=mem_limit)
    return rec


def measure_timed(step_path, definition, caps: list, terminals: list[str], h: float, md, info, rec: dict,
                  order: int = 2, f_probe=500.0, air: Air = AIR, rule: str = "whole", lossy: bool = False,
                  cap=None, free: float | None = None, **budget) -> dict:
    """Step 2 inside the run's fallback (B-164): the timed factorisation of the measured mesh (measure_factor_info). An
    inverted or flat element it meets (the P2 assembly maps through the cells as the run's sweep does) meshes again at
    the next stage (mesh_stages, _mesh_group's start), step 1 and 2 there, as the run would; past the last stage the
    error is raised. budget: measure_mesh's factor_k, budget_s, mem_limit, lib."""
    n = len(mesh_stages(rule, h))
    while True:
        try:
            return _factored(rec, measure_factor_info(md, info, terminals, order, f_probe, air, lossy))
        except Exception as ex:                          # (skfem's det J = 0 is a plain Exception)
            k = int(info.get("stage", 0)) + 1
            if not _degenerate(ex) or k >= n:
                raise
            last = ex
        del md
        md, info, rec = measure_mesh(step_path, definition, caps, terminals, h, order, f_probe, air, rule,
                                     lossy=lossy, start=k, before=last, cap=cap, **budget)
        why = measure_skip(rec, budget.get("budget_s"), budget.get("mem_limit"), free)
        if why or rec["factored"]:
            return dict(rec, skipped=why) if why else rec


def _factored(rec: dict, r: dict) -> dict:
    """A measure record with its step 2 factorisation (measure_factor_info) in place of the prediction."""
    return dict(rec, factor_s=float(r["seconds"]), lu_bytes=int(r["memory"]), analysis_s=float(r["analysis_s"]),
                solver=r["solver"], factored=True, predicted_s=rec["factor_s"], predicted_lu=rec["lu_bytes"])


# ---- FEM groups in parallel (19.11): each group of a run in its own process, within the memory ----------------
GROUP_MEMORY = 0.5e9                   # bytes per group process besides its solve and point_memory (Python, gmsh,
#                                        MKL; B-340: 0.15 GB measured on Linux, Windows loads larger libraries)
def group_share() -> float:
    """The share of the free memory the groups running at once may take: compute.memory_share (Settings > Tier 2 >
    Memory cap; Auto GROUP_MEM_SHARE)."""
    from .compute import memory_share
    return memory_share()


GROUP_MEM_SHARE = 0.75                 # the groups running at once within this share of the free memory (the popup's
#                                        red limit, compute.MEMORY_SHARE)
GROUP_START = 3.0                      # s to start the processes (spawn and imports; Windows is the slower one): groups
#                                        run in parallel only when that saves more than this


def makespan(times: list, w: int) -> float:
    """Seconds of jobs of these times on w processes, longest first to the least loaded one."""
    load = [0.0] * max(int(w), 1)
    for t in sorted((max(float(x), 0.0) for x in times), reverse=True):
        load[load.index(min(load))] += t
    return max(load) if times else 0.0


def group_schedule(times: list, mems: list, requested: int = 0, free: float | None = None) -> dict:
    """How the FEM groups of a run go: {workers, seconds, peak}. times: each group's predicted seconds (mesh and
    sweep), mems: its peak memory (the solver's and the reduced basis, as the popup shows). Workers: one per core less
    one for the window (requested > 0: Settings > Parallel processes), at most the groups, and only as many as fit:
    the largest groups' memory plus GROUP_MEMORY each within GROUP_MEM_SHARE of the free memory. One process when the
    parallel run would save less than GROUP_START. seconds: the run's time (makespan, plus GROUP_START when parallel);
    peak: the memory of the largest groups running at once, GROUP_MEMORY each included (B-340). A group's memory is
    its solver's plus point_memory (B-340: the mesh, the matrices, the reduced basis)."""
    import os
    n = len(times)
    one = dict(workers=1, seconds=float(sum(max(float(t), 0.0) for t in times)),
               peak=float(max(mems, default=0.0)) + (GROUP_MEMORY if mems else 0.0))
    if n <= 1:
        return one
    if free is None:
        from .extract_jobs import available_memory
        free = available_memory()
    from .compute import cores as run_cores
    cores = os.cpu_count() or 1
    req = int(requested or 0)
    want = run_cores(req)
    fit, used = 0, 0.0
    for m in sorted((float(x) for x in mems), reverse=True):
        if used + m + GROUP_MEMORY > group_share() * free and fit > 0:
            break
        used += m + GROUP_MEMORY
        fit += 1
    w = max(1, min(want, n, cores, fit))
    if w <= 1:
        return one
    par = makespan(times, w) + GROUP_START
    if req <= 0 and one["seconds"] - par <= 0:
        return one
    return dict(workers=w, seconds=float(par),
                peak=float(sum(sorted((float(x) for x in mems), reverse=True)[:w])) + w * GROUP_MEMORY)


def _job_seconds(j: dict) -> float:
    """A run job's predicted seconds: the window's from the popup's measurement ("est_s"), else its estimate."""
    return float(j.get("est_s") or (j.get("estimate") or {}).get("seconds") or 0.0)


def _job_memory(j: dict) -> float:
    return float(j.get("mem") or (j.get("estimate") or {}).get("memory") or 0.0)


def solver_line(lib: str, why: str, workers: int = 1) -> str:
    """The Log line of a run's solver: 'Tier 2 solver: PARDISO, 3 FEM groups in parallel.'."""
    par = f", {workers} FEM groups in parallel" if workers > 1 else ""
    if lib == "PARDISO":
        return f"Tier 2 solver: PARDISO{par}."
    return f"Tier 2 solver: SuperLU{par}." + (f" PARDISO not used: {why}." if why else "")


def _group_notes(name: str, rec: dict) -> list[str]:
    """Log lines of a group whose solves did not all run on PARDISO."""
    out = []
    if rec.get("solver_note"):
        out.append(f"Tier 2 {name}: SuperLU used. {rec['solver_note']}.")
    k = int(rec.get("superlu_solves", 0) or 0)
    if k and not rec.get("solver_note") and str(rec.get("solver", "")).startswith("PARDISO"):
        out.append(f"Tier 2 {name}: SuperLU took {k} solve{'s' if k != 1 else ''} near a cavity mode.")
    return out


def job_need(j: dict, lossy: bool) -> float:
    """B-343: a run job's memory need from the popup's measurement (the job's "dofs", "lu", "basis" and "lib"), the
    popup row's number (solver_memory); 0 when the job was not measured."""
    n = float(j.get("dofs") or 0.0)
    if n <= 0:
        return 0.0
    return solver_memory(n, not lossy, j.get("lib"), lu=float(j.get("lu") or 0.0), basis=float(j.get("basis") or 0.0))


def memory_error(name: str, ex: MemoryRefusal) -> dict:
    """A refused group's record: its error text with the group's name (compute.memory_text), "named" set so the
    window shows it without the name again."""
    from .compute import memory_text
    return dict(error=memory_text(ex.need, ex.budget, who=name), named=True, refused=True)


def _solve_job(step_path, d, j, order, air, s2, budget, prog, say) -> dict:
    """One run job (worker): solve_group with the job's mesh rule, field budget and losses; the record, or {"error"}.
    B-343: a job the popup measured is checked against the plan's free memory ("free") before its mesh is read, by
    the popup row's rule (job_need). The record gets "peak_memory", the memory the group took (extract_jobs.JobMemory,
    to refit the rule from the VM's runs), and "cpu_s", the process's CPU seconds over the group (B-353: the cores it
    really had). B-353: a mesh the popup kept but the run made again is said in the Log."""
    def log(t):                                          # the Log gets the mesh checks; the mesh and solver details
        if t.startswith("check: "):                      # are not Log lines
            say(f"Tier 2 check, {j['name']}: {t[len('check: '):]}.")
    from .extract_jobs import JobMemory
    lossy = bool(s2.losses)
    need = job_need(j, lossy)
    try:
        if need:
            check_memory(need, j.get("free"))
        mem, cpu0 = JobMemory(), time.process_time()
        try:
            rec = solve_group(step_path, d, j["caps"], j["terminals"], j["h"], j["f"], order, air, prog, log=log,
                              keep_field=dict(budget=budget, points=j.get("points"), store=j.get("store")),
                              mesh_dir=j.get("mesh_dir"), rule=j.get("rule", "space"), method=s2.solver,
                              losses=(j["losses"] if j.get("losses") is not None else True) if lossy else None,
                              cores=j.get("cores"), requested=int(j.get("workers", 0) or 0), top=j.get("top"),
                              cap=j.get("mesh_cap"), free=j.get("free"), need=need)
        finally:
            peak = mem.stop()
        rec.update(peak_memory=float(peak), cpu_s=float(time.process_time() - cpu0))
        if j.get("mesh_kept") and not rec.get("mesh_read"):
            say(f"Tier 2 {j['name']} meshed again in {float(rec.get('t_mesh', 0.0)):.0f} s. The popup's mesh was not "
                "reused.")
        for t in _group_notes(j["name"], rec):
            say(t)
        return rec
    except MemoryRefusal as ex:
        return memory_error(j["name"], ex)
    except MemoryError as ex:
        return dict(error="Out of memory." + (f" {ex}" if str(ex) else ""))
    except Exception as ex:                              # noqa: BLE001 - reported in the window, the space falls back
        return dict(error=f"{type(ex).__name__}: {ex}")


def _group_process(step_path, definition_dict, j: dict, settings_dict: dict, air_dict: dict, budget: float) -> dict:
    """One FEM group in a pool process (_run_parallel): progress and Log lines to the parent through the queue of
    extract_jobs._worker_init."""
    from . import extract_jobs as EJ
    from .definition import Definition
    pq = EJ._QUEUE

    def prog(i, n, fi, rate=None, note=None, left=None):
        if pq is not None:
            pq.put(("t2", j["key"], int(i), int(n), float(fi), rate, left))

    def say(t):
        if pq is not None:
            pq.put(("log", t))
    s2 = Tier2Settings.from_dict(settings_dict)
    count = _ACTIVE.get("count")
    if count is not None:
        with count.get_lock():
            count.value += 1
    from .sparse_solve import threads_seen
    threads_seen(reset=True)
    try:
        rec = _solve_job(step_path, Definition.from_dict(definition_dict), j, int(settings_dict.get("order", 2)),
                         Air(**air_dict), s2, budget, prog, say)
        if isinstance(rec, dict):
            rec["threads"] = threads_seen()              # (B-284: the solver's threads over the group's run)
        return rec
    finally:
        if count is not None:
            with count.get_lock():
                count.value -= 1


_ACTIVE = {}                            # a group process: the shared count of FEM groups running, the run's cores


def group_cores(default: int | None = None) -> int:
    """The cores this FEM group may use now (B-284): the run's cores over the groups running at this moment, so the
    last group running takes the cores the others freed. Outside a parallel run: default, else compute.cores."""
    if _ACTIVE.get("count") is not None:
        return max(int(_ACTIVE["cores"]) // max(int(_ACTIVE["count"].value), 1), 1)
    if default:
        return int(default)
    from .compute import cores
    return cores()


def _group_init(ppid: int, q=None, active=None, cores: int = 0):
    """A group process: extract_jobs._worker_init, the shared count of running groups (group_cores, PARDISO's threads
    before each factorisation), and PARDISO loading in the background from the start."""
    from .extract_jobs import _worker_init
    from .sparse_solve import preload, threads_from
    _worker_init(ppid, q)
    if active is not None:
        _ACTIVE.update(count=active, cores=int(cores))
        threads_from(group_cores)
    preload()


def _run_parallel(q, step_path, definition_dict, runs: list, settings_dict: dict, air_dict: dict, w: int,
                  budget: float, total: int) -> dict:
    """The run jobs in w spawned processes (as Tier 1's extraction, extract_jobs.run_jobs: they exit with this
    process). Progress: "Tier 2 [k/n]: <group> <f> Hz (3 FEM groups in parallel, <s> s left)", k the frequencies done
    over all groups, the time left the running groups' own and the rest's predicted shared over the processes. A
    pool that breaks (out of memory) leaves the rest to run here, one after the other."""
    import multiprocessing as mp
    import os
    import queue as _q
    import threading
    from concurrent.futures import ProcessPoolExecutor, as_completed
    from concurrent.futures.process import BrokenProcessPool
    ctx = mp.get_context("spawn")
    pq = ctx.Queue()
    state = {j["key"]: dict(done=0, n=len(j["f"]), left=_job_seconds(j), name=j["name"], running=False) for j in runs}
    stop = threading.Event()
    lock = threading.Lock()

    def line(key, fi):
        with lock:
            st = state[key]
            k = sum(s["done"] for s in state.values())
            run_left = [s["left"] for s in state.values() if s["running"] and s["done"] < s["n"]]
            rest = sum(s["left"] for s in state.values() if s["done"] < s["n"])
            left = max(max(run_left, default=0.0), rest / w)
            q.put(("progress", f"Tier 2 [{k}/{total}]: {st['name']} {fi:.0f} Hz ({w} FEM groups in parallel, "
                               f"{left:.0f} s left)"))   # text-rule: not shown (parsed by the window)

    def pump():
        while not stop.is_set():
            try:
                msg = pq.get(timeout=0.2)
            except _q.Empty:
                continue
            except (EOFError, OSError):
                return
            if msg[0] == "log":
                q.put(("progress", msg[1]))
                continue
            _k, key, i, n, fi, rate, left = msg
            with lock:
                st = state[key]
                st.update(done=min(i, st["n"]), running=True)
                if left is not None:
                    st["left"] = float(left)
                elif rate:
                    st["left"] = float(rate) * max(n - i, 0)
            line(key, fi)
    th = threading.Thread(target=pump, daemon=True)
    th.start()
    out = {}
    share = budget / max(len(runs), 1)                   # (each group's field within its share of the cap)
    active = ctx.Value("i", 0)                           # B-284: the groups running, for each one's share of cores
    cores = sum(int(j.get("cores", 1)) for j in runs[:w])
    try:
        with ProcessPoolExecutor(max_workers=w, mp_context=ctx, initializer=_group_init,
                                 initargs=(os.getpid(), pq, active, cores)) as ex:
            futs = {ex.submit(_group_process, step_path, definition_dict, j, settings_dict, air_dict, share): j
                    for j in runs}
            for fu in as_completed(futs):
                j = futs[fu]
                out[j["key"]] = fu.result()
                with lock:
                    state[j["key"]].update(done=state[j["key"]]["n"], left=0.0, running=False)
    except BrokenProcessPool:
        rest = [j for j in runs if j["key"] not in out]
        q.put(("progress", f"Tier 2: parallel processes failed. {len(rest)} FEM group{'s' if len(rest) != 1 else ''} "
                           "left to run one after the other."))
        s2 = Tier2Settings.from_dict(settings_dict)
        from .definition import Definition
        d = Definition.from_dict(definition_dict)
        for j in rest:
            out[j["key"]] = _solve_job(step_path, d, j, int(settings_dict.get("order", 2)), Air(**air_dict), s2,
                                       share, None, lambda t: q.put(("progress", t)))
    finally:
        stop.set()
        th.join(timeout=1.0)
    return out


# ---- the popup's measurement in parallel (B-336, 4.12) -------------------------------------------------------------
MEASURE_S_PER_POINT = 4e-4             # s per estimated mesh point of a group's measurement, besides MESH_SECONDS (the
#                                        container, 4.12: bc_s218bp 4-7 s per group at 30,000, Skhorn's Air 3 about
#                                        200 s); only to order the groups and decide whether processes pay off


def measure_schedule(jobs: list, free: float | None = None) -> dict:
    """B-336: how the popup's measurement meshes its FEM groups, by the run's rule (group_schedule): each group's
    time MESH_SECONDS plus MEASURE_S_PER_POINT per estimated mesh point (the job's "est_dofs"), its memory the P1
    proxy's solve within the job's mem_limit (proxy_ok) plus the mesh's, point_memory of the estimated points (B-340),
    plus GROUP_MEMORY; the processes the job's "workers" (Settings > Parallel processes, 0: one per core less the
    reserve). {workers, seconds, peak}."""
    times, mems = [], []
    for j in jobs:
        n = float(j.get("est_dofs") or 0.0)
        times.append(MESH_SECONDS + MEASURE_S_PER_POINT * n)
        lu1 = lu_from_dofs(n, j.get("lib")) / solver_model(j.get("lib"))["p2_per_p1"] if n > 0 else 0.0
        lim = j.get("mem_limit")
        mems.append((min(lu1, float(lim)) if lim else lu1) + point_memory(n))
    req = max((int(j.get("workers", 0) or 0) for j in jobs), default=0)
    return group_schedule(times, mems, requested=req, free=free)


def _measure_one(step_path, d, j: dict, order: int, air: Air) -> tuple[dict, tuple | None]:
    """Step 1 of one measure job (measure_mesh, measure_skip): (record, (md, info, f_probe) when step 2 times a solve
    of this mesh, else None). An error is the record {"error"}."""
    fp = j.get("f_probe") or (float(j["f"][-1]) if len(j.get("f", [])) else 500.0)
    try:
        md, info, rec = measure_mesh(step_path, d, j["caps"], j["terminals"], j["h"], order, fp, air,
                                     rule=j.get("rule", "whole"), factor_k=j.get("factor_k"),
                                     budget_s=j.get("budget_s"), mem_limit=j.get("mem_limit"),
                                     lossy=bool(j.get("lossy", False)), lib=j.get("lib"), cap=j.get("mesh_cap"))
    except Exception as ex:                              # noqa: BLE001 - reported in the popup and the Log
        return dict(error=mesh_why(ex)), None
    why = measure_skip(rec, j.get("budget_s"), j.get("mem_limit"), j.get("free"))
    if why:
        rec["skipped"] = why
        return rec, None
    return rec, (None if rec["factored"] else (md, info, fp))


def _measure_process(step_path, definition_dict, j: dict, order: int, air_dict: dict):
    """_measure_one in a pool process (_measure_meshes): the mesh goes into the session memo there, as the run's
    group process would put it (the run reads it), and comes back to the measuring process for step 2."""
    from .definition import Definition
    return _measure_one(step_path, Definition.from_dict(definition_dict), j, order, Air(**air_dict))


def _measure_init(ppid: int, threads: int):
    """A measuring pool process: exits with the measuring process (the popup closed), PARDISO's threads its share of
    the run's cores, PARDISO loading meanwhile."""
    from .extract_jobs import _worker_init
    from .sparse_solve import preload
    _worker_init(ppid, None, threads)
    preload()


def _measure_meshes(q, step_path, definition_dict, d, jobs: list, order: int, air: Air, air_dict: dict):
    """Step 1 of the popup's measure jobs: yields (key, record, (md, info, f_probe) or None) as each group is meshed.
    B-336: with several groups, one process per group as the run meshes them (measure_schedule: the run's cores and
    memory), the largest first. The memo folder is inherited, so each group's mesh is the one the run reads. A pool
    that breaks leaves the rest to mesh here, one after the other. One group, or no gain: here, in order."""
    import os
    w = int(measure_schedule(jobs)["workers"]) if len(jobs) > 1 else 1
    done = set()
    if w > 1:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor, as_completed
        from .compute import cores as run_cores
        req = max((int(j.get("workers", 0) or 0) for j in jobs), default=0)
        first = sorted(jobs, key=lambda j: -float(j.get("est_dofs") or 0.0))
        q.put(("progress", f"Tier 2 measuring {len(jobs)} FEM groups in parallel."))
        try:
            with ProcessPoolExecutor(max_workers=w, mp_context=mp.get_context("spawn"), initializer=_measure_init,
                                     initargs=(os.getpid(), max(run_cores(req) // w, 1))) as ex:
                futs = {ex.submit(_measure_process, step_path, definition_dict, j, order, air_dict): j for j in first}
                for fu in as_completed(futs):
                    j = futs[fu]
                    rec, kept = fu.result()
                    done.add(j["key"])
                    yield j["key"], rec, kept
        except Exception as ex:                          # noqa: BLE001 - a broken pool: the rest meshed here
            rest = len([j for j in jobs if j["key"] not in done])
            q.put(("progress", f"Tier 2 measuring: parallel processes failed. {rest} FEM group"
                               f"{'s' if rest != 1 else ''} meshed one after the other."))
    for j in jobs:
        if j["key"] in done:
            continue
        q.put(("progress", f"Tier 2 measuring {j['name']}: the mesh and a Draft solve"))
        rec, kept = _measure_one(step_path, d, j, order, air)
        yield j["key"], rec, kept


def worker(q, step_path, definition_dict, jobs: list, settings_dict: dict, air_dict: dict):
    """Background process (app/jobs.py): jobs [{key, name, caps, terminals, h, f, points, rule}] -> ("done", {key: record
    or {"error": text}}). rule: "space" (default, the per-space Tier 2) or "whole" (the whole-interior run, its key from
    cache_key(rule="whole")). A job with "job": "measure" returns measure_group's dict instead (f_probe: its "f_probe"
    or the last of "f"; rule default "whole"; budget_s, mem_limit, factor_k, lossy as measure_group): step 1 of every
    measure job first, each sent as ("partial", (key, record)) once meshed (B-336: several groups in parallel
    processes, _measure_meshes), then step 2 here, one group after the other, where it is within the budget, sent
    again. Progress lines "Tier 2 [k/n]: <space> <f> Hz (<s> s per frequency, about <m> min left)" (the
    rate measured from the first frequency on). Each record also holds its FEM field ("field", tier2_field.Keeper)
    while the run's fields stay within FIELD_CAP (else on disk when the job names a "store" path, else sampled at the
    job's "points", the paths' centreline points; else "field_note"). With Tier2Settings.losses a job's "losses" is its
    loss_spec (made from the assembled model by the window), else the definition's (loss_spec without the model)."""
    from .tier2_field import FIELD_CAP
    from .definition import Definition
    from .sparse_solve import preload
    preload()                                            # (while the first group meshes)
    d = Definition.from_dict(definition_dict)
    air = Air(**air_dict)
    order = int(settings_dict.get("order", 2))
    s2 = Tier2Settings.from_dict(settings_dict)
    total = sum(len(j["f"]) for j in jobs if j.get("job") != "measure")
    done = [0]
    out = {}
    budget = FIELD_CAP
    meshed = {}                                          # the measurement, step 1 for every component first (the
    mjobs = [j for j in jobs if j.get("job") == "measure"]   # popup has all DOFs within seconds), then step 2
    for key, rec, kept in _measure_meshes(q, step_path, definition_dict, d, mjobs, order, air, air_dict):
        out[key] = rec
        if kept is not None:
            meshed[key] = kept
        q.put(("partial", (key, rec)))                   # each component as it is meshed (the popup's row)
    th = 0
    if meshed:                                           # B-332: each solve timed on the threads the run gives it
        from .sparse_solve import threads_from
        th = measure_threads(mjobs, out, next((j.get("others") for j in mjobs if j.get("others")), None))
        threads_from(lambda th=th: th)
    for j in jobs:
        if j["key"] not in meshed:
            continue
        md, info, fp = meshed.pop(j["key"])
        rec = out[j["key"]]
        q.put(("progress", f"Tier 2 timing one solve of {j['name']}, predicted {rec['factor_s']:.1f} s"))
        try:                                             # (inside the run's fallback, measure_timed)
            out[j["key"]] = measure_timed(step_path, d, j["caps"], j["terminals"], j["h"], md, info, rec, order, fp,
                                          air, j.get("rule", "whole"), bool(j.get("lossy", False)),
                                          factor_k=j.get("factor_k"), budget_s=j.get("budget_s"),
                                          mem_limit=j.get("mem_limit"), lib=j.get("lib"), cap=j.get("mesh_cap"),
                                          free=j.get("free"))
            if out[j["key"]].get("factored"):                # (1 on MKL's sequential layer)
                from .compute import cores as run_cores
                from .sparse_solve import threads_wanted
                out[j["key"]]["threads"] = int(threads_wanted())
                out[j["key"]]["cores"] = int(run_cores(int(j.get("workers", 0) or 0)))   # (B-332: run_share)
        except Exception as ex:                          # noqa: BLE001 - the prediction stays, the reason in its tip
            out[j["key"]] = dict(rec, skipped=f"timing failed, {mesh_why(ex)}")
        del md
        q.put(("partial", (j["key"], out[j["key"]])))
    runs = [j for j in jobs if j.get("job") != "measure"]
    if runs:
        from .sparse_solve import solver_name, why_not
        sched = group_schedule([_job_seconds(j) for j in runs], [_job_memory(j) for j in runs],
                               requested=max(int(j.get("workers", 0) or 0) for j in runs))
        w = int(sched["workers"])
        req = max(int(j.get("workers", 0) or 0) for j in runs)
        from .compute import cores as run_cores
        total_cores = run_cores(req)
        for j in runs:                                   # a direct sweep's processes: the cores left per group
            j["cores"] = max(total_cores // max(w, 1), 1)
        q.put(("progress", solver_line(solver_name(), why_not(), w)))
        if w > 1:
            out.update(_run_parallel(q, step_path, definition_dict, runs, settings_dict, air_dict, w, budget, total))
            runs = []
    for j in runs:
        q.put(("progress", f"Tier 2 [{done[0]}/{total}]: {j['name']}: meshing"))

        def prog(i, n, fi, rate=None, note=None, left=None, j=j, base=done[0]):
            if note is not None:                         # the reduced model: the factorisations, the time left
                q.put(("progress", f"Tier 2 [{base + i}/{total}]: {j['name']} {fi:.0f} Hz ({note}, "
                                   f"{left or 0.0:.0f} s left)"))   # text-rule: not shown (parsed by the window)
                return
            lt = f", about {rate * (n - i) / 60:.1f} min left" if rate else ""
            q.put(("progress", f"Tier 2 [{base + i}/{total}]: {j['name']} {fi:.0f} Hz"
                               + (f" ({rate:.2f} s per frequency{lt})" if rate else "")))
        from .sparse_solve import threads_seen
        threads_seen(reset=True)
        rec = _solve_job(step_path, d, j, order, air, s2, budget, prog, lambda t: q.put(("progress", t)))
        if "error" not in rec:
            rec["threads"] = threads_seen()              # (B-332: as a group process's, rom_samples)
        fld = rec.get("field") or {}                     # (the run's fields in memory: a basis on disk is not)
        budget -= fld.get("resident", fld.get("bytes", 0))
        out[j["key"]] = rec
        done[0] += len(j["f"])
    q.put(("done", out))


def self_check(q=None):
    """One-frequency FEM of a 300 x 200 x 100 mm box with one terminal (20 Hz): gmsh + scikit-fem + the sparse solver
    work (the portable build). PARDISO is tried first (sparse_solve); the text names the solver that ran and, for
    SuperLU, why PARDISO did not. Returns (ok, text); in a worker process it is sent as ("done", (ok, text))."""
    from .sparse_solve import why_not
    t0 = time.time()
    try:
        import gmsh
        from skfem import MeshTet
        from .meshing import MeshData
        gmsh.initialize(interruptible=False)
        try:
            gmsh.option.setNumber("General.Terminal", 0)
            gmsh.model.add("selfcheck")
            gmsh.model.occ.addBox(0, 0, 0, 0.3, 0.2, 0.1)
            gmsh.model.occ.synchronize()
            gmsh.option.setNumber("Mesh.MeshSizeMax", 0.04)
            gmsh.model.mesh.generate(3)
            tags, xyz, _ = gmsh.model.mesh.getNodes()
            idx = np.zeros(int(tags.max()) + 1, int)
            idx[tags.astype(int)] = np.arange(len(tags))
            _, _, en = gmsh.model.mesh.getElements(3)
            T = idx[en[0].astype(int)].reshape(-1, 4)
        finally:
            gmsh.finalize()
        mesh = MeshTet(xyz.reshape(-1, 3).T, T.T)
        fac = mesh.facets_satisfying(lambda x: x[0] < 1e-9, boundaries_only=True)
        md = MeshData(mesh, {}, {"x0": fac}, {})
        r = nport_from_mesh(md, ["x0"], [20.0], 2, AIR)
        V = 0.3 * 0.2 * 0.1
        Y = -1 / r["Z"][0, 0, 0]                          # 20 Hz: kL 0.11, the tube's tan(kL) / kL 1.004
        Y0 = 2j * np.pi * 20 * V / (AIR.rho * AIR.c ** 2)
        ok = abs(Y / Y0 - 1) < 0.02
        lib = r.get("solver", "")
        why = "" if lib.startswith("PARDISO") else why_not()
        text = (f"Tier 2 self-check {'passed' if ok else 'FAILED'}: 6 L box at 20 Hz, compliance "
                f"{(Y / Y0).real * 100:.1f} % of V/(rho c^2), solver {lib}, {time.time() - t0:.1f} s."
                + (f" PARDISO not used: {why}." if why else ""))
    except Exception as ex:                              # noqa: BLE001 - the self-check reports any failure
        ok, text = False, f"Tier 2 self-check FAILED. {type(ex).__name__}: {ex}"
    if q is not None:
        q.put(("done", (ok, text)))
    return ok, text


# ---- the network ------------------------------------------------------------------------------------------
@dataclass
class Tier2State:
    """What a Tier1Model carries for its Tier 2 spaces: per group the record used (or None) and why not."""
    records: dict = field(default_factory=dict)       # group tuple -> record or None
    reasons: dict = field(default_factory=dict)       # group tuple -> text when the group runs as a lumped chamber
    f1: np.ndarray | None = None                      # the Tier 1 grid before regrid


def merged_grid(f1, f2) -> np.ndarray:
    """The Tier 1 frequencies outside the Tier 2 range plus the Tier 2 frequencies."""
    f1, f2 = np.asarray(f1, float), np.asarray(f2, float)
    if not len(f2):
        return f1
    keep = f1[(f1 < f2.min() * (1 - 1e-9)) | (f1 > f2.max() * (1 + 1e-9))]
    return np.unique(np.concatenate([keep, f2]))


def attach(model, records: dict, reasons: dict | None = None) -> bool:
    """Put the Tier 2 records ({group: record or None}) on an assembled Tier1Model and move its grid to the merged
    one (line matrices again). Returns True when the grid changed."""
    from .tier1 import line_matrices
    st = getattr(model, "tier2", None)
    if st is None:
        st = model.tier2 = Tier2State(f1=np.asarray(model.f, float).copy())
    st.records, st.reasons = dict(records), dict(reasons or {})
    fs = [r["f"] for r in st.records.values() if r is not None and len(r["f"])]
    f2 = np.unique(np.concatenate(fs)) if fs else np.array([])
    f = merged_grid(st.f1, f2)
    if len(f) == len(model.f) and np.allclose(f, model.f):
        model.f = f                                  # (the FEM points exactly: records from another machine differ
        model.cache.clear()                          # in the last digit, and the network finds them by value)
        return False
    model.f = f
    line_matrices(model.lines, f, model.air)
    model.cache.clear()
    return True


def _fallback_coupling(model, name: str, roles: dict, rho: float):
    """({terminal node: its node on the coupling}, X): the mass N-port of a lumped fallback chamber (add_to_network)
    from its static mass matrix (tier1.chamber_matrix_plans, model.chamber_matrices), as tier1.chamber_couplings puts
    it into plain Tier 1: X = rho G less its diagonal (the self masses are where they always are), entries below
    tier1.COUPLING_MIN of the smaller self mass left out. Empty without a matrix of this chamber alone or with fewer
    than two of its terminals in the network (block 4: the step where Tier 1 takes over from the FEM)."""
    from .tier1 import COUPLING_MIN
    rec = next((x for x in (getattr(model, "chamber_matrices", None) or {}).values()
                if list(x.get("parts") or []) == [name]), None)
    if rec is None:
        return {}, None
    r = model.regions[name]
    nodes = r.info.get("nodes", {})
    space = set(_space_nodes(model, name, roles))
    hooks = []
    for i, t in enumerate(rec["terms"]):
        dd = model.drivers.get(t)
        if dd is not None:
            sides = [k for k in ("front", "rear") if dd.get(k) == name and dd.get(f"{k}_node")]
            node = dd[f"{sides[0]}_node"] if len(sides) == 1 else None
        else:
            node = nodes.get(t)
        if node in space and all(node != h[1] for h in hooks):
            hooks.append((i, node))
    if len(hooks) < 2:
        return {}, None
    ix = [i for i, _ in hooks]
    X = rho * np.asarray(rec["G"], float)[np.ix_(ix, ix)]
    d = np.abs(np.diag(X)).copy()
    np.fill_diagonal(X, 0.0)
    X[np.abs(X) < COUPLING_MIN * np.minimum.outer(d, d)] = 0.0
    if not np.any(X):
        return {}, None
    return {node: f"{name}@lumped@coupling:{rec['terms'][i]}" for i, node in hooks}, X


def _space_nodes(model, name: str, roles: dict) -> list[str]:
    """The nodes of a space's surfaces that Tier 1 joins in its chamber node (caps and sealed rears are walls)."""
    r = model.regions[name]
    nodes = r.info.get("nodes", {})
    out = []
    for s in with_inner_drivers(r.surfaces, model.drivers, name):
        if roles.get(s) == "cap":
            continue
        dd = model.drivers.get(s)
        if dd is not None:
            out += [dd[f"{k}_node"] for k in ("front", "rear") if dd.get(k) == name and dd.get(f"{k}_node")]
        elif s in nodes:
            out.append(nodes[s])
    return list(dict.fromkeys(out))


def _gate_line(net, d: dict, fem, idx, upto: int) -> set:
    """A Tier 1 line of a Tier 2 space (its pieces and stubs, already in the network): open (no flow) at the FEM
    frequencies, unchanged elsewhere. Returns the line's nodes."""
    pairs = {(pc["node_a"], pc["node_b"]) for pc in d.get("pieces", [])} or {(d["node_a"], d["node_b"])}
    pairs |= {(n1, n2) for n1, n2, *_ in d.get("stub_nodes", ())}
    T_open = np.array([[1, OPEN], [0, 1]], complex)
    hit = set()
    for i in range(upto):
        a, c, Tf = net.twoports[i]
        if (a, c) in pairs:
            net.twoports[i] = (a, c, lambda fq, Tf=Tf: T_open if fem[idx[float(fq)]] else Tf(fq))
            hit |= {a, c}
    return hit


def component_volume(model, definition, name: str, without: str | None = None) -> float:
    """The volume of the Tier 2 group (FEM component) holding the space `name`, less the space `without` when it is
    in the group (a port's own bore); its own volume when it is in none."""
    roles = definition.surface_roles()
    regions = {n: r.surfaces for n, r in model.regions.items()}
    for g in groups(regions, model_kinds(model), set(model.drivers), cap_walls(roles)):
        if name in g:
            return float(sum(model.regions[n].volume for n in g if n != without))
    return float(model.regions[name].volume)


def qp_notes(model, definition, spaces) -> list[str]:
    """Ports with a QP next to a Tier 2 space in `spaces`: Tier 1 applies the port loss there with fb from the volume of
    the space's FEM component (design step 8: a port kept as a Tier 1 line next to any Tier 2 space, a line-kind one
    too); one note each for the Log. (Before step 8 the QP was left out next to a line-kind Tier 2 space.)"""
    from .definition import PORT_ENDS, port_end
    owners = {port_end(e.name, k): e for e in definition.of_kind("port") for k in PORT_ENDS}
    t2 = [n for n in spaces if n in model.regions]
    out = []
    for ln, d in model.lines.items():
        port = owners.get(d["a"])
        if port is None or owners.get(d["b"]) is not port or not port.params.get("QP") or ln in t2:
            continue
        ends = {d["node_a"], d["node_b"]}
        if any(x.kind == "chamber" and x.info.get("node") in ends for x in model.regions.values()):
            continue                                 # a Tier 1 chamber next to it: Tier 1 applies the QP as always
        for n in t2:
            r = model.regions[n]
            nodes = set(r.info.get("nodes", {}).values())
            if n in model.lines:
                d2 = model.lines[n]
                nodes |= {d2["node_a"], d2["node_b"]}
                nodes |= {x for pc in d2.get("pieces", []) for x in (pc["node_a"], pc["node_b"])}
            if ends & nodes:
                out.append(f"{port.name}: QP {port.params['QP']:g} with fb from the Tier 2 component of {n} "
                           f"({component_volume(model, definition, n, without=ln) * 1e3:.2f} L)")
                break
    return out


def _junction_fem(net, model, gs, idx, upto: int) -> list[str]:
    """A Tier 1 line tapped on a Tier 2 line carries the branch's junction mass (tier1.junction_corrections) in
    its T; at the FEM frequencies the FEM has the 3D flow at the junction, so the correction is taken off there (a
    series mass -M at that end) and not counted twice (design step 8)."""
    out = []
    in_group = {n: g for g in gs for n in g}
    fem_of = getattr(model, "tier2_fem", {}) or {}
    for ln, d in model.lines.items():
        r = model.regions.get(ln)
        if r is None or is_tier2(r):
            continue
        for srf, j in (r.info.get("junction") or {}).items():
            fem = fem_of.get(in_group.get(j.get("main")))
            if fem is None or not fem.any() or not j.get("mass") or j.get("end") not in ("a", "b"):
                continue
            pcs = d.get("pieces") or [d]
            pc = pcs[0] if j["end"] == "a" else pcs[-1]
            for i in range(upto):
                a, c, Tf = net.twoports[i]
                if (a, c) != (pc["node_a"], pc["node_b"]):
                    continue

                def Tn(fq, Tf=Tf, M=float(j["mass"]), end=j["end"], fem=fem):
                    T = Tf(fq)
                    if not fem[idx[float(fq)]]:
                        return T
                    Sm = np.array([[1, -2j * np.pi * fq * M], [0, 1]], complex)
                    return Sm @ T if end == "a" else T @ Sm
                net.twoports[i] = (a, c, Tn)
                out.append(f"{ln}: junction mass at {srf}, {j['t'] * 1e3:.1f} mm, left out at the FEM frequencies of "
                           f"{j['main']}. The FEM has the junction's flow")
                break
    return out


END_FIT = 3                          # the lowest FEM frequencies the static end mass of a port terminal is fitted on
END_FIT_KD = 0.25                    # ... while k times the component's size (V^1/3) stays below this (quasi-static)
END_FIT_CURV = 0.1                   # ... and the fit's omega^2 term stays below this share of the static mass


def terminal_lf_mass(rec, terminal: str, air: Air = AIR) -> float | None:
    """The static (k -> 0) acoustic mass (kg/m^4) of a terminal's own term in an FEM record: Im(Z_s) = omega M -
    1 / (omega C) + O(omega^3), Z_s = -Z (the record's sign), C the component's compliance, fitted as M + b omega^2
    over the END_FIT lowest frequencies; None when they are not quasi-static (k V^1/3 above END_FIT_KD, or the
    omega^2 term above END_FIT_CURV of M at the highest of them: a resonance inside the component close) or the
    terminal is not in the record."""
    if rec is None or terminal not in list(rec["terminals"]) or len(rec["f"]) < END_FIT:
        return None
    i = list(rec["terminals"]).index(terminal)
    f = np.asarray(rec["f"], float)
    k = np.argsort(f)[:END_FIT]
    if 2 * np.pi * f[k].max() / air.c * float(rec["volume"]) ** (1 / 3) > END_FIT_KD:
        return None
    w = 2 * np.pi * f[k]
    x = np.imag(-np.asarray(rec["Z"])[k, i, i]) / w
    if rec.get("lossy"):
        # B-114: with losses the low-frequency compliance is not V / (rho c^2) (the wall layer's and the stuffing's
        # heat exchange make it larger), so it is fitted too: Im(Z_s) / omega = M - 1 / (omega^2 C') + b omega^2
        M, s, b = np.linalg.lstsq(np.column_stack([np.ones_like(w), -1 / w ** 2, w ** 2]), x, rcond=None)[0]
    else:
        C = float(rec["volume"]) / (air.rho * air.c ** 2)
        M, b = np.linalg.lstsq(np.column_stack([np.ones_like(w), w ** 2]), x + 1 / (w ** 2 * C), rcond=None)[0]
    if not np.isfinite(M) or M <= 0 or abs(b) * w.max() ** 2 > END_FIT_CURV * M:
        return None
    return float(M)


def static_end_masses(md, terminals, order: int = 2, air: Air = AIR) -> dict:
    """B-087: {terminal: M (kg/m^4)} the static (k -> 0) acoustic mass of each terminal moving at uniform velocity into
    its own space ALONE: the potential flow in that space's elements only, the terminal's flux in, the rest of its
    boundary rigid (the other terminals and the faces it shares with the component's other spaces), the space's
    compression as a uniform sink; M = rho integral |grad phi|^2 / Q^2. On the record's own mesh and elements (P2,
    curved cells as the FEM), so it is what terminal_lf_mass gives for a component of that one space (case 3 of the
    entry rule), and it holds for a terminal of a component of several spaces (case 5), where the record's own term
    also carries the other spaces (a port between them: its mass share). Terminals on an internal face (a split
    diaphragm) or without facets are left out."""
    from skfem import Basis, BilinearForm, ElementTetP1, ElementTetP2, FacetBasis, LinearForm, asm
    from skfem.helpers import dot, grad
    from .extraction import solve_spd
    from .meshing import facet_mapping
    m = md.mesh
    e = ElementTetP1() if order == 1 else ElementTetP2()
    owner = -np.ones(m.nelements, int)
    names = list(md.elements)
    for i, n in enumerate(names):
        owner[np.asarray(md.elements[n], int)] = i
    fmap = facet_mapping(m)
    out = {}
    for t in terminals:
        fac = np.asarray(md.facets.get(t, ()), int)
        if not len(fac) or np.any(m.f2t[1, fac] >= 0):
            continue
        reg = owner[m.f2t[0, fac]]
        if np.any(reg < 0) or len(set(reg.tolist())) != 1:
            continue
        el = np.asarray(md.elements[names[int(reg[0])]], int)
        rb = Basis(m, e, intorder=4, elements=el)
        K = asm(BilinearForm(lambda u, v, w: dot(grad(u), grad(v))), rb).tocsr()
        mv = asm(LinearForm(lambda v, w: v), rb)
        bt = asm(LinearForm(lambda v, w: v), FacetBasis(m, e, facets=fac, intorder=6, mapping=fmap))
        A, V = float(bt.sum()), float(mv.sum())
        if A <= 0 or V <= 0:
            continue
        dofs = np.unique(rb.element_dofs)[1:]             # one point held at 0: the flux in equals the sink
        Ks = K[dofs][:, dofs].tocsr()
        r = (bt - A / V * mv)[dofs]
        x = solve_spd(Ks, r, 3, tol=1e-11, what="end mass", plain=True)[0]
        out[t] = float(air.rho * (x @ r) / A ** 2)
    return out


def _port_end_fem(net, model, gs, idx, upto: int) -> list[str]:
    """The entry rule (B-065 with B-085; docs/engine/tier2_step2/design.md 1.5b). Tier 1's entry correction of a line's end
    (tier1.entry_length) is the near field on the CHAMBER's side of that end. It is counted once at every frequency,
    by the model that holds the chamber's side there, and it always sits on the line's profile (tier1 assemble:
    lumped_or_fem_chamber; never on the lumped fallback's link):
      1. chamber Tier 1 (plain Tier 1; a Tier 2 chamber's lumped fallback outside the FEM range, after Stop or a
         failed FEM): the profile's entry correction, from the line or the gated Tier 2 line's fallback;
      2. chamber and line in one FEM component (a whole run, the port as air): the FEM's own flow; the line is gated
         at the FEM frequencies, Tier 1 adds nothing;
      3. chamber in the FEM, the line Tier 1 (a port as "Tier 1 line (with loss)", or a chamber set to Tier 2 alone
         with its port as a line), the component that one space: Tier 1's entry correction in place of the FEM
         terminal's uniform-velocity static end mass (below; the profile keeps it, the line's end takes minus the
         FEM's at the FEM frequencies);
      4. chamber Tier 1, the line in the FEM (a port's bore set to Tier 2 alone): the FEM holds the bore's side of
         the terminal only; the entry correction goes in series with that terminal (_line_end_masses);
      5. chamber in an FEM component of several spaces: as case 3, with the static mass of the FEM terminal moving
         into its own space alone (static_end_masses, rec["static_end_mass"], on the record's mesh; B-087, 21.11).
         Without it (a record solved before, or a single space whose lowest FEM frequencies are not quasi-static):
         the FEM terminal's own end mass; the line's end takes minus the entry correction at the FEM frequencies.
    Case 3 and 5 here. A Tier 1 line entering a Tier 2 chamber (a port kept as "Tier 1 line (with loss)", or a port
    of a chamber set to Tier 2) carries Tier 1's entry correction there (tier1.entry_length: the chamber's static
    flow from a uniform source, continuous with the bore's). The FEM terminal on the same surface moves at uniform
    velocity, which carries more near-field mass than the real flow out of the bore (Ported_Box: 6.89 against 6.38
    kg/m^4, its Helmholtz zero 0.5 % low; B-065). At the FEM frequencies the line's end takes a series mass of minus
    the FEM terminal's static mass (terminal_lf_mass), so that end carries Tier 1's entry correction in place of the
    FEM's: the FEM keeps the compliance, the modes and all above the static term. Where the component is that one
    space the record's own static term is the terminal's (the entry correction is its static flow alone); with more
    spaces the record's term also holds the others (a port between two chambers: its mass share), so the terminal's
    static mass into its own space alone is solved on the record's mesh (static_end_masses: Ported_Box 6.88272 against
    the record's 6.88271 kg/m^4; Bandpass_box Port 2 5.92 against Tier 1's entry correction 5.09). Without either
    the end takes minus the entry correction: the FEM's own end mass, as before B-065, never both."""
    out = []
    st = getattr(model, "tier2", None)
    fem_of = getattr(model, "tier2_fem", {}) or {}
    for g in gs:
        rec = (st.records if st is not None else {}).get(g)
        fem = fem_of.get(g)
        if rec is None or fem is None or not fem.any():
            continue
        terms = {t["surface"] for t in model.tier2_terms.get(g, [])}
        for ln, d in model.lines.items():
            r = model.regions.get(ln)
            if r is None or is_tier2(r) or ln in g:
                continue
            pcs = d.get("pieces") or [d]
            p0, p1 = pcs[0].get("profile"), pcs[-1].get("profile")
            for end, srf, Me in (("a", d.get("a"), getattr(p0, "entry_mass", 0.0)),
                                 ("b", d.get("b"), getattr(p1, "exit_mass", 0.0))):
                if srf not in terms or not Me or srf in (r.info.get("junction") or {}):
                    continue
                M = (terminal_lf_mass(rec, srf, model.air) if len(g) == 1     # B-087: several spaces, the static
                     else (rec.get("static_end_mass") or {}).get(srf))    # mass of the opening into its space alone
                pc = pcs[0] if end == "a" else pcs[-1]
                for i in range(upto):
                    a, c, Tf = net.twoports[i]
                    if (a, c) != (pc["node_a"], pc["node_b"]):
                        continue

                    def Tn(fq, Tf=Tf, M=(Me if M is None else M), end=end, fem=fem):
                        T = Tf(fq)
                        if not fem[idx[float(fq)]]:
                            return T
                        Sm = np.array([[1, -2j * np.pi * fq * M], [0, 1]], complex)
                        return Sm @ T if end == "a" else T @ Sm
                    net.twoports[i] = (a, c, Tn)
                    if M is None:                    # (a record of several spaces solved before B-087)
                        why = "more than one space in it" if len(g) > 1 else "its lowest frequencies not quasi-static"
                        out.append(f"{ln}: end {srf} at the FEM of {group_name(g)}, {why}. The FEM opening's "
                                   f"end mass is used there, Tier 1's entry correction {Me:.2f} kg/m⁴ taken off. "
                                   "End mass high, tuning about 0.5 % low")
                    else:
                        out.append(f"{ln}: end {srf} at the FEM of {group_name(g)}. Tier 1's entry correction "
                                   f"{Me:.2f} kg/m⁴ in place of the FEM opening's end mass {M:.2f} kg/m⁴")
                    break
    return out


def _line_end_masses(model, group, terms) -> tuple[dict, list[str]]:
    """Case 4b of the entry rule (_port_end_fem): a line of this group (a Tier 2 space whose Tier 1 kind is a line,
    e.g. a port's bore set to Tier 2 alone) whose end opens into a Tier 1 chamber outside the group (that end a
    terminal of the group). The FEM holds the bore's side of that terminal only; the chamber's near field (Tier 1's
    entry correction, on the gated line's profile) would be missing at the FEM frequencies. Returns ({terminal: the
    entry correction (kg/m^4)}, notes), the mass put in series with that terminal (_record_Y)."""
    ids = {t["surface"] for t in terms}
    out, notes = {}, []
    for ln in group:
        d, r = model.lines.get(ln), model.regions.get(ln)
        if d is None or r is None or r.kind != "line":
            continue
        pcs = d.get("pieces") or [d]
        for srf, Me in ((d.get("a"), getattr(pcs[0].get("profile"), "entry_mass", 0.0)),
                        (d.get("b"), getattr(pcs[-1].get("profile"), "exit_mass", 0.0))):
            if srf in ids and Me:
                out[srf] = out.get(srf, 0.0) + float(Me)
                notes.append(f"{ln}: end {srf} at the FEM of {group_name(group)}. Tier 1's entry correction "
                             f"{Me:.2f} kg/m⁴ in series with that opening, as the chamber's side of it is Tier 1")
    return out, notes


def terminal_Z(rec, k: int, terms, end_mass: dict | None = None, end_R: dict | None = None) -> np.ndarray:
    """The record's impedance matrix at its frequency index k as the network sees it from the terminals' nodes:
    end_mass {terminal: M (kg/m^4)} a series mass between a terminal and its node (_line_end_masses, case 4b of the
    entry rule): Z_s = -Z gains j w M there; end_R {terminal: R (Pa s/m^3)} a series resistance there (a port's QP at
    its outer terminal, port_loss_fem): Z_s gains R. The solve (_record_Y) and the FEM field (tier2_field.states) both
    use it, so the field is driven by the terminal flows the network solved."""
    Zk = np.array(rec["Z"][k], complex)
    w = 2 * np.pi * float(rec["f"][k])
    for j, t in enumerate(terms):
        name = t["surface"] if isinstance(t, dict) else t
        M = float((end_mass or {}).get(name, 0.0))
        if M:
            Zk[j, j] -= 1j * w * M
        R = (end_R or {}).get(name, 0.0)
        R = R.at(rec["f"][k]) if hasattr(R, "at") else float(R)   # losses.EndResistance: varies with f
        if R:
            Zk[j, j] -= R
    return Zk


def _record_Y(rec, terms, idx: dict, nf: int, end_mass: dict | None = None, end_R: dict | None = None, skip=None):
    """(Y (nf, k, k), FEM mask (nf,), FEM frequencies off the grid, singular ones) of a group's record on the model's
    grid idx {f: i}; mask None when the record does not fit the terminals (or there is none). end_mass {terminal:
    M (kg/m^4)}: a series mass between the terminal and its node (terminal_Z); end_R {terminal: R}: a series
    resistance there. skip: a bool mask on the grid where the record is left out (Tier 1's network in the edge band,
    edge_weights)."""
    Y = np.zeros((nf, len(terms), len(terms)), complex)
    if rec is None or not terms or [t["surface"] for t in terms] != list(rec["terminals"]):
        return Y, None, 0, 0
    fem = np.zeros(nf, bool)
    off, sing = 0, 0                                 # FEM frequencies not used: said in the Log
    for k, fk in enumerate(rec["f"]):
        i = idx.get(float(fk))
        if i is None:
            off += 1
            continue
        if skip is not None and skip[i]:
            continue
        Zk = terminal_Z(rec, k, terms, end_mass, end_R)
        try:
            Yk = -np.linalg.inv(Zk)
        except np.linalg.LinAlgError:
            sing += 1
            continue
        Y[i] = (Yk + Yk.T) / 2                       # reciprocal (the FEM matrix is complex symmetric)
        fem[i] = True
    return Y, fem, off, sing


def dish_behind_mass(model, terms, Y, fem, w, air, V_bulk: float | None = None) -> None:
    """B-266: a driver face's cone dish (Tier1Model.network, B-192) is air taken from the space behind the face's
    inside air mass, as in Tier 1.

    Tier 1 puts the dish compliance C_d at the space's node and the inside air mass m_in in the driver's moving mass.
    At the FEM frequencies the FEM carries m_in itself and the node is the face, so the same shunt sat in front of the
    mass: on a 139 L sealed box with a 21 in cone it gave 74 % of the dish's Fc shift, 0.3 % low. Here, per FEM
    frequency, on Z = Y^-1 seen from the nodes, less the node's own shunt D = j w C_d afterwards:
    - V_bulk given (spaces Tier 1 lumps as chambers, volume V_bulk): the dish comes off the bulk compliance C that every
      terminal shares, Z + (1 / (j w (C + sum C_d)) - 1 / (j w C)) 1 1^T. Exact with any number of faces and their
      mutual masses.
    - Otherwise (a line, also one the FEM covers whole, B-317): behind each face's own mass, as Tier 1's line node.
      A = Z - M, M the faces' j w m_in / Sd^2 on the diagonal, Z' = (A^-1 + D)^-1 + M, written (I + A D)^-1 A + M
      since A can be singular.
    In place on Y. tests/physics/test_tier2_sealed_dish_closed_form.py."""
    dish_at = getattr(model, "dish_at", None) or {}
    if not dish_at:
        return
    rc2 = air.rho * air.c ** 2
    faces = []
    for a, t in enumerate(terms):
        for x in dish_at.get(t["node"], ()):
            if t["surface"] in (x["driver"], terminal_id(x["driver"], x["side"])) and x["Sd"] > 0:
                faces.append((a, x["V"] / rc2, x["m"] / x["Sd"] ** 2))
    if not faces:
        return
    n = Y.shape[1]
    C = V_bulk / rc2 if V_bulk else 0.0
    Cd_sum = sum(Cd for _, Cd, _ in faces)
    if C and C + Cd_sum <= 0:
        return
    for i in np.flatnonzero(fem):
        jw = 1j * w[i]
        M, D = np.zeros((n, n), complex), np.zeros((n, n), complex)
        for a, Cd, Ma in faces:
            M[a, a] += jw * Ma
            D[a, a] += jw * Cd
        try:
            Z = np.linalg.inv(Y[i])
            if C:
                Yn = np.linalg.inv(Z + (1 / (jw * (C + Cd_sum)) - 1 / (jw * C)) * np.ones((n, n)))
            else:
                A = Z - M
                Yn = np.linalg.inv(np.linalg.solve(np.eye(n) + A @ D, A) + M)
        except np.linalg.LinAlgError:
            continue
        Y[i] = (Yn + Yn.T) / 2 - D


def port_loss_fem(model, definition, group, terms, rec) -> tuple[dict, list[str]]:
    """Port loss QP where a port's bore is air in the FEM (step 3): Tier 1 puts R = w_b M / QP (Tier1Model.port_loss:
    w_b and M as Tier 1 computes them, fb from the FEM component's volume) in series on the port's line, which is gated
    (open) at the FEM frequencies, so there the same R goes in series with the port's outer FEM terminal (the radiating
    end; the same volume velocity runs through the whole bore at the frequencies QP describes). Only with a lossy record
    (Tier2Settings.losses on): a lossless record keeps step 2's behaviour (no QP at the FEM frequencies). Returns
    ({terminal: R}, notes for the Log, details: the R applied, not a Log line)."""
    out, notes, details = {}, [], []
    ids = {t["surface"] for t in terms}
    if rec is None or not rec.get("lossy") or not hasattr(model, "port_loss"):
        return out, notes, details
    for ln in group:
        r = model.regions.get(ln)
        if ln not in model.lines or r is None or r.kind != "line":
            continue
        ql = model.port_loss(definition, ln)
        if ql is None:
            continue
        if ql["outer"] in ids:
            out[ql["outer"]] = out.get(ql["outer"], 0.0) + ql["R"]
            details.append(f"{ql['port'].name}: QP {ql['QP']:g} at the FEM frequencies as R = {ql['R']:.3g} Pa·s/m³ "
                           f"in series with its outer opening {ql['outer']}, fb {ql['fb']:.1f} Hz")
        else:
            notes.append(f"{ql['port'].name}: QP {ql['QP']:g} not applied in the FEM range of {group_name(group)}. "
                         "Both port ends are inside the FEM")
    ends = port_end_fem(model, definition, group, ids)
    if ends:
        from .losses import EndResistance
        for t, e in ends.items():
            out[t] = EndResistance(float(out.get(t, 0.0)), tuple(e), model.air)
    return out, notes, details


def port_end_fem(model, definition, group, ids) -> dict:
    """{terminal: [(sign, area, rim)]}: the viscous loss where the flow turns into a port's end (B-312,
    losses.port_end_resistance) at the FEM terminals that are port ends. The FEM holds it where the panel round the
    end is FEM air: on its walls' tangential gradient. Tier 1's port line holds it at both ends (Tier1Model.port_end_R).
    A bore in the FEM with an end on a terminal: the panel outside that end is not FEM air, so +1 there. A port kept as a
    Tier 1 line with an end on the FEM: the FEM's panel has it and so does the line, so -1 there."""
    from . import losses
    from .definition import PORT_ENDS, port_end
    if not losses.PORT_END_VISCOUS:
        return {}
    openings = getattr(model, "port_ends", None) or {}
    g = set(group)
    out = {}
    for e in definition.of_kind("port"):
        ends = [port_end(e.name, k) for k in PORT_ENDS]
        in_fem = any(n in g and set(ends) <= set(model.regions[n].surfaces) for n in g if n in model.regions)
        as_line = any(n not in g and {d.get("a"), d.get("b")} == set(ends) for n, d in model.lines.items())
        if not (in_fem or as_line):
            continue
        for s_ in ends:
            if s_ in ids and s_ in openings:
                out.setdefault(s_, []).append((1.0 if in_fem else -1.0, *openings[s_]))
    return out


def driver_fem_sides(model, definition) -> dict:
    """{driver or passive radiator: int array on model.f}: how many of its sides are FEM terminals at each frequency
    (a side counts at the FEM frequencies of the group that holds it). The moving-mass rule (design 1.5) uses it."""
    out = {}
    for dn, fl in driver_fem_side_flags(model, definition).items():
        out[dn] = sum(x.astype(int) for x in fl.values())
    return out


def driver_fem_side_flags(model, definition) -> dict:
    """{driver or passive radiator: {side: bool array on model.f}}: where each side is an FEM terminal (the FEM
    frequencies of the group that holds it); sides never in the FEM are left out."""
    st = getattr(model, "tier2", None) or Tier2State()
    roles = definition.surface_roles()
    f = np.asarray(model.f, float)
    idx = {float(fi): i for i, fi in enumerate(f)}
    regions = {n: r.surfaces for n, r in model.regions.items()}
    out = {}
    for g in groups(regions, model_kinds(model), set(model.drivers), cap_walls(roles)):
        _, fem, _, _ = _record_Y(st.records.get(g), group_terminals(model, g, roles), idx, len(f),
                                 skip=getattr(model, "tier2_skip", None))
        if fem is None or not fem.any():
            continue
        for dn, dd in model.drivers.items():
            for side in SIDES:
                if dd.get(side) in g and dd.get(f"{side}_node") is not None:
                    fl = out.setdefault(dn, {})
                    fl[side] = fl.get(side, np.zeros(len(f), bool)) | fem.astype(bool)
    return out


def moving_mass_sides(dd: dict, fem_sides) -> np.ndarray | int:
    """n(f): the faces whose air load the network supplies, each taking its held share off Mms (driver.held_per_face,
    B-294; tier1's mass rule): the radiator faces (their radiation
    impedance carries it), plus the FEM faces at the frequencies where a face is in the FEM (design 1.5). A face into a
    Tier 1 space keeps its m_a here (Tier1Settings inside_air_mass "baffle"; the default puts its own inside mass in
    place, tier1.inside_air_masses). B-053 (21.11): outside the FEM it was 1 whatever the faces ("the network supplies
    one"): an open baffle's two radiator faces lost one air load too few (measured.baffle_response, the FRD's
    infinite baffle, takes two), a driver with both faces inside one too many."""
    rad = sum(1 for side in SIDES if dd.get(side) is None and dd.get(f"{side}_node") is not None)
    if fem_sides is None or not np.any(fem_sides):
        return rad
    return np.where(np.asarray(fem_sides) > 0, rad + np.asarray(fem_sides), rad)


def add_to_network(net, model, definition) -> list[str]:
    """The Tier 2 groups of a Tier1Model as network elements (see the module docstring). Outside the FEM frequencies
    (and when there is no FEM record) each space is its own Tier 1 model: its line (assembled, opened at the FEM
    frequencies) or its lumped chamber (with its stuffing / QB). Returns notes for the Log; the model's tier2_details
    gets the internal steps (end and junction masses, QP as a resistance, fb from the FEM volume), not Log lines."""
    from .losses import Stuffing, chamber_admittance
    roles = definition.surface_roles()
    st = getattr(model, "tier2", None) or Tier2State()
    regions = {n: r.surfaces for n, r in model.regions.items()}
    drivers = set(model.drivers)
    air, f = model.air, np.asarray(model.f, float)
    idx = {float(fi): i for i, fi in enumerate(f)}
    w = 2 * np.pi * f
    upto = len(net.twoports)                         # the Tier 1 elements (the N-ports come after)
    gs = groups(regions, model_kinds(model), drivers, cap_walls(roles))
    notes = []
    model.tier2_details = details = qp_notes(model, definition, [n for g in gs for n in g])
    model.tier2_terms, model.tier2_centres = {}, {}  # the result keeps their pressures (the FEM field, tier2_field)
    model.tier2_fem = {}                             # group -> FEM frequency mask on model.f
    model.tier2_end_mass = {}                        # group -> {terminal: series end mass} (terminal_Z, the field)
    model.tier2_end_R = {}                           # group -> {terminal: series resistance} (port QP, step 3)
    for g in gs:
        gn = group_name(g)
        terms = group_terminals(model, g, roles)
        model.tier2_terms[g] = terms
        rec = st.records.get(g)
        ends, end_notes = _line_end_masses(model, g, terms)
        model.tier2_end_mass[g] = ends
        ends_R, qp_txt, qp_details = port_loss_fem(model, definition, g, terms, rec)
        model.tier2_end_R[g] = ends_R
        Y, fem, off, sing = _record_Y(rec, terms, idx, len(f), ends, ends_R, getattr(model, "tier2_skip", None))
        if fem is not None and fem.any():
            # B-317: the bulk form only for spaces Tier 1 lumps as chambers. A line the FEM covers (B-189) is
            # assembled as kind "tier2" with no line; its Tier 1 kind says it is a line (a tapped horn's whole path).
            bulk = not any((model.regions[n].info.get("tier1_kind") or model.regions[n].kind) == "line"
                           for n in g)
            dish_behind_mass(model, terms, Y, fem, w, air,
                             sum(model.regions[n].volume for n in g) if bulk else None)
            notes += qp_txt
            details += end_notes + qp_details
        if fem is not None:
            for k_, why in ((sing, "singular impedance matrix at {} FEM frequenc{}"),
                            (off, "{} FEM frequenc{} not on the Tier 1 grid")):
                if k_:
                    notes.append(f"{gn}: {why.format(k_, 'y' if k_ == 1 else 'ies')}. {fallback_text(model, g)} "
                                 "used there")
        elif rec is not None:
            notes.append(f"{gn}: the stored FEM result has other openings. {fallback_text(model, g)} used")
        if fem is None:
            fem = np.zeros(len(f), bool)
        model.tier2_fem[g] = fem
        both = sorted(dn for dn, dd in model.drivers.items() if any(
            dd.get("front") == dd.get("rear") == n and model.regions[n].kind != "line" for n in g))
        if both and not fem.all():                       # the lumped fallback joins the two sides (as Tier 1)
            from .definition import drivers_text         # 3 or more counted (the user, 13.11)
            notes.append(f"{gn}: {drivers_text(both)} front and rear in one lumped chamber "
                         f"{'outside the FEM range' if fem.any() else 'without an FEM result'}. Short-circuited there, "
                         "as in Tier 1")
        # the spaces' own Tier 1 models (all frequencies but the FEM ones)
        Yg = 1j * w * sum(model.regions[n].volume for n in g) / (air.rho * air.c ** 2)
        inner = set()
        for n in g:
            r = model.regions[n]
            if r.kind == "line" and n in model.lines:
                inner |= _gate_line(net, model.lines[n], fem, idx, upto)
                continue
            lo = definition.region_losses(r.info.get("key") or r.surfaces)
            from .tier1 import chamber_wall_area
            Yl = chamber_admittance(f, r.volume, Stuffing.from_dict(lo.get("stuffing")), float(lo.get("fill", 1.0)),
                                    lo.get("QB"), air, chamber_wall_area(r))
            centre = f"{n}@lumped"
            model.tier2_centres[n] = centre
            Yc = np.where(fem, 1j * w * r.volume / (air.rho * air.c ** 2), Yl)
            net.add_shunt(centre, lambda fq, Yc=Yc: Yc[idx[float(fq)]])
            Zl = np.where(fem, OPEN, 1j * w * air.rho * LINK_MASS)   # (a line's entry correction into the chamber
            mids, X = _fallback_coupling(model, n, roles, air.rho)    # is on the line's profile: entry_rule, B-085)
            for node in _space_nodes(model, n, roles):
                net.add_series(node, mids.get(node, centre), lambda fq, Zl=Zl: Zl[idx[float(fq)]])
                inner.add(node)
            if mids:                                     # the chamber's mutual air masses, as plain Tier 1 has them
                net.add_mass_coupling(centre, list(mids.values()), X)   # (tier1.chamber_couplings): at the FEM
                inner |= set(mids.values())              # frequencies the links are open and the N-port carries no flow
        if fem.any():                                    # nodes inside the FEM domain: isolated at FEM frequencies
            Yi = np.where(fem, Yg, 0)
            for node in sorted(inner - {t["node"] for t in terms}):
                net.add_shunt(node, lambda fq, Yi=Yi: Yi[idx[float(fq)]])
        # the N-port at the FEM frequencies
        for a in range(len(terms)):
            Ys = Y[:, a, :].sum(axis=1)
            net.add_shunt(terms[a]["node"], lambda fq, Ys=Ys: Ys[idx[float(fq)]])
            for b in range(a + 1, len(terms)):
                y = -Y[:, a, b]
                Zs = np.full(len(f), OPEN, complex)
                ok = fem & (np.abs(y) > 0)
                Zs[ok] = 1 / y[ok]
                net.add_series(terms[a]["node"], terms[b]["node"], lambda fq, Zs=Zs: Zs[idx[float(fq)]])
        if not fem.any():
            continue
        if rec is not None and rec.get("losses"):
            notes.append(f"{gn}: FEM with {loss_note(rec['losses'])}")
        elif any(Stuffing.from_dict(definition.region_losses(model.regions[n].info.get("key") or model.regions[n].surfaces).get("stuffing")) is not None
                 for n in g):
            notes.append(f"{gn}: stuffing ignored in the Tier 2 range because Tier 2 losses are off. It applies "
                         "outside that range")
        elif rec is not None and not rec.get("lossy"):
            notes.append(f"{gn}: FEM with lossless air. Tier 2 losses are off")
        if not fem.all():
            band = edge_band(rec, f)                     # (B-066: the range set, then the band to Tier 1)
            top = band[0] if band is not None else float(f[fem].max())
            notes.append(f"{gn}: FEM {f[fem].min():.0f}-{top:.0f} Hz, {fallback_text(model, g)} outside")
            if band is not None:                         # (an internal step: the 'Tier 2 used' line has the range)
                details.append(f"{gn}: the result moves from the FEM to Tier 1 over {band[0]:.0f}-{band[1]:.0f} Hz")
    details += _junction_fem(net, model, gs, idx, upto)
    details += _port_end_fem(net, model, gs, idx, upto)
    return notes


def edge_band(rec, f) -> tuple[float, float] | None:
    """B-066: (top, end) of a record's edge band on the grid f: from the top of the range set (rec["top"]) to the
    record's last frequency, where the result is Tier 1's; None without one (a record from before, or one whose range
    set reaches Tier 1's top)."""
    if rec is None or not rec.get("top") or not len(rec["f"]) or not len(f):
        return None
    top, end = float(rec["top"]), float(np.max(rec["f"]))
    return (top, end) if end > top * (1 + 1e-9) else None


def edge_weights(model) -> np.ndarray | None:
    """B-066: the share of Tier 1 in the result at each frequency of model.f: 0 up to the top of the FEM range set,
    rising as a raised cosine in log f over each record's edge band (edge_band) to 1 at its last FEM frequency, where
    Tier 1 takes over; None when no record has an edge band. Tier1Model.solve solves the edge band's frequencies again
    with Tier 1's network there (tier2_skip) and blends the two (blend_arrays)."""
    st = getattr(model, "tier2", None)
    if st is None:
        return None
    f = np.asarray(model.f, float)
    w = np.zeros(len(f))
    for rec in st.records.values():
        band = edge_band(rec, f)
        if band is None:
            continue
        top, end = band
        x = np.clip(np.log(f / top) / np.log(end / top), 0.0, 1.0)
        on = (f > top * (1 + 1e-9)) & (f <= end * (1 + 1e-9))
        w = np.maximum(w, np.where(on, 0.5 - 0.5 * np.cos(np.pi * x), 0.0))
    return w if w.any() else None


def blend_arrays(fem, t1, k, w):
    """B-066: the FEM's result arrays (Tier1Model._arrays: nested dicts of arrays over f) moved towards Tier 1's
    (t1, the same layout, at the indices k only) by the weights w (at k): level and phase apart, |x| = |a|^(1-w)
    |b|^w and the phase along the shorter way, so a level in dB is (1-w) of the FEM's plus w of Tier 1's and no
    cancellation appears between them. Values that are not complex arrays over f are kept. Changes fem in place."""
    if isinstance(fem, dict):
        for key, v in fem.items():
            if key in t1:
                r = blend_arrays(v, t1[key], k, w)
                if r is not None:
                    fem[key] = r
        return fem
    if not isinstance(fem, np.ndarray) or fem.ndim != 1 or not isinstance(t1, np.ndarray) or len(t1) != len(k):
        return None
    if not (np.iscomplexobj(fem) or np.iscomplexobj(t1)):
        out = np.array(fem, float)                       # (a real quantity: a straight blend)
        out[k] = (1 - w) * out[k] + w * np.asarray(t1, float)
        return out
    out = np.array(fem, complex)
    a, b = out[k], np.asarray(t1, complex)
    ok = (np.abs(a) > 0) & (np.abs(b) > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        geo = a * np.exp(w * np.log(np.where(ok, b / np.where(ok, a, 1), 1)))
    out[k] = np.where(ok, geo, (1 - w) * a + w * b)
    return out


def to_store(cache: dict) -> tuple[dict, dict]:
    """Records as JSON index + NumPy arrays (the project file; no pickle)."""
    index, arrays = {}, {}
    for i, (k, r) in enumerate(cache.items()):
        meta = {x: v for x, v in r.items() if x not in ("f", "Z", "field")}   # (the field: this session only)
        index[k] = dict(meta, n=i)
        arrays[f"f{i}"] = np.asarray(r["f"], float)
        arrays[f"Z{i}"] = np.asarray(r["Z"], complex)
    return index, arrays


def from_store(index: dict, arrays: dict) -> dict:
    out = {}
    for k, meta in index.items():
        i = meta.pop("n")
        out[k] = dict(meta, f=arrays[f"f{i}"], Z=arrays[f"Z{i}"])
    return out
