"""The user's definition of an enclosure, and the build that replays it onto the geometry.

A definition is a list of elements kept in the project file.  Surfaces are stored by how they were made,
not by B-rep tags, so they rebuild after a re-import of an edited model:

    boundary  a surface in the air with a role (mouth, throat, interface, termination), made by
              method "opening": an opening found on the envelope, by centre / area fingerprint
              method "edge":    the closed edge loop through the edge nearest a point (a click near the rim)
              method "section": a plane clipped to the air piece containing a point; the plane is an axis
                                plane (axis, value) or any plane (origin, normal, offset), e.g. from a face;
                                "points" (instead of "point") takes several pieces of the same plane, e.g. a
                                passage that braces cut into pieces
              method "faces":   wall faces of the model (key "faces", by centre / area), for a termination:
                                the closed end of a line
    driver    a Thiele/Small driver with its own radiating surface (made the same ways, key "surface");
              which side is the front; optional motor proxy behind the surface.  A diaphragm modelled as a
              solid has two sides that are different faces: method "faces" lists the front faces and the
              rear faces of the model by centre / area fingerprint.  A driver parameter "sealed_rear" (in
              params["driver"], from the library entry): the rear is closed in the driver itself (a dome, a
              sealed-back mid, a compression driver): the rear is no acoustic terminal, the air behind the cut-out
              does not load it (a wall of that space) and no motor proxy is placed
    port      a port: its two ends (end A and end B), each a surface made the ways above; the air between them
              is the port (a 1D line in Tier 1). An end opens to the outside or into a chamber, so a port can
              vent a box, or join two chambers (bandpass enclosures)
    brace     a plate of panel material in the air (key "face": one of its faces by centre / area; the plate is
              that face and the parallel face behind it). Mode "keep" (solid), "ignore" (filled with air before
              the air is made: quicker, and a line may become 2.5D) or "loss" (ignored, and counted in Tier 1: a
              perforated-plate mass across the flow, or its volume back off the line along the flow)
    floor     a rigid plane x[axis] = value (half-space results); it also sets the up axis
    wall      a rigid plane like the floor, on another axis: floor + wall = quarter space, + two walls = eighth
    ear       an observation point

`build()` imports the STEP file, finds the air, applies the motor proxies, makes the surfaces, splits the
air into regions, names them and reports what each element connects.  The model sits in a box of
surrounding air, so the outside is one region ("Exterior") joined to the inside through the openings
until boundaries close them.  The build is deterministic and needs no GUI.  Units: SI (m, m^2, m^3).

Project files of the first Phase 2 release ("cap" elements, drivers naming a cap) are converted on load.
"""
from __future__ import annotations

import copy
import json
import re
import time
from dataclasses import asdict, dataclass, field

import gmsh
import numpy as np

from .geometry import SUB_ROLES, Region, StepModel, sub_surface_parent

KINDS = ("boundary", "driver", "passive_radiator", "port", "brace", "floor", "wall", "ear")
DRIVER_KINDS = ("driver", "passive_radiator")   # a radiating surface between two spaces (a PR: a driver without motor)
SPACE_NAMES = {0: "full space", 1: "half space", 2: "quarter space", 3: "eighth space"}
BRACE_MODES = ("keep", "ignore", "loss")                 # solid / filled with air / filled with air, counted as a loss
PORT_ENDS = ("a", "b")
BOUNDARY_ROLES = ("mouth", "throat", "interface", "termination", "cap")   # port ends belong to Port elements
LEVELS = ("error", "warning", "incomplete", "note")       # per-element status, most severe first
FREE_AIR = ("both sides face the Exterior, the driver is in free air. Open holes join the box to the outside. Close "
            "holes for handles or connectors with the Cap tool.")   # B-092: the driver's status and the setup check
FREE_AIR_MANY = ("both sides face the Exterior, the drivers are in free air. Open holes join the box to the outside. "
                 "Close holes for handles or connectors with the Cap tool.")   # B-127: one check for several drivers
SLIVER_VOLUME = 1e-5          # m³: a space under 10 cm³ is a sliver between touching faces; it takes no model
SEALED = "Sealed space"       # the key of a space bounded by no surface: its volume and centre (region_key)


def region_key(r: dict) -> list[str] | None:
    """The key a space's stored model, losses and name go under: its surfaces, sorted. A sealed space, bounded by
    none, goes under its volume and centre, "Sealed space 3.562 L at (12.0, -40.0, 100.0) mm". B-121: the key []
    matched every sealed space and every sliver. None for a sliver and the Exterior: they take none."""
    if r.get("exterior") or r.get("volume", 1.0) < SLIVER_VOLUME:
        return None
    if r.get("caps"):
        return sorted(r["caps"])
    bb = r.get("bbox")
    c = ((np.asarray(bb[:3]) + np.asarray(bb[3:])) / 2 * 1e3) if bb is not None else np.zeros(3)
    return [f"{SEALED} {r.get('volume', 1.0) * 1e3:.3f} L at ({', '.join(f'{x:.1f}' for x in c)}) mm"]


def _sealed_at(key) -> tuple[float, np.ndarray] | None:
    """(volume L, centre mm) of a sealed space's key; None for any other key."""
    if len(key) != 1 or not str(key[0]).startswith(SEALED + " "):
        return None
    try:
        vol, _, rest = key[0][len(SEALED) + 1:].partition(" L at (")
        return float(vol), np.array([float(x) for x in rest.split(")")[0].split(",")])
    except ValueError:
        return None


def same_key(a, b) -> bool:
    """Two region keys name the same space: the same surfaces; for sealed spaces, the volume within 1 % and the
    centre within 3 mm (a rebuild moves them by rounding). [] matches nothing (old projects: every sealed space)."""
    a, b = sorted(a or []), sorted(b or [])
    if not a or not b:
        return False
    if a == b:
        return True
    sa, sb = _sealed_at(a), _sealed_at(b)
    return bool(sa and sb and abs(sa[0] - sb[0]) <= 0.01 * max(sa[0], sb[0]) and
                np.linalg.norm(sa[1] - sb[1]) <= 3.0)


ROLE_HELP = {
    "mouth": "Open end of a horn or line to the outside. It radiates.",
    "throat": "Where a chamber meets a horn or line. The line starts here.",
    "interface": "Cut between two air spaces, such as a part to stuff: the parts keep the kind of the space it cuts. "
                 "Joins as a branch cuts off a side branch.",
    "termination": "Closed end of a line. Pick its end wall. Drivers along the line are tapped at their position.",
    "cap": "Closes an opening or a pocket like a wall of the cabinet: the air on its two sides is not joined.",
}


@dataclass
class Element:
    kind: str
    name: str
    params: dict = field(default_factory=dict)

    def __post_init__(self):
        # Block H (2026-11-06) kept "sealed_rear" on the driver element; it is the driver's own parameter (its
        # library entry, copied into params["driver"]): an element-level key moves there, so results do not change
        if self.kind == "driver" and "sealed_rear" in (self.params or {}):
            p = dict(self.params)
            v = p.pop("sealed_rear")
            if v and isinstance(p.get("driver"), dict):
                p["driver"] = dict(p["driver"], sealed_rear=True)
            self.params = p

    def to_dict(self):
        return asdict(self)


@dataclass
class Definition:
    elements: list[Element] = field(default_factory=list)
    region_names: list[dict] = field(default_factory=list)      # [{"caps": [...], "name": ...}]
    up_axis: int = 1                                            # Y-up by default
    region_models: list[dict] = field(default_factory=list)     # [{"caps": [...], "model": "chamber" | "line" | None,
    #                                                              "losses": {QB, stuffing, fill, from, start, end}}]
    signal: dict | None = None                                  # the DSP chain (engine.dsp): inputs, blocks, wires,
    #                                                              outputs with their drivers; None: each driver at its E

    def planes(self) -> list[Element]:
        """The rigid planes in use (floors, walls; enabled), the first on each axis: parallel planes are not modelled."""
        out, axes = [], set()
        for e in self.elements:
            if e.kind in ("floor", "wall") and e.params.get("enabled", True) and int(e.params["axis"]) not in axes:
                out.append(e)
                axes.add(int(e.params["axis"]))
        return out

    def environment(self) -> str:
        """"full space", "half space" (a floor), "quarter space" (and a wall), "eighth space" (and two walls)."""
        return SPACE_NAMES[len(self.planes())]

    def up(self) -> int:
        """The up axis in use: the normal of the first floor (the floor sets it), else the project's up axis."""
        fl = next((f for f in self.of_kind("floor") if f.params.get("enabled", True)), None)
        return int(fl.params["axis"]) if fl is not None else int(self.up_axis)

    def up_sign(self, bbox=None) -> int:
        """The sign of the up direction: +1, or -1 for a floor on its axis' + side ("Above" in the Environment tool).
        The cabinet stands on its floor, so the view's up points from the floor into the cabinet (B-305). From the
        floor's clicked face or its side; a floor stored with neither (older projects): its position against the
        model's box (bbox, m), else +1. Nothing new is stored."""
        fl = next((f for f in self.of_kind("floor") if f.params.get("enabled", True)), None)
        if fl is None:
            return 1
        face, side = fl.params.get("face"), fl.params.get("side")
        if face is not None and len(face) >= 3 and int(face[0]) == int(fl.params["axis"]):
            return -1 if float(face[2]) > 0 else 1
        if side in ("Above", "Below"):
            return -1 if side == "Above" else 1
        if bbox is not None:
            k = int(fl.params["axis"])
            return -1 if float(fl.params["value"]) > (float(bbox[k]) + float(bbox[k + 3])) / 2 else 1
        return 1

    # ---- editing ---------------------------------------------------------------------------
    def get(self, name: str) -> Element | None:
        return next((e for e in self.elements if e.name == name), None)

    def of_kind(self, kind: str) -> list[Element]:
        return [e for e in self.elements if e.kind == kind]

    def driver_like(self) -> list[Element]:
        """Drivers and passive radiators: the surfaces that move (the geometry treats both alike)."""
        return [e for e in self.elements if e.kind in DRIVER_KINDS]

    def unique_name(self, base: str) -> str:
        """`base`, or the next free number: "Driver 1" -> "Driver 2", "Mouth" -> "Mouth 2"."""
        names = {e.name for e in self.elements}
        if base not in names:
            return base
        stem, _, num = base.rpartition(" ")
        stem, i = (stem, int(num) + 1) if num.isdigit() and stem else (base, 2)
        while f"{stem} {i}" in names:
            i += 1
        return f"{stem} {i}"

    def add(self, e: Element, index: int | None = None):
        if e.kind not in KINDS:
            raise ValueError(e.kind)
        if self.get(e.name):
            raise ValueError(f"an element named {e.name!r} already exists")
        self.elements.insert(len(self.elements) if index is None else index, e)
        sg = self.signal
        if e.kind == "driver" and sg and not any(e.name in o.get("drivers", []) for o in sg.get("outputs", [])):
            ids = {o["id"] for o in sg.get("outputs", [])}   # a driver added to a design with a chain: its own
            k = 1                                            # output from the first input (it shows in the chain)
            while f"out{k}" in ids:
                k += 1
            sg.setdefault("outputs", []).append(dict(id=f"out{k}", name=f"Out {k}", drivers=[e.name]))
            if sg.get("inputs"):
                sg.setdefault("wires", []).append([sg["inputs"][0]["id"], f"out{k}"])

    def remove(self, name: str) -> tuple[int, Element]:
        i = next(i for i, e in enumerate(self.elements) if e.name == name)
        for o in (self.signal or {}).get("outputs", []):  # a removed driver leaves its DSP output
            if name in o.get("drivers", []):
                o["drivers"] = [x for x in o["drivers"] if x != name]
                from .wiring import fit
                fit(o)                                    # reverse kept to its drivers, strings equal again
        return i, self.elements.pop(i)

    def replace(self, name: str, e: Element):
        i = next(i for i, x in enumerate(self.elements) if x.name == name)
        self.elements[i] = e

    def set_region_name(self, caps: list[str], name: str | None):
        """caps: the space's key (region_key). [] (a sliver, or an old caller's sealed space) names nothing."""
        key = sorted(caps)
        if not key:
            return
        self.region_names = [r for r in self.region_names if not same_key(r["caps"], key)]
        if name:
            self.region_names.append(dict(caps=key, name=name))

    def region_name(self, caps: list[str]) -> str | None:
        """The user's name of the space with this key (region_key), None: numbered."""
        return next((r["name"] for r in self.region_names if same_key(r["caps"], caps)), None)

    def _find_entry(self, caps: list[str]) -> dict | None:
        return next((r for r in self.region_models if same_key(r["caps"], caps)), None)

    def _region_entry(self, caps: list[str]) -> dict:
        r = self._find_entry(caps)
        if r is None:
            r = dict(caps=sorted(caps), model=None)
            self.region_models.append(r)
        return r

    def _prune_regions(self):
        self.region_models = [r for r in self.region_models if r.get("model") or r.get("losses")]

    def set_region_model(self, caps: list[str], model: str | None):
        """Tier 1 model of the region bounded by `caps` (its key, region_key): "chamber", "line", "tier2", or None for
        the default rule. Set to Tier 2, the entry keeps the hand choice before it ("prev"): a group the FEM refuses
        runs as that. [] (a sliver) takes none (B-121)."""
        if not caps:
            return
        e = self._region_entry(caps)
        if model == "tier2" and e.get("model") in ("chamber", "line"):
            e["prev"] = e["model"]
        elif model != "tier2":
            e.pop("prev", None)
        e["model"] = model or None
        self._prune_regions()

    def set_region_losses(self, caps: list[str], losses: dict | None):
        """Losses of the region bounded by `caps` (see engine.losses): a chamber takes QB (box loss Q), stuffing
        (dict: density kg/m^3, material, diameter m, sigma) and fill (fraction of its volume); a line takes
        stuffing over a stretch: start .. end (fractions of its length) measured from the end surface `from`."""
        if not caps:
            return
        self._region_entry(caps)["losses"] = losses or None
        self._prune_regions()

    def region_model(self, caps: list[str]) -> str | None:
        """The user's model of the region bounded by `caps` ("chamber", "line", "tier2"), None: automatic. caps: the
        space's key (region_key); [] matches nothing."""
        e = self._find_entry(caps)
        return e.get("model") if e is not None else None

    def region_losses(self, caps: list[str]) -> dict:
        e = self._find_entry(caps)
        return (e.get("losses") or {}) if e is not None else {}

    def sealed_losses(self) -> list:
        """The losses of every sealed space's entry (keys of region_key without surfaces), for a FEM cache key that has
        only the spaces' surfaces: a change to any of them solves a group with a sealed space again (B-121)."""
        return sorted((json.dumps(e.get("losses") or {}, sort_keys=True) for e in self.region_models
                       if _sealed_at(e.get("caps") or []) is not None), key=str)

    def model_of(self, r: dict) -> str | None:
        """The user's model of a build's space (region_key); None for a sliver and the Exterior."""
        k = region_key(r)
        return self.region_model(k) if k else None

    def losses_of(self, r: dict) -> dict:
        k = region_key(r)
        return self.region_losses(k) if k else {}

    def copy(self) -> "Definition":
        return copy.deepcopy(self)

    # ---- persistence -----------------------------------------------------------------------
    def to_dict(self) -> dict:
        out = dict(elements=[e.to_dict() for e in self.elements], region_names=self.region_names, up_axis=self.up_axis,
                   region_models=self.region_models)
        if self.signal:
            out["signal"] = self.signal
        return out

    @classmethod
    def from_dict(cls, d: dict | None) -> "Definition":
        if not d:
            return cls()
        els, names = _migrate([Element(**e) for e in d.get("elements", [])], copy.deepcopy(d.get("region_names", [])))
        models = copy.deepcopy(d.get("region_models", []))
        out = cls(els, [r for r in names if r.get("caps")], d.get("up_axis", 1),
                  [r for r in models if r.get("caps")], copy.deepcopy(d.get("signal")) or None)
        out.sealed_dropped = sum(1 for r in models + names if not r.get("caps"))   # B-121: saved before 18.11, an
        #                                  entry under [] matched every sealed space and every sliver: dropped
        from .losses import migrate_stuffing         # stuffing saved before 2026-11-16: that date's defaults
        out.stuffing_migrated = [(r["caps"], ch) for r in out.region_models
                                 if (ch := migrate_stuffing((r.get("losses") or {}).get("stuffing")))]
        return out

    def to_json(self) -> str:
        """The definition as the results depend on it: a space setting's point (where it is held, bind_settings) left
        out. A point added to an old project's settings on opening does not make its results out of date."""
        d = self.to_dict()
        d["region_models"] = [{k: v for k, v in r.items() if k != "point"} for r in d.get("region_models", [])]
        return json.dumps(d, indent=2)

    def build_json(self) -> str:
        """What a build depends on: the definition less the region models and losses (Tier 1 settings: a model
        chosen or stuffing set needs no new build; VM5: ~10 s after OK in the stuffing dialog)."""
        d = self.to_dict()
        d.pop("region_models", None)
        d.pop("signal", None)                            # the DSP chain is not geometry: never a new build
        return json.dumps(d, indent=2, sort_keys=True)   # a tool's parameters in another order: the same build (B-170)

    def dsp_active(self) -> bool:
        """A signal chain with at least one driver on an output, not bypassed."""
        sg = self.signal or {}
        return bool(not sg.get("bypass") and any(o.get("drivers") for o in sg.get("outputs", [])))

    def surfaces(self) -> list[tuple[str, dict, str]]:
        """(name, surface params, role) of every surface to build: boundaries, driver surfaces, port ends."""
        out = []
        for e in self.elements:
            if e.kind == "boundary":
                out.append((e.name, e.params, e.params.get("role", "interface")))
            elif e.kind in DRIVER_KINDS and e.params.get("surface"):
                out.append((e.name, e.params["surface"], "driver"))
            elif e.kind == "port":
                out += [(port_end(e.name, k), e.params[k], "port end") for k in PORT_ENDS if e.params.get(k)]
        return out

    def surface_roles(self) -> "SurfaceRoles":
        """{surface: role}; a sub-surface the build made of a surface cut into pieces ("Interface 1b", B-119) reads
        its parent's role."""
        return SurfaceRoles((n, r) for n, _, r in self.surfaces())

    def owner(self, surface: str) -> str:
        """The element a surface belongs to (a port end belongs to its port, a sub-surface to its parent)."""
        for e in self.of_kind("port"):
            if surface in (port_end(e.name, k) for k in PORT_ENDS):
                return e.name
        return sub_surface_parent(surface, {e.name for e in self.elements}) or surface


class SurfaceRoles(dict):
    """Definition.surface_roles: a dict that also answers for the sub-surfaces of a surface cut into pieces between
    different pairs of spaces (B-119: "Interface 1b" has the role of "Interface 1"). Iterating it lists the
    definition's surfaces only."""

    def _key(self, k):
        if dict.__contains__(self, k):
            return k
        p = sub_surface_parent(k, dict.keys(self))
        return k if p is None else p

    def __getitem__(self, k):
        return dict.__getitem__(self, self._key(k))

    def __contains__(self, k):
        return dict.__contains__(self, self._key(k))

    def get(self, k, default=None):
        return dict.get(self, self._key(k), default)


def surface_parent(build, name: str) -> str:
    """The defined surface a build's surface belongs to: its parent for a sub-surface (B-119), else itself."""
    return ((getattr(build, "surfaces", None) or {}).get(name) or {}).get("parent") or name


def rekey_split_entries(definition: "Definition", build) -> list[str]:
    """B-119 migration: models, losses and names stored before a boundary was split into one surface per pair of
    spaces are keyed by the space's old surfaces. An entry that matches no space moves to the one space whose surfaces,
    its sub-surfaces left out, are exactly the entry's, when no other space matches the same way. Changes `definition`
    in place; returns the spaces moved ("Air 2"), for one Log line."""
    names = {e.name for e in definition.elements}
    spaces = [(r["name"], region_key(r)) for r in build.regions if not r["exterior"]]
    spaces = [(n, k) for n, k in spaces if k]
    moved = []
    for lst in (definition.region_models, definition.region_names):
        for e in lst:
            if any(same_key(e["caps"], k) for _, k in spaces):
                continue
            hits = [(n, k) for n, k in spaces
                    if any(sub_surface_parent(c, names) for c in k)
                    and same_key([c for c in k if sub_surface_parent(c, names) is None], e["caps"])]
            if len(hits) == 1:
                e["caps"] = sorted(hits[0][1])
                moved.append(hits[0][0])
    return sorted(set(moved), key=natural_key)


def sub_surfaces(build, name: str) -> list[str]:
    """The sub-surfaces the build made of surface `name` (B-119), in name order."""
    return sorted((n for n, s in (getattr(build, "surfaces", None) or {}).items() if s.get("parent") == name),
                  key=natural_key)


_MODEL_WORD = {None: "Automatic", "chamber": "chamber", "line": "1D line", "tier2": "Tier 2 (FEM)"}


def carry_region_models(before: Definition, b0, after: Definition, b1, skip=(), say_lost: bool = True) -> list[str]:
    """A boundary added or deleted split or merged spaces (builds b0 -> b1): the models set by hand follow (R4,
    VM 11.11: a Tier 2 space split by an interface fell back to Automatic silently; deleting the interface brought the
    old choice back). Split: each new part gets its parent's model (two Tier 2 halves form one FEM group through the
    interface). Merge: the joined space gets the parts' model when they agree, else Automatic; an older entry with the
    same surfaces never comes back. The parent's entries are dropped (losses kept). Several spaces each way (B-122:
    a second interface crossing the first one on FINAL): each new space takes the old space on its side of the
    surfaces it kept (_sides_from), so a chamber cut in four stays the user's chamber. A model set by hand that
    cannot be carried gets a Log line. Changes `after` in place; returns one Log line per change. skip: keys of new
    spaces that take no model, a port's air (follow_settings). say_lost=False: no line for a model not carried, the
    caller places or drops it."""
    old = {tuple(k): r for r in b0.regions if (k := region_key(r))}         # (slivers take no model: B-121)
    new = {tuple(k): r for r in b1.regions if (k := region_key(r))}
    gone = [k for k in old if not any(same_key(k, n) for n in new)]
    came = [k for k in new if not any(same_key(k, o) for o in old)]
    if not gone:
        return []

    def lost(pairs):                                     # hand choices of spaces that went and were not carried
        done = {p for ps, _ in pairs for p in ps}
        if not say_lost:
            return []
        return [f"{old[g]['name']}: the model set by hand, {_MODEL_WORD.get(m, m)}, was not carried. Its space "
                "changed. Set the model again." for g in gone if g not in done and (m := before.region_model(list(g)))]
    if not came:
        return lost([])
    srf = lambda ks: {c for k in ks for c in k if _sealed_at([c]) is None}   # noqa: E731 - surfaces, not keys
    added = srf(came) - srf(old)
    removed = srf(gone) - srf(new)
    vol = lambda ks, d: sum(d[k]["volume"] for k in ks)   # noqa: E731
    if abs(vol(gone, old) - vol(came, new)) > 0.02 * max(vol(gone, old), 1e-9):
        return lost([])                                  # not one piece of air redistributed: nothing to carry
    if len(gone) == 1:
        pairs = [(gone, came)]                           # one space split into the new ones
    elif len(came) == 1:
        pairs = [(gone, came)]                           # several merged into one
    else:                                                # several each way: by the side of the surfaces they keep
        pairs = _sides_from(b0, b1, gone, came, old, new)
        if pairs is None:                                # no side known: by the surfaces they keep
            pairs = []
            for k in came:
                ps = [g for g in gone if (set(k) - added) & (set(g) - removed)]
                if len(ps) == 1:
                    pairs.append((ps, [k]))
    from .tier1 import line_refusal_of
    out = []
    skip = {tuple(k) for k in skip}
    for parents, kids in pairs:
        kids = [k for k in kids if tuple(k) not in skip]
        if not kids:                                     # its air became a port's: placed or dropped by the caller
            continue
        models = [before.region_model(list(p)) for p in parents]
        if len(kids) > 1 or len(parents) == 1:           # a split (or one space for another): the parent's model
            model = models[0]
        else:                                            # a merge: the parts' model when they agree
            model = models[0] if len(set(models)) == 1 else None
        stale = [k for k in kids if after.region_model(list(k)) not in (None, model)]
        if model is None and not stale and not any(models):   # nothing set by hand (B-097: differing models merge)
            continue
        for p in parents:
            after.set_region_model(list(p), None)        # the parent's model: carried, not left to come back
        no_line = []
        for k in kids:                                   # a 1D line only where one can be planned
            m = model
            if m == "line" and line_refusal_of(b1, after, new[k]):
                m = None
                no_line.append(new[k]["name"])
            after.set_region_model(list(k), m)
        pn = ", ".join(old[p]["name"] for p in parents)
        kn = ", ".join(new[k]["name"] for k in kids)
        made = _surfaces_only(added, before, b0)         # the surfaces drawn / deleted, not the ones that only became
        gone_s = _surfaces_only(removed, after, b1)      # or stopped being caps; 3 or more drivers counted
        how = ("split" + (" by " + caps_text(made, after) if made else "") if len(kids) > 1 else
               "joined" + (", " + caps_text(gone_s, before) + " deleted" if gone_s else "") if len(parents) > 1 else
               "changed")
        if len(parents) > 1 and len(set(models)) > 1:
            out.append(f"{pn} {how}. The models differed: {', '.join(_MODEL_WORD.get(m, m) for m in models)}. "
                       f"{kn} set to Automatic.")
        else:
            out.append(f"{pn} {how}: {_MODEL_WORD.get(model, model)} carried to {kn}"
                       + (f"; {', '.join(no_line)} Automatic: no 1D line possible" if no_line else ""))
    return out + lost(pairs)


def _surfaces_only(caps, other: Definition, b_other) -> list[str]:
    """The caps that are no surface of the other definition (nor of its build): the surfaces added or deleted (6x6.5,
    Interface 1 deleted: Interface 1 only, not the drivers and Interface 2 that stopped bounding the joined space).
    Sorted, numbers by value."""
    have = set(other.surface_roles()) | {e.name for e in other.elements}
    have |= set(getattr(b_other, "surfaces", None) or {})
    caps = set(caps)                                     # a sub-surface (B-119) goes with its surface
    return sorted((c for c in caps if c not in have and sub_surface_parent(c, (have | caps) - {c}) is None),
                  key=natural_key)


def _sides_from(b0, b1, gone, came, old, new):
    """carry_region_models with several spaces each way: [(parents, kids)] by the sides of the surfaces the new
    spaces kept. A new space on the plus side of a surface (or of a sub-surface of it, B-119) came from the old space
    on its plus side; a new space reached from several old ones is their merge. None when no new space keeps a
    surface of the old build."""
    by_name = {old[g]["name"]: g for g in gone}
    parents = {}
    for k in came:
        nm, got = new[k]["name"], set()
        for c in k:
            s1 = (b1.surfaces or {}).get(c)
            s0 = (b0.surfaces or {}).get(c) or (b0.surfaces or {}).get((s1 or {}).get("parent"))
            if s1 is None or s0 is None or s1.get("plus") == s1.get("minus"):
                continue
            side = "plus" if s1.get("plus") == nm else "minus" if s1.get("minus") == nm else None
            if side and s0.get(side) in by_name:
                got.add(by_name[s0[side]])
        parents[k] = got
    if not any(parents.values()):
        return None
    pairs, kids = [], {}
    for k, ps in parents.items():
        if len(ps) > 1:                                  # several old spaces in one new one: merged
            pairs.append((sorted(ps), [k]))
        elif ps:
            kids.setdefault(next(iter(ps)), []).append(k)
    return pairs + [([g], ks) for g, ks in kids.items()]


# ---- settings follow their space (B-259, the user 2.12: option 3) -------------------------------------------------
CLEAR_SHARE = 0.5          # a clear successor holds at least half the old space's air and is at least half old air


def port_air(caps, definition: "Definition") -> list[str]:
    """The ports whose air a space is: every surface bounding it is an end of a Port element, or a sub-surface of
    one (B-119). [] for any other space. A port's air takes no setting carried from another space."""
    ends = {port_end(e.name, k): e.name for e in definition.of_kind("port") for k in PORT_ENDS}
    if not caps or not ends:
        return []
    out = []
    for c in caps:
        p = c if c in ends else sub_surface_parent(c, ends.keys())
        if p is None:
            return []
        out.append(ends[p])
    return sorted(set(out), key=natural_key)


def space_text(caps, definition: "Definition") -> str:
    """A space by its name or its surfaces, for a text: "Bass chamber", "the space between Interface 3 and Mouth",
    "the space bounded by Driver 1, Interface 1 and Mouth", "the sealed space of 3.562 L"."""
    name = definition.region_name(list(caps))
    if name:
        return name
    sealed = _sealed_at(list(caps))
    if sealed is not None:
        return f"the sealed space of {sealed[0]:g} L"
    caps = sorted(caps, key=natural_key)
    return ("the space between " if len(caps) == 2 else "the space bounded by ") + caps_text(caps, definition)


def _air_grid(r, cells: float):
    """The inside of a display build's space on a grid of about `cells` cells (paths_voxel.Grid), or None without
    its closed surface. The pitch follows the thinnest side of its box, so a slot gets cells across it."""
    mesh = r.get("mesh_closed") or r.get("mesh")
    if mesh is None or not len(mesh.get("triangles", [])):
        return None
    from .paths_voxel import voxelise
    P, T = np.asarray(mesh["points"], float), np.asarray(mesh["triangles"], int)
    ext = np.maximum(P.max(0) - P.min(0), 1e-4)
    g = min((max(float(r.get("volume") or 0.0), 1e-9) / cells) ** (1 / 3), float(ext.min()) / 4)
    g = max(g, (float(np.prod(ext)) / 4e6) ** (1 / 3), 2e-4)   # at most about 4 million cells
    grid = voxelise(P, T, g)
    if int(grid.occ.sum()) < 50 and g > 2e-4:            # a thin space missed by the cells: once finer
        grid = voxelise(P, T, max(g / 2, 2e-4))
    return grid if grid.occ.any() else None


def air_shares(b0, gone, b1) -> dict:
    """{old key: {new key: (share of the old air, share of the new air)}} for the spaces `gone` of build b0 (keys,
    region_key) against every inside space of b1. Display builds: points on a grid inside each old space, counted in
    each new space's grid. Builds without their closed surfaces: by the surfaces the two still share."""
    old = {tuple(k): r for r in b0.regions if (k := region_key(r))}
    new = {tuple(k): r for r in b1.regions if (k := region_key(r))}
    grids, out = {}, {}

    def overlap(a, b):
        ba, bb = a.get("bbox"), b.get("bbox")
        if ba is None or bb is None:
            return True
        return bool(np.all(np.asarray(ba[:3]) <= np.asarray(bb[3:]) + 1e-6)
                    and np.all(np.asarray(bb[:3]) <= np.asarray(ba[3:]) + 1e-6))
    for g in gone:
        g = tuple(g)
        r0 = old.get(g)
        if r0 is None:
            continue
        v0 = max(float(r0.get("volume") or 0.0), 1e-12)
        grid0 = _air_grid(r0, 4000)
        X = grid0.xyz(np.argwhere(grid0.occ)) if grid0 is not None else None
        row = {}
        for n, r1 in new.items():
            v1 = max(float(r1.get("volume") or 0.0), 1e-12)
            if X is None or not (r1.get("mesh_closed") or r1.get("mesh")):
                srf = lambda k: {c for c in k if _sealed_at([c]) is None}   # noqa: E731 - by the shared surfaces
                both = srf(g) & srf(n)
                if both:
                    row[n] = (len(both) / max(len(srf(g)), 1), len(both) / max(len(srf(n)), 1))
                continue
            if not overlap(r0, r1):
                continue
            if n not in grids:
                grids[n] = _air_grid(r1, 1e5)
            gn = grids[n]
            if gn is None:
                continue
            idx, ok = gn.index(X)
            idx = idx[ok]
            f = float(gn.occ[idx[:, 0], idx[:, 1], idx[:, 2]].sum()) / len(X)
            if f > 0:
                row[n] = (f, min(f * v0 / v1, 1.0))
        out[g] = dict(sorted(row.items(), key=lambda kv: -kv[1][0]))
    return out


@dataclass
class SettingsCarry:
    """What follow_settings did: Log lines, and the stuffing to ask about (no clear successor). Each ask: caps (the
    old key), losses, space (its text), why (a sentence), options [(space name, key, share of the old air)]."""
    lines: list = field(default_factory=list)
    asks: list = field(default_factory=list)


def _move_entry_field(after: Definition, src: dict, key, model=None, losses=None):
    e = after._region_entry(list(key))
    if model is not None:
        e["model"] = model
        if src.get("prev"):
            e["prev"] = src["prev"]
    if losses is not None:
        e["losses"] = losses


def _measured_from(lo: dict, key, b0, b1) -> tuple[dict, str | None]:
    """B-322: stuffing measured from a surface ("from", the Measured from of a line's stuffing) that moved to a space
    the surface no longer bounds. It is measured from the new space's surface nearest the old one. Without a position
    to compare, "from" is dropped: Tier 1 then measures from the line's first end. Returns (losses, Log line or
    None)."""
    fr = (lo or {}).get("from")
    if not fr or fr in set(key):
        return lo, None
    lo = dict(lo)
    c0 = (((getattr(b0, "surfaces", None) or {}).get(fr) or {}).get("centre")) if b0 is not None else None
    near = []
    if c0 is not None and b1 is not None:
        for c in key:
            c1 = ((getattr(b1, "surfaces", None) or {}).get(c) or {}).get("centre")
            if c1 is not None and _sealed_at([c]) is None:
                near.append((float(np.linalg.norm(np.asarray(c1, float) - np.asarray(c0, float))), c))
    if near:
        lo["from"] = min(near)[1]
        return lo, _from_line(fr, lo["from"])
    lo.pop("from")
    return lo, _from_line(fr, None)


def _from_line(fr: str, to: str | None) -> str:
    """The Log line of _measured_from."""
    if to:
        return f"Stuffing measured from {fr} is now measured from {to}. {fr} no longer bounds its space."
    return f"Stuffing measured from {fr} is now measured from its line's first end. {fr} no longer bounds its space."


def _dropped_line(items) -> str:
    """One Log line for the model settings dropped: [(model, space text, reason kind, singular, plural)]."""
    models = {m for m, *_ in items}
    word = _MODEL_WORD.get(next(iter(models)), "") + " " if len(models) == 1 else ""
    if len(items) == 1:
        m, sp, _, one, _ = items[0]
        return f"The {word}setting of {sp} no longer applies. {one}"
    reasons = []
    for _, _, kind, _, many in items:
        if many not in reasons:
            reasons.append(many)
    return f"The {word}settings of {len(items)} spaces no longer apply. " + " ".join(reasons)


def follow_settings(before: Definition, b0, after: Definition, b1) -> SettingsCarry:
    """B-259 (the user 2.12, option 3): the models and stuffing set on spaces follow their air through any element
    change: a Port created or deleted, a cap, mouth, interface or throat, an element replaced, a driver moved.

    First the split and merge rule of carry_region_models. Then each setting still on a space that went: the new
    space holding the most of its air (air_shares) is its successor when that holds at least half of the old air
    and is at least half old air, and is no port's air. A model moves there, or is dropped with one Log line for
    all: "The 1D line setting of the space between Interface 3 and Mouth no longer applies. Port 1 replaced it."
    Stuffing moves there, with one Log line. Without a clear successor, or where the successor has stuffing of its
    own, it is asked (`asks`): never dropped silently. B-322: stuffing measured from a surface the new space lacks is
    measured from its nearest surface (_measured_from), said in the Log. A space's name follows its air by the same
    rule, to a successor without a name of its own. Without one it stays on its surfaces, as before. Changes `after`
    in place."""
    ports = {tuple(k) for r in b1.regions if (k := region_key(r)) and port_air(k, after)}
    lines = carry_region_models(before, b0, after, b1, skip=ports, say_lost=False)
    old = {tuple(k): r for r in b0.regions if (k := region_key(r))}
    new = {tuple(k): r for r in b1.regions if (k := region_key(r))}
    gone = [k for k in old if not any(same_key(k, n) for n in new)]
    todo = [(g, e) for g in gone for e in after.region_models
            if same_key(e["caps"], g) and (e.get("model") or e.get("losses"))]
    named = [(g, e) for g in gone for e in after.region_names if same_key(e["caps"], g)]
    if not todo and not named:
        return SettingsCarry(lines)
    shares = air_shares(b0, list(dict.fromkeys(tuple(g) for g, _ in todo + named)), b1)

    def successor(g):
        inside = [(n, s) for n, s in shares.get(g, {}).items() if n not in ports]
        best = inside[0] if inside else None
        return (best[0] if best and best[1][0] >= CLEAR_SHARE and best[1][1] >= CLEAR_SHARE else None), inside, best
    for g, e in named:                                   # B-322: names follow their air, as the settings do
        succ = successor(g)[0]
        if succ is not None and not after.region_name(list(succ)):
            e["caps"] = sorted(succ)
    nm = {k: after.region_name(list(k)) or r["name"] for k, r in new.items()}
    dropped, kept, asks, from_lines = [], [], [], []
    for g, e in todo:
        row = shares.get(g, {})
        succ, inside, best = successor(g)
        by_port = sorted({p for n, s in row.items() if n in ports and s[0] >= 0.1 for p in port_air(n, after)},
                         key=natural_key)
        sp = space_text(g, before)
        if by_port and succ is None and max((s[0] for n, s in row.items() if n in ports), default=0.0) \
                >= (best[1][0] if best else 0.0):
            why = (f"{list_names(by_port)} replaced it.", f"{list_names(by_port)} replaced them.")
        elif succ is None and best and best[1][0] >= CLEAR_SHARE:
            why = (f"Its air is now part of {nm[best[0]]}.", "Their air is now part of larger spaces.")
        elif succ is None and len(inside) > 1 and inside[1][1][0] >= 0.2:
            two = f"{nm[inside[0][0]]} and {nm[inside[1][0]]}"
            why = (f"Its air is split between {two}.", "Their air is split between spaces.")
        else:
            why = ("No inside space holds most of its air now.", "No inside space holds most of their air now.")
        m, lo = e.get("model"), e.get("losses")
        if m:
            own = after.region_model(list(succ)) if succ else None
            if succ is not None and own in (None, m):
                _move_entry_field(after, e, succ, model=m)
                lines.append(f"The {_MODEL_WORD.get(m, m)} setting of {sp} moved to {nm[succ]}.")
            elif succ is not None:
                sn = nm[succ]
                dropped.append((m, sp, "own", f"{sn} keeps its own {_MODEL_WORD.get(own, own)} setting.",
                                "The spaces that took their air keep their own settings."))
            else:
                dropped.append((m, sp, "gone", *why))
            e["model"] = None
            e.pop("prev", None)
        if lo:
            own = after.region_losses(list(succ)) if succ else None
            if succ is not None and not own:
                lo, said = _measured_from(lo, succ, b0, b1)
                _move_entry_field(after, e, succ, losses=lo)
                kept.append(nm[succ])
                e["losses"] = None
                if said:
                    from_lines.append(said)
            elif succ is not None and own == lo:
                e["losses"] = None                       # the same stuffing is there already
            else:
                if succ is not None:
                    why = (f"{nm[succ]} has stuffing of its own.",) * 2
                opts = [(nm[n], list(n), s[0]) for n, s in inside if s[0] >= 0.02]
                if not opts:                             # its air went to a port or outside: the nearest spaces
                    opts = [(nm.get(tuple(k), n), k, s) for n, k, s in _nearest_spaces(old[g], b1, after, ports)]
                measured = {tuple(sorted(k)): _measured_from(lo, k, b0, b1)[0].get("from") for _, k, _ in opts[:4]}
                asks.append(dict(caps=list(g), losses=lo, space=sp, why=why[0], options=opts[:4], measured=measured))
    after._prune_regions()
    if dropped:
        lines.append(_dropped_line(dropped))
    if kept:
        kept = sorted(set(kept), key=natural_key)
        lines.append(f"Stuffing kept on {names_text(kept)}. The surfaces bounding {'it' if len(kept) == 1 else 'them'} "
                     "changed.")
    return SettingsCarry(lines + from_lines, asks)


def _nearest_spaces(r0, b1, definition, ports) -> list:
    """The inside spaces of b1 nearest a space r0 (its box centre), no port's air: [(name, key, 0.0)]."""
    def centre(r):
        bb = r.get("bbox")
        return (np.asarray(bb[:3]) + np.asarray(bb[3:])) / 2 if bb is not None else np.zeros(3)
    c0 = centre(r0) if r0 is not None else np.zeros(3)
    out = [(float(np.linalg.norm(centre(r) - c0)), r["name"], list(k)) for r in b1.regions
           if (k := region_key(r)) and tuple(k) not in ports]
    return [(n, k, 0.0) for _, n, k in sorted(out, key=lambda x: x[0])]


def stale_settings(definition: Definition, build) -> SettingsCarry:
    """B-259 on opening a project: the settings whose surfaces bound no space of the build (unmatched_settings),
    with no space found by their point (bind_settings ran first). Their models are dropped with one Log line, the run
    is never blocked by them. Their stuffing is asked (`asks`), with the spaces that share a surface with it first.
    Changes `definition` in place."""
    un = unmatched_settings(definition, build)
    if not un:
        return SettingsCarry()
    ports = {tuple(k) for r in build.regions if (k := region_key(r)) and port_air(k, definition)}
    dropped, asks = [], []
    gone_srf = set()
    for e in un:
        sp = space_text(e["caps"], definition)
        if e.get("model"):
            dropped.append((e["model"], sp, "stale", "Its surfaces bound no space now.", ""))
            gone_srf.update(c for c in e["caps"] if _sealed_at([c]) is None)
            e["model"] = None
            e.pop("prev", None)
        if e.get("losses"):
            near = []
            for r in build.regions:
                k = region_key(r)
                if k and tuple(k) not in ports and (n := len(set(k) & set(e["caps"]))):
                    near.append((-n, natural_key(r["name"]), r["name"], list(k)))
            opts = [(n, k, 0.0) for _, _, n, k in sorted(near)]
            if not opts:
                opts = [(r["name"], list(k), 0.0) for r in sorted(build.regions, key=lambda r: natural_key(r["name"]))
                        if (k := region_key(r)) and tuple(k) not in ports]
            asks.append(dict(caps=list(e["caps"]), losses=e["losses"], space=sp,
                             why="Its surfaces bound no space now.", options=opts[:4]))
    definition._prune_regions()
    lines = []
    if dropped:
        if len(dropped) > 1:
            srf = sorted(gone_srf, key=natural_key)
            why = (f"Their surfaces, {', '.join(srf)}, bound no space now." if len(srf) <= 4
                   else "Their surfaces bound no space now.")      # a long list broke the text rule's 22 words
            dropped = [(m, sp, k, one, why) for m, sp, k, one, _ in dropped]
        lines.append(_dropped_line(dropped))
    return SettingsCarry(lines, asks)


def answer_stuffing(definition: Definition, ask: dict, key) -> str | None:
    """The user's answer to a stuffing ask: moved to the space with key `key`, or dropped (None). Stuffing the space
    has already is replaced. B-322: stuffing measured from a surface the space lacks is measured from the one
    follow_settings found nearest (ask["measured"]), else from its line's first end. Returns that Log line, or None."""
    e = definition._find_entry(ask["caps"])
    if e is not None:
        e["losses"] = None
    said = None
    if key is not None:
        lo = dict(ask["losses"] or {})
        fr = lo.get("from")
        if fr and fr not in set(key):
            to = (ask.get("measured") or {}).get(tuple(sorted(key)))
            if to:
                lo["from"] = to
            else:
                lo.pop("from")
            said = _from_line(fr, to)
        definition._region_entry(list(key))["losses"] = lo
    definition._prune_regions()
    return said


def ask_text(ask: dict, definition: Definition | None = None) -> str:
    """The question for a stuffing ask: "The space between Interface 1 and Mouth had stuffing of 8 g/L. Port 1
    replaced it. Air 1 holds 40 % of its air. Move it or drop it?". With the definition: a first option that has
    stuffing of its own is said."""
    lo = ask.get("losses") or {}
    st = lo.get("stuffing") or {}
    sp = ask["space"]
    what = (f"stuffing of {float(st.get('density', 0.0)):g} g/L" if st else
            f"a box loss of QB {float(lo['QB']):g}" if lo.get("QB") else "losses set")
    shares = [f"{n} holds {s * 100:.0f} % of its air." for n, _, s in ask["options"]
              if s > 0 and not re.search(rf"\b{re.escape(n)}\b", ask["why"])]
    first = ask["options"][0] if ask["options"] else None
    own = ([f"{first[0]} has stuffing of its own. Moving replaces it."] if first and definition is not None
           and definition.region_losses(first[1]) and f"{first[0]} has stuffing" not in ask["why"] else [])
    return " ".join([f"{sp[:1].upper()}{sp[1:]} had {what}.", ask["why"], *shares[:2], *own, "Move it or drop it?"])


def natural_key(n: str):
    """Sort key with the trailing number by value: "Driver 2" before "Driver 10"."""
    head, _, num = str(n).rpartition(" ")
    return (head, int(num)) if num.isdigit() else (str(n), 0)


def port_end(port: str, end: str) -> str:
    """Name of a port's end surface: "Port 1 end A", "Port 1 end B"."""
    return f"{port} end {end.upper()}"


def _migrate(els: list[Element], names: list[dict]):
    """First Phase 2 format: "cap" elements, and drivers that named the cap they sat on. A driver of a bundled
    library entry renamed since takes the entry's new name."""
    for e in els:
        if e.kind == "cap":
            e.kind = "boundary"
            if e.params.get("role") == "port":
                e.params["role"] = "port end"
    caps = {e.name: e for e in els if e.kind == "boundary"}
    moved = {}
    for drv in (e for e in els if e.kind == "driver"):
        cn = drv.params.pop("cap", None)
        if "surface" not in drv.params and cn in caps:
            drv.params["surface"] = {k: v for k, v in caps[cn].params.items() if k != "role"}
            moved[cn] = drv.name
    els = [e for e in els if not (e.kind == "boundary" and e.name in moved)]
    from .driver import library_name                 # a bundled entry renamed since (2.12)
    for e in els:
        d = e.params.get("driver") if e.kind == "driver" else None
        if isinstance(d, dict) and d.get("name") and library_name(d["name"]) != d["name"]:
            d["name"] = library_name(d["name"])
    for r in names:
        r["caps"] = sorted(moved.get(c, c) for c in r["caps"])
    return els, names


# ---- build ---------------------------------------------------------------------------------
@dataclass
class BuildResult:
    check: dict                          # model check on the bare air (before surfaces); "braces": detected plates
    openings: list                       # Opening objects (geometry.Opening)
    surfaces: dict                       # name -> dict(area, centre, normal, role, method, plus, minus, mesh)
    regions: list                        # dict(name, volume, caps, auto)
    drivers: dict                        # name -> dict(front, rear, area_ratio, motor)
    floors: list
    ears: dict
    warnings: list                       # model-level warnings (slivers, ...) and element warnings
    errors: dict                         # element name -> message (element skipped)
    seconds: float
    notes: dict = field(default_factory=dict)   # element name -> [(level, text)], level in LEVELS
    ports: dict = field(default_factory=dict)   # port name -> dict(a, b, region, joins, area_a, area_b, ...)
    size: np.ndarray | None = None               # outer size of the model (m)
    braces: dict = field(default_factory=dict)  # brace name -> dict(mode, thickness, area, open_ratio, volume, region, ...)
    inside: dict = field(default_factory=dict)  # region -> its outward boundary triangles (Tier 1's driver faces into
                                                # a chamber, B-056: tier1.inside_boundaries), dict(error) if none

    def region(self, name):
        """A space by its name. Several spaces joined by " + " ("Air 1 + Air 2", tier1.GROUP: a chamber split by
        interfaces, B-122) read as one: their surfaces less those between them, the volumes summed, the outer box."""
        r = next((r for r in self.regions if r["name"] == name), None)
        if r is None and isinstance(name, str) and " + " in name:
            parts = [next((x for x in self.regions if x["name"] == n), None) for n in name.split(" + ")]
            if len(parts) > 1 and all(p is not None and not p["exterior"] for p in parts):
                n_of = {}
                for p in parts:
                    for c in p["caps"]:
                        n_of[c] = n_of.get(c, 0) + 1
                bb = np.array([np.asarray(p["bbox"], float) for p in parts])
                return dict(name=name, members=tuple(x["name"] for x in parts), exterior=False,
                            caps=sorted(c for c, k in n_of.items() if k == 1),
                            volume=float(sum(p["volume"] for p in parts)),
                            bbox=np.concatenate([bb[:, :3].min(0), bb[:, 3:].max(0)]))
        return r

    def status(self, name) -> tuple[str, str]:
        """Most severe level for an element and every message at that level, one per line; ("ok", "") when there is
        nothing to say. A port collects the messages of its two ends, each on a line "End B: ..." (B-301: they were
        joined with '; ' into one long sentence)."""
        names = [name] + ([port_end(name, k) for k in PORT_ENDS] if name in self.ports else [])

        def own(n, t):
            return t if n == name else f"{n[len(name) + 1:].capitalize()}: {t}"
        for n in names:
            if n in self.errors:
                return "error", own(n, self.errors[n])
        notes = sorted(((lv, own(n, t)) for n in names for lv, t in self.notes.get(n, [])),
                       key=lambda x: LEVELS.index(x[0]))
        if not notes:
            return "ok", ""
        top = notes[0][0]                                # every message at the top level, not only the first
        return top, "\n".join(t for lv, t in notes if lv == top)


def lead(label: str, text: str) -> str:
    """A status text after a name or a level word, as the tree and the Workflow tab show it: "Port 1: the two ends
    ...". A text whose first sentence holds a colon itself ("End B: ...") starts on the next line, so no sentence
    reads as a chain of colons (B-301)."""
    first = re.split(r"(?<=[.!?])\s+|\n", text, maxsplit=1)[0]
    return f"{label}\n{text}" if ": " in first else f"{label}: {text}"


def sealed_rear(e) -> bool:
    """A driver whose rear is closed in the driver itself (dome, sealed-back mid, compression driver): its own rear
    chamber is in the T/S parameters, so only its front couples to the air of the model. A driver parameter: set in
    the library entry, read from the element's copy of it (params["driver"]["sealed_rear"])."""
    return (e is not None and getattr(e, "kind", None) == "driver"
            and bool(((e.params or {}).get("driver") or {}).get("sealed_rear")))


def terminal_caps(build, region: dict) -> list:
    """The surfaces of a space that couple it acoustically: its caps less the drivers whose rear, sealed in the
    driver, faces it (for that space the driver is a wall, as a cap is). A whole of several spaces (tier1.wholes,
    "members"): the driver's front in any of them."""
    drv = getattr(build, "drivers", None) or {}
    mem = tuple(region.get("members") or (region["name"],))
    return [c for c in region["caps"]
            if not ((drv.get(c) or {}).get("sealed_rear") and drv[c].get("front") not in mem)]


MOTOR_MIN_OFFSET = 0.5e-3    # m: B-183, a proxy that starts in the cut-out's plane removed no air (TH2: 2.51 L kept)


def motor_cylinder(cap_centre, inward, motor: dict):
    """Centre of the start face, axis vector and radius of a motor proxy behind a cap (SI). It starts at least
    MOTOR_MIN_OFFSET behind the surface: a start face in the surface's plane was filled again when the surface split
    the air."""
    inward = np.asarray(inward, float) / np.linalg.norm(inward)
    start = np.asarray(cap_centre, float) + inward * max(float(motor["offset"]), MOTOR_MIN_OFFSET)
    return start, inward, motor["diameter"] / 2, motor["length"]


def segment_blocked(tris: np.ndarray, a, b, end_gap: float = 0.003) -> bool:
    """Does the solid (its skin triangles, (n, 3, 3) in m) lie between point a and point b? The last `end_gap` m
    before b do not count: b is a radiating surface in the solid's own opening or cut-out."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    L = float(np.linalg.norm(b - a))
    if L <= end_gap or tris is None or not len(tris):
        return False
    d = (b - a) / L
    e1, e2 = tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]
    p = np.cross(d, e2)
    det = np.einsum("ij,ij->i", e1, p)
    ok = np.abs(det) > 1e-14
    inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
    tv = a - tris[:, 0]
    u = np.einsum("ij,ij->i", tv, p) * inv
    q = np.cross(tv, e1)
    v = (q @ d) * inv
    t = np.einsum("ij,ij->i", e2, q) * inv
    return bool(np.any(ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 1e-6) & (t < L - end_gap)))


def wall_distance(tris: np.ndarray, origin, direction, start: float = 1e-4) -> float:
    """Distance (m) from `origin` along `direction` to the first triangle of the solid ((n, 3, 3) in m) further than
    `start`; inf when the ray meets none."""
    if tris is None or not len(tris):
        return float("inf")
    a = np.asarray(origin, float)
    d = np.asarray(direction, float) / max(float(np.linalg.norm(direction)), 1e-12)
    e1, e2 = tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]
    p = np.cross(d, e2)
    det = np.einsum("ij,ij->i", e1, p)
    ok = np.abs(det) > 1e-14
    inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
    tv = a - tris[:, 0]
    u = np.einsum("ij,ij->i", tv, p) * inv
    q = np.cross(tv, e1)
    v = (q @ d) * inv
    t = np.einsum("ij,ij->i", e2, q) * inv
    hit = ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > start)
    return float(t[hit].min()) if hit.any() else float("inf")


def nearest_wall_front(tris: np.ndarray, centre, normal) -> tuple[int | None, float, float]:
    """B-229 (the user, 2.12): the front of a driver between two inside spaces. From the centre of its surface,
    measured perpendicularly outwards on both sides, the side whose wall is nearest is the front. Returns (sign, d+,
    d-): +1 for the side the normal points to, -1 for the other, None when neither side meets a wall or both are
    equally far; d+ and d- in m, inf where no wall is met. The walls alone: the Driver tool's default front is
    engine.driver_front, which puts the motor fit first, counts a mirror plane as a wall and gives a tie by the
    panel's depth."""
    n = np.asarray(normal, float)
    dp, dm = wall_distance(tris, centre, n), wall_distance(tris, centre, -n)
    if not np.isfinite(min(dp, dm)) or abs(dp - dm) < 1e-6:
        return None, dp, dm
    return (1 if dp < dm else -1), dp, dm


def ear_facing(point, radiators, openings, tris, distance: float):
    """B-106 (the user, 17.11): the default ear faces what radiates. `radiators`: (name, centre, outward normal,
    area) of the surfaces the ear rule took. When the solid lies between `point` and every radiator, a radiator's
    "outside" is air inside the cabinet that an undefined opening joins to the outside. The ear then goes `distance`
    in front of the first radiator it can see from there, largest first, else in front of the largest opening of the
    model. Returns (point, name) for a moved ear, else (point, None)."""
    if tris is None or not len(tris) or not radiators:
        return point, None
    if any(not segment_blocked(tris, point, r[1]) for r in radiators):
        return point, None
    for name, c, n, _ in sorted(radiators, key=lambda r: -r[3]):
        n = np.asarray(n, float) / max(np.linalg.norm(n), 1e-12)
        q = np.asarray(c, float) + n * distance
        if not segment_blocked(tris, q, c):
            return q, name
    for op in sorted(openings or [], key=lambda o: -o.area):
        c = np.asarray(op.centre, float)
        q = c + np.asarray(op.normal, float) / max(np.linalg.norm(op.normal), 1e-12) * distance
        if not segment_blocked(tris, q, c):
            return q, "the opening"
    return point, None


def names_text(names) -> str:
    """Element names, short: "Driver 1-9" for a numbered run, else listed (the middle left out past three)."""
    names = list(names)
    if len(names) <= 1:
        return ", ".join(names)
    parts = [n.rpartition(" ") for n in names]
    if all(p[0] == parts[0][0] and p[0] and p[2].isdigit() for p in parts):
        nums = sorted(int(p[2]) for p in parts)
        if nums == list(range(nums[0], nums[0] + len(nums))):
            return f"{parts[0][0]} {nums[0]}-{nums[-1]}"
    return ", ".join(names) if len(names) <= 3 else f"{names[0]}, {names[1]}, ... {names[-1]} ({len(names)})"


def _plural(stem: str) -> str:
    """"Driver" -> "Drivers", "Box" -> "Boxes", "Cavity" -> "Cavities"; a name of capitals alone ("PR") -> "PRs"."""
    if stem.endswith(("s", "x", "z", "ch", "sh")):
        return stem + "es"
    if len(stem) > 1 and stem.endswith("y") and stem[-2] not in "aeiou":
        return stem[:-1] + "ies"
    return stem + "s"


def list_names(names) -> str:
    """Element and surface names as a list in a text, each fact once: both ends of a port as "both ends of Side
    slot 1", a numbered run as "Drivers 1-9", the items joined with commas and a last "and" ("Drivers 1-9,
    Interfaces 1-2 and Mouth"). The order of first appearance is kept."""
    names = list(dict.fromkeys(str(n) for n in names))
    ends = {}
    for n in names:
        m = re.fullmatch(r"(.+) end ([AB])", n)
        if m:
            ends.setdefault(m.group(1), set()).add(m.group(2))
    stems = {}                                           # a stem whose numbers make one run: "Drivers 1-9"
    for n in names:
        m = re.fullmatch(r"(.*\D) (\d+)", n)
        if m:
            stems.setdefault(m.group(1), []).append(int(m.group(2)))
    run = {k: v for k, v in stems.items() if len(v) >= 2 and sorted(v) == list(range(min(v), min(v) + len(v)))}
    items = []
    for n in names:
        m = re.fullmatch(r"(.+) end ([AB])", n)
        if m and ends.get(m.group(1)) == {"A", "B"}:
            if m.group(2) == "A" or f"{m.group(1)} end A" not in names:
                items.append(f"both ends of {m.group(1)}")
            continue
        m = re.fullmatch(r"(.*\D) (\d+)", n)
        if m and m.group(1) in run:
            v = run[m.group(1)]
            t = f"{_plural(m.group(1))} {min(v)}-{max(v)}"
            if t not in items:                           # the run at its first name
                items.append(t)
            continue
        items.append(n)
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1] if items else ""


DRIVERS_COUNTED = 3                                      # the user (13.11): 3 or more drivers in a warning are
                                                         # counted ("9 drivers"), 1 or 2 named; the names in a tooltip


def drivers_counted(names) -> bool:
    """True when a warning counts these drivers (or driver sides) instead of naming them: DRIVERS_COUNTED or more."""
    return len({str(n).rsplit(" ", 1)[0] if str(n).endswith((" front", " rear")) else str(n) for n in names}) \
        >= DRIVERS_COUNTED


def drivers_text(names) -> str:
    """Drivers as a warning's subject: 'Driver 1' / 'Driver 1 and Driver 2' / '9 drivers' (3 or more counted, the
    user 13.11; the names then go in the tooltip: names_text)."""
    names = list(dict.fromkeys(names))
    if drivers_counted(names):
        return f"{len(names)} drivers"
    return " and ".join(names)


def caps_text(caps, definition) -> str:
    """The surfaces bounding a space, short: more than two drivers (or passive radiators) are counted ("9 drivers and
    Interface 2"; the PR box: "Driver 1 and PRs 1-2"), the rest as list_names gives them."""
    kind = {c: (e.kind if (e := definition.get(c)) is not None else None) for c in caps}
    drivers = [c for c in caps if kind[c] == "driver"]
    prs = [c for c in caps if kind[c] == "passive_radiator"]
    rest = [c for c in caps if c not in drivers and c not in prs]
    head = ([f"{len(drivers)} drivers"] if drivers_counted(drivers) else drivers) + \
        ([f"{len(prs)} passive radiators"] if len(prs) > 2 else prs)
    return list_names(head + rest)


def counted_names(names) -> str:
    """The drivers a warning counts, by name (its tooltip): 'Driver 1-9' for a numbered run, else all listed; ''
    when the warning names them itself (fewer than DRIVERS_COUNTED)."""
    names = list(dict.fromkeys(names))
    if not drivers_counted(names):
        return ""
    t = names_text(names)
    return t if "," not in t else ", ".join(names)


def caps_detail(caps, definition) -> str:
    """The drivers caps_text counts, by name ('' when it names them): the tooltip beside the short text."""
    return counted_names([c for c in caps if (e := definition.get(c)) is not None and e.kind == "driver"])


def port_touch_text(others, definition) -> tuple[str, str]:
    """The warning of a port whose bore also touches other surfaces, and its tooltip line: "the air between the ends
    also touches 9 drivers, Interface 2: ..." with "Drivers: Driver 1-9" (3 or more counted, the user 13.11; before
    every driver listed); 1 or 2 named, no tooltip line. Numbers by value."""
    others = sorted(others, key=natural_key)
    names = caps_detail(others, definition)
    return (f"the port is not closed between its ends. Its air also touches {caps_text(others, definition)}.",
            f"Drivers: {names}" if names else "")


def section_plane(sp: dict) -> tuple[np.ndarray, np.ndarray]:
    """Point and unit normal (SI) of a section surface: an axis plane, or any plane with an offset."""
    if "normal" in sp:
        n = np.asarray(sp["normal"], float)
        n = n / np.linalg.norm(n)
        return np.asarray(sp["origin"], float) + n * sp.get("offset", 0.0), n
    n = np.zeros(3)
    n[sp["axis"]] = 1.0
    return n * sp["value"], n


def _make_surface(m: StepModel, name: str, sp: dict):
    meth = sp.get("method")
    if meth == "edge":
        return m.cap_from_edge(name, sp["point"])
    if meth == "section":
        o, n = section_plane(sp)
        click = np.atleast_2d(np.asarray(sp.get("points") or [sp["point"]], float))
        click = click - ((click - o) @ n)[:, None] * n    # the clicked points, on the plane
        return m.section_cap(name, o, n, click, clip=sp.get("clip"))
    raise ValueError(f"unknown surface method {meth!r}")


RECESS_MAX = 0.060                   # m: a cut-out's bore probed this far on each side (a panel, not a duct)


def _recess(m, c: dict, step: float = 0.001, gap: float = 0.003) -> tuple[float, float]:
    """Depth (m) of the solid round a driver surface's rim on its +normal and its -normal side: the panel the cut-out
    goes through, which the side's air fills as a bore of the cut-out's size (B-056). Probed at four points `gap`
    outside the rim (the long and short axis of its shape), stepping along the normal until the point is in air; the
    median of the four. 0 where the rim is in air at once (the driver flush with that face of the panel);
    RECESS_MAX where no air is found within it."""
    n = np.asarray(c["normal"], float)
    n = n / np.linalg.norm(n)
    sh = c.get("shape") or {}
    u = np.asarray(sh.get("long_axis") or _perp_axis(n), float)
    u = u - (u @ n) * n
    u = u / np.linalg.norm(u)
    w = np.cross(n, u)
    r = np.sqrt(c["area"] / np.pi)
    lo, so = (sh.get("long") or 2 * r) / 2, (sh.get("short") or 2 * r) / 2
    pts = [np.asarray(c["centre"], float) + v * (h + gap) for v, h in ((u, lo), (-u, lo), (w, so), (-w, so))]
    out = []
    for sgn in (1, -1):
        depths = []
        for p in pts:
            s = 0.5 * step
            while s < RECESS_MAX and m.region_at(p + sgn * s * n) is None:
                s += step
            depths.append(min(s - 0.5 * step, RECESS_MAX) if s > step else 0.0)
        out.append(float(np.median(depths)))
    return out[0], out[1]


_RECESS_PROBE = _recess


def _perp_axis(n):
    a = np.array([1.0, 0, 0]) if abs(n[0]) < 0.9 else np.array([0, 1.0, 0])
    return np.cross(n, a)


def _gaps_sided(m, check, by_tag):
    """The model check's near-flush joints (geometry.near_contacts) named by the air they lie in, once the spaces are
    known (B-071): between inside air faces of a space: a warning naming it; on the outside (the Exterior): an info
    (check["infos"]), no effect on the enclosed air. A gap whose air is not found keeps the plain warning."""
    from .geometry import gap_text
    gaps = check.get("gaps") or []
    if not gaps:
        return
    plain = {gap_text(d, at) for d, at, _mid in gaps}
    warnings = [w for w in check["warnings"] if w not in plain]
    infos = list(check.get("infos") or [])
    import gmsh
    boxes = {}                                           # each air space's box (mm), the Exterior's tried last
    for t in by_tag:
        try:
            boxes[t] = np.asarray(gmsh.model.getBoundingBox(3, t), float)
        except Exception:                                # noqa: BLE001 - no box: always tried
            boxes[t] = None
    order = sorted(boxes, key=lambda t: by_tag[t] == "Exterior")

    def space_of(p_mm):
        """The space holding a gap's middle: isInside only where the space's box holds it. On a large model, a
        test against every space per gap took many minutes (B-197's 2 mm search finds many gaps)."""
        for t in order:
            b = boxes[t]
            if b is not None and (np.any(p_mm < b[:3] - 1e-3) or np.any(p_mm > b[3:] + 1e-3)):
                continue
            if gmsh.model.isInside(3, t, list(p_mm)) > 0:
                return t
        return None

    for d, at, mid in gaps:
        try:
            name = by_tag.get(space_of(np.asarray(mid, float)))
        except Exception:                                # noqa: BLE001 - the plain warning then
            name = None
        if name == "Exterior":
            infos.append(gap_text(d, at, "outside"))
        else:
            warnings.append(gap_text(d, at, f"between inside air faces of {name}" if name else None))
    check["warnings"], check["infos"] = warnings, infos


def build(step_path, definition: Definition, display: bool = True) -> BuildResult:
    """Replay a definition on a STEP file (see the module docstring)."""
    from .memo import memo

    def run():
        with StepModel(step_path) as m:
            return construct(m, definition, display)
    return memo("build", step_path, (definition.build_json(), display), run)


def display_meshes(m: StepModel, surfaces: dict, regions: list, sided) -> None:
    """The display part of a build (construct with display): the surfaces' and the inside spaces' triangle meshes,
    added to surfaces and regions in place. sided: the drivers on solid faces (their surfaces carry "faces")."""
    tags = {n: c.info.get("fragments", [c.tag]) for n, c in m.caps.items()}
    tags.update({n: surfaces[n]["faces"] for n in sided if n in surfaces})
    bound = {}                                   # the faces around each inside space (the view's Isolate);
    for r in regions:                            # slivers too: selected in the tree, they are shown in 3D
        if r["exterior"]:
            continue
        try:
            ss = [abs(int(t)) for d_, t in gmsh.model.getBoundary([(3, r["tag"])], oriented=False) if d_ == 2]
        except Exception:                        # noqa: BLE001 - display only
            continue
        bound[r["name"]] = ss
        tags.update({("region", r["name"], s): [s] for s in ss})
    meshes = m.surface_mesh(tags) if tags else {}
    for n, msh in meshes.items():
        if isinstance(n, str) and n in surfaces:
            surfaces[n]["mesh"] = msh
    for r in regions:
        if r["name"] not in bound:
            continue
        pts = []                                 # one point on each boundary face (a triangle's centre)
        for s in bound[r["name"]]:
            msh = meshes.get(("region", r["name"], s))
            if msh is not None and len(msh["triangles"]):
                P = msh["points"][msh["triangles"]]
                k = int(np.argmax(np.linalg.norm(np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]), axis=1)))
                pts.append(P[k].mean(axis=0))
        r["face_points"] = np.asarray(pts, float).reshape(-1, 3)
        slit = (set() if r["volume"] < 1e-5 else    # a sliver is all slit: drawn whole, it is shown alone
                _slit_faces({s: meshes.get(("region", r["name"], s)) for s in bound[r["name"]]}))
        for key, skip in (("mesh", slit), ("mesh_closed", set())):
            Ps, Ts, n0 = [], [], 0               # the space's own boundary (its air, not whole model faces)
            for s in bound[r["name"]]:
                if s in skip:                    # a CAD gap of a fraction of a mm: drawn, it stacks into stripes
                    continue
                msh = meshes.get(("region", r["name"], s))
                if msh is not None and len(msh["triangles"]):
                    Ps.append(msh["points"])
                    Ts.append(np.asarray(msh["triangles"]) + n0)
                    n0 += len(msh["points"])
            if Ps:                               # "mesh": drawn; "mesh_closed": every face, a closed surface for
                r[key] = dict(points=np.vstack(Ps), triangles=np.vstack(Ts))   # what fills its inside (voxels)
            if not slit:
                if "mesh" in r:
                    r["mesh_closed"] = r["mesh"]
                break
        if r["volume"] >= SLIVER_VOLUME and r.get("mesh_closed") is not None:
            try:                                 # where a setting of the space is held (bind_settings)
                r["point"] = inner_point(r["mesh_closed"])
            except Exception:                    # noqa: BLE001 - no point: its settings by their surfaces alone
                r["point"] = None


def point_in_mesh(mesh, p) -> bool:
    """p (m) inside the closed triangle surface `mesh` (points m, triangles): crossings of a ray, odd = inside."""
    if mesh is None or not len(mesh.get("triangles", [])):
        return False
    pts = np.asarray(mesh["points"], float)
    p = np.asarray(p, float)
    if np.any(p < pts.min(0)) or np.any(p > pts.max(0)):
        return False
    T = pts[np.asarray(mesh["triangles"])]
    d = np.array([0.5773, 0.5774, 0.5775])               # a skew ray: not along an edge or a face
    e1, e2 = T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]
    h = np.cross(d, e2)
    a = np.einsum("ij,ij->i", e1, h)
    ok = np.abs(a) > 1e-18
    f = np.where(ok, 1.0 / np.where(ok, a, 1.0), 0.0)
    s = p - T[:, 0]
    uu = f * np.einsum("ij,ij->i", s, h)
    qv = np.cross(s, e1)
    vv = f * (qv @ d)
    t = f * np.einsum("ij,ij->i", e2, qv)
    hits = ok & (uu >= 0) & (vv >= 0) & (uu + vv <= 1) & (t > 1e-9)
    return bool(int(hits.sum()) % 2)


def inner_point(mesh, cells: float = 4e4) -> list[float] | None:
    """The point (m) deepest inside a closed surface: its inside on a grid of about `cells` cells over its box, the
    cell farthest from the outside. A setting of a space is held there (bind_settings): far from the walls, a small
    change of the geometry leaves it in the same air."""
    from scipy.ndimage import distance_transform_edt

    from .paths_voxel import voxelise
    P, T = np.asarray(mesh["points"], float), np.asarray(mesh["triangles"], int)
    g = max(float(np.prod(np.maximum(P.max(0) - P.min(0), 1e-4)) / cells) ** (1 / 3), 1e-3)
    grid = voxelise(P, T, g)
    if not grid.occ.any():
        return None
    dist = distance_transform_edt(np.pad(grid.occ, 1))[1:-1, 1:-1, 1:-1]
    for i in np.argsort(-dist, axis=None)[:20]:          # the deepest cell that the surface itself holds inside
        x = grid.xyz(np.unravel_index(i, grid.occ.shape))
        if point_in_mesh(mesh, x):
            return [round(float(v), 5) for v in x]
    return None


def space_at(build, p) -> dict | None:
    """The inside space of a display build (its closed surface) that holds point p (m), or None."""
    if p is None:
        return None
    for r in getattr(build, "regions", None) or []:
        if not r.get("exterior") and point_in_mesh(r.get("mesh_closed") or r.get("mesh"), p):
            return r
    return None


def _space_of(build, caps) -> dict | None:
    """The space of a build whose key (region_key) is `caps`, or None."""
    return next((r for r in getattr(build, "regions", None) or [] if (k := region_key(r)) and same_key(k, caps)), None)


def bind_settings(definition: Definition, build) -> list[str]:
    """Block Q (B-255): each stored model and stuffing of a space (region_models) held to its space.

    An entry whose surfaces still bound a space stays there. It takes that space's point when it has none or its point
    lies elsewhere: an old project's entries get their points so. An entry whose surfaces bound no space goes to the
    space at its point, so a new interface or a changed geometry does not lose it. Where that space has an entry of
    its own, the moved entry fills the fields it lacks. A field both hold with different values leaves the moved entry
    where it was. Changes `definition` in place. Returns the spaces that took a setting by its point."""
    entries = definition.region_models
    matched = set()
    for e in entries:
        r = _space_of(build, e["caps"])
        if r is None:
            continue
        matched.add(id(e))
        pt = r.get("point")
        if pt is not None and (e.get("point") is None
                               or not point_in_mesh(r.get("mesh_closed") or r.get("mesh"), e["point"])):
            e["point"] = list(pt)
    moved, drop = [], []
    for e in entries:
        if id(e) in matched or e.get("point") is None:
            continue
        r = space_at(build, e["point"])
        k = region_key(r) if r is not None else None
        if not k:
            continue
        other = next((x for x in entries if x is not e and all(x is not y for y in drop) and same_key(x["caps"], k)),
                     None)
        if other is None:
            e["caps"] = sorted(k)
        else:
            if any(e.get(f) and other.get(f) and e.get(f) != other.get(f) for f in ("model", "losses")):
                continue
            for f in ("model", "prev", "losses"):
                if e.get(f) and not other.get(f):
                    other[f] = e[f]
            drop.append(e)
        moved.append(r["name"])
    if drop:
        definition.region_models = [x for x in entries if all(x is not y for y in drop)]
    return sorted(set(moved), key=natural_key)


def unmatched_settings(definition: Definition, build) -> list[dict]:
    """The stored models and stuffing (region_models) whose surfaces bound no space of the build: no run uses them."""
    return [e for e in definition.region_models if (e.get("model") or e.get("losses"))
            and _space_of(build, e["caps"]) is None]


def setting_text(e: dict, definition: Definition) -> str:
    """What an entry of region_models holds and the space it was for: "Stuffing 8 g/L for the space bounded by
    Driver 1, Interface 1"."""
    lo = e.get("losses") or {}
    what = []
    if e.get("model"):
        what.append(f"{_MODEL_WORD.get(e['model'], e['model'])} model")
    if lo.get("stuffing"):
        what.append(f"stuffing {float(lo['stuffing'].get('density', 0.0)):g} g/L")
    if lo.get("QB"):
        what.append(f"QB {float(lo['QB']):g}")
    name = definition.region_name(e["caps"])
    where = name or ("the space bounded by " + (caps_text(e["caps"], definition) or "no surface"))
    head = " and ".join(what) or "setting"
    return f"{head[:1].upper()}{head[1:]} for {where}"


class _Probes:
    """The parts of a build that only read the model, kept in the memo by what each depends on (B-278): the STEP file
    and the `deps` passed with each part. The air check and the solid's skin depend on the braces only, a driver's
    recess on the braces, the motor proxies and its own surface. A trial build with a new port, interface, cap or
    brace mode reads them and redoes only the air partition and the display meshes. The model operations themselves
    always run."""

    def __init__(self, m):
        self.m = m

    def get(self, key, deps, compute):
        from .memo import MISSING, _count, memo_get, memo_key, memo_put
        try:
            path = memo_key("build-part", self.m.path, (key, deps, PROBES_VERSION))
        except Exception:                                # noqa: BLE001 - no memo
            path = None
        value = memo_get(path, MISSING)
        if value is not MISSING:
            _count(f"build part {key}", 1)
            return value
        value = compute()
        memo_put(path, value)                            # (a pickle: later changes to value do not reach it)
        return value


PROBES_VERSION = 3                    # _Probes: hashed with each part's key (a change of what is probed: a new version;
                                      # 3: near-flush steps left out of the check, B-382)


def _deps_text(x) -> str:
    """A part's dependencies as a stable text: floats rounded to 1e-12, arrays as lists."""
    def clean(v):
        if isinstance(v, dict):
            return {str(k): clean(w) for k, w in sorted(v.items(), key=lambda kv: str(kv[0]))}
        if isinstance(v, (list, tuple)):
            return [clean(w) for w in v]
        if isinstance(v, np.ndarray):
            return clean(v.tolist())
        if isinstance(v, (float, np.floating)):
            return round(float(v), 12)
        if isinstance(v, np.integer):
            return int(v)
        return v
    return json.dumps(clean(x), sort_keys=True, default=str)


def construct(m: StepModel, definition: Definition, display: bool = True) -> BuildResult:
    """The build on an open model; afterwards `m.regions` holds the named air regions (for meshing)."""
    from .memo import count
    count("air build")
    probes = _Probes(m)
    air_deps = _deps_text([e.params for e in definition.of_kind("brace")])   # what the solid is cut from
    t0 = time.time()
    warnings, errors, notes = [], {}, {}

    def note(name, level, text, detail=""):
        """detail: a line for the tree's tooltip only (the counted drivers by name), not in the Log."""
        notes.setdefault(name, []).append((level, text + (f"\n{detail}" if detail else "")))
        if level == "warning":
            warnings.append(f"{name}: {text}")

    braces, detected = _apply_braces(m, definition, note)
    if not hasattr(m, "skin"):
        skin = probes.get("skin", air_deps, m.make_skin)
        if skin["healed"] and not hasattr(m, "skin"):    # (read from the memo: the healing it needed, repeated)
            m.heal_solids()
        m.skin = skin["skin"]
    m.make_air(m.default_margin())
    check = probes.get("check", air_deps, m.model_check)
    m._outer_openings = check["openings"]                # (model_check sets it: where section pieces stop)
    check["braces"] = detected
    openings = check["openings"]
    surf_defs = definition.surfaces()
    roles = {n: r for n, _, r in surf_defs}
    # 1. surfaces on openings found by the model check, and every driver surface: the motor proxies
    #    are placed from the driver surfaces and cut before the remaining surfaces (tags stay valid)
    first = [t for t in surf_defs if t[1].get("method") == "opening" or t[2] == "driver"]
    sided = {}                                       # drivers on solid faces: name -> {front, rear}
    taken = {}                                       # id(opening) -> the surface built on it (B-241)
    for name, sp, role in first:
        try:
            if sp.get("method") == "faces":
                if not sp.get("front") or not sp.get("rear"):
                    errors[name] = "choose the front faces and the rear faces of the diaphragm"
                    continue
                sided[name] = {k: m.faces_side(sp[k]) for k in ("front", "rear")}
            elif sp.get("method") == "opening":
                op, how = find_opening(openings, sp["opening"])
                if op is None:
                    errors[name] = ("the opening is divided by braces in this build. Ignore the braces or pick its "
                                    "pieces" if how == "split" else "the opening is no longer found in the geometry")
                    continue
                if how == "joined":                      # B-241: the braces that divided it are air in this build
                    first_on = taken.get(id(op))
                    if first_on is not None:
                        note(name, "note", f"part of {first_on}'s opening in this build. The braces between them "
                             "are air.")
                        continue
                    note(name, "note", "the braces that divided this opening are air in this build. It is one "
                         "opening now.")
                taken.setdefault(id(op), name)
                if getattr(op, "partial", False):        # partly covered hole (B1): a section 2 mm inside, through
                    nn = np.asarray(op.normal, float)    # the open part (the edge loop would also cover the panel)
                    c = _make_surface(m, name, dict(method="section", normal=nn.tolist(), origin=np.asarray(op.centre).tolist(),
                                                    offset=-0.002, point=(np.asarray(op.centre) - 0.002 * nn).tolist()))
                else:
                    c = m.cap_from_edge(name, op.rim)
                c.normal = np.asarray(op.normal, float)      # outward, towards the exterior
                c.info.update(method="opening")
            else:
                c = _make_surface(m, name, sp)
                if sp.get("flip"):
                    c.normal = -c.normal
        except Exception as ex:                      # noqa: BLE001 - reported to the user
            errors[name] = str(ex)
    # 2. motor proxies behind driver surfaces
    motors = {}
    for d in definition.of_kind("driver"):
        mot = d.params.get("motor") or {}
        c = m.caps.get(d.name)
        if not mot.get("enabled") or (c is None and d.name not in sided) or sealed_rear(d):
            continue                                 # (a sealed rear: the motor is inside the driver's own body)
        if d.name in sided:                          # behind the rear faces, into the rear air
            centre, inward = sided[d.name]["rear"]["centre"], sided[d.name]["rear"]["normal"]
        else:
            centre, inward = c.centre, -np.asarray(c.normal, float) * d.params.get("front_sign", 1)
        start, axis, r, length = motor_cylinder(centre, inward, mot)
        try:
            removed = m.subtract_cylinder(start, axis, r, length)
            full = np.pi * r * r * length
            motors[d.name] = dict(start=start, axis=axis, radius=r, length=length, volume=removed, cylinder=full)
            if full and removed < 0.02 * full:           # B-183: no air taken at all
                note(d.name, "warning", "the motor proxy removes no air. Check its offset and length, or switch it "
                     "off if the magnet is modelled.")
            elif full and removed < 0.7 * full:
                note(d.name, "note", "If the magnet is modelled, switch the proxy off. Reason: "
                     f"{(1 - removed / full) * 100:.0f} % of the motor proxy lies in the model's own material.")
            elif full and removed < 0.995 * full:        # B-183: it runs into a panel
                note(d.name, "warning", f"the motor proxy reaches a panel, {(1 - removed / full) * 100:.0f} % of it "
                     "lies in the model's material. The air behind the motor is cut off there. Shorten the proxy if "
                     "the motor stands clear of the panel.")
        except Exception as ex:                      # noqa: BLE001 - reported to the user
            errors[d.name] = f"motor proxy could not be cut from the air. Reason: {str(ex).rstrip('.')}."
    # 3. the other surfaces (boundaries from edges and sections); walls (a termination on the end wall of a
    #    line, method "faces") are existing faces of the air and are taken after the split
    done = {t[0] for t in first}
    walls = {}
    for name, sp, role in surf_defs:
        if name in done or name in errors:
            continue
        if sp.get("method") == "faces" and role != "driver":
            if not sp.get("faces"):
                errors[name] = "choose the wall faces"
            else:
                walls[name] = sp["faces"]
            continue
        try:
            c = _make_surface(m, name, sp)
            if sp.get("flip"):
                c.normal = -c.normal
        except Exception as ex:                      # noqa: BLE001
            errors[name] = str(ex)
    for name, c in m.caps.items():
        c.info["role"] = roles.get(name, "interface")
    # 4. split into regions and describe them
    # surfaces made from existing faces need no fragmenting; every other one is fragmented into the air
    for c in m.caps.values():
        if c.info.get("method") == "opening":
            c.info["method"] = "edge"
            c.info["was_opening"] = True
    regs = m.split()
    for c in m.caps.values():
        if c.info.pop("was_opening", False):
            c.info["method"] = "opening"
    by_vol = {r.tag: r for r in regs}
    for name, fps in walls.items():                  # a termination: the wall faces closing the end of a line
        try:
            tags = [m.find_face(fp["centre"], fp["area"]) for fp in fps]
        except LookupError:
            errors[name] = "the wall faces are no longer found in the geometry"
            continue
        sides = [m.air_side(t) for t in tags]
        c = m.cap_from_face(name, tags[0], normal=sides[0][1])
        c.area = sum(m.face(t).area for t in tags)
        c.info.update(fragments=tags, method="wall", role=roles.get(name, "termination"))
        for v in {v for v, _ in sides if v is not None}:
            if v in by_vol and name not in by_vol[v].caps:
                by_vol[v].caps.append(name)
    for name in list(sided):
        sp = next(sp for n, sp, _ in surf_defs if n == name)
        for k in ("front", "rear"):                  # the split (and a motor proxy) renumbered or cut the faces
            side = sided[name][k]
            side["volumes"] = [v for v in (m.region_at(q) for q in side["probes"]) if v is not None]
            side["tags"] = []
            for fp in sp[k]:
                try:
                    side["tags"].append(m.find_face(fp["centre"], fp["area"]))
                except LookupError:                  # cut by the motor proxy: not shown, still connected
                    pass
            if not side["volumes"]:
                errors[name] = f"the {k} faces no longer border any air. Check whether the motor proxy covers them."
        if name in errors:
            del sided[name]
            continue
        for side in sided[name].values():
            for v in set(side["volumes"]):
                if v in by_vol and name not in by_vol[v].caps:
                    by_vol[v].caps.append(name)
    regions, counter, slivers = [], 1, 1
    for r in sorted(regs, key=lambda r: (not m.is_exterior(r.tag), -r.volume)):
        ext = m.is_exterior(r.tag)
        bbox = np.array(m.occ.getBoundingBox(3, r.tag)) * 1e-3
        key = region_key(dict(caps=r.caps, volume=r.volume, exterior=ext, bbox=bbox))   # (None: a sliver)
        name = "Exterior" if ext else definition.region_name(key) if key else None
        if name is None and r.volume < SLIVER_VOLUME:
            name = f"Sliver {slivers}"
            slivers += 1
        elif name is None:
            name = f"Air {counter}"
            counter += 1
        try:                                             # the area of its walls and caps: how folded it is
            wall = 0.0 if ext else sum(m.occ.getMass(2, abs(t)) for _, t in
                                       gmsh.model.getBoundary([(3, r.tag)], oriented=False)) * 1e-6
        except Exception:                                # noqa: BLE001 - unknown: the box rules alone
            wall = 0.0
        regions.append(dict(name=name, tag=r.tag, volume=r.volume, caps=sorted(r.caps), exterior=ext,
                            auto=(not ext) and not (key and definition.region_name(key)), wall_area=wall, bbox=bbox))
    m.regions = {r["name"]: Region(r["name"], r["tag"], r["volume"], r["caps"]) for r in regions}
    by_tag = {r["tag"]: r["name"] for r in regions}
    _gaps_sided(m, check, by_tag)                        # near-flush joints: inside or outside (B-071)
    bounding = {n for r in regions for n in r["caps"]}
    surfaces = {}
    for name, c in m.caps.items():
        base = dict(area=c.area, centre=c.centre, normal=c.normal, role=c.info.get("role", "interface"),
                    method=c.info.get("method"), source=c.info.get("source", ""),
                    piece_areas=c.info.get("piece_areas"), width=_width(m, c.info.get("fragments", [c.tag])),
                    shape=_shape(m, c.info.get("fragments", [c.tag]), c.normal))
        if c.info.get("parent"):                         # a sub-surface of a surface cut into pieces (B-119)
            base["parent"] = c.info["parent"]
        if name not in bounding:
            # the surface does not separate anything yet (an internal face of one air volume); the point
            # classifier is unreliable next to such faces, so report the volume it lies in on both sides
            inside = next((v for v in (m.region_at(c.centre - c.normal * 0.001), m.region_at(c.centre + c.normal * 0.001))
                           if v is not None), None)
            nm = by_tag.get(inside, "?")
            surfaces[name] = dict(base, plus=nm, minus=nm, separates=False)
            if roles.get(name) != "driver":
                note(name, "incomplete", f"lies in {nm} and does not separate the air yet. Add the boundaries that "
                     "close the space.")
            continue
        plus, minus = _first_piece_sides(m, c) or m.cap_sides(c)
        if plus is None or minus is None or plus == minus:   # the centre of one piece in a wall (B-119), or in
            #                                          the hole of a ring round a port tube: the port's bore both sides
            plus, minus = _first_piece_sides(m, c, one=True) or (plus, minus)
        surfaces[name] = dict(base, plus=by_tag.get(plus, "solid" if plus is None else "?"),
                              minus=by_tag.get(minus, "solid" if minus is None else "?"), separates=True)
        for txt in _crossed_pieces(m, c, regions, by_tag):
            note(c.info.get("parent", name), "warning", txt)
    for name, sd in sided.items():
        fr, re_ = sd["front"], sd["rear"]
        fv, rv = set(fr["volumes"]), set(re_["volumes"])
        surfaces[name] = dict(area=fr["area"], centre=fr["centre"], normal=fr["normal"], role="driver", method="faces",
                              source=f"{len(fr['tags'])} front, {len(re_['tags'])} rear "
                              + ("face" if len(re_["tags"]) == 1 else "faces"), piece_areas=None,
                              plus=by_tag.get(next(iter(fv)), "?") if len(fv) == 1 else "?",
                              minus=by_tag.get(next(iter(rv)), "?") if len(rv) == 1 else "?", separates=True,
                              rear_area=re_["area"], rear_centre=re_["centre"], rear_normal=re_["normal"],
                              faces=fr["tags"] + re_["tags"])
        size = 2 * np.sqrt(max(fr["area"], re_["area"]) / np.pi)
        gap = float(np.linalg.norm(fr["centre"] - re_["centre"]))
        surfaces[name]["gap"] = gap
        if len(fv) > 1 or len(rv) > 1:
            note(name, "warning", "the front or rear faces border more than one air space. Pick the faces of "
                 "one side of the diaphragm only.")
        elif fv == rv:
            errors[name] = (f"the front and rear faces both border {surfaces[name]['plus']}. They cannot be the two "
                            "sides of one diaphragm.")
        if gap > max(0.5 * size, 0.02):
            note(name, "warning", f"the front and rear faces are {gap * 1e3:.0f} mm apart, the diaphragm "
                 f"{size * 1e3:.0f} mm across. Check that both belong to the same diaphragm.")
        if float(fr["normal"] @ re_["normal"]) > -0.3:
            note(name, "warning", "the front and rear faces do not face opposite ways. Check that both belong to the "
                 "same diaphragm.")
    # 5. drivers (and passive radiators: the same surface between two spaces, no motor)
    drivers = {}
    for d in definition.driver_like():
        if d.name in errors:
            continue
        if d.name not in surfaces:
            errors.setdefault(d.name, "the driver has no radiating surface" if not d.params.get("surface")
                              else "its radiating surface could not be made")
            continue
        c = surfaces[d.name]
        s = 1 if c["method"] == "faces" else d.params.get("front_sign", 1)
        front, rear = (c["plus"], c["minus"]) if s > 0 else (c["minus"], c["plus"])
        passive = d.kind == "passive_radiator"
        Sd = (d.params.get("pr", {}).get("Sp", 0.0) if passive else d.params.get("driver", {}).get("Sd", 0.0))
        ratio = Sd / c["area"] if c["area"] else 0.0
        sealed = sealed_rear(d)                          # the rear closed in the driver: no rear terminal; the
        behind, rear = (rear if front != rear else None, None) if sealed else (None, rear)   # space behind is walled
        drivers[d.name] = dict(surface=d.name, front=front, rear=rear, Sd=Sd, area_ratio=ratio,
                               motor=motors.get(d.name), passive=passive, sealed_rear=sealed, behind=behind)
        if c["method"] != "faces":                       # the cut-out's bore on each side (B-056: the inside air mass)
            deps = (air_deps, _deps_text(motors), _deps_text({k: c.get(k) for k in ("centre", "normal", "area", "shape")}))
            rc = (probes.get("recess", deps, lambda c=c: _recess(m, c)) if _recess is _RECESS_PROBE
                  else _recess(m, c))                    # (a job's lean build has no probe: not kept)
            drivers[d.name]["recess"] = dict(front=rc[0 if s > 0 else 1], rear=rc[1 if s > 0 else 0])
        if passive and front == rear:
            note(d.name, "error", f"both sides of the passive radiator are in {front}. It must sit between two "
                 "spaces, such as the box and the outside.")

        how = {"opening": "opening", "edge": "edge loop", "section": "section", "faces": "driver surfaces"}.get(c["method"], c["method"])
        if ratio > 1.05:
            note(d.name, "warning", f"Sd {Sd * 1e4:.0f} cm² is larger than its {how} of {c['area'] * 1e4:.0f} cm². "
                 "Pick the rim of the cut-out the cone sits in, or check the driver.")
        elif 0 < ratio < 0.5:                            # B-128: a tweeter's Sd is always far below its cut-out
            note(d.name, "note", f"Sd {Sd * 1e4:.0f} cm² is {ratio * 100:.0f} % of its {how} of "
                 f"{c['area'] * 1e4:.0f} cm². The surface carries the volume velocity of Sd. For a woofer, check the "
                 "surface.")
        elif ratio:
            note(d.name, "note", f"Sd {Sd * 1e4:.0f} cm² is {ratio * 100:.0f} % of the {c['area'] * 1e4:.0f} cm² "
                 "surface. The surface carries the volume velocity of Sd.")
        rear_r = next((r for r in regions if r["name"] == rear), None)
        if rear_r is not None and not rear_r["exterior"] and rear_r["caps"] == [d.name] and d.params.get("driver"):
            from .driver import driver_from_entry
            try:                                         # incomplete driver data (driver_check): no ratio
                alpha = driver_from_entry(d.params["driver"]).Vas() / rear_r["volume"]
            except (ZeroDivisionError, KeyError, TypeError, ValueError):
                alpha = 0.0
            if alpha > 20:
                note(d.name, "warning", f"the rear sees only {rear_r['name']}, {rear_r['volume'] * 1e3:.2f} L, "
                     f"Vas/V = {alpha:.0f}. If the diaphragm is modelled as a solid, define the driver by its front "
                     "and rear faces instead.")
        if front == rear == "Exterior":
            note(d.name, "incomplete", FREE_AIR + " Define other openings as a mouth boundary or a port. An opening "
                 "that is not a hole in a flat outer face needs Geometry. Use an edge loop on its rim or a plane across "
                 "it.")
        elif front == rear:
            note(d.name, "note", f"front and rear both open into {front}. This is right for a tapped horn or line. "
                 "Otherwise the surface does not separate the two sides.")
    # 6. ports: the air between the two ends is the port
    ports = {}
    for e in definition.of_kind("port"):
        na, nb = port_end(e.name, "a"), port_end(e.name, "b")
        info = dict(a=na, b=nb, region=None)
        ports[e.name] = info
        if na not in surfaces or nb not in surfaces:
            continue
        sa, sb = surfaces[na], surfaces[nb]
        info.update(area_a=sa["area"], area_b=sb["area"],
                    distance=float(np.linalg.norm(np.asarray(sa["centre"]) - np.asarray(sb["centre"]))))
        between = sorted((r for r in regions if na in r["caps"] and nb in r["caps"] and not r["exterior"]),
                         key=lambda r: (len(r["caps"]), r["volume"]))      # the bore, not a space around the tube
        if between:
            pr = between[0]
            info["region"], info["volume"] = pr["name"], pr["volume"]
            # what each end opens into: the region on the other side of its surface
            beyond = [next((x for x in (s_["plus"], s_["minus"]) if x != pr["name"]), "?") for s_ in (sa, sb)]
            info["joins"] = beyond
            if sorted(pr["caps"]) != sorted([na, nb]):
                note(e.name, "warning", *port_touch_text([c for c in pr["caps"] if c not in (na, nb)], definition))
            if beyond[0] == beyond[1]:
                txt = f"both ends open into {beyond[0]}. Pick the rims at the two ends of the tube."
                tag = next((t for t, nm in by_tag.items() if nm == beyond[0]), None)
                free = [n for n, dd in drivers.items() if not dd["passive"] and dd["front"] == "Exterior"
                        and dd["rear"] in ("Exterior", None) and not dd["sealed_rear"]]
                holes = (m.cutouts(tag, [s_["centre"] for s_ in surfaces.values()])
                         if tag is not None and not (free and beyond[0] == "Exterior") else [])
                if free and beyond[0] == "Exterior":     # B-092: the box air joins the outside through a hole no
                    txt = (f"both ends open into Exterior, {', '.join(free)} in free air. Open holes join the box "
                           "to the outside. Close holes for handles or connectors with the Cap tool.")
                elif holes:
                    a, c = holes[0]
                    txt = (f"both ends open into {beyond[0]}. The {a * 1e4:.0f} cm² cut-out at "
                           f"({', '.join(f'{x * 1e3:.0f}' for x in c)}) mm is still open. Define the mouth boundary "
                           "or the driver on it first.")
                note(e.name, "warning", txt)
        elif sa.get("separates", True) and sb.get("separates", True):
            note(e.name, "warning", "the two ends do not bound one air space. Check that both ends are on the same "
                 "port.")
    # 6b. caps: a wall across the air; it must separate two spaces
    roles = definition.surface_roles()
    for name, c in surfaces.items():
        if roles.get(name) != "cap" or name in errors:
            continue
        if c.get("plus") == c.get("minus"):
            note(name, "warning", f"the cap does not close anything. Both sides are {c.get('plus')}, joined "
                 "elsewhere.")
            continue
        for side in (c.get("plus"), c.get("minus")):
            r = next((x for x in regions if x["name"] == side), None)
            if r is not None and not r["exterior"] and all(roles.get(x) == "cap" for x in r["caps"]):
                note(name, "note", f"closes off {side}, {r['volume'] * 1e3:.2f} L. No driver and no opening are "
                     "left, so Tier 1 leaves it out.")
    # 7. environment and observers
    floors = [dict(name=f.name, axis=f.params["axis"], value=f.params["value"], kind=f.kind) for f in definition.planes()]
    for f in definition.of_kind("floor") + definition.of_kind("wall"):
        if f.params.get("enabled", True) and f not in definition.planes():
            note(f.name, "warning", f"a second plane on {'xyz'[int(f.params['axis'])]} is not used. Parallel planes, as "
                 "in a room, are not modelled.")
    ears = {e.name: np.asarray(e.params["point"], float) for e in definition.of_kind("ear")}
    for r in regions:
        if not r["exterior"] and r["volume"] < 1e-5:
            warnings.append(f"{r['name']}: sliver region of {r['volume'] * 1e6:.2f} cm³")
    if display:
        display_meshes(m, surfaces, regions, sided)
    for name, br in braces.items():                  # the air space each brace sits in (or next to, when kept)
        side = np.asarray(br["centre"]) + (0 if br["mode"] != "keep" else 1) * np.asarray(br["normal"]) * (br["thickness"] / 2 + 0.002)
        tag = m.region_at(side)
        br["region"] = by_tag.get(tag)
    for a_, b_ in same_surface(surfaces):            # two elements on one surface (VM 04.11: two drivers in one
        note(a_, "warning", f"on the same surface as {b_}. One of them is a duplicate.")   # cut-out)
        note(b_, "warning", f"on the same surface as {a_}. One of them is a duplicate.")
    return BuildResult(check, openings, surfaces, regions, drivers, floors, ears, check["warnings"] + warnings, errors,
                       time.time() - t0, notes, ports, (m.bbox_mm[3:] - m.bbox_mm[:3]) * 1e-3, braces)


def _first_piece_sides(m: StepModel, c, one: bool = False) -> tuple | None:
    """(plus, minus) air volumes of a surface cut into pieces, by its first piece: the spaces list it by that piece
    (geometry.split). The centre of the whole surface can lie on another piece, or on none (B-119: crossing interfaces
    on Sealed_box gave Interface 2 the sides Air 1 and Air 2, while Air 3 and Air 4 listed it; B-120: four pockets
    read "Air 2 | Air 2"). None for a surface in one piece: cap_sides. one=True: a surface in one piece too, when
    cap_sides found no air at its centre (B-119: the centre of an L-shaped piece left by a crossing interface lies in
    a wall). The piece is probed at its centre of mass, else at points of it on a 7 x 7 grid of its parameters."""
    frags = c.info.get("fragments") or []
    if len(frags) < (1 if one else 2):
        return None
    t = abs(frags[0])
    try:
        vols = list(gmsh.model.getAdjacencies(2, t)[0])
        com = np.array(m.occ.getCenterOfMass(2, t)) * 1e-3
    except Exception:                                    # noqa: BLE001 - the whole surface's centre instead
        return None
    if len(vols) != 2:
        return None
    n = np.asarray(c.normal, float)
    up = m.region_at(com + n * 0.001)
    if up not in vols:
        try:
            lo, hi = gmsh.model.getParametrizationBounds(2, t)
            uv = [(lo[0] + (hi[0] - lo[0]) * i / 8, lo[1] + (hi[1] - lo[1]) * j / 8)
                  for i in range(1, 8) for j in range(1, 8)]
            pts = [np.array(gmsh.model.getValue(2, t, list(q))) for q in uv]
            up = next((u for p in pts if gmsh.model.isInside(2, t, list(p)) > 0
                       and (u := m.region_at(p * 1e-3 + n * 0.001)) in vols), None)
        except Exception:                                # noqa: BLE001 - cap_sides then
            up = None
    if up not in vols:
        return None
    return up, next(v for v in vols if v != up)


def _crossed_pieces(m: StepModel, c, regions: list[dict], by_tag: dict) -> list[str]:
    """B-119: a surface crossed by another one is cut into pieces; so is one made of pieces in several spaces (B-120).
    A boundary's pieces between another pair of spaces are a sub-surface of their own (geometry.split), so what is
    left here is a piece that joins nothing: one with the same space on both sides, or a piece of a driver or port
    end between two other spaces (those are not split). Tier 1 and Tier 2 mesh it as a wall. One warning line per
    such piece of 1 cm² or more."""
    frags = c.info.get("fragments") or []
    if len(frags) < 2:
        return []
    listed = {r["tag"] for r in regions if c.name in r["caps"]}
    small = {r["tag"] for r in regions if r["volume"] < SLIVER_VOLUME}
    out = []
    for f in frags:
        try:
            vols = [v for v in gmsh.model.getAdjacencies(2, abs(f))[0] if v in by_tag]
            area = m.occ.getMass(2, abs(f)) * 1e-6
        except Exception:                                # noqa: BLE001 - the piece is gone: nothing to say
            continue
        if not vols or set(vols) <= listed | small or area < 1e-4:
            continue
        names = sorted({by_tag[v] for v in vols}, key=natural_key)
        closed = [r["name"] for r in regions if r["tag"] in vols and not r["caps"] and not r["exterior"]
                  and r["tag"] not in small]
        where = f"inside {names[0]} joins nothing and" if len(names) == 1 else f"between {' and '.join(names)}"
        out.append(f"its {area * 1e4:.0f} cm² piece {where} acts as a wall."
                   + (f" {', '.join(closed)} is closed off." if closed else "")
                   + ("" if c.info.get("role") in SUB_ROLES else
                      " A driver or port end must join one pair of spaces, so it must not be crossed."))
    return out


def same_surface(surfaces: dict, tol: float = 0.003) -> list[tuple[str, str]]:
    """Pairs of defined surfaces (drivers, boundaries, port ends) that are one: the same centre within 3 mm, the same
    area within 5 % and parallel."""
    items = [(n, np.asarray(s["centre"], float), float(s.get("area") or 0.0), np.asarray(s["normal"], float))
             for n, s in surfaces.items() if s.get("area")]
    out = []
    for i, (n1, c1, a1, v1) in enumerate(items):
        for n2, c2, a2, v2 in items[i + 1:]:
            if float(np.linalg.norm(c1 - c2)) < tol and abs(a1 - a2) <= 0.05 * max(a1, a2) and \
                    abs(abs(float(v1 @ v2)) / max(np.linalg.norm(v1) * np.linalg.norm(v2), 1e-12) - 1) < 0.01:
                out.append((n1, n2))
    return out


_DETECTED: dict = {}


def _sensed(step_path, m=None) -> list[dict]:
    """The plates sensed in a STEP file, once per file: in this process, then from the disk cache (a Check paths
    job or a Tier 1 worker is a new process: sensing walks every face pair, 28 s on the large model)."""
    from .extract_jobs import step_digest
    from .memo import persistent
    key = step_digest(step_path)
    if key not in _DETECTED:
        def sense():
            if m is not None:
                return [{k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in pl.items() if k not in ("face", "opposite", "edges", "edge_boxes")}
                        for pl in m.detect_braces()]
            with StepModel(step_path) as m2:
                return [{k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in pl.items() if k not in ("face", "opposite", "edges", "edge_boxes")}
                        for pl in m2.detect_braces()]
        _DETECTED[key] = persistent("braces-v5", step_path, sense)   # v5: one plate per slab by overlap (B-381)
    return _DETECTED[key]


def detected_braces(step_path) -> list[dict]:
    """The plates the model check senses as braces (memoised per file): dict(face_centre, face_area, centre, ...)."""
    return _sensed(step_path)


def _driver_points(definition: Definition) -> list[np.ndarray]:
    """Points on the drivers' surfaces (m): a rim point, an opening's or a section's point, the front faces."""
    out = []
    for e in definition.driver_like():
        sp = e.params.get("surface") or {}
        for q in ([sp.get("point")] + list(sp.get("points") or []) + [(sp.get("opening") or {}).get("centre")]
                  + [f.get("centre") for f in sp.get("front", [])]):
            if q is not None:
                out.append(np.asarray(q, float))
    return out


def _surface_points(definition: Definition) -> list[np.ndarray]:
    """Points of every defined surface: the drivers' (as _driver_points), and each boundary's and port end's
    rim point, section point(s) or opening centre."""
    out = _driver_points(definition)
    for e in definition.elements:
        sps = [e.params] if e.kind == "boundary" else [e.params.get(k) for k in PORT_ENDS] if e.kind == "port" else []
        for sp in sps:
            if not sp:
                continue
            for q in [sp.get("point")] + list(sp.get("points") or []) + [(sp.get("opening") or {}).get("centre")]:
                if q is not None:
                    out.append(np.asarray(q, float))
    return out


def _end_point(sp: dict | None) -> np.ndarray | None:
    """One point of a port end's surface (m): its rim point, its section points' mean or its opening's centre."""
    sp = sp or {}
    if sp.get("point") is not None:
        return np.asarray(sp["point"], float)
    if sp.get("points"):
        return np.mean(np.asarray(sp["points"], float), axis=0)
    c = (sp.get("opening") or {}).get("centre")
    return None if c is None else np.asarray(c, float)


def _port_through(c, n, bb, pad, ports) -> bool:
    """A defined port passes through the plate: its two ends on opposite sides of the mid-plane (c, n) and the line
    between them crossing it inside the plate's box (bb, padded)."""
    for pa, pb in ports:
        sa, sb = float((pa - c) @ n), float((pb - c) @ n)
        if sa * sb >= 0:
            continue
        q = pa + (pb - pa) * (sa / (sa - sb))
        if np.all(q >= bb[:3] - pad) and np.all(q <= bb[3:] + pad):
            return True
    return False


def not_baffles(plates: list[dict], definition: Definition) -> list[dict]:
    """Sensed plates without the walls: a plate whose openings hold a defined surface (a point of a driver's, a
    boundary's or a port end's surface in the plate's slab, inside its extent) is a baffle or a panel between two
    spaces (the Multi axis horn's slotted panel holding an interface), not a brace to fill with air; so is a plate a
    defined port passes through (a port lip standing proud of the wall puts the end outside the slab: VM round 8,
    Ported Flared 1)."""
    pts = _surface_points(definition)
    no_driver = not definition.driver_like()
    ports = [(pa, pb) for e in definition.of_kind("port")
             for pa, pb in [(_end_point(e.params.get("a")), _end_point(e.params.get("b")))]
             if pa is not None and pb is not None]
    ops = []                                             # the defined openings (a mouth, a port end on an opening)
    for e in definition.elements:
        sps = [e.params] if e.kind == "boundary" else [e.params.get(k) for k in PORT_ENDS] if e.kind == "port" else []
        for sp in sps:
            op = (sp or {}).get("opening") if (sp or {}).get("method") == "opening" else None
            if op and op.get("normal") is not None:
                ops.append((np.asarray(op["centre"], float), np.asarray(op["normal"], float),
                            float(np.sqrt(max(float(op.get("area", 0.0)), 0.0) / np.pi))))
    out = []
    for pl in plates:
        c, n = np.asarray(pl["centre"], float), np.asarray(pl["normal"], float)
        bb = np.asarray(pl["bbox"], float)
        pad = pl["thickness"] + 0.002
        held = 0.002 + np.abs(n) * (pl["thickness"] + BAFFLE_MARGIN)   # in its plane the plate's own extent only
        if any(abs((q - c) @ n) <= pl["thickness"] / 2 + BAFFLE_MARGIN + 1e-6 and np.all(q >= bb[:3] - held)
               and np.all(q <= bb[3:] + held) for q in pts):
            continue                                     # (1 um: a lip exactly proud by the margin missed by 5e-17 m;
                                                         # B-381: a brace edge-on to the baffle, level with a woofer,
                                                         # held its rim point 9 mm past the brace's edge with t + 2 mm)
        if _port_through(c, n, bb, pad, ports):
            continue
        if any(_plate_on_opening(bb, pad, oc, on, rad) for oc, on, rad in ops):
            continue                                     # a wall ending at an opening (a compound horn's front cavity's
        if no_driver and driver_cutout(pl):              # side walls at the mouth): filling it changes the opening
            pl = dict(pl, baffle=True)                   # no driver yet: a plate with round cut-outs >= 100 mm is
        out.append(pl)                                   # most likely the driver baffle (P16), marked as such
    return out


BAFFLE_MARGIN = 0.005                                    # m: a defined surface this far off a plate's face holds
                                                         # it (FINAL: a driver in a rebate 16.5 mm off the mid-plane
                                                         # of a 27 mm sub-baffle; 2 mm missed it, VM 09.11)
BAFFLE_CUTOUT = 0.100                                    # a round opening this wide (m) or more: a driver's cut-out


def driver_cutout(pl: dict) -> bool:
    """A sensed plate whose openings include a round cut-out of BAFFLE_CUTOUT or more (a driver baffle, not a
    brace's lightening hole)."""
    return any(d >= BAFFLE_CUTOUT for d in pl.get("round_holes") or [])


def _plate_on_opening(bb, pad, oc, on, rad) -> bool:
    """The plate's box ends flush in the opening's plane (2 mm), within the opening (its equivalent radius x 1.5)."""
    on = on / max(np.linalg.norm(on), 1e-12)
    corners = np.array([[x, y, z] for x in (bb[0], bb[3]) for y in (bb[1], bb[4]) for z in (bb[2], bb[5])])
    dist = (corners - oc) @ on
    if dist.min() > 0.002 or dist.max() < -0.002:        # the plate does not end flush in the opening's plane
        return False                                     # (a brace stopping short of the mouth stays a brace)
    lo, hi = bb[:3] - pad, bb[3:] + pad
    near = np.clip(oc, lo, hi)                           # the box's point nearest the opening's centre
    lat = near - oc - ((near - oc) @ on) * on
    return float(np.linalg.norm(lat)) <= 1.5 * rad


def with_braces_ignored(definition: Definition, step_path) -> Definition:
    """A copy for a quick run: every brace ignored, and every sensed plate that no brace covers added as an
    ignored brace ("Detected brace k")."""
    d = definition.copy()
    for e in d.of_kind("brace"):
        e.params = dict(e.params, mode="ignore")
    have = [np.asarray(e.params.get("face", {}).get("centre", [9e9] * 3), float) for e in d.of_kind("brace")]
    for i, pl in enumerate(not_baffles(detected_braces(step_path), definition), 1):
        if pl.get("baffle"):                             # a likely driver baffle stays a wall
            continue
        if all(np.linalg.norm(np.asarray(pl["face_centre"]) - c) > 0.005 for c in have):
            d.add(Element("brace", d.unique_name(f"Detected brace {i}"),
                          dict(face=dict(centre=pl["face_centre"], area=pl["face_area"]), mode="ignore")))
    return d


_FILLED: dict = {}                                       # (STEP, definition, filled) -> [(plate, log line)] kept
GUARD_VERSION = 5                                        # the guard's results kept on disk: a new version computes again


def guard_json(definition: Definition) -> str:
    """What the brace guard's builds depend on: the build definition less the drivers' own data (T/S parameters,
    FRD, impedance): a driver edit keeps the guard's result (VM 11.11, R11). A rear sealed in the driver stays (no
    rear terminal: another build)."""
    d = json.loads(definition.build_json())
    for e in d.get("elements", []):
        if e.get("kind") in DRIVER_KINDS:
            prm = e.get("params") or {}
            sealed = bool((prm.get("driver") or {}).get("sealed_rear"))
            prm.pop("driver", None)
            for k in ("E", "use_frd"):
                prm.pop(k, None)
            if sealed:
                prm["sealed_rear"] = True
    return json.dumps(d, sort_keys=True)


def braces_filled(definition: Definition, step_path, make, progress=None):
    """The definition and build of a quick solve with every brace and sensed plate filled with air
    (with_braces_ignored): Check paths, both methods, and Tier 1 with all braces ignored. progress(i, n): the guard's
    builds (plate i of n), the guard can take several builds. make(d) builds d the
    caller's way and returns its BuildResult, or a tuple ending with it (with what else the caller reads off the
    model; the model is closed by then: the guard's own builds use gmsh too).

    Guard: filling must not open enclosed air to the outside (VM round 8, V5: a sensed plate that was the side wall
    with a port through it) nor remove a defined surface's edges. The filled build is compared with the as-defined
    one (the one extra build, memoised per file and definition); the plates that do harm stay as walls: a sensed one
    is left out, a defined one goes back to the user's mode (with several plates filled, each is tried alone).
    Joining two enclosed spaces is allowed, except two that each hold a driver side; a fill must not add more air
    than the plate's own volume (a broken solid read as air: FINAL's mid sub-baffle). The air space a filled plate's centre lies in does not decide it: the
    centre can lie in the hole a port passes through. Returns (definition, made, kept): kept = log lines ("Detected
    brace 1 at x 191, y -147, z 0 mm opens Air 1 to the outside. It is kept as a wall.")."""
    from .extract_jobs import step_digest
    from .memo import memo
    filled = with_braces_ignored(definition, step_path)
    made = make(filled)
    b1 = made[-1] if isinstance(made, tuple) else made
    user = {e.name: e.params.get("mode", "keep") for e in definition.of_kind("brace")}
    out = [e.name for e in filled.of_kind("brace") if user.get(e.name) != "ignore"]   # filled for this solve only
    if not out:
        return filled, made, []
    key = (step_digest(step_path), guard_json(definition), guard_json(filled))
    if key not in _FILLED:
        import hashlib
        import os

        from .memo import persistent

        def compute():
            return _kept_walls(definition, filled, step_path, b1, out, progress)
        if os.environ.get("SOLIDWAVES_MEMO_DIR"):               # a test run: its own memo
            _FILLED[key] = memo(f"braces-filled-v{GUARD_VERSION}", step_path, key[1:], compute)
        else:                                            # kept on disk: the next Check paths (a new worker process)
            tag = hashlib.sha1(repr(key[1:]).encode()).hexdigest()[:16]   # needs no guard builds
            _FILLED[key] = persistent(f"braces-guard-v{GUARD_VERSION}-{tag}", step_path, compute)
    kept = _FILLED[key]
    if not kept:
        return filled, made, []
    d = filled.copy()
    for n, _ in kept:
        if definition.get(n) is not None:
            d.get(n).params = dict(definition.get(n).params)
        else:
            d.remove(n)
    return d, make(d), [t for _, t in kept]


def lost_air(b0: BuildResult, b1: BuildResult) -> list[str]:
    """The enclosed air spaces of b0 (as defined) that b1 (plates filled) opens to the outside: a side of a defined
    surface that was enclosed air is the exterior now (surface normals are deterministic, so the sides compare);
    else enclosed air volume lost. Joined spaces stay enclosed: not a loss."""
    ext1 = {r["name"] for r in b1.regions if r["exterior"]}
    enc0 = {r["name"]: r for r in b0.regions if not r["exterior"] and r["volume"] >= 1e-5}
    lost = []
    for name, s0 in b0.surfaces.items():
        s1 = b1.surfaces.get(name) or {}
        for side in ("plus", "minus"):
            r0 = s0.get(side)
            if r0 in enc0 and s1.get(side) in ext1 and r0 not in lost:
                lost.append(r0)
    v0 = sum(r["volume"] for r in enc0.values())
    v1 = sum(r["volume"] for r in b1.regions if not r["exterior"])
    if not lost and v1 < v0 - max(1e-5, 1e-3 * v0):
        lost.append(f"{(v0 - v1) * 1e3:.1f} L of enclosed air")
    return lost


def joined_drivers(b0: BuildResult, b1: BuildResult) -> list[str]:
    """Enclosed spaces of b0 that b1 joins into one while each holds a driver side ("Air 1 with Driver 1 and Air 2
    with Driver 2"; 3 or more counted: "Air 1 with 3 drivers and Air 2 with Driver 4", the user 13.11): filling a plate must
    not join two drivers' spaces (FINAL: the shelf between the mid and woofer chambers). The spaces are matched
    through the sides of the defined surfaces."""
    enc0 = {r["name"] for r in b0.regions if not r["exterior"] and r["volume"] >= 1e-5}
    ext1 = {r["name"] for r in b1.regions if r["exterior"]}
    into = {}                                            # b1 space -> the b0 spaces on the same side of a surface
    for name, s0 in b0.surfaces.items():
        s1 = b1.surfaces.get(name) or {}
        for side in ("plus", "minus"):
            r0, r1 = s0.get(side), s1.get(side)
            if r0 in enc0 and r1 is not None and r1 not in ext1:
                into.setdefault(r1, set()).add(r0)
    held = {}
    for dn, bd in b0.drivers.items():
        for side in ("front", "rear"):
            if bd.get(side) in enc0:
                held.setdefault(bd[side], []).append(dn)
    out = []
    for r0s in into.values():
        hold = sorted(r for r in r0s if r in held)
        if len(hold) >= 2:
            out.append(" and ".join(f"{r} with {_held_text(held[r])}" for r in hold))
    return out


def _held_text(names) -> str:
    """The drivers a space holds, in a warning: named up to 2, counted from 3 ("3 drivers", the user 13.11)."""
    names = list(dict.fromkeys(names))
    return f"{len(names)} drivers" if drivers_counted(names) else list_names(names)


def new_air(b0: BuildResult, b1: BuildResult, plates: float) -> float:
    """Enclosed air (m^3) that b1 has beyond b0 and the filled plates' own volume (x 1.5): a fill that turns the
    cabinet's wood into air (FINAL: the mid sub-baffle left a broken solid, a 24 L space with no opening)."""
    v0 = sum(r["volume"] for r in b0.regions if not r["exterior"])
    v1 = sum(r["volume"] for r in b1.regions if not r["exterior"])
    extra = v1 - v0 - 1.5 * plates
    return float(extra) if extra > max(1e-4, 0.01 * v0) else 0.0


def _sealed(b: BuildResult) -> list[float]:
    """Volumes (m^3) of b's enclosed spaces that no defined surface touches: air with no way in or out."""
    touched = {s.get(side) for s in b.surfaces.values() for side in ("plus", "minus")}
    return sorted(r["volume"] for r in b.regions
                  if not r["exterior"] and r["volume"] >= 1e-5 and r["name"] not in touched)


def new_sealed(b0: BuildResult, b1: BuildResult) -> list[float]:
    """Sealed spaces (volumes, m^3) of b1 with no sealed space of about the same volume (5 %) in b0: a fill that
    leaves a pocket of air with no defined surface (a broken solid, a closed gap behind the plate)."""
    pool, out = list(_sealed(b0)), []
    for v in _sealed(b1):
        j = next((i for i, v0 in enumerate(pool) if abs(v0 - v) <= 0.05 * max(v0, v)), None)
        if j is None:
            out.append(v)
        else:
            pool.pop(j)
    return out


def _harm(b0: BuildResult, b: BuildResult, names=(), definition: Definition | None = None) -> str:
    """What filling plates did to the as-defined build b0: "holds Driver 1" (a defined surface lost its edges),
    "opens Air 1 to the outside", "joins Air 1 with Driver 1 and Air 2 with Driver 2", "makes 24.1 L of air out of the
    solid", "makes a sealed space of 0.50 L", or "" (no harm). names: the filled plates (their volume is the air a
    fill may add); definition: the kinds of the surfaces held (3 or more drivers counted, the user 13.11)."""
    if b.errors:
        held = sorted(b.errors, key=natural_key)
        return "holds " + (caps_text(held, definition) if definition is not None else drivers_text(held))
    lost = lost_air(b0, b)
    if lost:
        return f"opens {list_names(lost)} to the outside"
    joined = joined_drivers(b0, b)
    if joined:
        return "joins " + ", ".join(joined)
    vol = 0.0                                            # the plates' own volume: thickness x area (the volume
    for n in names:                                      # removed can be the broken solid itself: FINAL brace 7)
        br = b.braces.get(n) or {}
        own = float(br.get("thickness") or 0.0) * float(br.get("area") or 0.0)
        vol += min(float(br.get("volume") or 0.0), own) if own > 0 else float(br.get("volume") or 0.0)
    extra = new_air(b0, b, vol)
    if extra:
        return f"makes {extra * 1e3:.1f} L of air out of the solid"
    sealed = new_sealed(b0, b)
    if sealed:
        return "makes a sealed space of " + ", ".join(f"{v * 1e3:.2f} L" for v in sealed)
    return ""


def _kept_walls(definition, filled, step_path, b1, out, progress=None) -> list[tuple[str, str]]:
    """[(plate, log line)] of the filled plates in `out` that do harm (braces_filled). progress(i, n): plate i of
    n (0: the build as defined)."""
    say = progress or (lambda i, n: None)
    say(0, len(out))
    try:
        b0 = build(step_path, definition, display=False)
    except Exception:                                    # noqa: BLE001 - nothing to compare: the filled build stays
        return []
    if b0.errors:                                        # the definition itself does not build: the caller says so
        return []
    harm = _harm(b0, b1, out, definition)
    if not harm:
        return []
    guilty, where = ({out[0]: harm} if len(out) == 1 else {}), {}
    if len(out) > 1:
        for i, n in enumerate(out):                      # each alone filled, the rest as defined
            say(i + 1, len(out))
            d = definition.copy()
            if d.get(n) is not None:
                d.get(n).params = dict(d.get(n).params, mode="ignore")
            else:
                d.add(Element("brace", n, dict(filled.get(n).params)))
            try:
                bn = build(step_path, d, display=False)
                h, where[n] = _harm(b0, bn, [n], definition), (bn.braces.get(n) or {}).get("centre")
            except Exception:                            # noqa: BLE001 - not decided: kept as a wall
                h = harm
            if h:
                guilty[n] = h
        guilty = guilty or {n: harm for n in out}        # only together: every one of them stays
    kept = []
    for n, h in guilty.items():
        c = (b1.braces.get(n) or {}).get("centre")
        c = where.get(n) if c is None else c
        c = filled.get(n).params.get("face", {}).get("centre", [np.nan] * 3) if c is None else c
        c = np.round(np.asarray(c, float) * 1e3) + 0.0   # (no "-0")
        kept.append((n, f"{n} at x {c[0]:.0f}, y {c[1]:.0f}, z {c[2]:.0f} mm {h}. It is kept as a wall."))
    return kept


def _apply_braces(m: StepModel, definition: Definition, note) -> tuple[dict, list]:
    """Braces before the air is made: find each defined plate, fill the ignored ones with air; and the plates the
    model check senses (with openings) that no brace covers yet. Returns ({name: info}, [detected])."""
    sensed = _sensed(m.path, m)                      # sensing walks every face pair: once per file
    out = {}
    plates = []
    for e in definition.of_kind("brace"):
        fp = e.params.get("face") or {}
        try:
            pl = m.plate(m.find_solid_face(fp["centre"], fp["area"]))
        except (KeyError, LookupError):
            pl = None
        if pl is None:
            note(e.name, "error", "no plate found at this face. A plate is a flat face with a parallel face 3-60 mm "
                 "behind it.")
            continue
        mode = e.params.get("mode", "keep")
        out[e.name] = dict(mode=mode, thickness=pl["thickness"], area=pl["area"], open_area=pl["open_area"],
                           open_ratio=pl["open_area"] / pl["area"], holes=pl["holes"], hole_radius=pl["hole_radius"],
                           centre=np.asarray(pl["centre"]), normal=np.asarray(pl["normal"]), bbox=np.asarray(pl["bbox"]),
                           volume=pl.get("volume", pl["thickness"] * pl["face_area"]),   # with its rounded ends (B-351)
                           face_centre=np.asarray(pl["face_centre"]), face_area=float(pl["face_area"]))
        if mode != "keep":
            plates.append((e.name, pl))
            if pl["holes"] == 0:
                note(e.name, "note", "no openings in this plate. If it divides one path, ignoring it makes a "
                     "shortcut.")
    for name, pl in plates:                          # tags change after each removal: find each plate again
        try:
            cur = m.plate(m.find_solid_face(pl["face_centre"], pl["face_area"]))
            out[name]["volume"] = m.remove_plate(cur)
        except Exception as ex:                      # noqa: BLE001 - reported on the element
            note(name, "error", f"the plate could not be removed. Reason: {str(ex).rstrip('.')}.")
    have = [b["centre"] for b in out.values()]
    detected = [d for d in not_baffles(sensed, definition)
                if all(np.linalg.norm(np.asarray(d["centre"]) - c) > 0.005 for c in have)]
    return out, detected


def _shape(m: StepModel, tags, normal) -> dict | None:
    """In-plane extents of a surface: its long axis (unit vector, m) and the extents along it and across it, from
    points on its edges. A slot reads as long >> short; a circle as long = short."""
    import gmsh
    try:
        cs = {abs(c) for t in tags for _, c in gmsh.model.getBoundary([(2, t)], oriented=False)}
        P = np.vstack([m._curve_points(c, 48) for c in cs]) * 1e-3
        n = np.asarray(normal, float) / np.linalg.norm(normal)
        Q = P - P.mean(0)
        Q = Q - np.outer(Q @ n, n)
        _, _, vt = np.linalg.svd(Q, full_matrices=False)
        u = vt[0] - (vt[0] @ n) * n
        u = u / np.linalg.norm(u)
        v = np.cross(n, u)
        return dict(long_axis=u.tolist(), long=float(np.ptp(Q @ u)), short=float(np.ptp(Q @ v)))
    except Exception:                                # noqa: BLE001 - informative only
        return None


def _width(m: StepModel, tags) -> float:
    """Largest extent (m) of a surface made of the given faces: the width that sets its first cross-mode."""
    try:
        bb = np.array([m.occ.getBoundingBox(2, t) for t in tags])
        return float(np.max(bb[:, 3:].max(0) - bb[:, :3].min(0))) * 1e-3
    except Exception:                                # noqa: BLE001 - informative only
        return 0.0


def _match_opening(openings, fp: dict, tol: float = 1e-4):
    best = None
    for op in openings:
        if abs(op.area - fp["area"]) > 1e-6 * max(fp["area"], 1e-9) + 1e-10:
            continue
        d = float(np.linalg.norm(op.centre - np.asarray(fp["centre"])))
        if d < tol and (best is None or d < best[0]):
            best = (d, op)
    return best[1] if best else None


NEAR_MM, NEAR_AREA, NEAR_COS = 2e-3, 0.01, np.cos(np.radians(2.0))   # an opening found again after a rebuild


def _in_outline(op, p, n) -> bool:
    """Is p (on the opening's plane) inside the opening's edge loop? Without a loop: inside its size round its
    centre."""
    n = np.asarray(n, float)
    a = np.cross(n, [1.0, 0, 0] if abs(n[0]) < 0.9 else [0, 1.0, 0])
    a /= np.linalg.norm(a)
    b = np.cross(n, a)
    c = np.asarray(op.centre, float)
    q = np.asarray(p, float) - c
    x, y = float(q @ a), float(q @ b)
    if op.outline is not None and len(op.outline) >= 3:
        P = (np.asarray(op.outline, float) - c) @ np.c_[a, b]
        inside = False
        for i in range(len(P)):
            (x1, y1), (x2, y2) = P[i], P[i - 1]
            if (y1 > y) != (y2 > y) and x < x1 + (y - y1) * (x2 - x1) / (y2 - y1):
                inside = not inside
        return inside
    return float(np.hypot(x, y)) <= 0.5 * max(op.size)


def find_opening(openings, fp: dict):
    """The opening a pick from the opening list (its fingerprint) stands for in this build: (opening, how).
    "same": found as picked. "near": the same opening, moved or resized a little by the rebuild (centre within 2 mm,
    area within 1 %, normal within 2 degrees). "joined": the pick lies inside a larger opening in its plane: the
    braces that divided the opening are air in this build (B-241). "split": the picked opening now holds smaller
    openings in its plane. (None, "") when none of these."""
    op = _match_opening(openings, fp)
    if op is not None:
        return op, "same"
    c0, n0, a0 = np.asarray(fp["centre"], float), np.asarray(fp.get("normal") or [0, 0, 0], float), float(fp["area"])
    if not np.linalg.norm(n0):
        return None, ""
    n0 = n0 / np.linalg.norm(n0)
    plane = [op for op in openings if float(np.asarray(op.normal, float) @ n0) > NEAR_COS
             and abs(float((np.asarray(op.centre, float) - c0) @ n0)) < NEAR_MM]
    near = [op for op in plane if np.linalg.norm(np.asarray(op.centre, float) - c0) < NEAR_MM
            and abs(op.area - a0) <= NEAR_AREA * a0]
    if near:
        return min(near, key=lambda op: np.linalg.norm(np.asarray(op.centre, float) - c0)), "near"
    big = [op for op in plane if op.area > a0 * (1 + NEAR_AREA) and _in_outline(op, c0, n0)]
    if big:
        return min(big, key=lambda op: op.area), "joined"
    if any(op.area < a0 * (1 - NEAR_AREA) and np.linalg.norm(np.asarray(op.centre, float) - c0) < 0.5 * np.sqrt(a0)
           for op in plane):
        return None, "split"
    return None, ""


_OPENINGS: dict = {}                 # STEP file -> its openings, where section pieces stop (B-134): found once


def section_pieces(step_path, point, normal, openings=None) -> list[dict]:
    """The pieces of inside air a plane through `point` with `normal` cuts (see StepModel.section_pieces). The
    model's openings are found once per file and kept: a plane moved in the Boundary tool reuses them. `openings`:
    the model check's of a build of this file, taken instead of finding them again (B-170: 5.4 of the 10 s the
    Boundary tool took to open one of the large model's interfaces)."""
    import os
    st = os.stat(step_path)
    key = (str(step_path), st.st_mtime_ns, st.st_size)
    with StepModel(step_path) as m:
        m.make_air(m.default_margin())
        if key not in _OPENINGS:
            if len(_OPENINGS) > 8:
                _OPENINGS.pop(next(iter(_OPENINGS)))
            _OPENINGS[key] = list(openings) if openings is not None else m.find_openings()
        return m.section_pieces(point, normal, openings=_OPENINGS[key])


SLIT = 5e-4                          # m: faces of a space this close and parallel are the two walls of a CAD gap


def _slit_faces(meshes: dict) -> set:
    """The boundary faces of a space that only bound a CAD gap thinner than SLIT (the large model: 0.13 mm slits along the
    front of the shelf braces, part of the front air): two parallel planar faces this close and overlapping, and
    planar faces this narrow. Display only: the translucent tint of the space stacks them into bright stripes."""
    planes = {}
    out = set()
    for s, msh in meshes.items():
        if msh is None or not len(msh["triangles"]):
            continue
        P = np.asarray(msh["points"], float)
        A = P[np.asarray(msh["triangles"])]
        nn = np.cross(A[:, 1] - A[:, 0], A[:, 2] - A[:, 0])
        ar = np.linalg.norm(nn, axis=1)
        if ar.sum() <= 0:
            continue
        n0 = (nn / np.maximum(ar, 1e-30)[:, None] * np.sign(nn @ nn[int(np.argmax(ar))])[:, None])
        n0 = (n0 * ar[:, None]).sum(axis=0)
        n0 /= max(np.linalg.norm(n0), 1e-30)
        if np.min(np.abs(nn @ n0) / np.maximum(ar, 1e-30)) < 0.999:
            continue                                 # curved: never a slit wall
        u = np.cross(n0, [1.0, 0, 0] if abs(n0[0]) < 0.9 else [0, 1.0, 0])
        u /= np.linalg.norm(u)
        v = np.cross(n0, u)
        uv = np.c_[P @ u, P @ v]
        lo, hi = uv.min(axis=0), uv.max(axis=0)
        if np.min(hi - lo) < SLIT:                  # a face as narrow as the gap: its edge
            out.add(s)
            continue
        planes[s] = (n0, float(P[0] @ n0), P)
    keys = list(planes)
    for i, a in enumerate(keys):
        na, da, Pa = planes[a]
        for b in keys[i + 1:]:
            nb, db, Pb = planes[b]
            c = float(na @ nb)
            gap = abs(da - np.sign(c) * db)
            if abs(c) < 0.999 or not 1e-5 < gap < SLIT:  # (0: one wall split in two faces)
                continue
            lo, hi = np.maximum(Pa.min(axis=0), Pb.min(axis=0)), np.minimum(Pa.max(axis=0), Pb.max(axis=0))
            inplane = np.abs(na) < 0.5
            if np.all((hi - lo)[inplane] > SLIT):    # they overlap: the two walls of one gap
                out.update((a, b))
    return out



# ---- trial builds of the Boundary tool (B-120, B-123) ---------------------------------------------------------------
SAME_GEOMETRY_ROLES = ("mouth", "throat", "interface")   # the build cuts and splits the air alike for these roles


def relabel_build(b: BuildResult, old: str, new: str, role: str | None = None) -> BuildResult:
    """The build of the same surface under another name or role (B-123): mouth, throat and interface cut and split
    the air alike, so a role change (and the name that follows it, or the Joins as a branch tick) needs no new build.
    The surface, the regions' caps, the notes and errors renamed, the surface's role set. Its sub-surfaces (B-119)
    follow. The meshes are shared."""
    import dataclasses

    from .geometry import SUB_LETTERS, sub_surface_name
    subs = {}
    for n in sub_surfaces(b, old):
        tail = n[len(old):].strip()
        subs[n] = sub_surface_name(new, SUB_LETTERS.index(tail) + 1) if len(tail) == 1 and tail in SUB_LETTERS \
            else new + n[len(old):]

    def ren(n):
        return new if n == old else subs.get(n, n)
    surfaces = {ren(k): (dict(v, **({"role": role} if role else {}), **({"parent": new} if k in subs else {}))
                         if k == old or k in subs else v) for k, v in b.surfaces.items()}
    regions = [dict(r, caps=sorted(ren(c) for c in r["caps"])) for r in b.regions]
    warnings = [new + w[len(old):] if w.startswith(old + ": ") else w for w in b.warnings]
    return dataclasses.replace(b, surfaces=surfaces, regions=regions, warnings=warnings,
                               notes={ren(k): v for k, v in b.notes.items()},
                               errors={ren(k): v for k, v in b.errors.items()})


def interface_groups(b: BuildResult, names: list[str]) -> list[list[int]] | None:
    """The pieces of one interface, each built as a surface of its own (`names`, in piece order), grouped by the two
    air spaces they lie between (B-120). Pieces between the same two spaces stay one interface: a passage that braces
    cut into pieces. Pieces between different spaces, such as four corner pockets off one chamber, are one interface
    each. Groups in the order of their first piece. None when a piece could not be built."""
    keys, groups = [], []
    for i, n in enumerate(names):
        c = b.surfaces.get(n)
        if c is None or n in b.errors:
            return None
        k = frozenset((str(c.get("plus")), str(c.get("minus"))))
        if k in keys:
            groups[keys.index(k)].append(i)
        else:
            keys.append(k)
            groups.append([i])
    return groups
