"""Replace geometry: the definition of one STEP moved onto a new STEP of the same cabinet.

Every pick is stored by geometry (an opening by its centre, area, normal and shape; a rim by a point on it; a
section by its plane and a clicked point; solid diaphragm and wall faces by centre and area; a brace by its plate
face). The matching runs in three passes:

1. exact: the definition builds on the new STEP and the surface is where it was (0.5 mm, 1 % area, 0.5 degrees);
2. nearby: the best candidate of the same kind within the tolerances (distance, area change, angle), scored on all
   three; two candidates within 20 % of each other are not guessed ("choose": both are offered);
3. not found: the element keeps its old values and is marked for a new pick.

rebind() returns the new definition and one row per surface or brace for the Review box.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .definition import (
    PORT_ENDS,
    Definition,
    _sensed,
    build,
    caps_detail,
    caps_text,
    port_end,
)
from .geometry import StepModel

SAME_MM, SAME_AREA, SAME_DEG = 0.5e-3, 0.01, 0.5


@dataclass
class Tolerance:
    mm: float = 25.0                                     # how far a surface may move and still be found
    area: float = 50.0                                   # how much it may grow or shrink, per cent
    deg: float = 5.0                                     # how much it may tilt

    @property
    def d(self) -> float:
        return self.mm * 1e-3


@dataclass
class Row:
    element: str                                         # the element (a port for its ends)
    surface: str                                         # the surface or brace name in the definition
    part: str                                            # "" or "end a" / "end b"
    status: str                                          # same / moved / resized / choose / not found / kept
    detail: str
    old: dict | None = None                              # centre (m), normal, area (m^2) before
    new: dict | None = None                              # and after
    options: list = field(default_factory=list)          # choose: [(label, params, place)], the first one taken
    pick: int = 0
    tip: str = ""                                        # the detail's tooltip when it differs (counted drivers)


def _place(s) -> dict | None:
    if s is None:
        return None
    return dict(centre=np.asarray(s["centre"], float), normal=np.asarray(s.get("normal", (0, 0, 1)), float),
                area=float(s["area"]))


def _angle(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    c = abs(float(a @ b) / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-12))
    return float(np.degrees(np.arccos(min(c, 1.0))))


def _score(old: dict, new: dict, tol: Tolerance, size_rule: bool = False):
    """None when outside a tolerance; else a score (0 = the same place). size_rule: an opening may also move by half
    its own size."""
    d = float(np.linalg.norm(new["centre"] - old["centre"]))
    lim = max(tol.d, 0.5 * np.sqrt(old["area"])) if size_rule else tol.d
    ratio = new["area"] / max(old["area"], 1e-12)
    ang = _angle(old["normal"], new["normal"])
    if d > lim or abs(ratio - 1) * 100 > tol.area or ang > tol.deg:
        return None
    return d / lim + abs(np.log(ratio)) / np.log(1 + tol.area / 100) + ang / max(tol.deg, 1e-9)


def _ranked(old, cands, tol, size_rule=False):
    """[(score, params, place)] within the tolerances, best first."""
    out = []
    for params, place in cands:
        s = _score(old, place, tol, size_rule)
        if s is not None:
            out.append((s, params, place))
    out.sort(key=lambda t: t[0])
    return out


AXES = "XYZ"


def describe(old: dict | None, new: dict | None) -> tuple[str, str]:
    """(status, detail) of a surface found again."""
    if old is None or new is None:
        return "kept", ""
    dv = new["centre"] - old["centre"]
    d = float(np.linalg.norm(dv))
    r = new["area"] / max(old["area"], 1e-12)
    bits = []
    if d > SAME_MM:
        k = int(np.argmax(np.abs(dv)))
        main = f"along {'+' if dv[k] > 0 else '-'}{AXES[k]}" if abs(dv[k]) > 0.9 * d else "diagonally"
        bits.append(f"moved {d * 1e3:.1f} mm {main}")
    if abs(r - 1) > SAME_AREA:
        bits.append(f"{old['area'] * 1e4:.0f} → {new['area'] * 1e4:.0f} cm², {(r - 1) * 100:+.0f} %")
    ang = _angle(old["normal"], new["normal"])
    if ang > SAME_DEG:
        bits.append(f"tilted {ang:.1f}°")
    if not bits:
        return "same", f"{new['area'] * 1e4:.0f} cm²"
    return ("resized" if abs(r - 1) > SAME_AREA else "moved"), ", ".join(bits)


def _rows_of(definition: Definition):
    """(element, surface, part, params) for every surface of the definition."""
    out = []
    for e in definition.elements:
        if e.kind == "boundary":
            out.append((e.name, e.name, "", e.params))
        elif e.kind in ("driver", "passive_radiator") and e.params.get("surface"):
            out.append((e.name, e.name, "", e.params["surface"]))
        elif e.kind == "port":
            for k in PORT_ENDS:
                if e.params.get(k):
                    out.append((e.name, port_end(e.name, k), f"end {k}", e.params[k]))
    return out


def _set_surface(d: Definition, element: str, surface: str, params: dict):
    e = d.get(element)
    if e.kind == "boundary":
        keep = {k: v for k, v in e.params.items() if k in ("role", "name", "flip", "pocket", "branch_side", "space", "space_n")}
        e.params = {**keep, **params}
    elif e.kind == "port":
        e.params[surface.rsplit(" end ", 1)[-1].lower()] = params
    else:
        e.params["surface"] = params


def _surface_keys(sp: dict) -> dict:
    """The surface part of a boundary's params (the rest is its role and options)."""
    return {k: v for k, v in sp.items() if k not in ("role", "flip", "pocket", "branch_side", "space", "space_n")}


class _Candidates:
    """Candidates on the new STEP, from one open model (air made once)."""

    def __init__(self, m: StepModel, openings):
        self.m, self.openings = m, openings
        self._faces = None

    def opening(self, sp, old, tol):
        cands = []
        kind = str(sp["opening"].get("shape", "")).split()[:1]   # "circular Ø230.0 mm": the kind, not the size
        for op in self.openings:
            if kind and str(op.shape).split()[:1] != kind:
                continue
            fp = op.fingerprint()
            cands.append((dict(sp, opening=fp), dict(centre=np.asarray(op.centre, float),
                                                     normal=np.asarray(op.normal, float), area=float(op.area))))
        return _ranked(old, cands, tol, size_rule=True)

    def edge(self, name, sp, old, tol):
        """Closed loops near the stored point: the curves within the distance, a point on each, its cap."""
        import gmsh
        m = self.m
        p = np.asarray(sp["point"], float) / 1e-3
        near = []
        for _, c in gmsh.model.getEntities(1):
            dist = m._curve_distance(c, p) * 1e-3
            if dist <= tol.d:
                near.append((dist, c))
        near.sort()
        cands, seen = [], []
        for _, c in near[:12]:
            try:
                q = np.array(gmsh.model.getClosestPoint(1, c, list(p))[0]) * 1e-3
                cap = m.cap_from_edge(f"_rebind_{name}_{c}", q, max_distance=0.002)
            except Exception:                            # noqa: BLE001 - not a closed loop
                continue
            place = dict(centre=np.asarray(cap.centre, float), normal=np.asarray(cap.normal, float), area=float(cap.area))
            if any(np.linalg.norm(place["centre"] - s) < 1e-4 for s in seen):
                continue
            seen.append(place["centre"])
            cands.append((dict(sp, point=[float(x) for x in q]), place))
        return _ranked(old, cands, tol)

    def section(self, sp, old, tol):
        from .definition import section_plane
        o, n = section_plane(sp)
        try:
            pieces = self.m.section_pieces(o, n)
        except Exception:                                # noqa: BLE001 - the plane misses the air
            return []
        cands = []
        for pc in pieces:
            params = {k: v for k, v in sp.items() if k != "points"}
            params["point"] = [float(x) for x in pc["point"]]
            cands.append((params, dict(centre=np.asarray(pc["centre"], float), normal=n, area=float(pc["area"]))))
        return _ranked(old, cands, tol)

    def faces(self, fps, tol):
        """Each {centre, area} to the nearest face within the tolerances; None if one is missing."""
        if self._faces is None:
            self._faces = self.m.summary()["faces"]
        out = []
        for fp in fps:
            old = dict(centre=np.asarray(fp["centre"], float), normal=np.asarray(fp.get("normal", (0, 0, 1)), float),
                       area=float(fp["area"]))
            best = None
            for f in self._faces:
                place = dict(centre=f.centre, normal=old["normal"] if "normal" not in fp else f.normal, area=f.area)
                s = _score(old, place, tol)
                if s is not None and (best is None or s < best[0]):
                    best = (s, f)
            if best is None:
                return None
            out.append(dict(fp, centre=[float(x) for x in best[1].centre], area=float(best[1].area)))
        return out


def rebind(old_step, new_step, definition: Definition, tol: Tolerance | None = None):
    """(the definition on the new STEP, [Row]). The input definition is not changed."""
    tol = tol or Tolerance()
    old_b = build(old_step, definition, display=False)
    trial = build(new_step, definition, display=False)
    d = definition.copy()
    rows: list[Row] = []
    todo = []
    for element, surface, part, sp in _rows_of(definition):
        old = _place(old_b.surfaces.get(surface))
        new = None if surface in trial.errors else _place(trial.surfaces.get(surface))
        if old is None:
            rows.append(Row(element, surface, part, "kept", "not built before the change either", None, new))
            continue
        if new is not None:
            st, det = describe(old, new)
            if st == "same":
                rows.append(Row(element, surface, part, st, det, old, new))
                continue
            if _score(old, new, tol) is not None and sp.get("method") in ("section",):
                rows.append(Row(element, surface, part, st, det, old, new))   # the plane kept: its piece changed
                continue
        todo.append((element, surface, part, sp, old))
    braces_todo = []
    for e in definition.of_kind("brace"):
        ob, nb = old_b.braces.get(e.name), trial.braces.get(e.name)
        if ob is None:
            rows.append(Row(e.name, e.name, "", "kept", "not found before the change either"))
            continue
        old = dict(centre=np.asarray(ob["centre"], float), normal=np.asarray(ob["normal"], float), area=float(ob["area"]))
        if nb is not None and e.name not in trial.errors and "error" not in [lv for lv, _ in trial.notes.get(e.name, [])]:
            new = dict(centre=np.asarray(nb["centre"], float), normal=np.asarray(nb["normal"], float),
                       area=float(nb["area"]))
            st, det = describe(old, new)
            rows.append(Row(e.name, e.name, "", st, det + f", plate {nb['thickness'] * 1e3:.0f} mm", old, new))
            continue
        braces_todo.append((e, old, ob))
    if todo or braces_todo:
        with StepModel(new_step) as m:
            sensed = _sensed(new_step, m) if braces_todo else []
            flat = {e.name: _plates_near(m, old, ob, tol) for e, old, ob in braces_todo}
            m.make_air(m.default_margin())
            cand = _Candidates(m, m.model_check()["openings"])
            for element, surface, part, sp, old in todo:
                meth = sp.get("method")
                ranked = []
                try:
                    if meth == "opening":
                        ranked = cand.opening(_surface_keys(sp), old, tol)
                    elif meth == "edge":
                        ranked = cand.edge(surface, _surface_keys(sp), old, tol)
                    elif meth == "section":
                        ranked = cand.section(_surface_keys(sp), old, tol)
                    elif meth == "faces":
                        keys = ("front", "rear") if sp.get("front") is not None else ("faces",)
                        new_sp = dict(_surface_keys(sp))
                        ok = True
                        for k in keys:
                            fs = cand.faces(sp.get(k) or [], tol)
                            if fs is None:
                                ok = False
                                break
                            new_sp[k] = fs
                        if ok:
                            ranked = [(0.0, new_sp, old)]
                except Exception:                        # noqa: BLE001 - the candidate search failed: not found
                    ranked = []
                if not ranked:
                    rows.append(Row(element, surface, part, "not found",
                                    "nothing near the old place within the tolerances: pick it again", old, None))
                    continue
                opts = [(f"{describe(old, pl)[1]}", params, pl) for _, params, pl in ranked[:4]]
                ambiguous = len(ranked) > 1 and ranked[1][0] <= 1.2 * ranked[0][0] + 1e-9
                _set_surface(d, element, surface, ranked[0][1])
                st, det = describe(old, ranked[0][2])
                rows.append(Row(element, surface, part, "choose" if ambiguous else st, det, old, ranked[0][2],
                                opts if ambiguous else []))
            for e, old, ob in braces_todo:
                cands = []
                for pl in sensed:
                    if abs(pl["thickness"] - ob["thickness"]) > 0.0015:
                        continue
                    cands.append((dict(centre=[float(x) for x in pl["face_centre"]], area=float(pl["face_area"])),
                                  dict(centre=np.asarray(pl["centre"], float), normal=np.asarray(pl["normal"], float),
                                       area=float(pl["area"]))))
                ranked = _ranked(old, cands, tol)
                if not ranked:                           # a plate without holes (a shelf set to air) is not sensed
                    ranked = _ranked(old, flat.get(e.name, []), tol)
                if not ranked:
                    rows.append(Row(e.name, e.name, "", "not found",
                                    "no plate of this thickness near the old place: pick it again", old, None))
                    continue
                d.get(e.name).params["face"] = ranked[0][1]
                st, det = describe(old, ranked[0][2])
                ambiguous = len(ranked) > 1 and ranked[1][0] <= 1.2 * ranked[0][0] + 1e-9
                rows.append(Row(e.name, e.name, "", "choose" if ambiguous else st,
                                det + f", plate {ob['thickness'] * 1e3:.0f} mm", old, ranked[0][2],
                                [(describe(old, pl)[1], params, pl) for _, params, pl in ranked[:4]] if ambiguous else []))
    _check_regions(definition, d, new_step, rows)
    order = {n: i for i, n in enumerate(e.name for e in definition.elements)}
    rows.sort(key=lambda r: (order.get(r.element, 1e9), r.part))
    return d, rows


def _plates_near(m: StepModel, old: dict, ob: dict, tol: Tolerance) -> list:
    """Candidates for a brace from every flat face near its old place with a plate of its thickness behind it: a plate
    without holes (a shelf set to air) is not sensed (block H: BANDPASS2's mid-duct shelf, 0.07 % larger once its
    faceted outline was simplified). Before the air is made: the solid's faces."""
    out = []
    for t in m._solid_faces:
        f = m.face(t)
        if abs(abs(float(np.asarray(f.normal) @ old["normal"])) - 1) > 1e-3 or \
                np.linalg.norm(np.asarray(f.centre) - old["centre"]) > tol.d + ob["thickness"]:
            continue
        pl = m.plate(t)
        if pl is None or abs(pl["thickness"] - ob["thickness"]) > 0.0015:
            continue
        if any(np.linalg.norm(np.asarray(pl["centre"]) - c[1]["centre"]) < 1e-3 for c in out):
            continue                                     # the same plate seen from its other face
        out.append((dict(centre=[float(x) for x in pl["face_centre"]], area=float(pl["face_area"])),
                    dict(centre=np.asarray(pl["centre"], float), normal=np.asarray(pl["normal"], float),
                         area=float(pl["area"]))))
    return out


def apply_choice(definition: Definition, row: Row, k: int) -> None:
    """A "choose" row: option k into the definition (in place)."""
    _, params, place = row.options[k]
    if definition.get(row.element).kind == "brace":
        definition.get(row.element).params["face"] = params
    else:
        _set_surface(definition, row.element, row.surface, params)
    row.pick, row.new = k, place


def _check_regions(before: Definition, after: Definition, new_step, rows):
    """Space names, chamber / line choices and losses set by hand follow their surfaces; one whose surfaces no longer
    bound a space is listed (not dropped silently)."""
    entries = [("name", r) for r in before.region_names] + [("model", r) for r in before.region_models]
    if not entries:
        return
    try:
        b = build(new_step, after, display=False)
    except Exception:                                    # noqa: BLE001 - the Review box still opens
        return
    have = {tuple(r["caps"]) for r in b.regions}
    for kind, r in entries:
        if tuple(sorted(r["caps"])) in have:
            continue
        what = (f"name {r['name']!r}" if kind == "name" else
                ", ".join(x for x in (r.get("model") and f"set to {r['model']}", r.get("losses") and "losses")
                          if x) or "settings")
        detail = f"the space bounded by {caps_text(r['caps'], before)}: {what} has no space to follow"
        names = caps_detail(r["caps"], before)           # 3 or more drivers counted: the names in the tooltip
        rows.append(Row("Air spaces", "", "", "not found", detail, tip=f"{detail}\nDrivers: {names}" if names else ""))
