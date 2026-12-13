"""The section plot: the Tier 2 FEM field on the Section tool's plane (design section 6; engine/tier2_slice.py).

Results > Section plot opens it (the section tool too, when the section is off; Plane in the row opens the tool on
the current plane, since turning the section off closes the plot). Moving or flipping the section moves the plot. The
frequency row of the 3D field drives it (the slider, Play, the drive); the frequency snaps to the nearest FEM
frequency of the run, and a click on a peak of the SPL or Impedance plot sets it (results.PlotTab.on_click). One
quantity at a time, chosen in the row:

    SPL         |p| in dB SPL at the drive (Peak), or the instant pressure in Pa while Play runs; levels of 120 to
                150 dB inside a box are normal at 2.83 V (the key says so)
    Deviation   20 log10 |p| / p_rms against the rms pressure over the point's own space (B-067: the complex
                volume mean vanishes at a cavity mode and saturated the plot). It shows |p| only: more than +/-1 dB
                is a standing wave Tier 1's lumped chamber does not see (a pure mode's antinodes: +3 dB for an axial
                mode, up to +6 / +9 dB for a tangential / oblique one; -inf at its nodes). A phase that varies with
                |p| uniform (a travelling wave, flow towards a port or mouth) reads 0 dB, so the status bar names
                each space whose complex spread rms |p - p_mean| / p_rms is above 12 % (the +1 dB factor;
                tier2_slice.lumped_spread) and the key then says "not lumped". Lumped: within +/-1 dB and not named.
                A line (horn, transmission line, port) is not lumped along its length (Tier 1's 1D line models that):
                for a line, colour changes across the passage are what matter
    Phase       arg p in degrees (a standing wave: two regions 180 degrees apart; a travelling wave: a ramp)
    Velocity    the peak particle velocity sqrt(2) |grad p| / (omega rho) in m/s (instant while Play runs; averaged
                over the points at one place); the status bar gives each space's speed exceeded in 1 % of its volume
                (the bore velocity of a port only when the port is its own space or holds more than 1 % of its
                space's volume: else read the plot across the bore; noise from about 17 m/s, 5 % of c) and the peak
                with its place, which sits at a sharp edge (inviscid flow is singular there: it grows with the mesh)

Grey under the plot: inside air of the cut without an FEM field (Tier 1 spaces, slivers left out of the mesh), from
the section's CAD air pieces once the plane rests; dark over it: a driver's motor proxy (solid, no air). A split
diaphragm shows its pressure jump: the two lips are separate elements. Probe (in the row): a click on the plot places a
probe; its SPL against frequency, beside its space's volume mean, goes to the Results tab Probe (where the two part,
the space is not uniform). Its label then follows the mouse with a leader from the point, and the next click anywhere
in the view, off the model too, places it (B-377). The leader leaves the label's edge nearest the point. A placed
label keeps its offset from its point on screen when the view turns or zooms, inside the view; a click on it picks it
up again. A probe more than one cell off the moved plane is not drawn (the status says so; its curve
stays); right-click Probe removes one or all. Modes (in the row): the rigid-walled cavity modes of the components
(engine/tier2_modes.py, in a worker process: busy bar, Stop) with their energy per space and their coupling to each
terminal; a click on a row shows the mode's shape on the plot. A field replaced while the plot shows (or plays): the
plot is drawn again from the new one.

Judging an enclosure: click each impedance or SPL peak and dip in the FEM range and look at Deviation; a chamber
within +/-1 dB and not named "not one lumped volume" in the status bar up to the top of the band needs no Tier 2;
the first frequency where it fails is where the lumped model ends (the mode list names the mode). For lines, look
across the passage at the top of the band; for ports, the velocity at the tuning and at the lowest frequency.
"""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import QEvent, QObject, Qt, QTimer
from PySide6.QtWidgets import (QAbstractItemView, QDialog, QHeaderView, QLabel, QTableWidget, QTableWidgetItem,
                               QVBoxLayout)

from . import errors

QUANTITIES = (("spl", "SPL"), ("deviation", "Deviation"), ("phase", "Phase"), ("velocity", "Velocity"))
TIPS = {"spl": "Sound pressure level at the drive. Inside a box, 120-150 dB is normal",
        "deviation": "Level against the space's rms pressure. Within ±1 dB, the space acts as one volume",
        "phase": "Phase of the pressure against the drive voltage",
        "velocity": "Peak air velocity. Port noise starts at about 17 m/s, 5 % of c"}
TITLES = {"spl": "Pressure, peak [dB SPL]", "deviation": "Deviation from space rms [dB]", "phase": "Phase [°]",
          "velocity": "Velocity, peak [m/s]"}
INSTANT = {"spl": "Pressure, instant [Pa]", "velocity": "Velocity, instant [m/s]"}
NOTES = {"spl": "inside: 120-150 dB normal", "deviation": "±1 dB: one volume"}
NOT_LUMPED = "not one volume"                # the Deviation key's note when a shown space's complex
#                                                          spread is above tier2_slice.LUMPED_SPREAD (B-067)
CMAPS = {"spl": "turbo", "deviation": "RdBu_r", "phase": "twilight_shifted", "velocity": "turbo"}
DEV_STEPS = (1, 2, 3, 6, 10)
PROBE_COLOURS = ("#ffd400", "#00e5ff", "#ff6ad5", "#7cff6b", "#ff8c1a", "#b388ff")
NO_FEM = ("The section plot needs a Tier 2 result. Run Analysis > Run Tier 2, or right-click a space > Model > "
          "Tier 2 (FEM).")
CURVES_ONLY = "This analysis keeps curves only. Run it again for the section plot."   # B-157 (Keep curves only)
MISSING = {"terminals differ": "made for other openings"}   # tier2_field.states' reasons, as the status bar says them
PLANES = 3                                               # section planes whose point matrices are kept (the last ones)
GEO_BUDGET = 300e6                                       # B: ... and at most this much of them
MOTOR = (0.33, 0.35, 0.40)                               # a motor proxy's cut (solid), as the view draws the proxy


def motor_section(start, axis, radius, length, origin, normal, res: int = 48):
    """The cut of a motor proxy (a cylinder from `start` along unit `axis`, m) by a plane: the convex polygon (k, 3)
    m in order, or None when the plane misses it (a res-gon prism, as the view draws the proxy)."""
    a = np.asarray(axis, float)
    a = a / np.linalg.norm(a)
    e1 = np.cross(a, [1.0, 0, 0] if abs(a[0]) < 0.9 else [0, 1.0, 0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(a, e1)
    t = np.linspace(0, 2 * np.pi, res, endpoint=False)
    ring = np.asarray(start, float) + radius * (np.cos(t)[:, None] * e1 + np.sin(t)[:, None] * e2)
    top = ring + a * length
    edges = [(ring[i], ring[(i + 1) % res]) for i in range(res)] + \
        [(top[i], top[(i + 1) % res]) for i in range(res)] + [(ring[i], top[i]) for i in range(res)]
    n = np.asarray(normal, float)
    n = n / np.linalg.norm(n)
    o = np.asarray(origin, float)
    pts = []
    for p, q in edges:
        sp, sq = (p - o) @ n, (q - o) @ n
        if sp == sq or sp * sq > 0:
            continue
        pts.append(p + (sp / (sp - sq)) * (q - p))
    if len(pts) < 3:
        return None
    P = np.array(pts)
    c = P.mean(axis=0)
    u = np.cross(n, [1.0, 0, 0] if abs(n[0]) < 0.9 else [0, 1.0, 0])
    u /= np.linalg.norm(u)
    w = np.cross(n, u)
    P = P[np.argsort(np.arctan2((P - c) @ w, (P - c) @ u))]
    keep = np.r_[True, np.linalg.norm(np.diff(P, axis=0), axis=1) > 1e-9 * max(radius, length)]
    P = P[keep]
    return P if len(P) >= 3 and polygon_area(P) > 0 else None


LABEL_PAD = (6.0, 3.0)                                   # px around a probe label's text, x and y
LABEL_GAP = 8.0                                          # px between the mouse pointer and the label it carries
LABEL_DARK = (22, 24, 28)                                # the label's box and the leader's halo: legible on any view


def label_centre(P, anchor, size, gap: float = LABEL_GAP):
    """The centre (display px) of a probe label carried at `anchor` (the mouse pointer, or the click that placed it)
    for its point at P: beside the pointer, on the side away from the point, its edge that faces the point next to
    the pointer, so the leader runs from the point to the pointer (the user, 8.12). Of the four sides the one facing
    the point most whose edge is also where leader_start lets the leader leave. size: the label's (w, h) px."""
    P, a = np.asarray(P, float), np.asarray(anchor, float)
    d = P - a
    w, h = size
    sides = (("left", np.array([1.0, 0.0]), w), ("right", np.array([-1.0, 0.0]), w),
             ("bottom", np.array([0.0, 1.0]), h), ("top", np.array([0.0, -1.0]), h))
    best = None
    for edge, u, ext in sides:                           # u: from the pointer into the label
        c = a + u * (ext / 2 + gap)
        s = leader_start(P, c, size)
        if s is not None and s[0] == edge and (best is None or -(u @ d) > best[0]):
            best = (-(u @ d), c)
    if best is not None:
        return best[1]
    if abs(d[0]) >= abs(d[1]):                           # the point at the pointer: the label right of it
        return a + np.array([(-1.0 if d[0] > 0 else 1.0) * (w / 2 + gap), 0.0])
    return a + np.array([0.0, (-1.0 if d[1] > 0 else 1.0) * (h / 2 + gap)])


def leader_start(P, c, size):
    """(edge, point px) where a label's leader leaves its box (centre c, size (w, h) px, display y up) for its point P:
    the middle of the nearest edge that faces P ("left", "right", "top", "bottom"). The leader never crosses the box.
    None when P lies inside the box."""
    P, c = np.asarray(P, float), np.asarray(c, float)
    w, h = size
    out = []
    if P[0] <= c[0] - w / 2:
        out.append(("left", c + (-w / 2, 0.0)))
    if P[0] >= c[0] + w / 2:
        out.append(("right", c + (w / 2, 0.0)))
    if P[1] >= c[1] + h / 2:
        out.append(("top", c + (0.0, h / 2)))
    if P[1] <= c[1] - h / 2:
        out.append(("bottom", c + (0.0, -h / 2)))
    return min(out, key=lambda e: float(np.linalg.norm(P - e[1]))) if out else None


def _quad(a, b, half):
    """The four corners of a band of half-width `half` px along a -> b, a little past both ends."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    u = b - a
    L = float(np.linalg.norm(u))
    u = u / L if L > 1e-9 else np.array([1.0, 0.0])
    n = np.array([-u[1], u[0]]) * half
    a, b = a - u * half * 0.5, b + u * half * 0.5
    return [a + n, b + n, b - n, a - n]


def callout_polys(P, c, size, start, rgb):
    """The label's box, frame and leader as polygons in display px with RGBA cell colours, drawn in order: the
    leader's dark halo, the box, the leader in the probe's colour, the frame. (points, quads, colours)"""
    col = tuple(int(round(255 * v)) for v in rgb)
    c = np.asarray(c, float)
    w, h = size
    x0, x1, y0, y1 = c[0] - w / 2, c[0] + w / 2, c[1] - h / 2, c[1] + h / 2
    quads = []
    if start is not None:
        quads.append((_quad(P, start[1], 2.5), LABEL_DARK + (210,)))
    quads.append(([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], LABEL_DARK + (215,)))
    if start is not None:
        quads.append((_quad(P, start[1], 1.0), col + (255,)))
    for q in (((x0, y0), (x1, y0)), ((x1, y0), (x1, y1)), ((x1, y1), (x0, y1)), ((x0, y1), (x0, y0))):
        quads.append((_quad(q[0], q[1], 0.75), col + (255,)))
    pts = np.array([p for q, _c in quads for p in q], float)
    return pts, len(quads), [cc for _q, cc in quads]


def polygon_area(P) -> float:
    """Area of a planar polygon (k, 3), m^2."""
    P = np.asarray(P, float)
    return float(0.5 * np.linalg.norm(np.cross(P - P[0], np.roll(P, -1, axis=0) - P[0]).sum(axis=0)))


def _dev_range(vals) -> tuple[float, float]:
    """Deviation: symmetric round 0, the smallest of 1, 2, 3, 6, 10 dB that holds 95 % of the values (at least 1;
    the rest saturates: the last few per cent are a mouth or a pressure node, -inf dB there)."""
    v = np.abs(np.asarray(vals, float))
    v = v[np.isfinite(v)]
    m = float(np.percentile(v, 95)) if v.size else 0.0
    r = next((s for s in DEV_STEPS if s >= m - 1e-9), DEV_STEPS[-1])
    return -float(r), float(r)


class SliceView:
    """The section plot inside FieldView (its mode "section"): the frequency row, Play and the drive are FieldView's;
    the key is FieldView's key with this plot's quantity."""

    OFFSET = 4e-4                                        # of the model's size: the plot lies over the section cap

    def __init__(self, fv):
        self.fv, self.w = fv, fv.w
        self.what = "spl"
        self._geo = {}                                   # (field id, plane) -> tier2_slice.Slice
        self.actor = None
        self._arr = None                                 # the point scalars of the drawn plot (frames write them)
        self.parts = []                                  # [(Slice, FemAt)] drawn last
        self.f = None                                    # the FEM frequency drawn last
        self.probes = []                                 # [dict(X m, label, colour, off: its label's centre from
        #                                                  the point, display px)]
        self.pending = None                              # the probe whose label follows the mouse until a click
        self.moving = None                               # (its label's place before) when a placed label was picked up
        self.mouse = None                                # the mouse in the view, display px (probe mode)
        self.probe_actors = []
        self.labels = []                                 # [dict(p, text, pd, X mm, size, g)] of the drawn labels
        self._follow = None                              # the view's mouse moves while a label follows (probe mode)
        self._label_obs = None                           # the render window's observer that places the labels
        self._move_timer = QTimer(self.w)                # one render per burst of mouse moves
        self._move_timer.setSingleShot(True)
        self._move_timer.setInterval(10)
        self._move_timer.timeout.connect(lambda: self.pending is not None and self.w.view.render())
        self.shape = None                                # (mode dict, field) shown instead of the field, or None
        self.modes_dialog = None
        self._modes = {}                                 # field id -> tier2_modes.cavity_modes result
        self.vmax = {}                                   # space -> region_velocity's dict at the frequency drawn
        self._timer = QTimer(self.w)                     # a dragged plane: one redraw per pause
        self._timer.setSingleShot(True)
        self._timer.setInterval(60)
        self._timer.timeout.connect(lambda: self.fv.mode == "section" and self.fv.draw())
        self.back = None                                 # the air of the cut in grey (no FEM field there)
        self._back_key = None
        self.back_area = 0.0                             # m^2 of that air
        self.motor = None                                # the motor proxies' cuts (solid) over the grey
        self.motor_area = 0.0                            # m^2 of those cuts
        self._back_timer = QTimer(self.w)                # its pieces (a CAD cut) once the plane rests
        self._back_timer.setSingleShot(True)
        self._back_timer.setInterval(400)
        self._back_timer.timeout.connect(lambda: self._backdrop(True))

    # ---- state ------------------------------------------------------------------------------------
    def available(self) -> str:
        w = self.w
        info = (getattr(getattr(w, "results", None), "meta", None) or {}).get("analysis")
        if isinstance(info, dict) and "fields" in info and not info["fields"] and info.get("kind", "tier1") != "tier1":
            return CURVES_ONLY                           # B-157: its field left with Keep curves only (opened with
        m, r = getattr(w, "tier1_model", None), getattr(w, "tier1_result", None)   # a project: no model made either)
        if m is None or r is None:
            return NO_FEM
        st = getattr(m, "tier2", None)
        if st is None or not any(rec is not None and len(rec["f"]) for rec in st.records.values()):
            return NO_FEM
        return ""

    def fem_indices(self) -> np.ndarray:
        """The result's frequency indices where a Tier 2 record has an FEM solution."""
        m, r = self.w.tier1_model, self.w.tier1_result
        fs = np.concatenate([np.asarray(rec["f"], float) for rec in m.tier2.records.values()
                             if rec is not None and len(rec["f"])] or [np.zeros(0)])
        f = np.asarray(r.f, float)
        if not fs.size:
            return np.zeros(0, int)
        d = np.min(np.abs(f[:, None] - fs[None, :]), axis=1)
        return np.nonzero(d <= 1e-6 * np.maximum(f, 1.0))[0]

    def index(self) -> int | None:
        idx = self.fem_indices()
        if not idx.size:
            return None
        f = np.asarray(self.w.tier1_result.f, float)
        f0 = self.fv.f if self.fv.f is not None else float(f[idx[0]])
        return int(idx[np.argmin(np.abs(np.log(f[idx]) - np.log(max(f0, 1e-3))))])

    def states(self, i):
        from ..engine.tier2_field import states
        from .analysis_tab import shown_fields           # (the shown analysis's own fields, B-157)
        return states(self.w.tier1_model, self.w.tier1_result, i, shown_fields(self.w))

    def groups(self, i):
        """[FemAt] of the groups with a kept field at result index i (one per field), {group: why not}."""
        fem, missing = self.states(i)
        out, seen = [], set()
        for g, fa in fem.items():
            if fa.field.U is None:                       # (closed: dropped while the window held it)
                missing[fa.spaces] = "cleared"
                continue
            if id(fa.field) not in seen:
                seen.add(id(fa.field))
                out.append(fa)
        return out, missing

    def plane(self):
        """(origin m, unit normal) of the section plane (the normal towards the viewer)."""
        o, n = self.w.view.section_plane()
        return np.asarray(o, float) * 1e-3, np.asarray(n, float)

    def geometry(self, field):
        """The plane's cut of a kept field (tier2_slice.Slice), cached for the last PLANES planes within GEO_BUDGET
        (a cut of a large mesh holds tens of MB of point matrices)."""
        from ..engine.tier2_slice import Slice
        o, n = self.plane()
        key = (id(field), tuple(np.round(o, 7)), tuple(np.round(n, 9)))
        sl = self._geo.pop(key, None)
        if sl is None:
            sl = Slice(field, o, n)
        self._geo[key] = sl                              # (the newest last)
        while len(self._geo) > 1:
            planes = list(dict.fromkeys(k[1:] for k in self._geo))
            size = sum(x.nbytes for x in self._geo.values())
            if len(planes) <= PLANES and size <= GEO_BUDGET:
                break
            old = planes[0]
            if old == key[1:]:
                break
            for k in [k for k in self._geo if k[1:] == old]:
                del self._geo[k]
        return sl

    def geo_bytes(self) -> int:
        return int(sum(x.nbytes for x in self._geo.values()))

    def fields_dropped(self, fields):
        """Kept fields closed (a field replaced by a new run, a new project): their cuts, modes and the drawn
        plot go; the plot is drawn again (it then says the field is not there)."""
        ids = {id(f) for f in fields}
        self._geo = {k: v for k, v in self._geo.items() if k[0] not in ids}
        self._modes = {k: v for k, v in self._modes.items() if k not in ids}
        if self.shape is not None and id(self.shape[1]) in ids:
            self.shape = None
        if any(id(fa.field) in ids for _, fa in self.parts):
            self.clear()
            if self.fv.mode == "section":
                QTimer.singleShot(0, self.fv.draw)

    def release(self):
        """The plot closed: the cached cuts (point matrices) freed."""
        self._geo = {}

    def reset(self):
        """A new model, project or geometry: the plot and the probes go."""
        self.clear()
        self.probes, self.pending, self.moving = [], None, None
        self._clear_probe_actors()
        self._geo, self._modes, self.shape = {}, {}, None
        if self.modes_dialog is not None:
            self.modes_dialog.close()
            self.modes_dialog = None
        self._cancel_modes()
        self.draw_probe_tab()

    def clear(self):
        """The plot's actor removed (the probes' marks too); the view not rendered here."""
        v = self.w.view
        if self.actor is not None:
            v.ren.RemoveActor(self.actor)
        self.actor, self._arr, self.parts = None, None, []
        self._clear_probe_actors()
        self._clear_back()

    def _clear_back(self):
        for a in (self.back, getattr(self, "motor", None)):
            if a is not None:
                self.w.view.ren.RemoveActor(a)
        self.back = self.motor = None

    def motor_cuts(self, o, n) -> list:
        """The motor proxies' cuts on the plane: [(driver, polygon (k, 3) m, area m^2)] (solid, no air)."""
        b = getattr(self.w, "build", None)
        out = []
        for name, d in (getattr(b, "drivers", None) or {}).items():
            mo = d.get("motor") if isinstance(d, dict) else None
            if not mo:
                continue
            poly = motor_section(mo["start"], mo["axis"], mo["radius"], mo["length"], o, n)
            if poly is not None:
                out.append((name, poly, polygon_area(poly)))
        return out

    def _backdrop(self, compute: bool):
        """The inside air of the cut in grey under the plot (the section's air pieces, a CAD cut cached per plane):
        where it shows, the plane has no FEM field (a Tier 1 space, a sliver left out). Computed once the plane rests
        (compute False: drawn from the cache, else the computation started)."""
        w = self.w
        if self.fv.mode != "section" or w.doc is None:
            return
        o, n = self.plane()
        key = (str(w.doc.path), tuple(np.round(o, 6)), tuple(np.round(n, 6)))
        cache = getattr(w, "_section_cache", {})
        if key not in cache and not compute:
            self._back_timer.start()
            return
        try:
            pieces = w.section_pieces(o, n)
        except Exception:                                # noqa: BLE001 - the plot stands without it
            return
        from .viewer import _polydata
        P, T, k0, area = [], [], 0, 0.0
        for pc in pieces:
            msh = pc.get("mesh") or {}
            X = np.asarray(msh.get("points", ()), float).reshape(-1, 3)
            tr = np.asarray(msh.get("triangles", ()), np.int64).reshape(-1, 3)
            if not len(tr):
                continue
            if np.abs(X).max() > 20:                     # (mm)
                X = X * 1e-3
            P.append(X)
            T.append(tr + k0)
            k0 += len(X)
            area += float(pc.get("area", 0.0))
        self._clear_back()
        self.back_area = area
        if not P:
            return
        v = w.view
        size = float(np.linalg.norm(v.doc.bbox[3:] - v.doc.bbox[:3]))
        X = (np.concatenate(P) + n * self.OFFSET * 0.5 * size) * 1e3
        a = v._actor(_polydata(X, np.concatenate(T)), (0.58, 0.60, 0.64))
        a.SetPickable(False)
        a.GetMapper().SetResolveCoincidentTopologyToPolygonOffset()
        a.GetMapper().SetRelativeCoincidentTopologyPolygonOffsetParameters(-1, -1)
        v.ren.AddActor(a)
        self.back, self._back_key = a, key
        cuts = self.motor_cuts(o, n)                     # the motor proxies: solid, not air without a field
        self.motor_area = float(sum(c[2] for c in cuts))
        if cuts:
            Pm, Tm, k0 = [], [], 0
            for _name, poly, _a in cuts:
                Pm.append(poly)
                Tm.append(np.array([[0, j, j + 1] for j in range(1, len(poly) - 1)], np.int64) + k0)
                k0 += len(poly)
            Xm = (np.concatenate(Pm) + n * self.OFFSET * 0.75 * size) * 1e3
            am = v._actor(_polydata(Xm, np.concatenate(Tm)), MOTOR)
            am.SetPickable(False)
            am.GetMapper().SetResolveCoincidentTopologyToPolygonOffset()
            am.GetMapper().SetRelativeCoincidentTopologyPolygonOffsetParameters(-2, -2)
            v.ren.AddActor(am)
            self.motor = am
        if compute:
            v.render()

    def _clear_probe_actors(self):
        v = self.w.view
        for a in self.probe_actors:
            v.ren.RemoveActor(a)
            v.ren_top.RemoveActor(a)
        self.probe_actors, self.labels = [], []

    def edit_plane(self):
        """Plane in the row: the section tool on the current plane (Cancel returns to it), so the plot can be moved
        without turning the section off (which closes the plot)."""
        v = self.w.view
        if v.doc is None:
            return
        if not v.section["enabled"]:
            v.open_section_tool()
            return
        v._sec_before = {k: (list(x) if isinstance(x, list) else x) for k, x in v.section.items()}
        v.secbar.setVisible(True)
        v._sync_section_controls()
        v._show_arrow()

    def plane_moved(self):
        if self.fv.mode == "section":
            self._timer.start()

    # ---- values -----------------------------------------------------------------------------------
    def values(self, sl, fa, phase=None, gain=1.0):
        from ..engine.tier2_slice import quantity
        if self.shape is not None:
            mode, fld = self.shape
            return sl.shape(mode["psi"]) if fld is sl.field else np.full(len(sl), np.nan)
        return quantity(sl, fa.k, fa.U, fa.omega, fa.rho, self.what, gain, phase)

    def why_none(self, f, missing, what="Section plot") -> str:
        """The status when no kept field shows at f: no FEM result stored (a Run solves and keeps the field) or a
        result from the project file (its field is not saved: field_view.FIELD_KEPT; B-116, no Re-run)."""
        if not getattr(self.w, "tier2_cache", None) or set(missing.values()) == {"cleared"}:
            return f"{what} {f:.1f} Hz: no FEM result stored. Run (F5) solves the FEM."
        why = "".join(f" {', '.join(g)}: {MISSING.get(m, m)}." for g, m in missing.items())
        from .field_view import FIELD_KEPT
        return f"{what} {f:.1f} Hz: no FEM field.{why} {FIELD_KEPT}"

    def _ranges(self, vals, phase, gain):
        """(lo, hi) of the key: Auto per quantity; Fixed kept per quantity and Peak / Instant."""
        from .field_view import _nice, _vel_top
        v = np.concatenate([x[np.isfinite(x)] for x in vals]) if vals else np.zeros(1)
        if not v.size:
            v = np.zeros(1)
        if self.shape is not None:
            m = _nice(float(np.abs(v).max()))
            return -m, m
        w = self.what
        if w == "phase":
            auto = (-180.0, 180.0)
        elif w == "deviation":
            auto = _dev_range(v)
        elif phase is not None:                          # instant: the cycle's peak (the same for every frame)
            pk = self._cycle_peak(gain)
            m = _vel_top(pk) if w == "velocity" else _nice(pk)
            auto = (0.0, m) if w == "velocity" else (-m, m)
        elif w == "spl":
            lo, hi = float(v.min()), float(v.max())
            b = float(np.floor(lo / 5) * 5)
            auto = (b, float(np.ceil(hi / 5) * 5) if hi > lo else b + 5)
        else:
            auto = (0.0, _vel_top(float(np.percentile(v, 99))))   # (a sharp edge's peak saturates)
        fv = self.fv
        if not fv.fixed_on:
            return auto
        k = (f"section:{w}", fv._kind())
        if k not in fv.fixed:
            fv.fixed[k] = auto
        return fv.fixed[k]

    def _cycle_peak(self, gain):
        pk = 0.0
        for sl, fa in self.parts:
            p, g = sl.pressure(fa.k, fa.U)
            if self.what == "velocity":
                v = np.sqrt((np.abs(g) ** 2).sum(axis=1)) / (fa.omega * fa.rho)
            else:
                v = np.abs(p)
            if v.size:
                pk = max(pk, float(np.sqrt(2) * gain * np.nanmax(v)))
        return pk

    # ---- drawing ------------------------------------------------------------------------------------
    def draw(self) -> dict | None:
        """The plot at FieldView's frequency, drive and phase: dict(lo, hi, title, cmap, note, f, source, text) for
        the key and the status bar, or dict(why=...) when there is nothing to colour (the row stays: the plane can be
        moved)."""
        from .field_view import _cm
        w, fv = self.w, self.fv
        self.clear()
        i = self.index()
        if i is None:
            return dict(why="Section plot: no FEM frequency in this result")
        f = float(w.tier1_result.f[i])
        self.f = f
        live = {id(x) for x in (getattr(w, "tier2_fields", None) or {}).values() if x.U is not None}
        self._geo = {k: v for k, v in self._geo.items() if k[0] in live}   # (fields dropped: their cuts go too)
        self._modes = {k: v for k, v in self._modes.items() if k in live}
        ats, missing = self.groups(i)
        if not ats:
            return dict(why=self.why_none(f, missing), f=f)
        gain = float(getattr(w.results, "gain", 1.0) or 1.0)
        phase = fv.phase if self.what in INSTANT and self.shape is None else None
        parts, vals, skipped = [], [], []
        for fa in ats:
            try:
                sl = self.geometry(fa.field)
            except ValueError as ex:                     # a field kept at path points only
                skipped.append(f"{', '.join(fa.spaces)}: {ex}")
                continue
            if not len(sl) or (self.shape is not None and fa.field is not self.shape[1]):
                continue                                 # (a mode's shape: its own component only, the rest grey)
            if not any(sl.space) and len(fa.spaces) == 1:
                sl.space = np.full(len(sl), fa.spaces[0], dtype=object)
            parts.append((sl, fa))
            vals.append(np.asarray(self.values(sl, fa, phase, gain), float))
        self.parts = parts
        if not parts:
            names = ", ".join(n for fa in ats for n in fa.spaces)
            return dict(why=f"Section plot {f:.1f} Hz: the plane does not cut {names}. Move the section."
                        + "".join(f" {s}." for s in skipped), f=f)
        lo, hi = self._ranges(vals, phase, gain)
        cm = _cm("RdBu_r" if self.shape is not None or (phase is not None and self.what == "spl") else CMAPS[self.what])
        self._actor(parts, vals, lo, hi, cm)
        self._backdrop(False)
        self.vmax = {}
        if self.what == "velocity" and self.shape is None:
            from ..engine.tier2_slice import region_velocity
            for fa in ats:
                try:
                    self.vmax.update(region_velocity(fa.field, fa.k, fa.U, fa.omega, fa.rho))
                except Exception:                        # noqa: BLE001 - the plot stands without the readout
                    pass
            self.vmax = {s: dict(e, v99=e["v99"] * gain, vmax=e["vmax"] * gain) for s, e in self.vmax.items()}
        self._draw_probes()
        spaces = sorted({n for _, fa in parts for n in fa.spaces})
        not_lumped = []                                  # [(space, complex spread)] above LUMPED_SPREAD (B-067)
        text = f"Section plot {f:.1f} Hz: {', '.join(spaces)} from the Tier 2 FEM. Grey: no FEM field." \
            + (" Dark: the driver's motor." if self.motor_cuts(*self.plane()) else "")
        if self.shape is not None:
            md = self.shape[0]
            text = (f"Section plot: shape of the cavity mode at {md['f']:.1f} Hz. A frequency change shows the field "
                    "again.")
        elif self.vmax:
            top = max(self.vmax.items(), key=lambda t: t[1]["vmax"])
            at = top[1]["at"] * 1e3
            text += (" Velocity exceeded in 1 % of the volume: " + ", ".join(
                f"{s} {e['v99']:.2f} m/s" for s, e in sorted(self.vmax.items()))
                + f". Highest {top[1]['vmax']:.1f} m/s in {top[0]} at ({at[0]:.0f}, {at[1]:.0f}, {at[2]:.0f}) mm. "
                "A peak at a sharp edge grows with a finer mesh.")
        elif self.what == "deviation":
            from ..engine.tier2_slice import LUMPED_SPREAD, lumped_spread
            for _sl, fa in parts:
                try:
                    not_lumped += [(s, e) for s, e in lumped_spread(fa.field, fa.k, fa.U).items()
                                   if s in spaces and e > LUMPED_SPREAD]
                except Exception:                        # noqa: BLE001 - the plot stands without the readout
                    pass
            if not_lumped:
                text += (" Standing or travelling wave, not one lumped volume: "
                         + ", ".join(f"{s} {e * 100:.0f} %" for s, e in sorted(set(not_lumped)))
                         + f". This spread against the rms pressure is above {LUMPED_SPREAD * 100:.0f} %.")
        text += "".join(f" {s}." for s in skipped)
        away = self.off_plane()
        if away:
            text += " " + ", ".join(f"{p['label']} {d * 1e3:.0f} mm" for p, d in away) + \
                " off the plane, not drawn. Results > Probe keeps the curve."
        title = (f"Mode {self.shape[0]['f']:.1f} Hz, shape" if self.shape is not None else
                 INSTANT[self.what] if phase is not None else TITLES[self.what])
        note = "" if self.shape is not None or phase is not None else \
            NOT_LUMPED if not_lumped else NOTES.get(self.what, "")
        return dict(lo=lo, hi=hi, title=title, cmap=cm.name, note=note, f=f, text=text,
                    source=f"{', '.join(spaces)}: Tier 2 FEM field")

    def _actor(self, parts, vals, lo, hi, cmap):
        from vtkmodules.util.numpy_support import numpy_to_vtk
        from vtkmodules.vtkCommonCore import vtkLookupTable
        from vtkmodules.vtkRenderingCore import vtkActor, vtkPolyDataMapper
        from .viewer import _polydata
        v = self.w.view
        o, n = self.plane()
        size = float(np.linalg.norm(v.doc.bbox[3:] - v.doc.bbox[:3])) if v.doc is not None else 1.0
        X, T, S, k0 = [], [], [], 0
        for (sl, _fa), val in zip(parts, vals):
            X.append(sl.X)
            T.append(sl.tris + k0)
            S.append(val)
            k0 += len(sl)
        X = (np.concatenate(X) + n * self.OFFSET * size) * 1e3
        pd = _polydata(X, np.concatenate(T))
        s = np.concatenate(S).astype(np.float32)
        nan = ~np.isfinite(s)
        arr = numpy_to_vtk(np.where(nan, lo, s), deep=True)
        arr.SetName("value")
        pd.GetPointData().SetScalars(arr)
        lut = vtkLookupTable()
        lut.SetNumberOfTableValues(256)
        lut.SetRange(lo, hi)
        for k in range(256):
            lut.SetTableValue(k, *cmap(k / 255))
        lut.Build()
        mp = vtkPolyDataMapper()
        mp.SetInputData(pd)
        mp.SetLookupTable(lut)
        mp.SetScalarRange(lo, hi)
        mp.ScalarVisibilityOn()
        mp.SetResolveCoincidentTopologyToPolygonOffset()
        mp.SetRelativeCoincidentTopologyPolygonOffsetParameters(-3, -3)
        a = vtkActor()
        a.SetMapper(mp)
        a.SetPickable(False)
        a.GetProperty().SetAmbient(0.35)
        a.GetProperty().SetDiffuse(0.7)
        v.ren.AddActor(a)
        self.actor, self._arr, self._pd = a, arr, pd

    def frame(self) -> bool:
        """One animation frame: the instant values written into the drawn plot (the key stays)."""
        fv = self.fv
        if self.actor is None or self._arr is None or not self.parts or self.what not in INSTANT or self.shape:
            return False
        if any(fa.field.U is None for _, fa in self.parts):
            return False                                 # (a field cleared under the animation: drawn anew)
        from vtkmodules.util.numpy_support import vtk_to_numpy
        gain = float(getattr(self.w.results, "gain", 1.0) or 1.0)
        vals = np.concatenate([np.asarray(self.values(sl, fa, fv.phase, gain), float) for sl, fa in self.parts])
        a = vtk_to_numpy(self._arr)
        if len(a) != len(vals):
            return False
        a[:] = np.where(np.isfinite(vals), vals, 0.0)
        self._arr.Modified()
        self._pd.Modified()
        self.w.view.render()
        return True

    # ---- probes ----------------------------------------------------------------------------------------
    def set_probe_mode(self, on: bool):
        """Probe in the row: a click in the view places a probe or its label (the view's pick mode "section"); off:
        picking as before."""
        v = self.w.view
        if on:
            self._pick_before = (v.pick_mode, v.pick_callback)
            v.set_pick_mode("section", self.probe_click)
            if self._follow is None:
                self._follow = _MouseFollow(self)
                v.vtk.installEventFilter(self._follow)
            self.w.st_main.setText("Probe: click the point on the section plot, then where its label goes. "
                                   "Results > Probe shows its curve.")
        else:
            self.cancel_pending(quiet=True)
            if self._follow is not None:
                v.vtk.removeEventFilter(self._follow)
                self._follow = None
            prev = getattr(self, "_pick_before", None)
            if prev is not None and v.pick_mode == "section":
                v.set_pick_mode(*prev)
            self._pick_before = None

    def field_at(self, X):
        """(FemAt, field) of the kept field whose mesh holds point X (m) at the drawn frequency, or (None, None)."""
        for sl, fa in self.parts:
            fld = fa.field
            if fld.probe is None:
                continue
            _c, _r, ok = fld.probe.locate(np.asarray(X, float).reshape(1, 3))
            if bool(ok[0]):
                return fa, fld
        return None, None

    def probe_click(self, X, xy=None):
        """Probe mode, a click in the view: X where it meets the section plane (m, None when it does not), xy the
        click in display px. The first click places a probe on the plot. Its label then follows the mouse with a
        leader from the point, and the second click, on or off the model, puts the label there (the user, 8.12). A
        click on a placed label picks it up again. A drag between clicks turns the view."""
        if xy is not None:
            self.mouse = np.asarray(xy, float)
        if self.pending is not None:
            return self.place_label(xy)
        hit = self.label_at(xy) if xy is not None else None
        if hit is not None:
            self.pending, self.moving = hit, (hit.get("off"),)
            self.w.view.render()
            self.w.st_main.setText(f"Label {hit['label']} follows the mouse. Click where it goes. Esc leaves it where it "
                                   "was. Delete deletes the probe.")
            return True
        if X is None or not self.add_probe(X, log=False):
            if X is None:
                self.w.st_main.setText("Probe: outside the FEM mesh. Click on the coloured plot.")
            return False
        self.pending = self.probes[-1]
        self.w.st_main.setText(f"Probe {self.pending['label']} placed. Click where its label goes. Esc: no probe.")
        return True

    def follow(self, xy):
        """A mouse move in the view (display px): the label waiting for its click follows it."""
        self.mouse = np.asarray(xy, float)
        if self.pending is not None and not self._move_timer.isActive():
            self._move_timer.start()

    def place_label(self, xy=None):
        """The second click (display px): the pending probe's label beside it, joined to its point by a leader. The
        label keeps that offset from its point on screen when the view turns or zooms."""
        p, moved = self.pending, self.moving
        if xy is not None:
            self.mouse = np.asarray(xy, float)
        rec = next((r for r in self.labels if r["p"] is p), None)
        self.pending, self.moving = None, None
        if p is None or not any(q is p for q in self.probes):
            return False
        if rec is not None:
            g = self._label_geometry(rec, anchor=self.mouse, carried=True)
            p["off"] = tuple(float(v) for v in g["c"] - g["P"])
        self.w.view.render()
        if moved is not None:
            self.w.st_main.setText(f"Label {p['label']} moved")
            return True
        X = p["X"]
        self.w.st_main.setText(f"Probe {p['label']} in {p['space']} at ({X[0] * 1e3:.0f}, {X[1] * 1e3:.0f}, "
                               f"{X[2] * 1e3:.0f}) mm. Its curve is in Results > Probe.")
        self._log_probe(p)
        return True

    def cancel_pending(self, quiet=False) -> bool:
        """Esc while a label follows the mouse: a new probe is not kept, a picked-up label goes back. False when no
        label follows."""
        p, moved = self.pending, self.moving
        self.pending, self.moving = None, None
        if p is None:
            return False
        if moved is not None:
            p["off"] = moved[0]
            self.w.view.render()
            if not quiet:
                self.w.st_main.setText(f"Label {p['label']} not moved")
            return True
        self.probes = [q for q in self.probes if q is not p]
        self._draw_probes()
        self.w.view.render()
        self.draw_probe_tab()
        if not quiet:
            self.w.st_main.setText(f"Probe {p['label']} cancelled")
        return True

    def delete_pending(self) -> bool:
        """Delete while a label follows the mouse: that probe, its label and its curve in Results > Probe go. False
        when no label follows."""
        p = self.pending
        if p is None:
            return False
        self.remove_probe(p["label"])
        return True

    def add_probe(self, X, log=True):
        """A click on the plot (m): a probe there when a kept mesh holds it; the Probe tab shows it."""
        X = np.asarray(X, float)
        fa, _fld = self.field_at(X)
        if fa is None:
            self.w.st_main.setText("Probe: outside the FEM mesh. Click on the coloured plot.")
            return False
        k = max((int(p["label"][1:]) for p in self.probes), default=0)
        c, _r, _ok = fa.field.probe.locate(X.reshape(1, 3))
        h = float(np.cbrt(1.0 / abs(np.linalg.det(fa.field.probe.invJ[int(c[0])]))))   # cell size: det J = h^3
        self.probes.append(dict(X=X, label=f"P{k + 1}", colour=PROBE_COLOURS[k % len(PROBE_COLOURS)],
                                space=self._space_at(fa, X), h=h))
        self._draw_probes()
        self.w.view.render()
        self.draw_probe_tab()
        self.w.results.show_tab("Probe")
        p = self.probes[-1]
        self.w.st_main.setText(f"Probe {p['label']} in {p['space']} at ({X[0] * 1e3:.0f}, {X[1] * 1e3:.0f}, "
                               f"{X[2] * 1e3:.0f}) mm. Its curve is in Results > Probe.")
        if log:
            self._log_probe(p)
        return True

    def _log_probe(self, p):
        X = p["X"]
        self.w.work.message(f"Section plot: probe {p['label']} in {p['space']} at ({X[0] * 1e3:.1f}, "
                            f"{X[1] * 1e3:.1f}, {X[2] * 1e3:.1f}) mm")

    def clear_probes(self):
        self.probes, self.pending, self.moving = [], None, None
        self._clear_probe_actors()
        self.w.view.render()
        self.draw_probe_tab()

    def remove_probe(self, label: str):
        """One probe removed (the Probe button's right-click menu); the others keep their names."""
        self.probes = [p for p in self.probes if p["label"] != label]
        if self.pending is not None and self.pending["label"] == label:
            self.pending, self.moving = None, None
        self._draw_probes()
        self.w.view.render()
        self.draw_probe_tab()
        self.w.st_main.setText(f"Probe {label} removed")

    def off_plane(self) -> list:
        """[(probe, distance m)] of the probes more than one cell (their own) from the plane: not drawn."""
        o, n = self.plane()
        out = []
        for p in self.probes:
            d = abs(float((p["X"] - o) @ n))
            if d > p.get("h", 0.0) + 1e-6:
                out.append((p, d))
        return out

    @staticmethod
    def _space_at(fa, X):
        d = fa.field.data
        c, _r, _ok = fa.field.probe.locate(np.asarray(X, float).reshape(1, 3))
        for r, tets in (d.get("elements") or {}).items():
            if int(c[0]) in set(np.asarray(tets).tolist()):
                return r
        return fa.spaces[0] if fa.spaces else ""

    def probe_value(self, p):
        """(SPL dB, |v| m/s) at a probe at the drawn frequency and drive, or None outside the meshes."""
        fa, fld = self.field_at(p["X"])
        if fa is None:
            return None
        pr, g, _ok = fld.at(fa.k, fa.U, p["X"].reshape(1, 3))
        gain = float(getattr(self.w.results, "gain", 1.0) or 1.0)
        from ..engine.medium import spl
        return float(spl(pr[0] * gain)), float(np.sqrt(2) * gain * np.linalg.norm(np.abs(g[0])) / (fa.omega * fa.rho))

    def _draw_probes(self):
        """Each probe on the plane: its mark on the plot (3D) and its label with the leader, drawn over the view in
        display px. _place_labels puts them at every render."""
        from vtkmodules.vtkCommonDataModel import vtkPolyData
        from vtkmodules.vtkFiltersSources import vtkSphereSource
        from vtkmodules.vtkRenderingCore import vtkActor2D, vtkPolyDataMapper2D, vtkTextActor
        from PySide6.QtGui import QColor
        self._clear_probe_actors()
        v = self.w.view
        if v.doc is None or self.fv.mode != "section":
            return
        if self._label_obs is None:
            self._label_obs = v.vtk.GetRenderWindow().AddObserver("StartEvent", lambda *_a: self._place_labels())
        size = float(np.linalg.norm(v.doc.bbox[3:] - v.doc.bbox[:3])) * 1e3
        _o, n = self.plane()
        away = {id(p) for p, _d in self.off_plane()}
        for p in self.probes:
            if id(p) in away:                            # (off the plane: the Probe tab keeps its curve)
                continue
            c = QColor(p["colour"])
            rgb = (c.redF(), c.greenF(), c.blueF())
            pos = (p["X"] + n * self.OFFSET * 2 * size * 1e-3) * 1e3
            sp = vtkSphereSource()
            sp.SetCenter(*pos)
            sp.SetRadius(size * 0.006)
            sp.SetThetaResolution(16)
            sp.SetPhiResolution(12)
            sp.Update()
            a = v._actor(sp.GetOutput(), rgb)
            a.SetPickable(False)
            v.ren.AddActor(a)
            self.probe_actors.append(a)
            val = self.probe_value(p) if self.shape is None else None
            pd = vtkPolyData()
            m = vtkPolyDataMapper2D()
            m.SetInputData(pd)
            m.SetScalarModeToUseCellData()
            m.SetColorModeToDirectScalars()
            la = vtkActor2D()
            la.SetMapper(m)
            la.SetPickable(False)
            la._swv_leader = p["label"]                   # the label's box, frame and leader
            v.ren_top.AddActor(la)
            self.probe_actors.append(la)
            t = vtkTextActor()
            t.SetInput(p["label"] + (f"  {val[0]:.1f} dB" if val is not None and self.what != "velocity" else
                                     f"  {val[1]:.2f} m/s" if val is not None else ""))
            tp = t.GetTextProperty()
            tp.SetFontSize(15)
            tp.SetBold(True)
            tp.SetColor(*rgb)
            tp.SetJustificationToCentered()
            tp.SetVerticalJustificationToCentered()
            t.GetPositionCoordinate().SetCoordinateSystemToDisplay()
            t.SetPickable(False)
            v.ren_top.AddActor(t)
            self.probe_actors.append(t)
            bb = [0.0] * 4
            t.GetBoundingBox(v.ren_top, bb)
            box = (bb[1] - bb[0] + 1 + 2 * LABEL_PAD[0], bb[3] - bb[2] + 1 + 2 * LABEL_PAD[1])
            self.labels.append(dict(p=p, text=t, pd=pd, X=pos, size=box, rgb=rgb, g=None))
        self._place_labels()

    def _label_geometry(self, rec, anchor=None, carried=None):
        """Where a label goes now, in display px: dict(P its point, c the label's centre, size, start (edge, point)
        where the leader leaves the label, or None). A label that follows the mouse sits beside the pointer, a placed
        one keeps its offset from its point, a new one with no mouse yet sits right of the point. Kept inside the
        view."""
        v = self.w.view
        v.ren.SetWorldPoint(*rec["X"], 1.0)
        v.ren.WorldToDisplay()
        P = np.array(v.ren.GetDisplayPoint()[:2], float)
        p, size = rec["p"], rec["size"]
        carried = (p is self.pending) if carried is None else carried
        if carried:
            a = anchor if anchor is not None else self.mouse
            c = label_centre(P, P if a is None else a, size)
        elif p.get("off") is not None:
            c = P + np.asarray(p["off"], float)
        else:
            c = label_centre(P, P, size)
        W, H = v.ren_top.GetSize()
        w, h = size
        if W > w + 4 and H > h + 4:
            c = np.array([min(max(c[0], w / 2 + 2), W - w / 2 - 2), min(max(c[1], h / 2 + 2), H - h / 2 - 2)])
        return dict(P=P, c=c, size=size, start=leader_start(P, c, size))

    def _place_labels(self):
        """At every render (the render window's start): each label and its leader where _label_geometry puts them."""
        if not self.labels:
            return
        from vtkmodules.vtkCommonCore import vtkPoints, vtkUnsignedCharArray
        from vtkmodules.vtkCommonDataModel import vtkCellArray
        from vtkmodules.util.numpy_support import numpy_to_vtk
        for rec in self.labels:
            g = rec["g"] = self._label_geometry(rec)
            rec["text"].GetPositionCoordinate().SetValue(float(g["c"][0]), float(g["c"][1]))
            P, nq, cols = callout_polys(g["P"], g["c"], g["size"], g["start"], rec["rgb"])
            pts = vtkPoints()
            pts.SetData(numpy_to_vtk(np.c_[P, np.zeros(len(P))], deep=True))
            cells = vtkCellArray()
            for k in range(nq):
                cells.InsertNextCell(4, [4 * k, 4 * k + 1, 4 * k + 2, 4 * k + 3])
            arr = vtkUnsignedCharArray()
            arr.SetNumberOfComponents(4)
            for col in cols:
                arr.InsertNextTuple4(*col)
            pd = rec["pd"]
            pd.SetPoints(pts)
            pd.SetPolys(cells)
            pd.GetCellData().SetScalars(arr)
            pd.Modified()

    def label_at(self, xy):
        """The probe whose drawn label holds display point xy (px), or None."""
        q = np.asarray(xy, float)
        for rec in self.labels:
            g = rec["g"]
            if g is not None and abs(q[0] - g["c"][0]) <= g["size"][0] / 2 and abs(q[1] - g["c"][1]) <= g["size"][1] / 2:
                return rec["p"]
        return None

    def label_geometry(self, label):
        """The drawn label of probe `label` as last placed: dict(P, c, size, start) in display px, or None."""
        rec = next((r for r in self.labels if r["p"]["label"] == label), None)
        return None if rec is None or rec["g"] is None else rec["g"]

    def probe_curves(self) -> list[dict]:
        """Per probe: dict(label, colour, space, f, spl (dB at the drive), mean (the space's volume mean, dB), vel (the
        peak particle velocity, m/s, B-362)) over the run's FEM frequencies; one read of the kept fields per probe
        set."""
        from ..engine.medium import spl
        from ..engine.tier2_field import ON_MESH
        from ..engine.tier2_slice import probe_series
        w = self.w
        if not self.probes or self.available():
            return []
        idx = self.fem_indices()
        gain = float(getattr(w.results, "gain", 1.0) or 1.0)
        per_field = {}                                   # field id -> (field, {k: U}, {k: f}, groups' spaces, rho)
        for i in idx:
            ats, _ = self.groups(int(i))
            for fa in ats:
                e = per_field.setdefault(id(fa.field), (fa.field, {}, {}, fa.spaces, fa.rho))
                e[1][fa.k] = fa.U
                e[2][fa.k] = float(w.tier1_result.f[i])
        try:                                             # (the FEM record with losses: the tab's note)
            lossy = {n: v[3] for n, v in w._tier2_space_ranges(w.tier1_model).items()}
        except Exception:                                # noqa: BLE001 - no model: the note says lossless
            lossy = {}
        out = []
        for p in self.probes:
            for fld, flows, freqs, spaces, rho in per_field.values():
                if fld.data.get("mode") not in ON_MESH:
                    continue
                if not bool(fld.get_probe().locate(p["X"].reshape(1, 3))[2][0]):
                    continue
                vals, _ok = probe_series(fld, p["X"], flows, grad=True)
                ks = sorted(vals)
                f = np.array([freqs[k] for k in ks])
                pv = np.array([vals[k][0][0] for k in ks]) * gain
                g = np.array([np.linalg.norm(np.abs(vals[k][1][0])) for k in ks])
                vel = np.sqrt(2) * gain * g / (2 * np.pi * np.maximum(f, 1e-9) * rho)   # as the plot's readout
                mean = np.array([fld.region_means(k, flows[k]).get(p["space"], fld.mean(k, flows[k])) for k in ks])
                out.append(dict(label=p["label"], colour=p["colour"], space=p["space"], f=f, spl=spl(pv),
                                mean=spl(mean * gain), vel=vel, lossy=bool(lossy.get(p["space"]))))
                break
        return out

    def draw_probe_tab(self):
        r = self.w.results
        if hasattr(r, "draw_probe"):
            try:
                r.draw_probe(self.probe_curves())
            except Exception as ex:                      # noqa: BLE001 - said in the tab
                r.draw_probe([], f"Probe: {type(ex).__name__}: {ex}")

    # ---- cavity modes ------------------------------------------------------------------------------------
    def _mode_items(self):
        """(kept fields at the drawn frequency [(key, FemAt, terminal surfaces)], highest FEM frequency, why none)."""
        w = self.w
        i = self.index()
        if i is None:
            return [], 0.0, "Cavity modes: no FEM frequency in this result"
        ats, missing = self.groups(i)
        if not ats:
            return [], 0.0, self.why_none(float(w.tier1_result.f[i]), missing, "Cavity modes")
        m = w.tier1_model
        terms_of = getattr(m, "tier2_terms", {}) or {}
        fmax = max(float(np.max(rec["f"])) for rec in m.tier2.records.values() if rec is not None and len(rec["f"]))
        out = []
        for fa in ats:
            terms = [t["surface"] for t in terms_of.get(fa.spaces, [])] or \
                    next((t for g, t in ((g, [x["surface"] for x in tt]) for g, tt in terms_of.items())
                          if set(g) == set(fa.spaces)), [])
            out.append((id(fa.field), fa, terms))
        return out, fmax, ""

    def modes(self):
        """{field id: (cavity_modes result, FemAt, terminal surfaces)} of the kept fields at the drawn frequency,
        computed here (blocking; the Modes button runs them in a worker: show_modes)."""
        from ..engine.tier2_modes import cavity_modes
        items, fmax, _why = self._mode_items()
        out = {}
        for key, fa, terms in items:
            if key not in self._modes:
                self._modes[key] = cavity_modes(fa.field, terms, fmax, fa.rho, self.w.tier1_model.air.c)
            out[key] = (self._modes[key], fa, terms)
        return out

    def show_modes(self):
        """Modes in the row: the mode list (non-modal); a row shows the shape on the plot. Components not computed
        yet run in a worker process (the status bar's busy bar, Stop); the list opens when they are done."""
        w = self.w
        if self.fv.mode != "section":
            return None
        items, fmax, why = self._mode_items()
        if not items:
            w.st_main.setText(why)
            return None
        todo = [(k, fa, t) for k, fa, t in items if k not in self._modes]
        if not todo:
            return self._open_modes({k: (self._modes[k], fa, t) for k, fa, t in items})
        job = getattr(w, "modes_job_", None)
        if job is not None and not job.done:
            w.st_main.setText("Cavity modes are running. Stop ends them.")
            return None
        from ..engine.tier2_modes import payload
        from .jobs import modes_job
        try:
            load = [(k, payload(fa.field), t, fmax, ", ".join(fa.spaces)) for k, fa, t in todo]
        except Exception as ex:                          # noqa: BLE001 - said, not silent
            w.st_main.setText(f"Cavity modes failed. {type(ex).__name__}: {ex}")
            return None
        job = modes_job(load, items[0][1].rho, w.tier1_model.air.c, parent=w)
        w.modes_job_ = job
        spaces = ", ".join(n for _k, _pl, _t, _f, n in load)
        text = f"Cavity modes: computing for {spaces}"

        def progress(t):
            w.busy(t)
            w.st_main.setText(t)

        def done(res):
            w.modes_job_ = None
            w.busy(None)
            live = {id(f) for f in (getattr(w, "tier2_fields", None) or {}).values() if f.U is not None}
            self._modes.update({k: v for k, v in res.items() if k in live})
            n = sum(len(v["modes"]) for v in res.values())
            w.work.message(f"Cavity modes: {n} mode{'s' if n != 1 else ''} in {spaces}.")
            if self.fv.mode == "section":
                self.show_modes()

        def failed(t):
            w.modes_job_ = None
            w.busy(None)
            w.st_main.setText(errors.failed("Cavity modes", t))
            w.work.message(errors.failed("Cavity modes", t))

        job.progress.connect(progress)
        job.finished.connect(done)
        job.failed.connect(failed)
        progress(text)
        job.start()
        return None

    def _cancel_modes(self) -> bool:
        """Stop (or a new model): a running mode job ends."""
        w = self.w
        job = getattr(w, "modes_job_", None)
        w.modes_job_ = None
        if job is None or job.done:
            return False
        job.cancel()
        w.busy(None)
        w.work.message("Cavity modes: stopped")
        w.st_main.setText("Cavity modes stopped")
        return True

    def _open_modes(self, data):
        if self.modes_dialog is not None:
            self.modes_dialog.close()
        dlg = ModesDialog(self, data)
        self.modes_dialog = dlg
        dlg.show()
        return dlg

    def show_shape(self, mode, field):
        """A mode's shape on the plot (RdBu, +/- its peak) until the frequency or the quantity changes, or the mode
        list closes (B-360)."""
        self.shape = (mode, field)
        self.fv.draw()

    def modes_closed(self, dlg):
        """The mode list closed: the plot shows the quantity in the row again (B-360: it kept the mode's shape)."""
        if self.modes_dialog is dlg:
            self.modes_dialog = None
        if self.end_shape() and self.fv.mode == "section":
            self.fv.draw()

    def end_shape(self):
        if self.shape is not None:
            self.shape = None
            return True
        return False


class _MouseFollow(QObject):
    """Mouse moves over the 3D view in probe mode, to SliceView.follow in display px (VTK's: device px, y up). Only
    watches: the view's own mouse controls are untouched."""

    def __init__(self, sv):
        super().__init__(sv.w)
        self.sv = sv

    def eventFilter(self, obj, ev):
        if ev.type() == QEvent.MouseMove:
            r = obj.devicePixelRatioF()
            q = ev.position()
            self.sv.follow((int(q.x() * r), int(obj.height() * r) - int(q.y() * r) - 1))
        return False


class ModesDialog(QDialog):
    """Cavity modes: f, the spaces, the coupling to each terminal (a split driver: front minus rear), in band."""

    def __init__(self, sv, data):
        super().__init__(sv.w)
        self.sv = sv
        self.setWindowTitle("Cavity modes")
        self.setAttribute(Qt.WA_DeleteOnClose, False)
        v = QVBoxLayout(self)
        rows, terms = [], []
        top, short = 0.0, []
        for res, fa, tt in data.values():
            top = max(top, res["f_top"])
            if not res.get("complete", True) and res["modes"]:
                short.append(f"{', '.join(fa.spaces)}: the first {res.get('n_max', len(res['modes']))} modes only, "
                             f"up to {max(m['f'] for m in res['modes']):.0f} Hz.")
            for t in tt:
                s = t.rsplit(":", 1)[0] if t.endswith((":front", ":rear")) else t
                if s not in terms:
                    terms.append(s)
            for md in res["modes"]:
                rows.append((md, fa))
        rows.sort(key=lambda t: t[0]["f"])
        self.rows = rows
        fem_hi = max((float(np.max(fa.field.data["f"])) for _, fa, _ in data.values()), default=0.0)
        lab = QLabel("Each row is a resonance of the air inside the box, up to "
                     f"{top:.0f} Hz. Click a row to see its shape on the section plot. A driver or port column shows "
                     "how strongly it drives the mode. Near 0, it hardly does." + "".join(f" {s}" for s in short))
        lab.setWordWrap(True)
        v.addWidget(lab)
        cols = ["f [Hz]", "Spaces"] + [f"{t}" for t in terms] + ["In FEM range"]
        tb = QTableWidget(len(rows), len(cols))
        tb.setHorizontalHeaderLabels(cols)
        tips = {"Spaces": "Share of the mode in each air space",
                "In FEM range": "The mode lies in the frequency range of the Tier 2 run"}
        for j, c in enumerate(cols):
            tip = tips.get(c, "" if j == 0 else "Drive of the mode by this opening. For a driver: front minus rear")
            if tip:
                tb.horizontalHeaderItem(j).setToolTip(tip)
        tb.verticalHeader().setVisible(False)
        tb.setEditTriggers(QAbstractItemView.NoEditTriggers)
        tb.setSelectionBehavior(QAbstractItemView.SelectRows)
        tb.setSelectionMode(QAbstractItemView.SingleSelection)
        for i, (md, fa) in enumerate(rows):
            items = [f"{md['f']:.1f}", ", ".join(f"{s} {sh * 100:.0f} %" for s, sh in md["spaces"].items())
                     or ", ".join(fa.spaces)]
            items += [f"{md['coupling'][t]:.2f}" if t in md["coupling"] else "" for t in terms]
            items.append("yes" if md["f"] <= fem_hi * (1 + 1e-9) else "no")
            for j, t in enumerate(items):
                it = QTableWidgetItem(t)
                if j != 1:
                    it.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                tb.setItem(i, j, it)
        hh = tb.horizontalHeader()
        hh.setSectionResizeMode(QHeaderView.ResizeToContents)
        hh.setSectionResizeMode(1, QHeaderView.Stretch)
        tb.cellClicked.connect(self._clicked)
        self.finished.connect(lambda _r: self.sv.modes_closed(self))
        v.addWidget(tb, 1)
        if not rows:
            v.addWidget(QLabel(f"No cavity mode below {top:.0f} Hz. The air spaces are small against the "
                               "wavelength."))
        self.table = tb
        self.resize(640, 420)

    def _clicked(self, row, _col):
        md, fa = self.rows[row]
        self.sv.show_shape(md, fa.field)
