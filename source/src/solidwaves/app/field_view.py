"""Pressure and air velocity along the paths in the 3D view (block D).

The Check paths centrelines coloured by the sound pressure level or the peak air velocity at one frequency, from the
Tier 1 result: each line's field (tier1.line_field, the Line tab's data) mapped onto its centreline by arc length;
chambers as see-through spheres in their pressure's colour. The key (bottom right; Auto fits each frequency, Fixed
keeps the range so a louder drive or a resonance shows as hotter colours) and the frequency row beside it (the view,
a log slider, the value, the phase animation, the drive) are overlays of the 3D view. The frequency follows the Line
tab and the Line tab follows it (the Line tab's λ/4 or fb jumps to a line's own frequency); the drive is Results >
Drive (one value, edited in either place) and scales the colours without a new solve. A new run refreshes the
slider's range (result_changed); a new model, project or geometry closes the field (reset). Results > Image draws
the key into the saved image with the frequency, the drive and the phase (paint_export, Key.paint).

Every piece is sampled at least 64 times or every 2 mm (_dense): a straight port is a 2-point line, and sampled only
at its ends the tube of a flared port showed 46 against the Line tab's 76 m/s (VM round 8, V6). A Tier 1 line that
Check paths has no centreline for is drawn on the run's own centreline (with_model, _run_paths); one with none at all
is named in the status bar ('Port 1: no path, run Check paths'), and nothing to colour closes the field.

A space set to Tier 2 is drawn from its FEM field inside its FEM range (engine/tier2_field.py: the FEM solutions kept
in this session, superposed with the N-port's terminal flows of the result): its pieces along the paths, a chamber's
sphere its volume mean; the status bar and the key's tooltip name those spaces. Outside the range, Tier 1 as before. In
the range without FEM values (the field not kept: a project opened again; a path outside the mesh) a line is not drawn
(its Tier 1 line is opened there) and a chamber shows the mean of its terminal pressures; the status bar says so.

One complex field per frequency, view and result (field_complex, cached by the controller); both views come from it:
Peak (paused: SPL in dB or the peak velocity, turbo) and Instant (playing: sqrt(2) Re{X e^(j phi)}, blue-white-red).
While playing the key holds the cycle's +/- peak, so a frame near a zero crossing fades to white instead of filling
the key (VM round 8, V2); the phase follows the clock, one cycle per 3 s at 1x (right-click on Play: the speed).
"""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import QElapsedTimer, QEvent, QObject, QPoint, QRectF, QSizeF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QFontMetrics, QLinearGradient, QPainter
from PySide6.QtWidgets import (QComboBox, QDoubleSpinBox, QFrame, QHBoxLayout, QLabel, QMenu, QSlider, QStyle,
                               QStyleOptionSlider, QToolButton, QWidget)

from . import errors
from . import theme

CMAP, CMAP_PHASE = "turbo", "RdBu_r"
FIELD_KEPT = "The FEM field is kept only for FEM solved in this session."   # B-116: no Re-run, stored FEM reused
TITLES = {"pressure": "Pressure, peak [dB SPL]", "velocity": "Velocity, peak [m/s]"}           # paused
PHASE_TITLES = {"pressure": "Pressure, instant [Pa]", "velocity": "Velocity, instant [m/s]"}  # playing
PERIOD_S = 3.0                                           # one cycle of the animation at 1x
SPEEDS = (0.5, 1.0, 2.0)
FRAME_MS = 40
DENSE_STEP, DENSE_MIN, DENSE_MAX = 0.002, 64, 20000     # samples along a piece: every 2 mm, at least 64


def _cm(name):
    import matplotlib
    return matplotlib.colormaps[name]


# ---- data -------------------------------------------------------------------------------------------------------------
def field_complex(w, f_hz: float, view: str) -> dict:
    """The field at the computed frequency nearest f_hz, at the result's own drive, as complex RMS values: tubes
    [(points mm, complex array or None)] one per piece, balls [(centre mm, radius mm, complex or None)] one per
    chamber off the lines, f (the computed frequency used), marks [points mm] where the flow enters or joins, nopath
    [Tier 1 lines drawn nowhere: no centreline from Check paths or the run]. view "pressure": the pressure (Pa);
    "velocity": the particle velocity (m/s, positive from the line's end a towards end b). The values are drawn on
    the path network's smooth lines, one piece per air space (engine.path_pieces): a line's piece from the Tier 1 line
    by its position along the line, a chamber's piece its one pressure (velocity: from the cone or the opening at one
    end to the opening at the other). Without a network, each line on its own centreline; a line Check paths has no
    centreline for, on the run's own (_run_paths). Every piece densified (_dense) before the values are read along it.
    The views come from it with shown()."""
    from ..engine.tier1 import line_field
    from .viewer import net_pieces
    m, r = w.tier1_model, w.tier1_result
    d = getattr(w, "_result_definition", None) or w.definition
    i = int(np.argmin(np.abs(r.f - f_hz)))
    fls, node_p = {}, {}
    for ln, ld in m.lines.items():
        fls[ln] = line_field(m, d, r, ln, i)
        o = r.lines[ln]
        for j, pc in enumerate(ld.get("pieces") or [ld]):
            node_p[pc["node_a"]] = o[f"p_{j}a"][i]
            node_p[pc["node_b"]] = o[f"p_{j}b"][i]
    ends = {}                                            # surface -> (p, u) of the line that ends there
    for ln, ld in m.lines.items():
        fl = fls[ln]
        for key, k in (("a", 0), ("b", -1)):
            if ld.get(key):
                ends[ld[key]] = (fl["p"][k], fl["u"][k])
        for name, xt in (fl.get("taps") or {}).items():  # a surface tapped on the line (a throat on the way):
            sf = (w.build.surfaces.get(name) or {}) if w.build is not None else {}
            if name in ends or xt is None or not sf.get("area"):   # the flow through it (the step of the
                continue                                 # line's volume velocity there) over its area
            k = int(np.clip(np.searchsorted(fl["x"], float(xt)), 1, len(fl["x"]) - 2))
            U = fl["u"] * fl["S"]
            ends[name] = (np.interp(float(xt), fl["x"], np.real(fl["p"])), (U[k + 1] - U[k - 1]) / float(sf["area"]))
    fem, fem_missing = _fem_states(w, m, r, i)
    fem_missing = set(fem_missing)
    centres = getattr(m, "tier2_centres", None) or {}
    for sp, x in centres.items():                        # a Tier 2 chamber outside its FEM range: lumped (Tier 1)
        if x in getattr(r, "nodes", {}):
            node_p[x] = r.nodes[x][i]
    used = set()                                         # spaces drawn from the FEM field
    nofem = {}                                           # in the FEM range, no FEM values: space -> why (not kept,
                                                         # path outside the mesh); a chamber its terminal mean, a
                                                         # line not drawn (its Tier 1 line is opened there)

    def fem_gap(sp, why):
        """No FEM values for space sp in its FEM range: the mean of its terminal pressures (a chamber), else None."""
        reg = m.regions.get(sp)
        kind = reg.info.get("tier1_kind", reg.kind) if reg is not None else None   # B-276: a FEM-only space's own
        tm = _terminal_mean(m, r, i, sp) if reg is not None and kind != "line" else None   # kind (B-189)
        nofem[sp] = (why, "drawn as one value" if tm is not None else "not drawn")
        return tm

    def chamber_node(sp):
        reg = m.regions[sp]
        return reg.info.get("node") if reg.kind == "chamber" else centres.get(sp)

    def from_fem(sp, P, x=None):
        """The FEM field along the points P (m) of space sp, velocity along the points (a line: from its end a)."""
        st = fem.get(sp)
        if st is None:
            return None
        t = None
        if view != "pressure":
            from ..engine.tier2_field import _tangents
            t = _tangents(P)
            if x is not None and len(x) > 1 and x[-1] < x[0]:
                t = -t
        v = st.values(P, view, t)
        if v is not None:
            used.add(sp)
        return v

    def gap_values(sp, n):
        """A Tier 2 space in its FEM range without FEM values along n points: (handled, values or None)."""
        if sp in fem:
            why = "path outside the FEM mesh"
        elif sp in fem_missing:
            why = "FEM field not kept"
        else:
            return False, None
        if view != "pressure" and sp not in m.lines:     # a chamber's velocity: the flows at its ends (Tier 1)
            nofem[sp] = (why, "Tier 1 end flows")
            return False, None
        tm = fem_gap(sp, why)
        return True, (None if tm is None else np.full(n, complex(tm)))
    net = getattr(w.paths, "network", None) if w.paths is not None else None
    pcs = net_pieces(w.paths, w.build) if net else None
    tubes, balls, marks, on_lines, spaces = [], [], [], set(), []   # spaces: each tube's air space
    if pcs:
        steps = []                                       # (point, value before, value after) between pieces
        for li, pl in enumerate(pcs):
            prev = None
            for pc in pl:
                sp, P = pc["space"], _dense(pc["points"])
                on_lines.add(sp)
                val, gap = None, False
                if sp in m.lines:
                    x = _along(w, sp, m.lines[sp], fls[sp], P)
                    val = from_fem(sp, P, x)
                    if val is None:
                        gap, val = gap_values(sp, len(P))
                    if val is None and not gap:
                        fl = fls[sp]
                        q = fl["p" if view == "pressure" else "u"]
                        val = np.interp(x, fl["x"], np.real(q)) + 1j * np.interp(x, fl["x"], np.imag(q))
                elif sp in m.regions:
                    val = from_fem(sp, P)
                    if val is None:
                        gap, val = gap_values(sp, len(P))
                if val is not None or gap:
                    if val is None:                      # not drawn: no values to show (said in the status bar)
                        prev = None
                        continue
                elif sp in m.regions and m.regions[sp].kind in ("chamber", "tier2"):
                    p = node_p.get(chamber_node(sp))
                    if view == "pressure":
                        if p is None:
                            continue
                        val = np.full(len(P), complex(p))
                    else:
                        ua = _end_u(w, r, i, pc["a"], ends, net["lines"][li] if pc["a"] is None else None)
                        ub = _end_u(w, r, i, pc["b"], ends, None)
                        if ua is None and ub is None:
                            val = None
                        else:
                            ua, ub = (ub if ua is None else ua), (ua if ub is None else ub)
                            t = _frac(P)
                            val = ua * (1 - t) + ub * t
                else:
                    continue
                tubes.append((P * 1e3, val))
                spaces.append(sp)
                if prev is not None and val is not None:
                    steps.append((P[0] * 1e3, prev, val[0]))
                prev = None if val is None else val[-1]
        if view != "pressure":                           # where the flow enters or joins, the peak velocity steps:
            vals = [np.abs(t[1]) for t in tubes if t[1] is not None]   # a ring there (the same in both views)
            span = float(np.sqrt(2) * np.ptp(np.concatenate(vals))) if vals else 0.0
            marks = [q for q, a, b in steps if span and np.sqrt(2) * abs(abs(a) - abs(b)) > 0.2 * span]
            for t in net.get("taps", []):                # a driver tapped on a line (not at the line's start)
                q = np.asarray(t["point"], float)
                if all(float(np.linalg.norm(q - np.asarray(ln["points"][0], float))) > 0.03 for ln in net["lines"]):
                    marks.append(q * 1e3)
    else:                                                # no network: each line's own centreline
        for ln, ld in m.lines.items():
            tb = _line_tube(w, w.paths.spaces.get(ln) if w.paths is not None else None, ld, fls[ln], view)
            if tb is not None:
                tb = _fem_tube(tb, ln, from_fem, gap_values)
                on_lines.add(ln)
            if tb is not None:
                tubes.append(tb)
                spaces.append(ln)
                on_lines.add(ln)
    nopath = []
    for ln, ld in m.lines.items():                       # Check paths has no centreline for a Tier 1 line (no space
        s = w.paths.spaces.get(ln) if w.paths is not None else None   # for it, or the whole box lost, VM round 8,
        if ln in on_lines or (s is not None and s.polylines):         # V6): the run's own centreline
            continue
        rp = _run_paths(w, d, m)
        tb = _line_tube(w, rp.spaces.get(ln) if rp is not None else None, ld, fls[ln], view)
        if tb is None:
            nopath.append(ln)
            continue
        on_lines.add(ln)
        tb = _fem_tube(tb, ln, from_fem, gap_values)
        if tb is None:
            continue
        tubes.append(tb)
        spaces.append(ln)
        on_lines.add(ln)
    for ln in fem_only_lines(m):                         # B-337: a line the FEM covers over the whole run has no
        if ln in on_lines:                               # Tier 1 line: drawn on the run's path line
            continue
        pth = _fem_line_path(w, ln)
        if pth is None:                                  # (no path line: its FEM mean as a sphere, below)
            continue
        val = from_fem(ln, pth[0])
        if val is None:
            _gap, val = gap_values(ln, len(pth[0]))
        if val is None:
            continue
        tubes.append((pth[0] * 1e3, val))
        spaces.append(ln)
        on_lines.add(ln)
    for name, reg in m.regions.items():                  # a chamber no line passes: its pressure as a sphere
        if reg.kind not in ("chamber", "tier2") or name in on_lines:
            continue
        p = node_p.get(chamber_node(name))
        if name in fem:                                  # the FEM's volume mean
            p = fem[name].mean()
            used.add(name)
        elif name in fem_missing and view == "pressure":   # (velocity: a sphere has no value either way)
            p = fem_gap(name, "FEM field not kept")
        s = w.paths.spaces.get(name) if w.paths is not None else None
        if s is None and p is not None:
            rp = _run_paths(w, d, m)
            s = rp.spaces.get(name) if rp is not None else None
        if p is None or s is None:
            continue
        v = complex(p) if view == "pressure" else None
        balls.append((np.asarray(s.centroid) * 1e3, (reg.volume ** (1 / 3)) * 1e3 * 0.16, v))
    return dict(tubes=tubes, balls=balls, f=float(r.f[i]), marks=marks, i=i, nopath=nopath, spaces=spaces,
                fem=sorted(used), nofem={n: nofem[n] for n in sorted(nofem)},
                fem_missing=sorted(n for n in nofem if nofem[n][0] == "FEM field not kept"))


def _fem_tube(tb, ln, from_fem, gap_values):
    """A line's tube (points mm, Tier 1 values) with the FEM values of a Tier 2 line in its FEM range; None when it is
    in the range without FEM values (not drawn)."""
    v = from_fem(ln, tb[0] / 1e3)
    if v is not None:
        return tb[0], v
    gap, v = gap_values(ln, len(tb[0]))
    if not gap:
        return tb
    return None if v is None else (tb[0], v)


def _terminal_mean(m, r, i, sp):
    """The mean pressure of a Tier 2 space's terminals at index i (those of the space itself, else its group's), or
    None: the stand-in for a chamber whose FEM field is not here (its lumped centre is cut off in the FEM range)."""
    nodes = getattr(r, "nodes", {}) or {}
    for g, terms in (getattr(m, "tier2_terms", None) or {}).items():
        if sp not in g:
            continue
        own = [t["node"] for t in terms if str(t["node"]).startswith(f"{sp}@")] or [t["node"] for t in terms]
        ps = [complex(nodes[n][i]) for n in own if n in nodes]
        return complex(np.mean(ps)) if ps else None
    return None


def line_fem(w, ln: str, i: int, fl: dict):
    """The Line tab of a Tier 2 line: (p, u) from the FEM field at the line's positions fl["x"] (u from its end a to
    b), on the centreline the 3D field uses (Check paths, else the run's own); None when the FEM is not used there;
    the reason (str) when it is used but has no values here (its Tier 1 line is opened in the FEM range)."""
    m, r = w.tier1_model, w.tier1_result
    if m is None or r is None or ln not in m.lines or getattr(m, "tier2", None) is None:
        return None
    fem, missing = _fem_states(w, m, r, i)
    st = fem.get(ln)
    if st is None:
        return f"FEM field not kept. {FIELD_KEPT}" if ln in missing \
            else None
    ld = m.lines[ln]
    s = w.paths.spaces.get(ln) if w.paths is not None else None
    if s is None or not s.polylines:
        rp = _run_paths(w, getattr(w, "_result_definition", None) or w.definition, m)
        s = rp.spaces.get(ln) if rp is not None else None
    tb = _line_tube(w, s, ld, fl, "pressure")
    if tb is None:
        return "No centreline for the FEM field. Run Check paths."
    P = tb[0] / 1e3
    xP = _frac(P) * fl["length"]
    from ..engine.tier2_field import _tangents
    p, u = st.values(P, "pressure"), st.values(P, "velocity", _tangents(P))
    if p is None or u is None:
        return "path outside the FEM mesh"
    x = np.asarray(fl["x"], float)
    return (np.interp(x, xP, p.real) + 1j * np.interp(x, xP, p.imag),
            np.interp(x, xP, u.real) + 1j * np.interp(x, xP, u.imag))


def fem_only_lines(m) -> list:
    """The spaces Tier 1 would model as a line whose stored FEM covers the whole run (B-189): Tier 1 makes no line
    for them, so the Line tab reads them from the FEM field (fem_line, B-337)."""
    if m is None:
        return []
    return [n for n, reg in m.regions.items()
            if reg.info.get("fem_only") and reg.info.get("tier1_kind") == "line" and n not in m.lines]


def fem_line(w, ln: str, i, make: bool = True):
    """The Line tab of a line space the stored FEM covers over the whole run, which has no Tier 1 line (B-337): a dict
    like tier1.line_field's (x m from end a, length, volume, a, b, taps, S None: no area profile is measured), with p
    and u from the FEM field along the space's centreline at index i (u from end a to b). i None: the centreline
    only. The reason (str) when there is no centreline or no FEM field. make False: None when the centreline would
    have to be made first (B-347: made when the Line tab opens, not for a tab not shown)."""
    m, r = w.tier1_model, w.tier1_result
    if m is None or ln not in m.regions:
        return "No FEM result for this space."
    pth = _fem_line_path(w, ln, make)
    if pth is None:
        if not make and _run_lines(w, False) is None:
            return None
        return "No centreline for the FEM field. Run Check paths."
    P, a, b = pth
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    out = dict(x=s, length=float(s[-1]), volume=float(m.regions[ln].volume), a=a, b=b, S=None,
               taps=_fem_line_taps(w, ln, P, s, (a, b)))
    if i is None:
        return out
    fem, missing = _fem_states(w, m, r, i)
    st = fem.get(ln)
    if st is None:
        return f"FEM field not kept. {FIELD_KEPT}" if ln in missing else "No FEM result at this frequency."
    from ..engine.tier2_field import _tangents
    p, u = st.values(P, "pressure"), st.values(P, "velocity", _tangents(P))
    if p is None or u is None:
        return "Path outside the FEM mesh."
    return dict(out, p=p, u=u)


def _fem_line_path(w, ln, make: bool = True):
    """(P m, a, b) of a FEM-only line space: its centreline (_fem_line_points) turned as Tier 1 turns a line, and the
    surfaces at its ends (_end_names); None without a centreline."""
    P = _fem_line_points(w, ln, make)
    if P is None:
        return None
    reg = next((x for x in (w.build.regions if w.build is not None else []) if x["name"] == ln), None)
    return _end_names(w, [c for c in (reg["caps"] if reg else []) if c in w.build.surfaces], P)


def _fem_line_points(w, ln, make: bool = True):
    """The densified centreline (m) of a FEM-only line space: its longest piece of the path lines, as the 3D field
    draws it, else Check paths' main polyline. From Check paths, else the run's paths (the window's paths_run, made
    after a run that assembled the model), else the run's own paths with their path lines (_run_lines, B-347: a Run
    on a stored result and a reopened project make none). make False: those only when made already."""
    from .viewer import net_pieces
    for pa in (w.paths, getattr(w, "paths_run", None), "run"):
        if isinstance(pa, str):
            pa = _run_lines(w, make)
        if pa is None:
            continue
        if getattr(pa, "network", None):
            pcs = [np.asarray(pc["points"], float) for pl in (net_pieces(pa, w.build) or []) for pc in pl
                   if pc["space"] == ln and len(pc["points"]) >= 2]
            if pcs:
                return _dense(max(pcs, key=lambda q: float(np.linalg.norm(np.diff(q, axis=0), axis=1).sum())))
        s = pa.spaces.get(ln)
        if s is not None and s.polylines:
            P = np.asarray(s.polylines[min(getattr(s, "main", 0) or 0, len(s.polylines) - 1)], float)
            if len(P) >= 2:
                return _dense(P)
    return None


def _end_names(w, caps, P):
    """(P, a, b): the centreline turned as Tier 1 turns a line, and the surfaces at its ends. A closed end, None, comes
    first, as in a Tier 1 line, else a driver's face. An end is closed when no surface of the space lies within a
    quarter of the line's length."""
    L = float(np.linalg.norm(np.diff(P, axis=0), axis=1).sum())
    cen = {c: np.asarray(w.build.surfaces[c]["centre"], float) for c in caps
           if w.build.surfaces[c].get("centre") is not None}

    def near(q):
        if not cen:
            return None
        c = min(cen, key=lambda k: float(np.linalg.norm(cen[k] - q)))
        return c if float(np.linalg.norm(cen[c] - q)) < 0.25 * L else None
    a, b = near(P[0]), near(P[-1])
    drivers = set(getattr(w.build, "drivers", {}) or {})
    if (b is None and a is not None) or (a is not None and b in drivers and a not in drivers):
        return P[::-1].copy(), b, a
    return P, a, b


def _fem_line_taps(w, ln, P, s, ends):
    """{surface: x m} of the surfaces Check paths taps on the line, other than its ends: each tap point projected
    onto the centreline."""
    pa = next((x for x in (w.paths, getattr(w, "paths_run", None)) if x is not None), None) or _run_lines(w, False)
    sp = pa.spaces.get(ln) if pa is not None else None
    out = {}
    for name, (pt, _x) in ((sp.taps if sp is not None else None) or {}).items():
        if pt is None or any(e and name.startswith(e) for e in ends):
            continue
        k = int(np.argmin(np.linalg.norm(P - np.asarray(pt, float), axis=1)))
        out[name] = float(s[k])
    return out


def _fem_states(w, m, r, i):
    """({space: tier2_field.FemAt} of the Tier 2 spaces whose FEM the result uses at index i and whose field this
    session kept, [spaces in their FEM range without a kept field])."""
    if getattr(m, "tier2", None) is None:
        return {}, []
    from ..engine.tier2_field import states
    try:
        from .analysis_tab import shown_fields
        fem, missing = states(m, r, i, shown_fields(w))   # (Keep curves only: the shown analysis's fields, B-157)
    except Exception:                                    # noqa: BLE001 - the Tier 1 values are drawn
        return {}, []
    return fem, [n for g in missing for n in g]


def _line_tube(w, s, ld, fl, view):
    """(points mm, complex values) of a Tier 1 line drawn on the centreline of space s (its main polyline, turned to
    run from the line's end a, densified, the values read by arc length), or None without one."""
    if s is None or not s.polylines:
        return None
    P = np.asarray(s.polylines[min(getattr(s, "main", 0) or 0, len(s.polylines) - 1)], float)
    if len(P) < 2:
        return None
    a_end = (w.build.surfaces.get(ld["a"]) or {}).get("centre") if ld.get("a") and w.build is not None else None
    if a_end is not None and np.linalg.norm(P[-1] - a_end) < np.linalg.norm(P[0] - a_end):
        P = P[::-1]
    P = _dense(P)
    xf = _frac(P) * fl["length"]
    q = fl["p"] if view == "pressure" else fl["u"]
    return P * 1e3, np.interp(xf, fl["x"], np.real(q)) + 1j * np.interp(xf, fl["x"], np.imag(q))


def _run_paths(w, d, m):
    """The run's own spaces and centrelines (paths.with_model without Check paths), once per run and build; None
    when they cannot be made."""
    c = getattr(w, "_field_run_paths", None)
    if c is not None and c[0] is m and c[1] is w.build:
        return c[2]
    try:
        from ..engine.paths import folded_port, with_model
        p = with_model(None, w.build, d, m) if w.build is not None else None
        roles = d.surface_roles() if p is not None else {}
        for r in (w.build.regions if p is not None else []):  # a straight port: the line between its ends, as
            s, caps = p.spaces.get(r["name"]), r["caps"]     # Check paths draws it (the slab centres zig-zag)
            if s is not None and r["name"] in m.lines and len(caps) == 2 and not folded_port(w.build, r) \
                    and all(roles.get(cp) == "port end" and cp in w.build.surfaces for cp in caps):
                s.polylines = [np.array([w.build.surfaces[cp]["centre"] for cp in caps], float)]
    except Exception:                                    # noqa: BLE001 - nothing to fall back on
        p = None
    w._field_run_paths = (m, w.build, p)                 # (holds the run and the build: their ids stay theirs)
    return p


def _run_lines(w, make: bool = True):
    """The run's own paths (_run_paths) with the path lines the view draws (window.with_network), for the centreline
    of a FEM-only line space when there is no Check paths and no paths_run (B-347). Made once per model and build:
    1-2 s. make False: only when made already, else None."""
    m = getattr(w, "tier1_model", None)
    if m is None or getattr(w, "build", None) is None:
        return None
    c = getattr(w, "_field_run_paths", None)
    made = c is not None and c[0] is m and c[1] is w.build and c[2] is not None and c[2].network is not None
    if not make:
        return c[2] if made else None
    p = _run_paths(w, getattr(w, "_result_definition", None) or w.definition, m)
    if p is None or p.network is not None or not hasattr(w, "with_network"):
        return p
    try:
        w.with_network(p, w._network_source(getattr(w, "paths", None), getattr(w, "paths_run", None)), quiet=True)
    except Exception:                                    # noqa: BLE001 - the spaces' polylines alone
        pass
    if p.network is None:
        p.network = {}                                   # (none for this design: not made again)
    return p


def _dense(P):
    """The polyline P (n, 3) with points added along its segments, its own vertices kept: at least DENSE_MIN samples
    or one per DENSE_STEP (m). A straight port is two points; read only there, the tube showed the end values."""
    P = np.asarray(P, float)
    if P.ndim != 2 or len(P) < 2:
        return P
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    if not s[-1] > 0:
        return P
    n = int(min(max(DENSE_MIN, np.ceil(s[-1] / DENSE_STEP) + 1), DENSE_MAX))
    t = np.union1d(np.linspace(0.0, s[-1], n), s)
    t = t[np.r_[True, np.diff(t) > 1e-9 * s[-1]]]      # no coincident points (a tube cannot turn on them)
    return np.column_stack([np.interp(t, s, P[:, j]) for j in range(P.shape[1])])


def shown(X, view: str, gain: float = 1.0, phase: float | None = None):
    """What is drawn from complex RMS values X (array, scalar or None) at the drive gain: phase None, the Peak view
    (SPL in dB for pressure, the peak velocity sqrt(2)|u| in m/s); a phase (rad), the Instant view sqrt(2) Re{X e^(j
    phase)} (Pa or m/s)."""
    if X is None:
        return None
    from ..engine.medium import spl
    X = np.asarray(X) * gain
    if phase is not None:
        return np.sqrt(2) * np.real(X * np.exp(1j * phase))
    return spl(X) if view == "pressure" else np.sqrt(2) * np.abs(X)


def derive(c: dict, view: str, gain: float = 1.0, phase: float | None = None):
    """(tubes, balls) of field_complex's c as drawn: Peak (phase None) or Instant at the phase."""
    tubes = [(P, shown(X, view, gain, phase)) for P, X in c["tubes"]]
    balls = [(q, rad, None if X is None else float(shown(X, view, gain, phase))) for q, rad, X in c["balls"]]
    return tubes, balls


def cycle_peak(c: dict, view: str, gain: float = 1.0) -> float:
    """The largest instantaneous value over the cycle: sqrt(2)|X| at the drive (pressure: the spheres too)."""
    vals = [np.abs(np.asarray(X)).ravel() for _, X in c["tubes"] if X is not None]
    if view == "pressure":
        vals += [np.array([abs(X) for _, _, X in c["balls"] if X is not None], float)]
    vals = np.concatenate(vals) if vals else np.zeros(1)
    vals = vals[np.isfinite(vals)]
    return float(np.sqrt(2) * gain * vals.max()) if vals.size else 0.0


def field(w, f_hz: float, view: str, gain: float = 1.0, phase: float | None = None):
    """([(points mm, values)] per piece, [(centre mm, radius mm, value or None)] per chamber off the lines, the
    computed frequency used, [points mm] where the flow enters or joins). view "pressure": dB SPL (or Pa at a phase);
    "velocity": peak m/s (or m/s at a phase). field_complex, then derive."""
    c = field_complex(w, f_hz, view)
    tubes, balls = derive(c, view, gain, phase)
    return tubes, balls, c["f"], c["marks"]


def _frac(P):
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    return s / max(s[-1], 1e-12)


def _along(w, name, ld, fl, P):
    """x (m from the line's end a) of each point of a piece: its nearest point on the space's Tier 1 centreline
    (a symmetric space's other half mirrored onto it), by arc length along that centreline."""
    s = w.paths.spaces.get(name) if w.paths is not None else None
    L = float(fl["length"])
    if s is None or not s.polylines:
        return _frac(P) * L
    E = np.asarray(s.polylines[min(getattr(s, "main", 0) or 0, len(s.polylines) - 1)], float)
    a_end = (w.build.surfaces.get(ld["a"]) or {}).get("centre") if ld.get("a") and w.build is not None else None
    if a_end is not None:
        if np.linalg.norm(E[-1] - a_end) < np.linalg.norm(E[0] - a_end):
            E = E[::-1]
    elif ld.get("b") and w.build is not None and (w.build.surfaces.get(ld["b"]) or {}).get("centre") is not None:
        b_end = np.asarray(w.build.surfaces[ld["b"]]["centre"], float)
        if np.linalg.norm(E[0] - b_end) < np.linalg.norm(E[-1] - b_end):
            E = E[::-1]
    Q = P.copy()
    mp = getattr(s, "mirror_plane", None)
    if mp:
        k, c = int(mp[0]), float(mp[1])
        side = np.sign(np.mean(E[:, k]) - c) or 1.0
        flip = np.sign(Q[:, k] - c) == -side
        Q[flip, k] = 2 * c - Q[flip, k]
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(E, axis=0), axis=1))]
    tE = np.linspace(0, arc[-1], max(200, int(arc[-1] / 0.002)))
    D = np.column_stack([np.interp(tE, arc, E[:, j]) for j in range(3)])
    from scipy.spatial import cKDTree
    _, ix = cKDTree(D).query(Q)
    x = tE[ix] / max(arc[-1], 1e-12) * L
    return np.maximum.accumulate(x) if x[-1] >= x[0] else np.minimum.accumulate(x)


def _end_u(w, r, i, surface, ends, start_line):
    """The particle velocity (complex) where a chamber's piece ends: the line ending at that surface, or the cone
    (the piece starts at a driver)."""
    if surface is not None:
        e = ends.get(surface)
        return None if e is None else complex(e[1])
    if start_line is not None and start_line.get("start_kind") == "driver":
        taps = (getattr(w.paths, "network", None) or {}).get("taps") or []
        if taps:
            P0 = np.asarray(start_line["points"][0], float)
            lab = min(taps, key=lambda t: float(np.linalg.norm(np.asarray(t["point"], float) - P0)))["label"]
            dn = lab.rsplit(" ", 1)[0]
            if dn in r.u:
                return complex(r.u[dn][i])
    return None


def auto_range(tubes, balls, view):
    """The Peak view's key: pressure in 5 dB steps; velocity from 0 to the top rounded up to 0.5 m/s."""
    vals = [np.asarray(t[1], float) for t in tubes if t[1] is not None] + \
        ([np.array([b[2] for b in balls if b[2] is not None])] if view == "pressure" else [])
    vals = np.concatenate([v for v in vals if len(v)]) if vals else np.zeros(1)
    vals = vals[np.isfinite(vals)]
    if not vals.size:
        return 0.0, 1.0
    lo, hi = float(vals.min()), float(vals.max())
    if view == "pressure":
        return float(np.floor(lo / 5) * 5), float(np.ceil(hi / 5) * 5) if hi > lo else float(np.floor(lo / 5) * 5) + 5
    return 0.0, _vel_top(hi)


def _vel_top(hi):
    return max(float(np.ceil(hi * 2) / 2), 0.5)


def _nice(m):
    """m rounded up to 1, 2, 4, 6 or 8 times a power of ten (the key's five values stay round)."""
    if not (m > 0 and np.isfinite(m)):
        return 1.0
    e = 10.0 ** np.floor(np.log10(m))
    return float(next(k * e for k in (1, 2, 4, 6, 8, 10) if k * e >= m * (1 - 1e-9)))


def instant_range(peak, view):
    """The Instant view's key for the whole cycle, symmetric round the cycle's peak: velocity +/- the Peak view's
    top (the two views' colours compare 1:1), pressure +/- the peak in Pa rounded up."""
    m = _vel_top(peak) if view == "velocity" else _nice(peak)
    return -m, m


def convert_range(rg, view, to):
    """A Fixed range carried to the other view ("peak" or "instant") of the same quantity: velocity +/- the Peak
    top; pressure the Pa amplitude of the top SPL and back (the bottom 30 dB below it)."""
    from ..engine.medium import P_REF
    lo, hi = rg
    if view == "velocity":
        m = max(abs(lo), abs(hi))
        return (-m, m) if to == "instant" else (0.0, m)
    if to == "instant":
        m = float(np.sqrt(2) * P_REF * 10 ** (hi / 20))
        return -m, m
    top = float(20 * np.log10(max(abs(hi), 1e-12) / np.sqrt(2) / P_REF))
    return top - 30.0, top


# ---- the overlays ---------------------------------------------------------------------------------------------------------
class Key(QWidget):
    """The colour key: the quantity, Auto / Fixed, a vertical bar with five values."""
    modeChanged = Signal(bool)                           # True: fixed

    W, H = 104, 232                                      # the same size above the Tier 1 limit (VM 08.11 P12)

    def __init__(self, parent):
        super().__init__(parent)
        self.lo, self.hi, self.title, self.cmap, self.note, self.warn = 0.0, 1.0, "", CMAP, "", ""
        self.source = ""
        self.setFixedSize(self.W, self.H)
        self.fixed = QToolButton(self)
        self.fixed.setText("Auto")
        self.fixed.setCheckable(True)
        self.fixed.setToolTip("Auto: the range fits each frequency. Fixed: kept when the frequency or drive changes")
        self.fixed.toggled.connect(self._toggled)
        self.fixed.setGeometry(8, 22, 56, 20)

    def _toggled(self, on):
        self.fixed.setText("Fixed" if on else "Auto")
        self.modeChanged.emit(on)

    def set(self, lo, hi, title, cmap, note="", warn="", warn_tip="", source="", note_tip=None):
        """warn: 'above Tier 1 limit 165 Hz' at a frequency above the run's accuracy limit, not drawn on screen (the
        slider's red track shows it; the key keeps its size): the tooltip gives warn_tip, a saved image the text.
        source: the spaces drawn from the Tier 2 FEM field (status bar and tooltip). note: a line under the bar
        (note_tip its tooltip line; default the paths' '○ flow joins')."""
        self.lo, self.hi, self.title, self.cmap, self.note, self.warn = lo, hi, title, cmap, note, warn
        self.source = source
        if note_tip is None:
            note_tip = "○: flow enters or joins here, so the velocity steps" if note else ""
        tips = ([source] if source else []) + ([warn_tip or warn] if warn else []) + ([note_tip] if note_tip else [])
        self.setToolTip("\n".join(tips))
        fm = QFontMetrics(self._font())                  # as wide as the title and the note
        self.setFixedSize(max(self.W, fm.horizontalAdvance(title) + 16, fm.horizontalAdvance(note) + 20), self.H)
        self.update()

    def _font(self):
        f = QFont(self.font())
        f.setPointSizeF(8)
        return f

    def export_size(self, title, line) -> QSizeF:
        """The key's size in a saved image: as on screen, wide enough for the export's title and line (with the
        'above Tier 1 limit' text)."""
        fm = QFontMetrics(self._font())
        line = " · ".join(t for t in (line, self.warn) if t)
        w = max([self.width()] + [fm.horizontalAdvance(t) + 16 for t in (title, line) if t])
        return QSizeF(w, self.height())

    def bar_rect(self, rect) -> QRectF:
        """The colour bar inside the key drawn into rect (lo at the bottom, hi at the top)."""
        return QRectF(rect.x() + 10, rect.y() + 50, 14, rect.height() - 78)

    def paint(self, p, rect, export=None):
        """The key drawn into rect by p, on screen and into a saved image (one look). export None: on screen, the
        Auto / Fixed button a child widget over it; else (title, line) for Results > Image: the title with the
        frequency, the line (the drive, the phase) in the button's place."""
        x0, y0, w, h = rect.x(), rect.y(), rect.width(), rect.height()
        p.save()
        p.setRenderHint(QPainter.Antialiasing)
        p.setBrush(QColor(theme.HUD))
        p.setPen(Qt.NoPen)
        p.drawRoundedRect(QRectF(rect), 4, 4)
        p.setFont(self._font())
        p.setPen(QColor(theme.TXT))
        title, line = export if export else (self.title, "")
        p.drawText(QRectF(x0 + 8, y0 + 3, w - 12, 16), Qt.AlignLeft | Qt.AlignVCenter, title)
        warn = self.warn if export else ""               # a saved image has no slider: the limit on the line, red
        if line or warn:
            box = QRectF(x0 + 8, y0 + 22, w - 12, 20)
            if line:
                p.setPen(QColor(theme.TXT2))
                p.drawText(box, Qt.AlignLeft | Qt.AlignVCenter, line + (" · " if warn else ""))
            if warn:
                dx = QFontMetrics(self._font()).horizontalAdvance(line + " · ") if line else 0
                p.setPen(QColor(theme.ERR))
                p.drawText(box.adjusted(dx, 0, 0, 0), Qt.AlignLeft | Qt.AlignVCenter, warn)
        bar = self.bar_rect(rect)
        g = QLinearGradient(0, bar.bottom(), 0, bar.top())
        cm = _cm(self.cmap)
        for k in range(11):
            c = cm(k / 10)
            g.setColorAt(k / 10, QColor.fromRgbF(c[0], c[1], c[2]))
        p.setBrush(g)
        p.setPen(QColor(theme.EDGE))
        p.drawRect(bar)
        p.setPen(QColor(theme.TXT2))
        span = self.hi - self.lo
        for t in np.linspace(self.lo, self.hi, 5):
            y = bar.bottom() - (t - self.lo) / (span or 1) * bar.height()
            txt = f"{t:.0f}" if span >= 8 else f"{t:.1f}" if span >= 0.8 else f"{t:.2f}"
            p.drawText(QRectF(bar.right() + 6, y - 7, 60, 14), Qt.AlignLeft | Qt.AlignVCenter, txt)
        if self.note:
            p.setPen(QColor(theme.TXT2))
            p.drawText(QRectF(x0 + 8, y0 + h - 22, w - 12, 16), Qt.AlignLeft | Qt.AlignVCenter, self.note)
        p.restore()

    def paintEvent(self, _ev):
        p = QPainter(self)
        self.paint(p, QRectF(self.rect()))
        p.end()


class LimitSlider(QSlider):
    """The frequency slider with its track red above the Tier 1 accuracy limit (N6)."""

    def __init__(self, *a):
        super().__init__(*a)
        self.limit = None                                # slider value of the limit, or None

    def paintEvent(self, ev):
        if self.limit is None or not self.minimum() < self.limit < self.maximum():
            return super().paintEvent(ev)
        p = QPainter(self)
        opt = QStyleOptionSlider()
        self.initStyleOption(opt)
        st = self.style()
        opt.subControls = QStyle.SC_SliderGroove         # the track, the red part, then the handle over them
        st.drawComplexControl(QStyle.CC_Slider, opt, p, self)
        gr = st.subControlRect(QStyle.CC_Slider, opt, QStyle.SC_SliderGroove, self)
        hl = st.subControlRect(QStyle.CC_Slider, opt, QStyle.SC_SliderHandle, self).width()
        x = gr.left() + hl / 2 + QStyle.sliderPositionFromValue(self.minimum(), self.maximum(), int(self.limit),
                                                                 max(gr.width() - hl, 1))
        th = min(gr.height(), 4)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(theme.ERR))
        p.drawRoundedRect(QRectF(x, gr.center().y() - th / 2 + 0.5, max(gr.right() - x, 0), th), th / 2, th / 2)
        opt.subControls = QStyle.SC_SliderHandle
        st.drawComplexControl(QStyle.CC_Slider, opt, p, self)
        p.end()


class FrequencyRow(QFrame):
    """Pressure / Velocity, the log slider, the value, the phase animation (Play, the phase while it plays), the
    drive. No marker buttons (VM round 8, V10: the Line tab's λ/4 or fb sets a line's frequency)."""
    viewChanged = Signal(str)
    frequencyChanged = Signal(float)
    phaseToggled = Signal(bool)

    PLAY_TIP = "One period at this frequency, slowed down. Right-click: speed"
    SLIDER_TIP = "Frequency, log scale. The Line tab follows"

    def __init__(self, parent):
        super().__init__(parent)
        self.setObjectName("hud")                        # a solid background over the 3D view (a see-through one
        self.setAutoFillBackground(True)                 # kept old text on Windows: "50 50.1 Hz")
        self.f0, self.f1 = 10.0, 500.0
        h = QHBoxLayout(self)
        h.setContentsMargins(8, 4, 8, 4)
        h.setSpacing(6)
        self.views = {}
        for key, text in (("pressure", "Pressure"), ("velocity", "Velocity")):
            b = QToolButton()
            b.setText(text)
            b.setCheckable(True)
            b.setAutoExclusive(True)
            b.clicked.connect(lambda _=False, key=key: self.viewChanged.emit(key))
            b.setToolTip("SPL along the paths" if key == "pressure" else "Peak air velocity along the paths")
            h.addWidget(b)
            self.views[key] = b
        from .slice_view import QUANTITIES, TIPS
        self.qty = QComboBox()                           # the section plot's quantity (in place of the two views)
        for key, text in QUANTITIES:
            self.qty.addItem(text, key)
            self.qty.setItemData(self.qty.count() - 1, TIPS[key], Qt.ToolTipRole)
        self.qty.setToolTip("Section plot: the quantity on the plane")
        self.qty.setVisible(False)
        h.addWidget(self.qty)
        self.slider = LimitSlider(Qt.Horizontal)
        self.slider.setRange(0, 1000)
        self.slider.setMinimumWidth(140)
        self.slider.setToolTip(self.SLIDER_TIP)
        self.f_limit = None
        self.slider.valueChanged.connect(self._slid)
        h.addWidget(self.slider, 1)
        self.value = QDoubleSpinBox()
        self.value.setDecimals(1)
        self.value.setSuffix(" Hz")
        self.value.setKeyboardTracking(False)
        self.value.setFixedWidth(84)
        self.value.valueChanged.connect(self._typed)
        h.addWidget(self.value)
        self.play = QToolButton()
        f_ = self.play.font()                            # a larger play button (VM 12.11 U6)
        f_.setPointSizeF(f_.pointSizeF() * 1.6)
        self.play.setFont(f_)
        self.play.setMinimumHeight(30)
        self.play.setText("⏸")
        wp = self.play.sizeHint().width()
        self.play.setText("▶")
        self.play.setFixedWidth(max(wp, self.play.sizeHint().width(), 40))   # the same size playing or paused
        self.play.setCheckable(True)
        self.play.setToolTip(self.PLAY_TIP)
        self.play.setContextMenuPolicy(Qt.CustomContextMenu)   # right-click: the speed (FieldView.show_speed_menu)
        self.play.toggled.connect(lambda on: (self.play.setText("⏸" if on else "▶"), self.phaseToggled.emit(on)))
        h.addWidget(self.play)
        self.phase = QLabel("φ 360°")                    # the phase while playing; its place kept when paused
        self.phase.setFixedWidth(self.phase.sizeHint().width() + 4)   # (Pause stays under the mouse)
        self.phase.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.phase.setToolTip("Phase within the period")
        sp = self.phase.sizePolicy()
        sp.setRetainSizeWhenHidden(True)
        self.phase.setSizePolicy(sp)
        self.phase.setVisible(False)
        h.addWidget(self.phase)
        self.drive = QDoubleSpinBox()                    # Results > Drive, edited here too (FieldView links them)
        self.drive.setRange(0.01, 1000.0)
        self.drive.setDecimals(2)
        self.drive.setSuffix(" V")
        self.drive.setKeyboardTracking(False)
        self.drive.setValue(2.83)
        self.drive.setFixedWidth(72)
        self.drive.setToolTip("Drive level, the same as Results > Drive")
        h.addWidget(self.drive)
        self.probe = QToolButton()                       # the section plot: probes and the cavity modes
        self.probe.setText("Probe")
        self.probe.setCheckable(True)
        self.probe.setToolTip("Click the plot: a probe, its SPL in Results > Probe. Right-click: remove the probes")
        self.probe.setContextMenuPolicy(Qt.CustomContextMenu)
        self.modes = QToolButton()
        self.modes.setText("Modes")
        self.modes.setToolTip("Resonances of the air in the Tier 2 spaces. Click a row to see its shape")
        self.plane = QToolButton()
        self.plane.setText("Plane")
        self.plane.setToolTip("Move the section plane with the section tool. Drag the arrow or type, then OK")
        for b in (self.plane, self.probe, self.modes):
            b.setVisible(False)
            h.addWidget(b)
        self._busy = False

    def set_section(self, on: bool):
        """The row of the section plot (its quantity, Probe, Modes) or of the paths (Pressure / Velocity)."""
        for b in self.views.values():
            b.setVisible(not on)
        for wd in (self.qty, self.plane, self.probe, self.modes):
            wd.setVisible(on)
        if not on and self.probe.isChecked():
            self.probe.setChecked(False)

    def set_phase(self, phase):
        """The phase readout (rad, or None: hidden)."""
        on = phase is not None
        if on:
            self.phase.setText(f"φ {round(float(np.degrees(phase))) % 360}°")
        if self.phase.isVisible() != on:
            self.phase.setVisible(on)

    def set_range(self, f0, f1):
        self.f0, self.f1 = float(f0), float(f1)
        self.value.blockSignals(True)
        self.value.setRange(self.f0, self.f1)
        self.value.blockSignals(False)

    def set_limit(self, f_lim):
        """The Tier 1 accuracy limit (Hz) or None: the track red above it."""
        self.f_limit = float(f_lim) if f_lim else None
        k = None
        if self.f_limit is not None and self.f0 < self.f_limit < self.f1:
            k = 1000 * np.log(self.f_limit / self.f0) / np.log(self.f1 / self.f0)
        tip = self.SLIDER_TIP
        if k is not None:
            tip += f". Red above the Tier 1 accuracy limit, {self.f_limit:.0f} Hz"
        self.slider.setToolTip(tip)
        if k != self.slider.limit:
            self.slider.limit = k
            self.slider.update()

    def set_frequency(self, f, emit=False):
        self._busy = True
        f = float(np.clip(f, self.f0, self.f1))
        self.slider.setValue(int(round(1000 * np.log(f / self.f0) / np.log(self.f1 / self.f0))))
        self.value.setValue(f)
        self._busy = False
        if emit:
            self.frequencyChanged.emit(f)

    def _slid(self, k):
        if self._busy:
            return
        f = self.f0 * (self.f1 / self.f0) ** (k / 1000)
        self._busy = True
        self.value.setValue(f)
        self._busy = False
        self.frequencyChanged.emit(f)

    def _typed(self, f):
        if not self._busy:
            self.set_frequency(f, emit=True)


class FieldView(QObject):
    """The controller: the view's mode (None, "pressure", "velocity"), the frequency, the key's range, the phase
    animation and its speed, the drive linked with Results > Drive."""

    def __init__(self, window):
        super().__init__(window)
        self.w = window
        self.mode = None
        self.f = None
        self.fixed_on = False
        self.fixed = {}                                  # (mode, "peak" / "instant") -> the kept range
        self.phase = None
        self.speed = 1.0                                 # cycles per PERIOD_S (Settings "anim_speed")
        self._cache = None                               # (key, field_complex)
        self._st_text = ""                               # the status text the field set last (cleared when stale)
        self._drawn = None                               # what the path actors show: (cache key, gain, range, ...)
        self.values = None                               # (tubes, balls) as drawn last, the frame's values
        self.speed_menu = None
        self.key = Key(window.view)
        self.row = FrequencyRow(window.view)
        for wd in (self.key, self.row):                  # placed by hand: the row above the view's tag (it sat on
            wd.setVisible(False)                         # it), the key at the bottom right
            window.view.overlays.append(wd)
        window.view.installEventFilter(self)
        self.row.viewChanged.connect(self.set_mode)
        self.row.frequencyChanged.connect(self.set_frequency)
        self.row.phaseToggled.connect(self._phase_toggled)
        self.row.play.customContextMenuRequested.connect(self.show_speed_menu)
        self.key.modeChanged.connect(self._fixed)
        self.timer = QTimer(window)
        self.timer.setInterval(FRAME_MS)
        self.timer.timeout.connect(self._tick)
        self.clock = QElapsedTimer()
        self._phase0 = 0.0
        r = window.results
        r.line_f.valueChanged.connect(lambda f: self.mode and abs(f - (self.f or 0)) > 0.05 and self.set_frequency(f))
        r.drive.valueChanged.connect(self._header_drive)  # one drive: the header's and the bar's
        self.row.drive.valueChanged.connect(self._bar_drive)
        r.drive.installEventFilter(self)                 # its enabled state too
        self._sync_drive()
        if hasattr(r, "show3d"):                         # the Line tab's Show in 3D view, with its View
            r.show3d.toggled.connect(lambda on: self.set_mode(self._line_view() if on else None))
            r.line_view.currentIndexChanged.connect(lambda _i: r.show3d.isChecked() and self.mode != self._line_view()
                                                    and self.set_mode(self._line_view()))
        window.view.field_hook = self.draw
        window.view.export_hook = self.paint_export      # Results > Image: the key in the saved image
        from .slice_view import SliceView
        self.slice = SliceView(self)                     # the section plot (mode "section", design section 6)
        self.picked_f = None                             # a frequency clicked on a plot with no field shown
        self.row.qty.currentIndexChanged.connect(self._quantity)
        self.row.probe.toggled.connect(self.slice.set_probe_mode)
        self.row.probe.customContextMenuRequested.connect(self._probe_menu)
        self.row.modes.clicked.connect(self.slice.show_modes)
        self.row.plane.clicked.connect(self.slice.edit_plane)
        window.view.sectionChanged.connect(self.slice.plane_moved)
        window.view.userSectionChanged.connect(self._section_user)

    def eventFilter(self, obj, ev):
        if "w" not in self.__dict__:                     # B-215: its state gone, the event passed on
            return False
        if obj is self.w.results.drive:
            if ev.type() == QEvent.EnabledChange:
                self.row.drive.setEnabled(obj.isEnabled())
            return False
        if ev.type() in (QEvent.Resize, QEvent.Show, QEvent.LayoutRequest):
            self._place()
        return False

    def _place(self):
        """The frequency row at the bottom (clear of the axes, the tag hidden meanwhile); the key at the bottom right,
        above the row where the row reaches under it."""
        v = self.w.view
        W, H = v.width(), v.height()
        self.row.adjustSize()
        rw = min(self.row.sizeHint().width(), max(240, W - 120))   # clear of the axes (bottom left)
        self.row.resize(rw, self.row.sizeHint().height())
        x = max(110, min((W - rw) // 2, W - 10 - rw))
        self.row.move(x, max(0, H - self.row.height() - 10))
        ky = H - self.key.height() - 10                  # the key at the bottom right; above the row where the row
        if self.row.isVisible() and x + rw > W - self.key.width() - 18:   # reaches under it (it covered the key's
            ky = self.row.y() - self.key.height() - 8                       # lower values)
        self.key.move(max(0, W - self.key.width() - 10), max(0, ky))
        on = self.row.isVisible()                        # the row takes the bottom edge: the view's tag (the
        if getattr(self, "_tag_hidden", None) != on:     # display mode, bottom left) waits until it closes
            v.tag.setVisible(not on)
            self._tag_hidden = on


    # ---- state ------------------------------------------------------------------------------------
    def available(self) -> str:
        """Why the field cannot be drawn ("" when it can)."""
        w = self.w
        if self.mode == "section":
            return self.slice.available()
        if getattr(w, "tier1_result", None) is None or getattr(w, "tier1_model", None) is None:
            return "Run Analysis first. The field comes from its result."
        m = w.tier1_model                                # B-276: a space the stored FEM covers has no Tier 1 line
        if not m.lines and not any(x.info.get("tier2") for x in m.regions.values()):   # (B-189), its FEM field draws
            return "No lines or ports in this model."
        return ""

    def _line_view(self):
        return "velocity" if self.w.results.line_view.currentText() == "Velocity" else "pressure"

    def _sync_line_tab(self):
        r = self.w.results
        on = self.mode in ("pressure", "velocity")
        if hasattr(r, "show3d") and r.show3d.isChecked() != on:
            r.show3d.blockSignals(True)
            r.show3d.setChecked(on)
            r.show3d.blockSignals(False)

    def _hide(self):
        """The key and the row hidden, the animation stopped, the Paths drop-down on Lines."""
        self._phase_toggled(False)
        self.row.play.setChecked(False)
        for wd in (self.key, self.row):
            wd.setVisible(False)
        self._place()
        self.w.view.set_field_menu(None)
        self._marker(None)

    def _marker(self, f):
        """The shown frequency as a line on the SPL and Impedance plots (None: removed)."""
        m = getattr(self.w.results, "set_field_marker", None)
        if m is not None:
            m(f)

    def _action(self, on: bool):
        a = getattr(self.w, "actions", {}).get("section_plot")
        if a is not None and a.isChecked() != on:
            a.blockSignals(True)
            a.setChecked(on)
            a.blockSignals(False)

    def _leave_section(self):
        """The section plot closed (another view of the field, or none): its actor, probes' marks and Probe mode."""
        self.slice.end_shape()
        self.slice.clear()
        self.slice.release()                             # (the cuts' point matrices: tens of MB on a large mesh)
        self.row.set_section(False)
        self._action(False)
        self.w.view.render()

    def _open_section(self):
        """Results > Section plot: the FEM field on the section plane (the section tool opens when the section is
        off; its plane can be moved at any time)."""
        w = self.w
        prev = self.mode
        self.mode = "section"
        why = self.slice.available()
        if why:
            self.mode = prev if prev != "section" else None
            self._action(False)
            w.st_main.setText(why)
            self._log_once(why)
            return
        if prev in ("pressure", "velocity"):             # one coloured result at a time: the paths as lines
            w.view.set_field_menu(None)
            if w.view.paths_on:
                self.mode = None
                w.show_paths(True)
                self.mode = "section"
        QTimer.singleShot(0, self._sync_line_tab)
        r = w.tier1_result
        self.row.set_range(r.f[0], r.f[-1])
        picked, self.picked_f = self.picked_f, None
        if picked is not None:                           # a frequency clicked on SPL / Impedance before
            self.f = float(np.clip(picked, r.f[0], r.f[-1]))
        elif self.f is None or prev != "section":
            self.f = float(np.clip(w.results.line_f.value(), r.f[0], r.f[-1]))
        self.row.set_frequency(self.f)
        self.row.set_section(True)
        self._action(True)
        if not w.view.section["enabled"]:                # the plane: the section tool (OK keeps it, Esc cancels)
            w.view.open_section_tool()
        self.draw()
        self.row.setVisible(True)
        self.row.raise_()
        self.key.raise_()
        self._place()

    def _section_user(self, what):
        """The user's section: off (or cancelled to off) closes the section plot."""
        if self.mode == "section" and not self.w.view.section["enabled"]:
            self.set_mode(None)
            self.w.st_main.setText("Section plot closed: the section is off")

    def _quantity(self, _i):
        from .slice_view import INSTANT
        self.slice.what = self.row.qty.currentData() or "spl"
        self.slice.end_shape()
        pv = getattr(self.w.results, "probe_view_changed", None)
        if pv is not None:                               # Results > Probe in the plot's quantity (B-362)
            pv()
        self.row.play.setEnabled(self.slice.what in INSTANT)
        if self.slice.what not in INSTANT and self.row.play.isChecked():
            self.row.play.setChecked(False)
        if self.mode == "section":
            self.draw()

    def picked(self, f):
        """A click on the SPL or Impedance plot (results.frequencyPicked): the shown field at that frequency; with no
        field shown, the frequency is kept for Results > Section plot and said in the status bar."""
        if self.mode:
            self.set_frequency(f)
            return
        self.picked_f = float(f)
        self.w.st_main.setText(f"{f:.1f} Hz picked. Results > Section plot opens at it.")

    def _probe_menu(self, pos):
        m = QMenu(self.w)
        for p in self.slice.probes:
            m.addAction(f"Remove {p['label']} in {p['space']}", lambda lab=p["label"]: self.slice.remove_probe(lab))
        if self.slice.probes:
            m.addSeparator()
        a = m.addAction(f"Remove all {len(self.slice.probes)} probes" if len(self.slice.probes) > 1 else
                        "Remove all probes", self.slice.clear_probes)
        a.setEnabled(bool(self.slice.probes))
        self._pmenu = m
        m.popup(self.row.probe.mapToGlobal(pos))
        return m

    def set_mode(self, mode):
        """None: the paths as lines; "pressure" / "velocity": coloured; "section": the section plot (the Tier 2 FEM
        field on the section plane). Opening, the field takes the Line tab's frequency (a field closed at 36 Hz
        opened again at 36 Hz with the Line tab at 100 Hz)."""
        if self.mode == "section" and (mode or None) != "section":
            self._leave_section()
        if mode == "section":
            return self._open_section()
        opening = self.mode is None
        self.mode = mode or None
        QTimer.singleShot(0, self._sync_line_tab)
        why = self.available() if self.mode else ""
        if self.mode is None or why:
            self.mode = None
            self._hide()                                 # (no result: the row and key of a model before go too)
            if why:
                self.w.st_main.setText(why)
                self._log_once("Nothing to colour along the paths. " + why)
            elif self.w.view.paths_on:
                self.w.show_paths(True)
            return
        w = self.w
        if w.paths is None:                              # the run's own centrelines
            from ..engine.paths import with_model
            w.paths = with_model(None, w.build, w.definition, w.tier1_model)
        r = w.tier1_result
        self.row.set_range(r.f[0], r.f[-1])
        if self.f is None or opening:                    # the Line tab's frequency (its line's λ/4, fb or typed)
            self.f = float(np.clip(w.results.line_f.value(), r.f[0], r.f[-1]))
        self.row.set_frequency(self.f)
        for k, b in self.row.views.items():
            b.setChecked(k == self.mode)
        self.w.view.set_field_menu(self.mode)
        if not w.view.paths_on:
            w.view.paths_on = True
            w.view.buttons["paths"].setChecked(True)
            w.show_paths(True)
        else:
            self.draw()
        if not self.mode:                                # nothing to colour: draw closed it and said why
            return
        for wd in (self.key, self.row):
            wd.setVisible(True)
            wd.raise_()
        self._place()

    def result_changed(self):
        """A new Tier 1 result (a re-run, Settings > Air): the slider's range follows the run, the frequency is
        clipped into it, the field drawn again (the row kept the first run's range and marks, VM round 8, V10)."""
        if not self.mode:
            return
        if self.available():
            self.set_mode(None)
            return
        if self.mode == "section":
            self.slice.draw_probe_tab()
        r = self.w.tier1_result
        self.row.set_range(r.f[0], r.f[-1])
        self.set_frequency(float(np.clip(self.f if self.f is not None else r.f[0], r.f[0], r.f[-1])))

    def reset(self):
        """A new model, project or geometry (import, Open, Replace geometry and its undo): the field closed, the
        animation stopped, Play off, the key and the row hidden, the view, frequency and Fixed range cleared (the
        old model's bar, key and running timer stayed, VM round 8, V14)."""
        self.timer.stop()
        self.phase = None
        pl = self.row.play
        pl.blockSignals(True)
        pl.setChecked(False)
        pl.setText("▶")
        pl.blockSignals(False)
        self.row.set_phase(None)
        self.mode = self.f = None
        self.fixed_on, self.fixed = False, {}
        fx = self.key.fixed
        fx.blockSignals(True)
        fx.setChecked(False)
        fx.setText("Auto")
        fx.blockSignals(False)
        self._cache = self._drawn = self.values = None
        self.slice.reset()
        self.row.set_section(False)
        self._action(False)
        self._marker(None)
        self.w._field_run_paths = None                   # the run's own centrelines (_run_paths) of the model before
        self.row.set_limit(None)
        for wd in (self.key, self.row):
            wd.setVisible(False)
        self._place()
        self.w.view.set_field_menu(None)
        self._sync_line_tab()

    def set_frequency(self, f):
        self.f = float(f)
        self.row.set_frequency(self.f)
        r = self.w.results
        if abs(r.line_f.value() - self.f) > 0.05:        # the Line tab at the same frequency
            r._line_typed = True
            r.line_f.setValue(self.f)
        if self.mode == "section":
            self.slice.end_shape()                       # a mode's shape: back to the field at a new frequency
        if self.mode:
            self.draw()

    def _fixed(self, on):
        """Fixed: the range shown is kept for this view; the other view of the quantity gets it converted."""
        self.fixed_on = bool(on)
        self.fixed = {(self.mode, self._kind()): (self.key.lo, self.key.hi)} if on and self.mode else {}
        self.draw()

    def _kind(self):
        return "peak" if self.phase is None else "instant"

    # ---- drive: Results > Drive, edited in the bar too ------------------------------------------------------
    def _sync_drive(self):
        """The bar's drive as the header's: the value and the enabled state."""
        hd, bd = self.w.results.drive, self.row.drive
        if abs(bd.value() - hd.value()) > 1e-9:
            bd.blockSignals(True)
            bd.setValue(hd.value())
            bd.blockSignals(False)
        bd.setEnabled(hd.isEnabled())

    def _header_drive(self, _v):
        self._sync_drive()
        if self.mode:
            self.draw()

    def _bar_drive(self, v):
        hd = self.w.results.drive
        if abs(hd.value() - v) > 1e-9:
            hd.setValue(v)                               # the header redraws the plots, then this view
        self._sync_drive()

    # ---- the phase animation ------------------------------------------------------------------------------
    def _phase_toggled(self, on):
        if on:
            self._phase0 = 0.0
            self.clock.start()
            self.phase = 0.0
            self.timer.start()
        else:
            self.timer.stop()
            self.phase = None
        self.row.set_phase(self.phase)
        if self.mode:
            self.draw()

    def period(self) -> float:
        """Seconds per cycle of the animation."""
        return PERIOD_S / self.speed

    def _phase_now(self) -> float:
        return (self._phase0 + 2 * np.pi * self.clock.elapsed() / 1000.0 / self.period()) % (2 * np.pi)

    def set_speed(self, speed, save=True):
        """The animation's speed (0.5, 1 or 2: cycles per 3 s); save: into the user's settings."""
        speed = float(speed) if float(speed) > 0 else 1.0
        if self.phase is not None and self.clock.isValid():   # playing: on from the phase shown
            self._phase0 = self._phase_now()
            self.clock.restart()
        self.speed = speed
        w = self.w
        if save and not (getattr(w, "_no_prompt", False) and "settings_file" not in vars(w)):
            from . import settings as S  # (tests leave the user's settings file alone)
            w.user_settings = {**(getattr(w, "user_settings", None) or {}), "anim_speed": speed}
            try:
                S.save(w.settings_file(), dict(anim_speed=speed))
            except OSError as ex:
                w.work.message(f"Settings not saved. {errors.reason(ex)}")

    def show_speed_menu(self, pos=None):
        """Right-click on Play: the speed."""
        if self.speed_menu is not None:                  # one menu at a time (each right-click left one behind)
            self.speed_menu.deleteLater()
        m = QMenu(self.w)                                # (the row is a native child window: no transient parent)
        for sp in SPEEDS:
            a = m.addAction(f"Speed {sp:g}×, {PERIOD_S / sp:g} s per cycle")
            a.setCheckable(True)
            a.setChecked(abs(sp - self.speed) < 1e-9)
            a.triggered.connect(lambda _=False, sp=sp: self.set_speed(sp))
        self.speed_menu = m
        m.popup(self.row.play.mapToGlobal(pos if pos is not None else QPoint(0, self.row.play.height())))
        return m

    def _tick(self):
        if self.phase is None or not self.mode or not self.w.view.isVisible():   # (a window closing: no render)
            return
        self.phase = self._phase_now()
        if not self._frame():
            self.draw()
            if self._drawn is None:                      # nothing shown (Paths off, an error): the animation stops
                self.row.play.setChecked(False)          # (it redrew the hidden field 25 times a second)

    # ---- drawing --------------------------------------------------------------------------------------
    def _complex(self):
        """field_complex at the current frequency and view, computed once per (frequency, view, result, paths)."""
        w = self.w
        r = w.tier1_result
        i = int(np.argmin(np.abs(r.f - (self.f or 50.0))))
        objs = (r, w.tier1_model, w.paths, getattr(w.paths, "network", None) if w.paths is not None else None,
                w.build, getattr(w, "_result_definition", None) or w.definition)
        if self._cache is not None:
            (o, ci, cv), c = self._cache
            if ci == i and cv == self.mode and len(o) == len(objs) and all(a is b for a, b in zip(o, objs)):
                return c
        c = field_complex(w, float(r.f[i]), self.mode)
        self._cache = ((objs, i, self.mode), c)          # (holds the objects: their ids stay theirs)
        return c

    def _range(self, c, tubes, balls, gain):
        """The key's range: Auto, Peak view from the values shown, Instant from the cycle's peak (the same for every
        frame); Fixed, the range kept for this view, else carried over from the other view, else the Auto one."""
        kind = self._kind()
        auto = auto_range(tubes, balls, self.mode) if kind == "peak" else \
            instant_range(cycle_peak(c, self.mode, gain), self.mode)
        if not self.fixed_on:
            return auto
        k = (self.mode, kind)
        if k not in self.fixed:
            other = self.fixed.get((self.mode, "instant" if kind == "peak" else "peak"))
            self.fixed[k] = convert_range(other, self.mode, kind) if other is not None else auto
        return self.fixed[k]

    def draw(self):
        """The coloured paths (called after the view draws the paths: the field replaces the lines), or the section
        plot."""
        shown_ = bool(self.mode) and (self.mode == "section" or self.w.view.paths_on) and not self.available()
        for wd in (self.key, self.row):
            wd.setVisible(shown_)
        self._place()
        self._drawn = None
        if not shown_:
            return
        if self.mode == "section":
            return self._draw_section()
        w = self.w
        gain = float(getattr(w.results, "gain", 1.0) or 1.0)
        try:
            c = self._complex()
        except Exception as ex:                          # noqa: BLE001 - said in the status bar
            w.st_main.setText(f"Pressure and velocity along the paths failed. {ex}")
            return
        why = self._no_path(c)
        src = self.source_text(c)
        text = " ".join(t for t in (why, src) if t)
        if not c["tubes"] and not any(b[2] is not None for b in c["balls"]):
            self._nothing(text or "No path to colour. Run Check paths.")   # (not a 0-0.5 key over an empty view)
            return
        if text:                                         # some lines drawn, these not; the FEM's spaces
            w.st_main.setText(text)
        elif self._st_text and w.st_main.text() == self._st_text:
            w.st_main.setText("Ready")                   # (a frequency outside the FEM range: not the last one's)
        self._st_text = text
        ph = self.phase is not None
        tubes, balls = derive(c, self.mode, gain, self.phase)
        lo, hi = self._range(c, tubes, balls, gain)
        cmap = CMAP_PHASE if ph else CMAP
        w.view.draw_field(tubes, balls, lo, hi, _cm(cmap), c["marks"])
        self._drawn = (self._cache[0], gain, lo, hi, self.mode)
        self.values = (tubes, balls)
        fi = c["f"]
        fl = w.results.f_lim()                           # N6: red above the Tier 1 accuracy limit
        self.row.set_limit(fl)
        why_lim = (w.results.meta.get("accuracy") or {}).get("reason", "")
        self.key.set(lo, hi, (PHASE_TITLES if ph else TITLES)[self.mode], cmap,
                     "○ flow joins" if self.mode == "velocity" and c["marks"] else "", w.results.above_limit(fi),
                     _limit_tip(fl, why_lim) if fl else "", source=f"{', '.join(c['fem'])}: Tier 2 FEM field" if c.get("fem") else "")
        self._place()
        self._sync_drive()
        self.row.set_phase(self.phase)
        self._marker(fi)
        if abs(fi - (self.f or fi)) > 0.05 and not self.row.value.hasFocus():
            self.row.set_frequency(fi)                   # the nearest computed frequency

    def _draw_section(self):
        """The section plot at the frequency, drive and phase; the key shows its quantity."""
        w = self.w
        try:
            res = self.slice.draw()
        except Exception as ex:                          # noqa: BLE001 - said in the status bar
            res = dict(why=f"Section plot: {type(ex).__name__}: {ex}")
        gain = float(getattr(w.results, "gain", 1.0) or 1.0)
        fi = res.get("f")
        if "why" in res:
            self.key.setVisible(False)
            w.st_main.setText(res["why"])
            self._st_text = res["why"]
            w.view.render()
        else:
            self.key.set(res["lo"], res["hi"], res["title"], res["cmap"], res["note"], "", "",
                         source=res["source"], note_tip=self.slice_tip())
            self._drawn = ("section", gain, res["lo"], res["hi"], self.mode)
            w.st_main.setText(res["text"])
            self._st_text = res["text"]
            self.row.set_limit(None)
            w.view.render()
        self._place()
        self._sync_drive()
        self.row.set_phase(self.phase)
        if fi is not None:
            self._marker(fi)
            if abs(fi - (self.f or fi)) > 0.05 and not self.row.value.hasFocus():
                self.row.set_frequency(fi)               # the nearest FEM frequency

    def slice_tip(self) -> str:
        from .slice_view import TIPS
        return TIPS.get(self.slice.what, "")

    @staticmethod
    def source_text(c) -> str:
        """'Air 1, Air 2: Tier 2 FEM field' for the spaces drawn from the FEM; for those in their FEM range without FEM
        values: 'Air 1: FEM field not kept, not drawn; Air 2: FEM field not kept, terminal mean' (a chamber), and
        where to get the field back."""
        out = []
        if c.get("fem"):
            out.append(f"{', '.join(c['fem'])}: Tier 2 FEM field")
        groups = {}
        for n, (why, how) in (c.get("nofem") or {}).items():
            groups.setdefault(f"{why}, {how}", []).append(n)
        out += [f"{', '.join(ns)}: {t}" for t, ns in groups.items()]
        if c.get("fem_missing"):
            out.append(FIELD_KEPT[:-1])
        return " ".join(f"{t}." for t in out)

    def _no_path(self, c) -> str:
        """'Port 1: no path, run Check paths' for the Tier 1 lines the field could draw nowhere, or ""."""
        names = [self.w.results.line_label(ln) for ln in c.get("nopath") or []]
        names = [n[:-len(" (line)")] if n.endswith(" (line)") else n for n in names]
        return f"{', '.join(names)}: no path. Run Check paths." if names else ""

    def _nothing(self, why):
        """Nothing to colour: the field closed, the reason in the status bar and the log."""
        self.mode = None
        self._hide()
        QTimer.singleShot(0, self._sync_line_tab)
        self.w.st_main.setText(why)
        self._log_once("Nothing to colour along the paths. " + why)

    def _log_once(self, text):
        """A reason the field cannot be drawn into the Log once per state (B-167, VM 21.11: "The section plot needs a
        Tier 2 result" at every click): again only when the result shown, its model or the text changed."""
        w = self.w
        state = (text, id(getattr(w, "tier1_result", None)), id(getattr(w, "tier1_model", None)))
        if getattr(self, "_logged_why", None) != state:
            self._logged_why = state
            w.work.message(text)

    def _frame(self) -> bool:
        """One frame of the animation: the Instant values at the new phase written into the actors drawn (the key
        stays). False when they no longer show this field (the caller draws it all)."""
        d = self._drawn
        if self.mode == "section":
            from .slice_view import INSTANT
            if self.slice.what not in INSTANT or self.slice.shape is not None:
                return True                              # (static: Play is off for these)
            if d is None or not self.row.isVisible():
                return False
            ok = self.slice.frame()
            if ok:
                self.row.set_phase(self.phase)
            return ok
        if d is None or self._cache is None or self._cache[0] is not d[0] or not self.row.isVisible():
            return False
        gain = float(getattr(self.w.results, "gain", 1.0) or 1.0)
        if abs(gain - d[1]) > 1e-12 or d[4] != self.mode:
            return False
        tubes, balls = derive(self._cache[1], self.mode, gain, self.phase)
        if not self.w.view.update_field([t[1] for t in tubes], [b[2] for b in balls]):
            return False
        self.values = (tubes, balls)
        self.row.set_phase(self.phase)
        return True

    # ---- Results > Image ------------------------------------------------------------------------------
    def export_texts(self) -> tuple[str, str]:
        """The key's title and line in a saved image: 'Velocity, peak [m/s] · 62.4 Hz' (the computed frequency
        drawn); the drive, and the phase in the Instant view: '5.00 V · φ 90°'."""
        fi = self.slice.f if self.mode == "section" and self.slice.f is not None else \
            self._cache[1]["f"] if self._cache is not None else (self.f or 0.0)
        hd = self.w.results.drive
        line = [f"{hd.value():.2f} V"] if hd.isEnabled() else []
        if self.phase is not None:
            line.append(f"φ {round(float(np.degrees(self.phase))) % 360}°")
        return f"{self.key.title} · {fi:.1f} Hz", " · ".join(line)

    def export_rect(self, W, H) -> QRectF:
        """Where the key goes in a saved W x H (logical px) image of the view: the bottom right corner."""
        sz = self.key.export_size(*self.export_texts())
        return QRectF(W - sz.width() - 10, H - sz.height() - 10, sz.width(), sz.height())

    def paint_export(self, p, W, H) -> bool:
        """Results > Image: the key drawn by p into a W x H image of the view as on screen (Key.paint), with the
        frequency, the drive and the phase; no Auto / Fixed button. False when the field is not shown."""
        if not (self.mode and self.key.isVisibleTo(self.w.view) and self._drawn is not None):
            return False
        self.key.paint(p, self.export_rect(W, H), self.export_texts())
        return True


def _limit_tip(fl: float, why: str) -> str:
    """The key's tooltip above the Tier 1 limit: the limit, its reason when it fits in one tooltip line, and Tier 2."""
    tip = f"Tier 1 limit {fl:.0f} Hz. {why[:1].upper()}{why[1:].rstrip('.')}. Use Tier 2 here." if why else ""
    return tip if tip and len(tip) <= 90 else f"Above the Tier 1 accuracy limit, {fl:.0f} Hz. Use Tier 2 here."
