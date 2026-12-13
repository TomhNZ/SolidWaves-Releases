"""Results pane: SPL, impedance, excursion, air velocity, phase / group delay of a Tier 1 result, the Tier 0
indicators (text only), export.

Plots are matplotlib figures on Qt canvases (zoom / pan from the small toolbar, values under the cursor).
The drive level in the results bar scales every driver's voltage together; the network is linear, so the
response scales exactly and nothing is re-solved. Excursion and air velocity state the level at which Xmax or
the velocity limit is reached; "Max SPL" draws the SPL those two limits allow at each frequency. The Tier 0
(textbook, ideal box) curve can be drawn dotted for comparison, and the Tier 0 frequencies marked on the axis.
FRD and ZMA files are the plain text formats crossover tools read: frequency, magnitude (dB SPL or ohm),
phase (degrees), one line per frequency.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QBrush, QColor, QFont, QIcon
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox, QHBoxLayout, QHeaderView, QInputDialog, QLabel,
                               QLineEdit, QMenu, QPushButton, QToolButton,
                               QTableWidget, QTableWidgetItem, QTabWidget, QVBoxLayout, QWidget)

from . import errors
from ..engine.medium import spl
from .dialog_base import SnapSpin
from . import theme
from .dialog_base import place

BG, FG, GRID = "#26282c", "#c9ccd1", "#3a3d43"
KEY, SUM = "#2f3136", "#ffffff"                     # the key's background, the summed curve
COLOURS = ["#5aa9e6", "#f0ad4e", "#5cb85c", "#e06c6c", "#b48ead", "#88c0d0"]
T0 = "#bfc3ca"                                       # Tier 0 comparison curves (dotted)
FIELD_MARK = "#4fa3ff"                                # the 3D field's frequency on SPL and Impedance
KEPT = ["#d9a7e0", "#9fd3a0", "#e9e66b", "#8fb7e8", "#e8a0a0", "#c9c9c9"]   # kept results (dashed), no orange: phase


def default_palette(mode: str) -> dict:
    """The plots' curve colours as SolidWaves ships them for a theme (Settings > Colours lays the user's over them)."""
    pal = theme.LIGHT if mode == "light" else theme.DARK
    if mode == "light":                             # darker curves on white: every one readable against it
        return dict(COLOURS=["#1f6fd1", "#d17a00", "#2e8b3a", "#c0392b", "#7b4fa8", "#138a9c"], T0="#6b7280",
                    KEPT=["#a2479f", "#3c8a3e", "#8a8500", "#2f6db3", "#b83b3b", "#6b6b6b"],
                    SUM=pal["SUM"])
    return dict(COLOURS=["#5aa9e6", "#f0ad4e", "#5cb85c", "#e06c6c", "#b48ead", "#88c0d0"], T0="#bfc3ca",
                KEPT=["#d9a7e0", "#9fd3a0", "#e9e66b", "#8fb7e8", "#e8a0a0", "#c9c9c9"], SUM=pal["SUM"])


def _sync_palette():
    """The plot colours of the current theme (theme.set_mode calls it before the plots are drawn again)."""
    global BG, FG, GRID, KEY, SUM, COLOURS, T0, KEPT
    BG, FG, GRID, KEY, SUM = theme.PLOT_BG, theme.PLOT_FG, theme.PLOT_GRID, theme.PLOT_KEY, theme.SUM
    d = default_palette(theme.MODE)
    COLOURS, T0, KEPT = list(d["COLOURS"]), d["T0"], list(d["KEPT"])


theme.on_change(_sync_palette)


def _curve(k: int) -> dict:
    """Curve k's colour and its Settings > Colours slot as the line's gid (a right-click on its key entry edits it)."""
    return dict(color=COLOURS[k % len(COLOURS)], gid=f"plot_{k % len(COLOURS) + 1}")


def _sum() -> dict:
    return dict(color=SUM, gid="plot_sum")


EMPTY = "Run Analysis"                               # an empty plot (B-165, the user 21.11: not "Run Tier 1 (F5)")
AMBER, RED = "#f0ad4e", "#e06c6c"                    # accuracy bands: approaching / above the Tier 1 limit
OFF_AXIS = (0, 15, 30, 45, 60, 90)
LINE_TIER2 = "No line view for Tier 2 analysis. Select a Tier 1 air space or view section plots."   # B-363 (the
#                                                     user's words, 7.12): the Line tab's Area view of a line the FEM covers
VELOCITY_LIMIT = 17.0                                # m/s, about 5 % of c: port noise becomes audible above it


def _names_text(names) -> str:
    """'Driver 1-3, 7-9' for numbered names with one stem (sorted), else the names joined."""
    import re
    m = [re.fullmatch(r"(.*?)(\d+)", n) for n in names]
    if not all(m) or len({x.group(1) for x in m}) != 1:
        return ", ".join(names)
    stem, nums = m[0].group(1), sorted(int(x.group(2)) for x in m)
    runs, a = [], nums[0]
    for p_, q_ in zip(nums, nums[1:] + [None]):
        if q_ != p_ + 1:
            runs.append(f"{a}" if a == p_ else f"{a}-{p_}")
            a = q_
    return stem + ", ".join(runs)


RADIATOR_TIPS = {"Ports": "Each port's sound at the ear", "PRs": "Each passive radiator's sound at the ear",
                 "Mouths": "Each mouth's sound at the ear"}   # B-187: Show lists what radiates out of the cabinet


def radiator_kinds(r, ear, definition) -> dict:
    """B-187 (the user, 22.11): what radiates out of the cabinet at the ear, by kind: {"Drivers", "Ports", "PRs",
    "Mouths": [(name, label, curve)]} from the result's parts. A driver behind a mouth radiates through it: it is no
    part of its own. Kinds from the definition (the drivers, the passive radiators, the port ends' roles)."""
    out = {k: [] for k in ("Drivers", "Ports", "PRs", "Mouths")}
    parts = (getattr(r, "parts", None) or {}).get(ear) or {}
    drivers = {d.name for d in definition.of_kind("driver")} if definition is not None else set()
    prs = {d.name for d in definition.of_kind("passive_radiator")} if definition is not None else set()
    roles = definition.surface_roles() if definition is not None else {}
    for name, pp in parts.items():
        owner, _, side = name.partition(":")
        label = f"{owner} rear" if side == "rear" else owner if side else name
        kind = ("Drivers" if owner in drivers and side else "PRs" if owner in prs and side else
                "Ports" if roles.get(name) == "port end" else "Drivers" if side and not definition else "Mouths")
        if kind == "Ports" and definition is not None:   # a port's end: named after its port
            label = definition.owner(name) or name
        out[kind].append((name, label, np.asarray(pp, complex)))
    return out


def same_curve_tip(names, output: str) -> str:
    """The tooltip of a Show > Drivers entry: "Driver 1, 2 and 3 have the same curve on Out 2."; "" for one driver
    (its label says it all). Five or more: "Drivers 1-9 have ..." (a tooltip stays short)."""
    names = list(names)
    if len(names) < 2:
        return ""
    import re
    m = [re.fullmatch(r"(.*?) ?(\d+)", n) for n in names]
    if len(names) >= 5:
        from ..engine.tier1 import short_names
        who = short_names(names, plural=True)
    elif all(m) and len({x.group(1) for x in m}) == 1:
        nums = [x.group(2) for x in sorted(m, key=lambda x: int(x.group(2)))]
        who = f"{m[0].group(1)} {', '.join(nums[:-1])} and {nums[-1]}"
    else:
        who = ", ".join(names[:-1]) + f" and {names[-1]}"
    return f"{who} have the same curve on {output}."


def _canvas():
    import matplotlib
    matplotlib.use("QtAgg")
    from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
    from matplotlib.figure import Figure
    fig = Figure(figsize=(6, 3), dpi=100, facecolor=BG, layout="constrained")
    canvas = FigureCanvasQTAgg(fig)
    bar = NavigationToolbar2QT(canvas, None)
    bar.setIconSize(bar.iconSize() * 0.8)
    return fig, canvas, bar


def _hz(x, _pos=None) -> str:
    """A frequency tick as a plain number: 20, 50, 100, 1k, 2k (no 10^2)."""
    return f"{x / 1000:g}k" if x >= 1000 else f"{x:g}"


def plain(v: float) -> str:
    """A value with 3 significant digits in plain notation (1590, 0.00123; never 1.59e+03)."""
    return np.format_float_positional(float(v), precision=3, unique=False, fractional=False, trim="-")


def freq_ticks(lo: float, hi: float) -> list[float]:
    """The labelled frequencies between lo and hi: 1, 2, 5 per decade over a wide range; every 1-9 per decade when
    fewer than 3 of those are in view; below that plain steps of 1, 2 or 5 times a power of ten (B-129: a zoom to
    35-58 Hz showed one number). At least 3 in view."""
    lo, hi = sorted((float(lo), float(hi)))
    lo = max(lo, 1e-9)
    if not np.isfinite(hi) or hi <= lo:
        return []
    eps = 1e-9 * hi
    decades = 10.0 ** np.arange(np.floor(np.log10(lo)), np.ceil(np.log10(hi)) + 1)
    out = []
    for digits in ((1, 2, 5), tuple(range(1, 10))):
        out = [float(d * m) for m in decades for d in digits if lo - eps <= d * m <= hi + eps]
        if len(out) >= 3:
            return out
    k0 = int(np.floor(np.log10(hi - lo)))
    for k in range(k0, k0 - 4, -1):
        for d in (5, 2, 1):
            step = d * 10.0 ** k
            t = np.arange(np.ceil((lo - eps) / step), np.floor((hi + eps) / step) + 1) * step
            if len(t) >= 3:
                return [float(x) for x in np.round(t, 9 - k)]
    return out


def _freq_locator():
    from matplotlib.ticker import Locator

    class FreqLocator(Locator):
        def __call__(self):
            return self.tick_values(*self.axis.get_view_interval())

        def tick_values(self, vmin, vmax):
            return freq_ticks(vmin, vmax)
    return FreqLocator()


def _style(ax, ylabel, xlabel="Frequency [Hz]"):
    from matplotlib.ticker import FuncFormatter, NullFormatter
    ax.set_facecolor(BG)
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(_freq_locator())
    ax.xaxis.set_major_formatter(FuncFormatter(_hz))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.grid(True, which="both", color=GRID, lw=0.6)
    ax.tick_params(colors=FG, labelsize=8)
    for sp in ax.spines.values():
        sp.set_color(GRID)
    ax.set_xlabel(xlabel, color=FG, fontsize=8)
    ax.set_ylabel(ylabel, color=FG, fontsize=8)


def _style_lin(ax, ylabel, xlabel):
    """Linear axes (time, position along a line) in the plots' style."""
    ax.set_facecolor(BG)
    ax.grid(True, color=GRID, lw=0.6)
    ax.tick_params(colors=FG, labelsize=8)
    for sp in ax.spines.values():
        sp.set_color(GRID)
    ax.set_xlabel(xlabel, color=FG, fontsize=8)
    ax.set_ylabel(ylabel, color=FG, fontsize=8)


def _unit(label: str) -> str:
    lab = label.split(" [")
    return lab[1].rstrip("]") if len(lab) > 1 else ""


def _legend_key(ax) -> tuple:
    """Which plot of a tab a key belongs to: the axes' place and its level label (Phase and Group delay share a tab)."""
    try:
        k = ax.figure.axes.index(ax)
    except ValueError:
        k = 0
    return k, ax.get_ylabel()


def _legend_clamp(leg, ax, tab=None):
    """A dragged key kept whole inside its plot (VM 11.11 R8: dragged off the plot it squeezed the plot by 57 %) and
    its top left corner remembered by the tab, so a redraw puts it back there."""
    try:
        r = ax.figure.canvas.get_renderer()
        lb, ab = leg.get_window_extent(r), ax.get_window_extent(r)
    except Exception:                                    # noqa: BLE001 - nothing drawn yet
        return
    if ab.width <= 0 or ab.height <= 0:
        return
    wf, hf = min(lb.width / ab.width, 1.0), min(lb.height / ab.height, 1.0)
    loc = leg._loc if isinstance(leg._loc, tuple) else ((lb.x0 - ab.x0) / ab.width, (lb.y0 - ab.y0) / ab.height)
    x = float(np.clip(loc[0], 0.0, 1.0 - wf))
    y = float(np.clip(loc[1], 0.0, 1.0 - hf))
    leg.set_bbox_to_anchor(None)
    leg._loc = (x, y)
    if tab is not None:
        tab.leg_pos[_legend_key(ax)] = (x, y + hf)


def _slots(keys) -> int:
    """The colour slots driver_keys' entries take."""
    return len({k[0] for k in keys})


def _legend(ax, *more, outside=False, **kw):
    """The legend of `ax` with the curves of twin axes (`more`, e.g. the impedance phase on its right axis): inside
    the plot, at the top left by default (VM 11.11 R8), the plot the pane's full width, whatever the number of curves.
    Many curves: a smaller font. It can be dragged inside the plot: never out of it, not counted by the layout (the
    plot keeps its size), and it stays where it was put across redraws of the tab. `outside` is kept for the
    callers; it no longer moves the key."""
    h, lab = ax.get_legend_handles_labels()
    for a in more:
        h2, l2 = a.get_legend_handles_labels()
        h, lab = h + h2, lab + l2
    seen, keep = set(), []                               # B-327: curves of one key (equal drivers) once, by its label
    for hd, lb in zip(h, lab):
        key = getattr(hd, "_swv_key", None)
        if key is None or key not in seen:
            seen.add(key)
            keep.append((hd, getattr(hd, "_swv_keylab", None) or lb))
    h, lab = [k[0] for k in keep], [k[1] for k in keep]
    if h:
        kw.setdefault("fontsize", 7 if len(h) < 6 else 6)
        tab = getattr(ax.figure, "_swv_tab", None)
        pos = tab.leg_pos.get(_legend_key(ax)) if tab is not None else None
        if pos is not None:                              # where the user put it: its top left corner
            kw.update(loc="upper left", bbox_to_anchor=pos, bbox_transform=ax.transAxes, borderaxespad=0.0)
        else:
            kw.setdefault("loc", "upper left")
        leg = ax.legend(h, lab, facecolor=KEY, edgecolor=GRID, labelcolor=FG, **kw)
        leg.get_frame().set_alpha(0.6)                   # B-327: the curves show through (0.9 hid them)
        leg.set_in_layout(False)                         # inside the plot: the layout never makes room for it
        drag = leg.set_draggable(True)
        done = drag.finalize_offset

        def finalize(done=done, leg=leg, ax=ax, tab=tab):
            done()
            _legend_clamp(leg, ax, tab)
            ax.figure.canvas.draw_idle()
        drag.finalize_offset = finalize
        leg._swv_src = list(h)                          # each entry's curve (its gid: the colour slot)
        for txt, hd in zip(leg.get_texts(), h):         # a curve's note (a group's members) on its key entry
            if getattr(hd, "_swv_tip", ""):
                txt._swv_tip = hd._swv_tip
        return leg


from ..engine.wiring import LOW_LOAD  # noqa: E402 - an amplifier load below this [ohm] is flagged


def _note(ax, text, y=0.95, color=None):
    """A note to a plot, under it at the left on the axis label's line (never over the curves); stacked when there
    are several. y = 0.5: a message in the middle of an empty plot. color: a warning's colour (theme.ERR)."""
    if y == 0.5:
        ax.annotate(text, xy=(0.01, y), xycoords="axes fraction", color=color or FG, fontsize=7, va="top")
        return
    n = sum(1 for t in ax.texts if getattr(t, "_swv_note", False))
    a = ax.annotate(text, xy=(0.0, 0.0), xycoords="axes fraction", xytext=(-28, -22 - 10 * n),
                    textcoords="offset points", color=color or theme.TXT2, fontsize=7, va="top", ha="left",
                    annotation_clip=False)
    a._swv_note = True
    return a


SMOOTHING = (0, 48, 24, 12, 6, 3)                    # the SPL plot's smoothing: 1/n octave, 0 none


def smoothing_text(n: int) -> str:
    """'1/6 oct smoothing' (the note in the plot and in the exported title), '' for none."""
    return f"1/{n} oct smoothing" if n else ""


# ---- B-230: a one-driver result keeps no copy of its driver's own solution -------------------------------------------
def units_from_result(r, driver: str, V) -> dict:
    """The own solution of the only driver of result r (Tier1Units.units[driver]), from the result and the drive
    voltage V over f it was weighted with: each field of the result over V. With one driver the result is V times
    that solution (Tier1Units.combine), and the impedance is 1 / Y."""
    V = np.asarray(V, complex)
    with np.errstate(divide="ignore", invalid="ignore"):
        def per(x):
            return np.asarray(x) / V
        lines = {ln: {k: (per(x) if k.startswith(("U_", "p_")) else x) for k, x in o.items()}
                 for ln, o in (r.lines or {}).items()}
        return dict(i={driver: 1 / np.asarray(r.Z[driver], complex)}, u={k: per(x) for k, x in r.u.items()},
                    parts={e: {k: per(x) for k, x in pp.items()} for e, pp in r.parts.items()},
                    p={e: per(x) for e, x in r.p.items()}, U={k: per(x) for k, x in r.U.items()}, lines=lines,
                    nodes={k: per(x) for k, x in (r.nodes or {}).items()})


def _same_tree(a, b, rtol: float = 1e-9) -> bool:
    """Two solutions equal: the same keys, the arrays within rtol of the largest value."""
    if isinstance(b, dict):
        return isinstance(a, dict) and set(a) == set(b) and all(_same_tree(a[k], b[k], rtol) for k in b)
    if isinstance(b, np.ndarray) or isinstance(a, np.ndarray):
        a, b = np.asarray(a), np.asarray(b)
        if a.shape != b.shape:
            return False
        if not np.issubdtype(b.dtype, np.number):
            return bool(np.array_equal(a, b))
        scale = float(np.max(np.abs(b))) if b.size else 0.0
        return bool(np.all(np.isfinite(a) == np.isfinite(b)) and
                    np.all(np.abs(np.nan_to_num(a - b)) <= rtol * max(scale, 1e-300)))
    return a == b


def lean_units(r, units):
    """B-230: what a one-driver result stores in place of its driver's own solution: dict(driver, V, E), V the drive
    over f (the result's cone velocity over the solution's). None when the result has several drivers, or when the
    solution does not follow from the result to 1e-9 (then the whole solution is stored, as before)."""
    if units is None or len(units.drivers) != 1:
        return None
    d = units.drivers[0]
    own = units.units.get(d) or {}
    try:
        with np.errstate(divide="ignore", invalid="ignore"):
            V = np.asarray(r.u[d], complex) / np.asarray(own["u"][d], complex)
        if not np.all(np.isfinite(V)) or not np.all(np.abs(V) > 0):
            return None
        if not _same_tree(units_from_result(r, d, V), own):
            return None
    except (KeyError, TypeError, ValueError, AttributeError):
        return None
    return dict(driver=d, V=V, E=dict(units.E))


def _enc(v, arrays: dict):
    """A result, its meta or a curve as JSON with the NumPy arrays apart (np.savez, no pickle). Raises TypeError for
    anything else (a Tier 1 network, a mesh)."""
    from ..engine.definition import Definition
    from ..engine.radiation import Mirror
    from ..engine.tier1 import Tier1Result
    if v is None or isinstance(v, (bool, str)):
        return v
    if isinstance(v, np.bool_):
        return bool(v)
    if isinstance(v, (int, float, np.integer, np.floating)):
        return v.item() if isinstance(v, np.generic) else v
    if isinstance(v, (complex, np.complexfloating)):
        return {"__c__": [float(v.real), float(v.imag)]}
    if isinstance(v, np.ndarray):
        if v.dtype == object:
            raise TypeError("object array")
        seen = getattr(arrays, "seen", None)             # (_Arrays: an array stored once, by its content)
        if seen is not None:
            import hashlib
            a = np.ascontiguousarray(v)
            h = (a.dtype.str, a.shape, hashlib.blake2b(a.view(np.uint8).reshape(-1) if a.size else b"",
                                                       digest_size=16).hexdigest())
            if h in seen:
                return {"__a__": seen[h]}
        key = f"a{len(arrays)}"
        arrays[key] = v
        if seen is not None:
            seen[h] = key
        return {"__a__": key}
    if isinstance(v, dict):
        return {"__d__": [[_enc(k, arrays), _enc(x, arrays)] for k, x in v.items()]}
    if isinstance(v, (list, tuple)):
        out = [_enc(x, arrays) for x in v]
        return out if isinstance(v, list) else {"__t__": out}
    if isinstance(v, Tier1Result):
        from dataclasses import fields
        d = {f.name: _enc(getattr(v, f.name), arrays) for f in fields(v)}
        sig = getattr(v, "signal", None)
        out = {"__t1__": d, "signal": _enc(sig, arrays) if sig is not None else None}
        units = getattr(v, "units", None)                # B-219: each driver's own solution, for a chain edit
        lean = lean_units(v, units)
        if lean is not None:                             # B-230: one driver, its drive only. An earlier build reads
            out["units_v"] = _enc(lean, arrays)          # no units, and Run updates a chain edit there
        elif units is not None:
            out["units"] = _enc(units, arrays)
        return out
    from ..engine.tier1 import Tier1Units
    if isinstance(v, Tier1Units):
        return {"__units__": dict(f=_enc(v.f, arrays), drivers=list(v.drivers), units=_enc(v.units, arrays),
                                  E=_enc(v.E, arrays))}
    if isinstance(v, Definition):
        return {"__def__": v.to_dict()}
    if isinstance(v, Mirror):
        return {"__mirror__": [int(v.axis), float(v.value)]}
    raise TypeError(type(v).__name__)


class _Arrays(dict):
    """The arrays of one store, each stored once by its content (7.12: every run is a row, so the shown result's meta
    and its row's meta hold the same curves)."""

    def __init__(self):
        super().__init__()
        self.seen = {}


def _dec(v, arrays: dict):
    """The inverse of _enc."""
    if isinstance(v, list):
        return [_dec(x, arrays) for x in v]
    if not isinstance(v, dict):
        return v
    if "__a__" in v:
        return np.asarray(arrays[v["__a__"]])
    if "__c__" in v:
        return complex(*v["__c__"])
    if "__d__" in v:
        return {_key(_dec(k, arrays)): _dec(x, arrays) for k, x in v["__d__"]}
    if "__t__" in v:
        return tuple(_dec(x, arrays) for x in v["__t__"])
    if "__t1__" in v:
        from ..engine.tier1 import Tier1Result
        r = Tier1Result(**{k: _dec(x, arrays) for k, x in v["__t1__"].items()})
        if v.get("signal") is not None:
            r.signal = _dec(v["signal"], arrays)
        if v.get("units") is not None:                   # (projects saved before 3.12 hold it for one driver too)
            r.units = _dec(v["units"], arrays)
        elif v.get("units_v") is not None:               # B-230: rebuilt from the result and its drive
            from ..engine.tier1 import Tier1Units
            lean = _dec(v["units_v"], arrays)
            d = lean["driver"]
            r.units = Tier1Units(r.f, [d], {d: units_from_result(r, d, lean["V"])}, dict(lean["E"]))
        return r
    if "__units__" in v:
        from ..engine.tier1 import Tier1Units
        u = v["__units__"]
        return Tier1Units(_dec(u["f"], arrays), list(u["drivers"]), _dec(u["units"], arrays), _dec(u["E"], arrays))
    if "__def__" in v:
        from ..engine.definition import Definition
        return Definition.from_dict(v["__def__"])
    if "__mirror__" in v:
        from ..engine.radiation import Mirror
        return Mirror(axis=int(v["__mirror__"][0]), value=float(v["__mirror__"][1]))
    return {k: _dec(x, arrays) for k, x in v.items()}


def _key(k):
    """A dictionary key back from JSON: a list (a tuple key) as a tuple."""
    return tuple(_key(x) for x in k) if isinstance(k, list) else k


# ---- B-238: the accuracy band from a Tier 2 result of the same model ------------------------------------------------
def run_kind(meta: dict) -> str:
    """"tier1", "whole" (Tier 2 of all air spaces) or "space" (Tier 2 per space) of a result's meta: its analysis
    details, else its label (as analysis_tab.analysis_info for a result without its model)."""
    k = ((meta or {}).get("analysis") or {}).get("kind")
    if k:
        return k
    label = (meta or {}).get("label", "") or ""
    if label.startswith("Tier 2: all air spaces"):
        return "whole"
    return "space" if " · Tier 2: " in label and "not used" not in label else "tier1"


def fem_range(meta: dict):
    """(lo, hi) of the FEM of a Tier 2 result, Hz: its analysis details, else its label "Tier 2: all air spaces
    18-500 Hz"."""
    import re
    fem = ((meta or {}).get("analysis") or {}).get("fem")
    if fem:
        return float(fem[0]), float(fem[1])
    m = re.search(r"all air spaces (\d+(?:\.\d+)?)-(\d+(?:\.\d+)?) Hz", (meta or {}).get("label", "") or "")
    return (float(m.group(1)), float(m.group(2))) if m else None


def _definition_key(d) -> str | None:
    import json
    if d is None:
        return None
    dd = d.to_dict() if hasattr(d, "to_dict") else dict(d)
    dd.pop("signal", None)                               # (the chain changes the drive, not the model)
    return json.dumps(dd, sort_keys=True, default=float)


def _same_model(a: dict, b: dict) -> bool:
    """Two results' metas of the same model: the same definition apart from the signal chain, the same air."""
    ka, kb = _definition_key(a.get("definition")), _definition_key(b.get("definition"))
    if ka is None or ka != kb:
        return False
    ra, rb = a.get("air"), b.get("air")
    return ra is None or rb is None or bool(np.allclose(np.asarray(ra, float), np.asarray(rb, float), rtol=1e-9))


def band_text(acc: dict, fl: float, fem: bool = False) -> tuple[str, str]:
    """(label, tooltip) of the red band above the accuracy limit fl. The label short, the limit's kind and its
    frequency: "Folds 157 Hz" (B-331, the user 3.12). What it means and why: the tooltip. fem: a Tier 2 result of all
    air spaces, a radiation limit is named so."""
    from ..engine.tier1 import FOLD_DEV
    t2 = acc.get("tier2") or {}
    upto = t2.get("f") or (t2.get("checked") or (0.0, 0.0))[1]
    within = (f"Tier 1 is within {t2.get('dev', 0.0) * 100:.1f} % of Tier 2 up to {upto:.0f} Hz."
              if t2.get("n") else "")
    from ..engine.tier_check import RADIATION
    if acc.get("all_fem") or (fem and acc.get("reason", "").startswith(RADIATION)):
        return (f"Radiation limit {fl:.0f} Hz",
                "The inside is FEM. The radiation to the outside is Tier 1, valid below this limit")
    if acc.get("radiation"):
        return f"Radiation limit {fl:.0f} Hz", (within + " The radiation outside is Tier 1 in both.").strip()
    if acc.get("kind") == "tier2":
        w = t2.get("worst")
        if w is None:
            return f"Tier 2 checked to {fl:.0f} Hz", within
        if w.get("f1") is not None and w.get("f2") is not None:
            dev = abs(w["dev"]) * 100
            return (f"Tier 1 {dev:.1f} % off Tier 2 from {fl:.0f} Hz",
                    " ".join(t for t in (within, f"Above {fl:.0f} Hz a feature differs by {dev:.1f} %.") if t))
        return f"Tier 1 off Tier 2 from {fl:.0f} Hz", (within + " A peak or dip there has no Tier 2 match.").strip()
    if acc.get("kind") == "folds":
        return (f"Folds {fl:.0f} Hz",
                f"Tier 1 may be {FOLD_DEV * 100:.0f} % off above {fl:.0f} Hz, where the line folds. Run Tier 2 to "
                "check. Its result then sets this limit.")
    return f"Accuracy limit {fl:.0f} Hz", "Tier 1 is less accurate above this frequency."


def smooth_octave(f, y, n: int):
    """y [dB] smoothed over a 1/n octave window as power: 10^(y/10) averaged on a moving window centred in log
    frequency, each point weighted by its share of the log-frequency axis (any grid: Tier 1, FRD, kept runs).
    Points that are not finite stay as they are; n = 0 returns y."""
    y = np.array(y, float)
    f = np.asarray(f, float)
    if not n or y.size < 3 or f.shape != y.shape:
        return y
    ok = np.flatnonzero(np.isfinite(f) & (f > 0) & np.isfinite(y))
    if ok.size < 3:
        return y
    idx = ok[np.argsort(f[ok], kind="stable")]
    lx, yy = np.log2(f[idx]), y[idx]
    top = float(yy.max())
    P = 10.0 ** ((yy - top) / 10.0)                  # <= 1: the sums keep their precision
    gap = np.diff(lx)
    wt = np.empty_like(lx)                           # each point's share of the axis (half the gaps either side)
    wt[1:-1] = (gap[:-1] + gap[1:]) / 2
    wt[0], wt[-1] = gap[0] / 2, gap[-1] / 2
    wt = np.maximum(wt, 1e-12)
    h = 0.5 / n
    lo = np.searchsorted(lx, lx - h, side="left")
    hi = np.searchsorted(lx, lx + h, side="right")
    C = np.concatenate(([0.0], np.cumsum(wt * P)))
    W = np.concatenate(([0.0], np.cumsum(wt)))
    avg = (C[hi] - C[lo]) / (W[hi] - W[lo])
    deep = np.flatnonzero(~(avg > 1e-9))             # far below the curve's top: summed directly (no cancellation)
    for i in deep:
        s = slice(lo[i], hi[i])
        avg[i] = float(np.sum(wt[s] * P[s]) / np.sum(wt[s]))
    out = y.copy()
    out[idx] = top + 10.0 * np.log10(np.maximum(avg, 1e-300))
    return out


class PlotTab(QWidget):
    """A plot without a toolbar row (audit D1): mouse wheel zooms the frequency axis at the cursor (Shift: the level
    axis), a drag pans, a double-click fits, the right mouse button opens the menu (fit, copy, save image, the tab's
    switches). The value under the cursor and the switches sit in the corner box beside the tabs."""

    def __init__(self, static: bool = False):
        super().__init__()
        self.static = static                         # a picture (a block tool's graph): no zoom, pan or menu
        self.fig, self.canvas, self.bar = _canvas()
        self.fig._swv_tab = self                     # _legend: the key's place in this tab
        self.leg_pos = {}                            # _legend_key -> the key's top left corner (axes fraction)
        self.bar.setVisible(False)
        v = QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(0)
        v.addWidget(self.canvas, 1)
        self.ctrl_box = QWidget()                    # the corner of the tab bar (ResultsPane) shows this tab's box
        top = QHBoxLayout(self.ctrl_box)
        top.setContentsMargins(0, 0, 4, 0)
        self.readout = QLabel("", self.canvas)       # the value under the cursor, on the plot's top right
        self.readout.setStyleSheet(f"color:{FG}; background: rgba(38,40,44,200); padding: 1px 4px;")
        self.readout.setAttribute(Qt.WA_TransparentForMouseEvents)
        self.readout.hide()
        self.controls = top                          # the tab's switches go here
        self.reset = None                            # what a fit does (the pane redraws the tab)
        self.menu_boxes = []                         # switches kept in a drop-down (SPL's Show), offered on right-click
        self.title = ""                              # drawn in exported images only (audit B3)
        self.curve_unit = ""                         # set (a block tool's graph: "dB"): the readout gives the curves'
                                                     # values at the cursor frequency, not the cursor's height
        self.colour_menu = None                      # (menu, slot, tab): 'Colour: Curve N' on a key entry
        self.on_click = None                         # (axes, x, y data, x, y px) of a left click that did not drag
        self._click = None
        self._drag = None
        self.view = None                             # the user's zoom / pan, kept across redraws of the same result
        evs = (("motion_notify_event", self._motion),) if static else (
            ("scroll_event", self._wheel), ("button_press_event", self._press),
            ("button_release_event", self._release), ("motion_notify_event", self._motion))
        for ev, fn in evs:
            self.canvas.mpl_connect(ev, fn)
        self._boxes = None                           # the labels' places on the canvas, found again after each draw
        self.canvas.mpl_connect("draw_event", lambda _ev: setattr(self, "_boxes", None))

    def clear(self):
        self.fig.clear()
        self.fig.set_facecolor(BG)                   # the theme of the moment (a switch redraws every tab)
        self.readout.setStyleSheet(f"color:{FG}; background: {KEY}; padding: 1px 4px;")

    def draw(self):
        for ax in self.fig.axes:                     # labels on the curves never take room from the plot (B-129);
            for a in ax.texts:                       # the notes under it do
                if not getattr(a, "_swv_note", False):
                    a.set_in_layout(False)
        self._apply_view()
        self.canvas.draw_idle()

    # ---- the user's zoom and pan, kept while the switches redraw the plot (B-130) ------------------------------
    def _hold_view(self):
        """The axes' ranges after a wheel zoom or a drag: a redraw of the same result (a Show switch, Drive, a kept
        run) keeps them. Fit (double-click) and a new result drop them."""
        self.view = {i: (ax.get_xlabel(), ax.get_xscale(), ax.get_xlim(), ax.get_ylabel(), ax.get_ylim())
                     for i, ax in enumerate(self.fig.axes) if self._cartesian(ax)}

    def _apply_view(self):
        """The held ranges on the axes drawn anew, each only where the axis shows the same quantity (Phase and Group
        delay share a tab, Impulse and Spectral decay too)."""
        if not self.view:
            return
        for i, ax in enumerate(self.fig.axes):
            v = self.view.get(i)
            if v is None or not self._cartesian(ax):
                continue
            xlab, xsc, xl, ylab, yl = v
            if ax.get_xlabel() == xlab and ax.get_xscale() == xsc:
                ax.set_xlim(*xl)
            if ax.get_ylabel() == ylab:
                ax.set_ylim(*yl)

    def placeholder(self, text):
        """An empty plot with one line in the middle (no result yet)."""
        self.clear()
        self.fig.text(0.5, 0.5, text, color=theme.TXT2, ha="center", va="center", fontsize=10)
        self.canvas.draw_idle()

    # ---- the mouse -----------------------------------------------------------------------------
    @staticmethod
    def _cartesian(ax):
        return ax is not None and ax.name != "polar"

    @staticmethod
    def _clamp_x(ax, lo, hi):
        """The frequency axis kept on the computed range (VM 02.11.26: a pan far left drew an empty axis down to 2 Hz):
        a zoom out stops at the whole range, a pan stops at its ends."""
        xs = [np.asarray(ln.get_xdata(), float) for ln in ax.lines if len(ln.get_xdata()) > 2]
        xs = [x[np.isfinite(x)] for x in xs]
        xs = [x for x in xs if x.size]
        if not xs:
            return lo, hi
        a, b = min(float(x.min()) for x in xs), max(float(x.max()) for x in xs)
        log = ax.get_xscale() == "log" and a > 0
        tr = (np.log10, lambda v: 10 ** v) if log else (lambda v: v, lambda v: v)
        A, B, L, H = tr[0](a), tr[0](b), tr[0](max(lo, 1e-12) if log else lo), tr[0](max(hi, 1e-12) if log else hi)
        if H - L >= B - A:
            return a, b
        if L < A:
            L, H = A, A + (H - L)
        if H > B:
            L, H = B - (H - L), B
        return tr[1](L), tr[1](H)

    def _wheel(self, ev):
        ax = ev.inaxes
        if not self._cartesian(ax) or ev.xdata is None:
            return
        k = 0.8 if ev.button == "up" else 1.25
        from PySide6.QtWidgets import QApplication
        if QApplication.keyboardModifiers() & Qt.ShiftModifier:
            lo, hi = ax.get_ylim()
            y = ev.ydata
            ax.set_ylim(y - (y - lo) * k, y + (hi - y) * k)
        else:
            lo, hi = ax.get_xlim()
            if ax.get_xscale() == "log":
                lx, l0, l1 = np.log10(ev.xdata), np.log10(lo), np.log10(hi)
                ax.set_xlim(*self._clamp_x(ax, 10 ** (lx - (lx - l0) * k), 10 ** (lx + (l1 - lx) * k)))
            else:
                x = ev.xdata
                ax.set_xlim(*self._clamp_x(ax, x - (x - lo) * k, x + (hi - x) * k))
        self._hold_view()
        self.canvas.draw_idle()

    def _press(self, ev):
        if ev.dblclick and ev.button == 1:
            self.fit()
            return
        if ev.button == 3:
            self.menu(ev)
            return
        legs = list(self.fig.legends) + [a.get_legend() for a in self.fig.axes if a.get_legend() is not None]
        if any(leg.contains(ev)[0] for leg in legs):     # the key is dragged on its own; the plot stays
            return
        if ev.button == 1 and self._cartesian(ev.inaxes):
            ax = ev.inaxes
            self._drag = (ax, ev.x, ev.y, ax.get_xlim(), ax.get_ylim())
            self._click = (ax, ev.xdata, ev.ydata, ev.x, ev.y)

    def _release(self, ev):
        self._drag = None
        c, self._click = self._click, None
        if c is not None and self.on_click is not None and getattr(ev, "button", None) == 1 \
                and abs(ev.x - c[3]) + abs(ev.y - c[4]) <= 3:
            ax = c[0]                                    # (the press's data point: the axes did not move)
            self.on_click(ax, c[1], c[2], c[3], c[4])
        self._legend_fit()

    def _legend_fit(self):
        """A key dragged from its column beside the plot onto the plot gives the column back: the plot fills the pane
        again (VM 03.11.26: an empty strip stayed on the right)."""
        from matplotlib.transforms import Bbox
        if not self.fig.legends or not self.fig.axes:
            return
        try:
            r = self.canvas.get_renderer()
            ax = Bbox.union([a.get_window_extent(r) for a in self.fig.axes if a.get_visible()])
        except Exception:                                # noqa: BLE001 - nothing drawn yet
            return
        changed = False
        for leg in self.fig.legends:
            inside = leg.get_window_extent(r).overlaps(ax)
            if leg.get_in_layout() == inside:            # in the layout only while it stands beside the plot
                leg.set_in_layout(not inside)
                changed = True
        if changed:
            self.canvas.draw_idle()

    def _motion(self, ev):
        ax = ev.inaxes
        if self._drag is not None:
            ax0, x0, y0, xl, yl = self._drag
            bb = ax0.bbox
            fx, fy = (ev.x - x0) / max(bb.width, 1), (ev.y - y0) / max(bb.height, 1)
            if ax0.get_xscale() == "log":
                l0, l1 = np.log10(xl)
                d = (l1 - l0) * fx
                ax0.set_xlim(*self._clamp_x(ax0, 10 ** (l0 - d), 10 ** (l1 - d)))
            else:
                d = (xl[1] - xl[0]) * fx
                ax0.set_xlim(*self._clamp_x(ax0, xl[0] - d, xl[1] - d))
            d = (yl[1] - yl[0]) * fy
            ax0.set_ylim(yl[0] - d, yl[1] - d)
            self._hold_view()
            self.canvas.draw_idle()
        tip = ""                                         # a Tier 0 mark's label under the mouse: what it is
        if self._cartesian(ax) and self._drag is None:
            tip = next((t._swv_tip for t in ax.texts if getattr(t, "_swv_tip", "") and t.contains(ev)[0]), "")
        if not tip and self._drag is None:               # a key entry with a note (a polar frequency above the limit)
            tip = self._legend_tip(ev)
        if tip != self.canvas.toolTip():
            self.canvas.setToolTip(tip)
        if self._cartesian(ax) and ev.xdata is not None:
            xu, yu = _unit(ax.get_xlabel()) or "Hz", _unit(ax.get_ylabel())
            if self.curve_unit:
                self.readout.setText(f"{plain(ev.xdata)} {xu} · {self._curves_at(ax, ev.xdata)}")
            else:
                self.readout.setText(f"{plain(ev.xdata)} {xu} · {plain(ev.ydata)} {yu}".rstrip())
            self.readout.adjustSize()
            self._place_readout()
            self.readout.show()
        elif ax is None:
            self.readout.hide()

    def _label_boxes(self) -> list:
        """Where the plot's labels and keys are drawn, as QRects on the canvas (the accuracy-limit label, notes, the
        key). Kept until the next draw."""
        from PySide6.QtCore import QRect
        if getattr(self, "_boxes", None) is not None:
            return self._boxes
        try:
            r = self.canvas.get_renderer()
        except Exception:                                # noqa: BLE001 - nothing drawn yet
            return []
        dpr = float(getattr(self.canvas, "device_pixel_ratio", 1.0) or 1.0)
        H = float(self.fig.bbox.height)
        arts = list(self.fig.texts) + list(self.fig.legends)
        for ax in self.fig.axes:
            arts += [t for t in ax.texts if t.get_visible() and t.get_text()]
            if ax.get_legend() is not None:
                arts.append(ax.get_legend())
        boxes = []
        for a in arts:
            try:
                bb = a.get_window_extent(r)
            except Exception:                            # noqa: BLE001 - an artist not laid out yet
                continue
            if bb.width > 0 and bb.height > 0:
                boxes.append(QRect(int(bb.x0 / dpr), int((H - bb.y1) / dpr), int(np.ceil(bb.width / dpr)) + 1,
                                   int(np.ceil(bb.height / dpr)) + 1))
        self._boxes = boxes
        return boxes

    def _place_readout(self):
        """The readout at the plot's top right, moved down below any label or key it would cover (B-026: it hid the
        accuracy-limit label)."""
        from PySide6.QtCore import QRect
        rd = self.readout
        boxes = self._label_boxes()
        dpr = float(getattr(self.canvas, "device_pixel_ratio", 1.0) or 1.0)
        xs = [self.canvas.width() - rd.width() - 8]      # the canvas's right edge, else the plot's (a key beside it)
        if self.fig.axes:
            xs.append(int(self.fig.axes[0].bbox.x1 / dpr) - rd.width() - 4)
        low = self.canvas.height() - rd.height() - 4
        for x in xs:
            y = 4
            for _ in range(len(boxes) + 1):
                hit = [b for b in boxes if b.intersects(QRect(x, y, rd.width(), rd.height()).adjusted(-2, -2, 2, 2))]
                if not hit:
                    break
                y = max(b.bottom() for b in hit) + 4
            if not hit and y <= low:
                rd.move(x, y)
                return
        rd.move(xs[0], 4)

    def _legend_tip(self, ev) -> str:
        """The note of the key entry under the mouse (its text or its line), '' when none."""
        legs = list(self.fig.legends) + [a.get_legend() for a in self.fig.axes if a.get_legend() is not None]
        if not any(getattr(t, "_swv_tip", "") for leg in legs for t in leg.get_texts()):
            return ""
        try:
            r = self.canvas.get_renderer()
        except Exception:                                # noqa: BLE001 - nothing drawn yet
            return ""
        from matplotlib.transforms import Bbox
        for leg in legs:
            for txt, hd in zip(leg.get_texts(), leg.legend_handles):
                tip = getattr(txt, "_swv_tip", "")
                if not tip:
                    continue
                bb = txt.get_window_extent(r)
                if hd is not None:
                    bb = Bbox.union([bb, hd.get_window_extent(r)])
                if bb.x0 - 2 <= ev.x <= bb.x1 + 2 and bb.y0 - 2 <= ev.y <= bb.y1 + 2:
                    return tip
        return ""

    def _curves_at(self, ax, x) -> str:
        """The curves' values at the frequency x: '-3.0 dB', or per named curve 'low -3.0 · high -3.0 dB'."""
        vals = []
        for ln in ax.lines:
            xs, ys = np.asarray(ln.get_xdata(), float), np.asarray(ln.get_ydata(), float)
            if len(xs) < 2:
                continue
            lx = np.log10(xs) if ax.get_xscale() == "log" else xs
            y = round(float(np.interp(np.log10(x) if ax.get_xscale() == "log" else x, lx, ys)), 1) + 0.0   # no -0.0
            lab = ln.get_label()
            vals.append((lab if lab and not lab.startswith("_") else "", y))
        if not vals:
            return ""
        if len(vals) == 1:
            return f"{vals[0][1]:.1f} {self.curve_unit}"
        return " · ".join(f"{lab} {y:.1f}".strip() for lab, y in vals) + f" {self.curve_unit}"

    def fit(self):
        self.view = None
        if self.reset is not None:
            self.reset()

    def key_slot(self, ev) -> str | None:
        """The Settings > Colours slot of the key entry under a mouse event (its text or its line), or None (kept
        runs, Tier 0, limits: no slot)."""
        from . import colours
        if ev is None:
            return None
        try:
            r = self.canvas.get_renderer()
        except Exception:                                # noqa: BLE001 - nothing drawn yet
            return None
        slots = {k for k, _g, _l in colours.ITEMS}
        legs = list(self.fig.legends) + [a.get_legend() for a in self.fig.axes if a.get_legend() is not None]
        for leg in legs:
            src = getattr(leg, "_swv_src", None) or []
            for s_, txt, hd in zip(src, leg.get_texts(), leg.legend_handles):
                bb = txt.get_window_extent(r)
                if hd is not None:
                    from matplotlib.transforms import Bbox
                    bb = Bbox.union([bb, hd.get_window_extent(r)])
                if bb.x0 - 2 <= ev.x <= bb.x1 + 2 and bb.y0 - 2 <= ev.y <= bb.y1 + 2:
                    gid = s_.get_gid()
                    return gid if gid in slots else None
        return None

    def menu(self, ev=None):
        from PySide6.QtGui import QCursor, QGuiApplication
        m = QMenu(self)
        slot = self.key_slot(ev) if self.colour_menu is not None else None
        if slot:                                         # a key entry: its colour in place (VM round 8, V19)
            self.colour_menu(m, slot, self)
            m.addSeparator()
        m.addAction("Fit (double-click)", self.fit)
        m.addAction("Copy image", lambda: QGuiApplication.clipboard().setPixmap(self.canvas.grab()))
        m.addAction("Save image...", self.save_dialog)  # the switches stay beside the tabs (VM 04.11.26: not twice)
        extra = getattr(self, "extra_menu", None)        # a tab's own entries (SPL: Frequency range, Smoothing)
        if extra is not None:
            m.addSeparator()
            for text, cb in extra():
                if isinstance(cb, (list, tuple)):        # a submenu of choices: (text, callback, checked)
                    from PySide6.QtGui import QActionGroup
                    sub = m.addMenu(text)
                    grp = QActionGroup(sub)
                    for t2, cb2, on in cb:
                        a = sub.addAction(t2)
                        a.setCheckable(True)
                        a.setChecked(bool(on))
                        grp.addAction(a)
                        a.triggered.connect(lambda _=False, cb2=cb2: cb2())
                else:
                    m.addAction(text, cb)
        m.popup(QCursor.pos())
        self._menu = m

    def save_image(self, path):
        """The plot as a PNG with its title (the app shows the title in its controls instead)."""
        t = self.fig.suptitle(self.title, color=FG, fontsize=9) if self.title else None
        try:
            self.fig.savefig(str(path), dpi=150, facecolor=BG)
        finally:
            if t is not None:
                t.remove()
                self.canvas.draw_idle()

    def has_data(self) -> bool:
        """Curves drawn: an axes with a line of more than two points, a filled area or an image. A placeholder has
        no axes, a marker line two points."""
        for ax in self.fig.axes:
            if ax.collections or ax.images or any(len(ln.get_xdata()) > 2 for ln in ax.get_lines()):
                return True
        return False

    def image(self, width: int, dpr: float, aspect: float):
        """The plot as shown (curves, key, ranges, title) as a QImage width device pixels wide and aspect * width
        high (Results > Image, under the 3D view): laid out at that size in screen pixels, its text at the size on
        screen. The figure's own size is restored after."""
        import io
        from PySide6.QtGui import QImage
        fig = self.fig
        ppi = getattr(fig, "_original_dpi", fig.dpi)    # screen pixels per inch (the canvas scales by dpr itself)
        size0 = fig.get_size_inches().copy()
        lw = width / dpr
        t = fig.suptitle(self.title, color=FG, fontsize=9) if self.title else None
        buf = io.BytesIO()
        try:
            fig.set_size_inches(lw / ppi, lw * aspect / ppi, forward=False)
            fig.savefig(buf, format="png", dpi=ppi * dpr, facecolor=BG)
        finally:
            if t is not None:
                t.remove()
            fig.set_size_inches(*size0, forward=False)
            self.canvas.draw_idle()
        img = QImage.fromData(buf.getvalue(), "PNG")
        if img.width() != width:                         # a pixel off from rounding
            img = img.scaled(width, round(width * aspect))
        return img

    def save_dialog(self):
        from PySide6.QtWidgets import QFileDialog
        path, _ = QFileDialog.getSaveFileName(self, "Save plot image", "plot.png", "PNG image (*.png)")
        if path:
            self.save_image(path)


class ResultsPane(QWidget):
    """Tabs of plots for the latest Tier 1 result, with drive level, ear and driver choices, and export."""
    exportRequested = Signal(str)                # "frd" | "zma"
    runRequested = Signal()                      # "Run" in the header: the results are out of date
    spaceRequested = Signal(int)                 # the space switch: 0 full, 1 half, 2 quarter, 3 eighth space
    smoothingChanged = Signal(int)               # the SPL plot's smoothing chosen (1/n octave, 0 none): saved
    logMessage = Signal(str)                     # a line for the Log (exports written or failed)

    TABS = ("SPL", "Impedance", "Excursion", "Air velocity", "Phase / GD", "Time", "Line", "Crossover", "Probe")
    frequencyPicked = Signal(float)              # a click on the SPL or Impedance plot: the frequency (a peak or dip
                                                 # near the click), for the 3D field and the section plot
    tabsArranged = Signal(list, list)            # the tabs' order and the hidden ones (kept in the settings)
    resultShown = Signal()                       # set_result drew a result (a run, a re-solve, an analysis shown)
    keptChanged = Signal()                       # the analyses list changed (saved, ticked, renamed, removed)

    def __init__(self):
        super().__init__()
        self.result, self.meta, self.gain = None, {}, 1.0
        self.line_colour = None                      # line name -> its colour now (hex) or None; set by the window
        self.line_fem = None                         # (line, index, field) -> (p, u) of the Tier 2 FEM, None or why not
        self.line_fem_range = None                   # line -> (lo, hi, text) of its FEM range, or None (B-043)
        self.fem_line = None                         # (line, index or None, make) -> the field of a line space the
                                                     # FEM covers over the whole run, no Tier 1 line (B-337), or why
                                                     # not; None: its centreline is made when the tab opens (B-347)
        self._line_due = False                       # B-347: a FEM-only line waits for the Line tab to open
        self.line_source = "tier1"                   # the Line tab drawn last: "tier1", "fem" or "none" (no values)
        self.signal = None                           # the definition's DSP chain (Crossover tab)
        self.show_band = True                        # the red band above the Tier 1 accuracy limit (Settings)
        self.smoothing = 0                           # the SPL plot's smoothing, 1/n octave (0 none); display only
        self._arranging = False
        self._yhold = None                           # the SPL plot's level axis, held while one design is re-solved
        v = QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        self.head_row = QWidget()                    # what is shown and Run: the main window puts it in the pane's
        bar = QHBoxLayout(self.head_row)             # title bar, so the plots keep the height of a row
        bar.setContentsMargins(4, 0, 0, 0)
        self.status = theme.elided_label("Run Analysis to see the results here.")
        self.status.setStyleSheet(f"color:{theme.TXT2};")
        bar.addWidget(self.status, 1)
        self.match_note = QLabel("")                 # B-116: the results match the model and the settings (beside
        self.match_note.setStyleSheet(f"color:{theme.OK};")   # where Run shows when they are out of date)
        self.match_note.setVisible(False)
        bar.addWidget(self.match_note)
        self.run_btn = QPushButton("Run")
        self.run_btn.setToolTip("Runs the shown analysis with the current model and settings")
        self.run_btn.setVisible(False)
        self.run_btn.clicked.connect(lambda: self.runRequested.emit())
        bar.addWidget(self.run_btn)
        self.run_btn.setMaximumHeight(24)
        from PySide6.QtWidgets import QSizePolicy
        self.status.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)   # long: cut, whole in the tooltip
        self.ctrl = QWidget()                        # Drive, Ear / Driver in the title row (doc 3 R2)
        bar2 = QHBoxLayout(self.ctrl)
        bar2.setContentsMargins(0, 0, 0, 0)
        bar2.setSpacing(4)
        from .environment import SPACES
        self.space = QComboBox()                     # kept for the model; the space is the Environment's (doc 3 R1)
        self.space.addItems(SPACES)
        self.space.setVisible(False)
        self.space.activated.connect(lambda i: self.spaceRequested.emit(i))
        self.kept, self._kept_n = [], 0              # the analyses, one per run (the Analysis tab's rows, 7.12):
        #                                              dict(label "n: name", result, meta, gain, visible (drawn
        #                                              dashed), pinned (always True: saved with the project), time)
        self.migrated = []                           # numbers of the rows an open of an older project added
        self.t2_ref = None                           # B-238: the last Tier 2 result of all air spaces shown in this
        #                                              session, dict(result, meta): it checks a later Tier 1 run
        bar2.addWidget(QLabel("Drive"))
        self.drive = QDoubleSpinBox()
        self.drive.setRange(0.01, 1000.0)
        self.drive.setDecimals(2)
        self.drive.setSuffix(" V")
        self.drive.setKeyboardTracking(False)
        self.drive.setValue(2.83)
        self.drive.setEnabled(False)
        self.drive.setFixedWidth(72)
        self.drive.setToolTip("Voltage per amplifier channel for the plots. The definition stays unchanged")
        self.drive.valueChanged.connect(self._drive_changed)
        bar2.addWidget(self.drive)
        self.ear_lab, self.ear = QLabel("Ear"), QComboBox()
        self.ear.setMinimumWidth(100)
        self.ear.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.ear.setMinimumContentsLength(8)
        self.ear.setMaximumWidth(140)                # the title row's status keeps its room (VM 02.11.26)
        self.ear.setToolTip("The listening point of SPL and Phase / GD")
        self.driver_lab, self.driver = QLabel("Driver"), QComboBox()
        self.driver.setMinimumWidth(90)
        self.driver.setMaximumWidth(140)
        self.driver.setToolTip("Driver for Impedance and Excursion. SPL is always the whole system")
        for wdg in (self.ear_lab, self.ear, self.driver_lab, self.driver):
            bar2.addWidget(wdg)
        for wdg in (self.drive, self.ear, self.driver):
            wdg.setMaximumHeight(24)
        self.frd = QPushButton("Export FRD…")            # export: the Results ribbon's Export (doc 3 R4); kept for
        self.zma = QPushButton("Export ZMA…")            # scripts, not shown
        self.frd.clicked.connect(lambda: self.exportRequested.emit("frd"))
        self.zma.clicked.connect(lambda: self.exportRequested.emit("zma"))
        for b in (self.frd, self.zma):
            b.setEnabled(False)
            b.setVisible(False)
        bar.insertWidget(1, self.ctrl)
        self.ctrl.setVisible(False)                      # shown with a result (audit A4)
        v.addWidget(self.head_row)
        self.tabs = QTabWidget()
        self.tabs.setStyleSheet("QTabBar::tab { padding: 5px 9px; }")   # the switches fit beside the tabs
        self.tabs.setMovable(True)                       # dragged into the order the user wants (remembered)
        self.tabs.setUsesScrollButtons(True)
        self.tabs.tabBar().setElideMode(Qt.ElideNone)
        self.tabs.tabBar().setContextMenuPolicy(Qt.CustomContextMenu)
        self.tabs.tabBar().customContextMenuRequested.connect(lambda _pos: self.tab_menu())
        self.tabs.tabBar().tabMoved.connect(lambda *_: self._arranged())
        self.tabs.tabBar().setToolTip("Right-click: show or hide tabs. Drag a tab to move it")
        self.plots = {}
        from PySide6.QtWidgets import QStackedWidget
        self.corner = QStackedWidget()                   # the tab's readout and switches beside the tabs: no row of
        self.tabs.setCornerWidget(self.corner, Qt.TopRightCorner)   # their own (audit A2)
        for name in self.TABS:
            if name == "Line":                           # a box with its options (_line_tab)
                continue
            self.plots[name] = PlotTab()
            self.plots[name].reset = self.redraw
            self.tabs.addTab(self.plots[name], name)
        self.plots["SPL"].reset = self.fit_spl           # Fit frees the held level axis
        self.field_f = None                              # the 3D field's frequency: a line on SPL and Impedance
        self._marks = []
        for name in ("SPL", "Impedance"):                # a click: that frequency in the 3D field / section plot
            self.plots[name].on_click = self._plot_clicked
        self.probe_source = None                         # () -> the section plot's probe curves (Probe tab)
        self._probe_shown = None                         # the probe curves last drawn from the field (saved)
        self._probe_stored = None                        # the ones opened with the project (B-099)
        self.plots["Probe"].reset = lambda: self.draw_probe()
        self.probe_quantity = None                       # () -> the section plot's quantity: "velocity", "spl", ...
        self._probe_off, self._probe_means = set(), False   # Show: the probes unticked, the means (B-362)
        self._probe_view = None
        self.probe_show = QToolButton()                  # the Probe tab's curves, as SPL's Show drop-down
        self.probe_show.setText("Show")
        theme.set_icon(self.probe_show, "eye-outline")
        self.probe_show.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.probe_show.setPopupMode(QToolButton.InstantPopup)
        self.probe_show.setToolTip("Curves on the Probe plot")
        self.probe_show.setMaximumHeight(24)
        self.probe_menu = QMenu(self.probe_show)
        self.probe_show.setMenu(self.probe_menu)
        self.probe_show.setVisible(False)
        self.plots["Probe"].controls.addWidget(self.probe_show)
        self.frd_top = None                              # SPL above the run from the drivers' FRD data (Hz), or None
        self.frd_choice = None                           # the dialog's (ticked, Up to) as last accepted
        self.plots["SPL"].extra_menu = lambda: [("Frequency range...", self.frequency_range),
                                                ("Smoothing", self._smoothing_choices())]
        self.spl_show = QToolButton()                    # SPL's switches in one drop-down: the ten tabs keep their
        self.spl_show.setText("Show")                    # room beside them (SolidWorks' Hide / Show Items)
        theme.set_icon(self.spl_show, "eye-outline")
        self.spl_show.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.spl_show.setPopupMode(QToolButton.InstantPopup)
        self.spl_show.setToolTip("Curves and marks on the SPL plot")
        self.spl_show.setMaximumHeight(24)
        self.spl_menu = QMenu(self.spl_show)
        self.spl_show.setMenu(self.spl_menu)
        self.plots["SPL"].controls.addWidget(self.spl_show)
        self.show_t0 = QCheckBox("Tier 0")               # the textbook curves are not drawn (the user, 2026-11-02:
        self.show_t0.setChecked(False)                   # Tier 1 is the result; Tier 0 stays in its tab and the
        self.show_t0.setVisible(False)                   # markers); kept unchecked for scripts
        self.show_max = self._switch("SPL", "Max SPL", False, "SPL limit from Xmax and the port velocity limit. "
                                     "Thermal limits are not included")
        self.show_marks = self._switch("SPL", "Markers", True, "Tier 0 frequencies on the axis: tunings, pipe "
                                       "resonances, baffle step, floor notch")
        self.show_outputs = self._switch("SPL", "Outputs", True, "Each output's drivers summed at the ear, one curve "
                                         "per output")
        self.show_drivers = self._switch("SPL", "Drivers", True, "Each driver's own curve where drivers share an "
                                         "output")
        self.show_sum = self._switch("SPL", "Summed", True, "Drivers summed at the ear")
        self.show_rad = {cat: self._switch("SPL", cat, True, tip) for cat, tip in RADIATOR_TIPS.items()}   # B-187
        for cb in (self.show_outputs, self.show_drivers, self.show_sum, *self.show_rad.values()):
            self.offer(cb, False)                        # offered when the result has them
        self.gd_view = QComboBox()                       # one plot per tab: phase or group delay (not stacked)
        self.gd_view.addItems(["Phase", "Group delay"])
        self.gd_view.setFixedWidth(130)
        self.gd_view.currentIndexChanged.connect(lambda _: self.redraw())
        self.plots["Phase / GD"].controls.addWidget(self.gd_view)
        self.time_view = QComboBox()                     # Time: impulse, step or spectral decay at the ear
        self.time_view.addItems(["Impulse", "Step", "Spectral decay"])
        self.time_view.setFixedWidth(150)
        self.time_view.setToolTip("Impulse, step or spectral decay at the ear, from the Tier 1 band. Decay in 1/3 "
                                  "octaves")
        self.time_view.currentIndexChanged.connect(lambda _: self._draw_time())
        self.plots["Time"].controls.addWidget(self.time_view)
        self.plots["Time"].reset = self._draw_time
        self.vlim = QDoubleSpinBox()
        self.vlim.setRange(1.0, 100.0)
        self.vlim.setDecimals(1)
        self.vlim.setSuffix(" m/s")
        self.vlim.setValue(VELOCITY_LIMIT)
        self.vlim.setKeyboardTracking(False)
        self.vlim.setToolTip("Peak air velocity limit. About 17 m/s, 5 % of c, is a common port target")
        self.plots["Air velocity"].controls.addWidget(QLabel("Limit"))
        self.plots["Air velocity"].controls.addWidget(self.vlim)
        self.vlim.valueChanged.connect(lambda _: self.redraw())
        self.tier0 = QTableWidget(0, 3)
        self.tier0.setHorizontalHeaderLabels(["Indicator", "Value", "Note"])
        self.tier0.verticalHeader().setVisible(False)
        hh = self.tier0.horizontalHeader()              # the columns share the width: no sideways scrolling; a
        hh.setSectionResizeMode(0, QHeaderView.Interactive)   # cut text ends in "…", whole in its tooltip
        hh.setSectionResizeMode(1, QHeaderView.ResizeToContents)
        hh.setSectionResizeMode(2, QHeaderView.Stretch)
        self.tier0.setColumnWidth(0, 220)
        self.tier0.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.tier0.setTextElideMode(Qt.ElideRight)
        self.tier0.setWordWrap(False)                    # one line per row (equal heights); the note whole in its tooltip
        self.tier0.verticalHeader().setDefaultSectionSize(24)
        from PySide6.QtWidgets import QSplitter
        t0box = QSplitter(Qt.Horizontal)                  # the indicators and a basic graph side by side (one plot)
        t0box.addWidget(self.tier0)
        self.plots["Tier 0"] = PlotTab()
        self.plots["Tier 0"].reset = self._draw_tier0
        t0box.addWidget(self.plots["Tier 0"])
        t0box.setSizes([560, 440])
        t0box.plot_tab = self.plots["Tier 0"]
        self.t0_view = QComboBox()
        self.t0_view.addItems(["SPL", "Impedance", "Excursion"])
        self.t0_view.setFixedWidth(130)
        self.t0_view.setToolTip("Tier 0: ideal closed or vented box, or the driver on an infinite baffle")
        self.t0_view.currentIndexChanged.connect(lambda _: self._draw_tier0())
        self.plots["Tier 0"].controls.addWidget(self.t0_view)
        self.t0_curves = None
        self.tabs.addTab(t0box, "Tier 0")
        self._polar_tab()                                # Slices: with Tier 2 (Phase 4), not shown before (audit A7)
        self._line_tab()
        self._corner_of = {}                             # each tab's page in the corner, by widget (tabs move)
        for i in range(self.tabs.count()):
            wdg = self.tabs.widget(i)
            pt = wdg if isinstance(wdg, PlotTab) else getattr(wdg, "plot_tab", None)
            page = pt.ctrl_box if pt is not None else QWidget()
            self.corner.addWidget(page)
            self._corner_of[wdg] = page
        self.tabs.currentChanged.connect(self._tab_changed)
        v.addWidget(self.tabs, 1)
        self.ear.currentTextChanged.connect(lambda _: self.redraw())
        self.driver.currentTextChanged.connect(lambda _: self.redraw())
        self.status.setText("")
        self.corner.setVisible(False)
        self._tab_changed(0)
        self._empty()

    def _polar_tab(self):
        """Directivity from the Tier 1 sources: polar plot, sonogram or off-axis curves, with the accuracy limit."""
        from ..engine.polar import DIRECTIVITY
        from PySide6.QtWidgets import QFormLayout
        t = PlotTab()
        box = QWidget()
        outer = QHBoxLayout(box)                          # the options in a column on the left: the plot keeps the
        outer.setContentsMargins(0, 0, 0, 0)             # height (doc 3 R5)
        outer.setSpacing(6)
        side = QWidget()
        side.setFixedWidth(220)
        c = QFormLayout(side)
        c.setContentsMargins(6, 6, 0, 6)
        c.setLabelAlignment(Qt.AlignRight)
        outer.addWidget(side)
        col = QWidget()
        v = QVBoxLayout(col)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(0)
        outer.addWidget(col, 1)
        self.pol_view = QComboBox()
        self.pol_view.addItems(["Polar plot", "Sonogram", "Off-axis curves"])
        self.pol_plane = QComboBox()
        self.pol_plane.addItems(["Horizontal", "Vertical"])
        self.pol_dist = QDoubleSpinBox()
        self.pol_dist.setRange(0.3, 50.0)
        self.pol_dist.setValue(2.0)
        self.pol_dist.setSuffix(" m")
        self.pol_dist.setKeyboardTracking(False)
        self.pol_freqs = QLineEdit("100, 200, 400, 800")
        self.pol_freqs.setToolTip("Polar plot frequencies in Hz, comma-separated")
        self.pol_freqs.setMinimumWidth(80)
        self.pol_mode = QComboBox()
        for k, text in DIRECTIVITY.items():
            self.pol_mode.addItem(text, k)
        self.pol_mode.setToolTip("Source directivity, AkAbak style: piston in full space, piston in a baffle, point "
                                 "source")
        for lab, wdg in (("View", self.pol_view), ("Plane", self.pol_plane), ("Distance", self.pol_dist),
                         ("Hz", self.pol_freqs), ("Sources", self.pol_mode)):
            c.addRow(lab, wdg)
        for wdg in (self.pol_view, self.pol_plane, self.pol_mode):
            wdg.currentIndexChanged.connect(lambda _: self._draw_polar())
        self.pol_dist.valueChanged.connect(lambda _: self._draw_polar())
        self.pol_freqs.editingFinished.connect(self._draw_polar)
        self.pol_freqs.textEdited.connect(lambda _: setattr(self, "_pol_typed", True))
        self._pol_typed = False
        self.pol_warn = QLabel("")
        self.pol_warn.setWordWrap(True)
        self.pol_warn.setContentsMargins(6, 2, 6, 2)
        v.addWidget(t)
        v.addWidget(self.pol_warn)
        self.pol_warn.setVisible(False)                  # the accuracy note is the tab's tooltip and warning mark;
        self.plots["Polar"] = t                          # the plot keeps the height (doc 3 R5)
        box.plot_tab = t
        self.polar_box = box
        self.tabs.addTab(box, "Polar")

    def _line_tab(self):
        """A line's area profile S(x) with its taps, or the pressure or air velocity along it at one frequency."""
        from PySide6.QtWidgets import QFormLayout
        t = PlotTab()
        box = QWidget()
        outer = QHBoxLayout(box)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(6)
        side = QWidget()                                 # the form at the top, Show in 3D view centred at the
        side.setFixedWidth(220)                          # bottom (VM round 8, V11)
        col = QVBoxLayout(side)
        col.setContentsMargins(6, 6, 0, 6)
        c = QFormLayout()
        c.setContentsMargins(0, 0, 0, 0)
        c.setLabelAlignment(Qt.AlignRight)
        col.addLayout(c)
        col.addStretch(1)
        self.line_side = side
        outer.addWidget(side)
        outer.addWidget(t, 1)
        self.line_pick = QComboBox()
        self.line_pick.setToolTip("The line or port: from its end a to its end b")
        self.line_view = QComboBox()
        self.line_view.addItems(["Area", "Pressure", "Velocity"])
        self.line_view.setToolTip("Area: cross-section, drivers, side openings. Pressure, Velocity: at the frequency "
                                  "below")
        self.line_f = QDoubleSpinBox()
        self.line_f.setRange(1.0, 20000.0)
        self.line_f.setDecimals(1)
        self.line_f.setSuffix(" Hz")
        self.line_f.setKeyboardTracking(False)
        self.line_f.setValue(50.0)
        self.line_f.setToolTip("Frequency of the pressure and velocity curves. The nearest computed one is used")
        self.line_len, self.line_vol = QLabel(""), QLabel("")
        self.line_tune_lab = QLabel("λ/4")               # the line's own frequency: c/4L, a port's fb; a click
        self.line_tune = QToolButton()                   # sets it (the 3D bar's marker buttons were, V10 / V11)
        self.line_tune.setAutoRaise(True)
        self.line_tune.setStyleSheet("QToolButton { padding: 1px 2px; }")
        self.line_tune.setEnabled(False)
        self.line_tune.clicked.connect(self._line_tune_go)
        self._line_tune_f = None
        for lab, wdg in (("Line", self.line_pick), ("View", self.line_view), ("Frequency", self.line_f),
                         ("Length", self.line_len), ("Volume", self.line_vol), (self.line_tune_lab, self.line_tune)):
            c.addRow(lab, wdg)
        self.show3d = QPushButton("Show in 3D view")      # the same frequency and view as pressure / velocity
        self.show3d.setCheckable(True)                   # along the paths in the 3D view (VM 04.11)
        self.show3d.setToolTip("Pressure or velocity along the paths in the 3D view, at this frequency")
        col.addWidget(self.show3d, 0, Qt.AlignHCenter)
        self.line_len.setToolTip("Along the line's centre, end a to end b")
        self.line_vol.setToolTip("The sum of the cross-sections times their lengths")
        self.line_pick.currentIndexChanged.connect(lambda _: self._line_chosen())
        self.line_view.currentIndexChanged.connect(lambda _: self._draw_line())
        self.line_f.valueChanged.connect(lambda _: self._draw_line())
        self.line_f.lineEdit().textEdited.connect(lambda _: setattr(self, "_line_typed", True))
        self._line_typed = False
        self.plots["Line"] = t
        t.reset = self._draw_line
        box.plot_tab = t
        self.line_box = box
        self.tabs.insertTab(self.tab_index("Time") + 1, box, "Line")

    EAR_TABS, DRIVER_TABS = ("SPL", "Phase / GD", "Time"), ("Impedance", "Excursion")

    def _tab_changed(self, i):
        """The corner shows the tab's switches; Ear only where the plot is at an ear, Driver only where it is a
        driver's own (doc 3 R3)."""
        page = getattr(self, "_corner_of", {}).get(self.tabs.widget(i))
        if page is not None:
            self.corner.setCurrentWidget(page)
        name = self.tabs.tabText(i)
        for wdg in (self.ear_lab, self.ear):
            wdg.setVisible(name in self.EAR_TABS)
        for wdg in (self.driver_lab, self.driver):
            wdg.setVisible(name in self.DRIVER_TABS)
        if name == "Line" and self._line_due and self.result is not None:
            self._line_due = False                       # B-347: the FEM-only line's centreline made now
            self._line_chosen()

    def set_colour_menu(self, fn):
        """fn(menu, slot, tab): the window's 'Colour: Curve N' entry for a right-click on a key entry, every plot."""
        for t in self.plots.values():
            t.colour_menu = fn

    def retheme(self):
        """A new palette: every plot drawn again, the empty ones too."""
        if self.result is None:
            self._empty()
        else:
            self.redraw()
        self._draw_tier0()

    def _empty(self):
        for name, t in self.plots.items():
            if name not in ("Crossover", "Tier 0"):       # these draw without a Tier 1 result
                t.placeholder(EMPTY)
        self._draw_crossover()

    # ---- the 3D field's frequency: picked on a plot, marked on SPL and Impedance --------------------------------
    PICK_DECADES = 0.06                              # a click snaps to a peak or dip within this (log10 f)

    def _plot_clicked(self, ax, x, y, px, py):
        """A left click on SPL or Impedance: the peak or dip of the curve nearest the click (within PICK_DECADES),
        else the frequency clicked; emitted for the 3D field."""
        if x is None or not x > 0:
            return
        ax = ax.figure.axes[0]                           # the main curves (Impedance's phase is a twin on top)
        best = None
        for ln in ax.lines:
            if getattr(ln, "_swv_marker", False):
                continue
            xs, ys = np.asarray(ln.get_xdata(), float), np.asarray(ln.get_ydata(), float)
            if len(xs) < 5 or not ln.get_visible():
                continue
            ok = np.isfinite(xs) & np.isfinite(ys) & (xs > 0)
            xs, ys = xs[ok], ys[ok]
            if len(xs) < 5:
                continue
            k = np.arange(1, len(ys) - 1)
            ext = k[((ys[k] > ys[k - 1]) & (ys[k] >= ys[k + 1])) | ((ys[k] < ys[k - 1]) & (ys[k] <= ys[k + 1]))]
            ext = ext[np.abs(np.log10(xs[ext]) - np.log10(x)) <= self.PICK_DECADES]
            if not len(ext):
                continue
            P = ax.transData.transform(np.column_stack([xs[ext], ys[ext]]))
            dist = np.hypot(P[:, 0] - px, P[:, 1] - py)
            j = int(np.argmin(dist))
            if best is None or dist[j] < best[0]:
                best = (float(dist[j]), float(xs[ext[j]]))
        self.frequencyPicked.emit(best[1] if best is not None else float(x))

    def set_field_marker(self, f):
        """The 3D field's (or section plot's) frequency as a thin line on SPL and Impedance; None removes it."""
        f = None if f is None else float(f)
        if f == self.field_f and (f is None or self._marks):
            return
        self.field_f = f
        self._draw_marks()

    def _draw_marks(self):
        for a in self._marks:
            try:
                a.remove()
            except (ValueError, NotImplementedError, AttributeError):
                pass
        self._marks = []
        if self.field_f is None or self.result is None:
            for name in ("SPL", "Impedance"):
                self.plots[name].draw()
            return
        for name in ("SPL", "Impedance"):
            t = self.plots[name]
            for ax in t.fig.axes[:1]:                    # (the main axes; Impedance's phase twin shares x)
                if not PlotTab._cartesian(ax) or ax.get_xscale() != "log":
                    continue
                ln = ax.axvline(self.field_f, color=FIELD_MARK,
                                lw=1.0, ls="-", alpha=0.8, zorder=1, label="_field")
                ln._swv_marker = True
                self._marks.append(ln)
            t.draw()

    def draw_probe(self, curves=None, note: str = ""):
        """The Probe tab: the section plot's quantity against frequency at each probe, over the FEM frequencies at the
        drive (B-362, the user 7.12): velocity in m/s while the plot shows velocity, else SPL. Show picks the curves:
        the probes, ticked, and their spaces' volume means, dashed, not ticked by default. Smooth lines, no markers."""
        if curves is None:
            try:
                curves = self.probe_source() if self.probe_source is not None else []
            except Exception as ex:                      # noqa: BLE001 - said in the tab
                curves, note = [], f"Probe: {type(ex).__name__}: {ex}"
        # B-099: the probes saved with the project, until the section plot has a field to place new ones
        stored = not curves and bool(getattr(self, "_probe_stored", None))
        if stored:
            curves = self._probe_stored
        elif curves:
            self._probe_shown = curves                   # (saved with the project)
        self._probe_view = (list(curves or []), note, stored)
        self._probe_menu_fill()
        self._plot_probe()

    def probe_view_changed(self):
        """The section plot's quantity changed: the Probe tab follows it, from the curves it holds."""
        if getattr(self, "_probe_view", None) is not None:
            self._probe_menu_fill()
            self._plot_probe()

    def _probe_velocity(self, curves) -> bool:
        q = self.probe_quantity() if self.probe_quantity is not None else "spl"
        return q == "velocity" and bool(curves) and all(c.get("vel") is not None for c in curves)

    def _probe_menu_fill(self):
        """Show's rows: one per probe, then the spaces' means (SPL only). Made again only when the probes change: a
        box is never deleted while its click is handled."""
        from PySide6.QtWidgets import QWidgetAction
        curves, _note_, _stored = self._probe_view
        labels = [(c["label"], c["space"]) for c in curves]
        self.probe_show.setVisible(bool(curves))
        if labels != getattr(self, "_probe_labels", None):
            self._probe_labels = labels
            self.probe_menu.clear()
            self.probe_boxes = {}
            for lab, sp in labels:
                cb = QCheckBox(f"{lab} ({sp})")
                cb.setChecked(lab not in self._probe_off)
                cb.toggled.connect(lambda on, lab=lab: (self._probe_off.discard(lab) if on else self._probe_off.add(lab),
                                                        self._plot_probe()))
                self.probe_boxes[lab] = cb
            cb = QCheckBox("Air space means")
            cb.setToolTip("The mean over each probe's air space, dashed. Where the two part, the space is not uniform")
            cb.setChecked(self._probe_means)
            cb.toggled.connect(lambda on: (setattr(self, "_probe_means", bool(on)), self._plot_probe()))
            self.probe_boxes[None] = cb
            for k, cb in self.probe_boxes.items():
                if k is None:
                    self.probe_menu.addSeparator()
                cb.setContentsMargins(8, 2, 12, 2)
                wa = QWidgetAction(self.probe_menu)
                wa.setDefaultWidget(cb)
                self.probe_menu.addAction(wa)
        mb = self.probe_boxes.get(None)
        if mb is not None:
            mb.setEnabled(not self._probe_velocity(curves))   # (a space's mean is of the pressure)

    @staticmethod
    def _smooth(f, y):
        """A smooth curve through the FEM frequencies for the plot: monotone cubic in log f, no overshoot."""
        f, y = np.asarray(f, float), np.asarray(y, float)
        ok = np.isfinite(y) & (f > 0)
        if ok.sum() < 3:
            return f, y
        from scipy.interpolate import PchipInterpolator
        x = np.log(f[ok])
        xs = np.linspace(x[0], x[-1], max(200, 8 * int(ok.sum())))
        return np.exp(xs), PchipInterpolator(x, y[ok])(xs)

    def _plot_probe(self):
        t = self.plots["Probe"]
        curves, note, stored = self._probe_view
        t.clear()
        if not curves:
            t.placeholder(note or "Results > Section plot, Probe: click on the plot to place a probe")
            return
        vel = self._probe_velocity(curves)
        shown = [c for c in curves if c["label"] not in self._probe_off]
        if not shown:
            t.placeholder("Tick a probe in Show.")
            return
        means = self._probe_means and not vel
        ax = t.fig.add_subplot(111)
        _style(ax, "Velocity, peak [m/s]" if vel else "SPL [dB]")
        vals, seen = [], set()
        for c in shown:
            y = np.asarray(c["vel"] if vel else c["spl"], float)
            ax.plot(*self._smooth(c["f"], y), color=c["colour"], lw=1.6, label=f"{c['label']} ({c['space']})")
            vals.append(y)
            if means and c["space"] not in seen:         # (one mean per space, however many probes it holds)
                seen.add(c["space"])
                ax.plot(*self._smooth(c["f"], c["mean"]), color=c["colour"], lw=1.1, ls="--",
                        label=f"{c['space']} mean")
                vals.append(np.asarray(c["mean"], float))
        v = np.concatenate(vals)
        v = v[np.isfinite(v)]
        if v.size and vel:
            ax.set_ylim(0.0, float(v.max()) * 1.1 if v.max() > 0 else 1.0)
        elif v.size:
            ax.set_ylim(np.floor(v.min() / 5) * 5 - 5, np.ceil(v.max() / 5) * 5 + 5)
        f = np.concatenate([c["f"] for c in shown])
        ax.set_xlim(float(f.min()), float(f.max()))
        _note(ax, "Tier 2 FEM at each probe." + (" Dashed: the mean of its air space." if means else "") + " "
              + ("With losses." if all(c.get("lossy") for c in curves) else "Lossless air: peaks too high."))
        if stored:
            _note(ax, "Probes from the saved project. New probes need the FEM field: run Tier 2.")
        _legend(ax, outside=True)
        t.title = "Probe: air velocity inside the enclosure" if vel else "Probe: SPL inside the enclosure"
        t.draw()

    def _switch(self, tab, text, on, tip):
        cb = QCheckBox(text)
        cb.setChecked(on)
        cb.setToolTip(tip)
        cb.toggled.connect(lambda _: self.redraw())
        if tab == "SPL":                                 # in the Show drop-down
            from PySide6.QtWidgets import QWidgetAction
            cb.setContentsMargins(8, 2, 12, 2)
            wa = QWidgetAction(self.spl_menu)
            wa.setDefaultWidget(cb)
            self.spl_menu.addAction(wa)
            cb.menu_action = wa
            self.plots[tab].menu_boxes.append(cb)
        else:
            self.plots[tab].controls.addWidget(cb)
        return cb

    @staticmethod
    def offer(cb, on: bool):
        """A switch offered or not (in the corner, or as a row of the Show drop-down)."""
        cb.setProperty("offered", bool(on))
        a = getattr(cb, "menu_action", None)
        if a is not None:
            a.setVisible(bool(on))
        else:
            cb.setVisible(bool(on))

    @staticmethod
    def offered(cb) -> bool:
        v = cb.property("offered")
        return bool(v) if v is not None else not cb.isHidden()

    def image_plots(self) -> list[str]:
        """The plots with data, in tab order: Results > Image offers them under the 3D view."""
        names = [self.tabs.tabText(i) for i in range(self.tabs.count())]
        return [n for n in names if n in self.plots and self.plots[n].has_data()]

    def image_aspect(self, name: str) -> float:
        """Height over width of the plot as on screen, 0.25 to 0.75. A plot not shown since the pane was laid out
        takes the shown tab's."""
        c = self.plots[name].canvas
        if not c.isVisible():
            cur = self.tabs.currentWidget()
            pt = cur if isinstance(cur, PlotTab) else getattr(cur, "plot_tab", None)
            c = pt.canvas if pt is not None and pt.canvas.isVisible() else cur
        return min(max(c.height() / max(c.width(), 1), 0.25), 0.75)

    def tab_index(self, name: str) -> int:
        return next(i for i in range(self.tabs.count()) if self.tabs.tabText(i) == name)

    # ---- the tabs: shown, hidden, in the user's order ----------------------------------------------
    def tab_names(self) -> list[str]:
        """Every tab in its current order, hidden ones included."""
        return [self.tabs.tabText(i) for i in range(self.tabs.count())]

    def hidden_tabs(self) -> list[str]:
        return [self.tabs.tabText(i) for i in range(self.tabs.count()) if not self.tabs.isTabVisible(i)]

    def _arranged(self):
        if not self._arranging:
            self.tabsArranged.emit(self.tab_names(), self.hidden_tabs())

    def set_tab_visible(self, name: str, on: bool):
        """Show or hide a tab; the last one shown stays."""
        i = self.tab_index(name)
        if not on and sum(self.tabs.isTabVisible(k) for k in range(self.tabs.count())) <= 1:
            return
        cur = self.tabs.currentIndex()
        self.tabs.setTabVisible(i, on)
        if not on and cur == i:                          # the next shown tab instead
            nxt = next((k for k in list(range(i + 1, self.tabs.count())) + list(range(i))
                        if self.tabs.isTabVisible(k)), None)
            if nxt is not None:
                self.tabs.setCurrentIndex(nxt)
        self._arranged()

    def show_tab(self, name: str):
        """Open a tab (a ribbon button, a tool): shown again if it was hidden."""
        i = self.tab_index(name)
        if not self.tabs.isTabVisible(i):
            self.tabs.setTabVisible(i, True)
            self._arranged()
        self.tabs.setCurrentIndex(i)

    def show_all_tabs(self):
        for i in range(self.tabs.count()):
            self.tabs.setTabVisible(i, True)
        self._arranged()

    def arrange_tabs(self, order, hidden):
        """The order (names; unknown ones skipped, new tabs kept at the end) and the hidden tabs from the settings."""
        self._arranging = True
        try:
            bar = self.tabs.tabBar()
            names = self.tab_names()
            seq = [n for n in order if n in names] + [n for n in names if n not in order]
            for pos, n in enumerate(seq):
                i = self.tab_index(n)
                if i != pos:
                    bar.moveTab(i, pos)
            hide = set(hidden or [])
            if len(hide & set(seq)) >= len(seq):         # never all hidden
                hide.discard(seq[0])
            for i in range(self.tabs.count()):
                self.tabs.setTabVisible(i, self.tabs.tabText(i) not in hide)
            if not self.tabs.isTabVisible(self.tabs.currentIndex()):
                self.tabs.setCurrentIndex(next(i for i in range(self.tabs.count()) if self.tabs.isTabVisible(i)))
        finally:
            self._arranging = False
        self._tab_changed(self.tabs.currentIndex())

    def tab_menu(self, at=None):
        """Right-click on the tab bar: tick the tabs to show; Show all. Dragging a tab moves it."""
        from PySide6.QtGui import QCursor
        m = QMenu(self)
        shown = sum(self.tabs.isTabVisible(k) for k in range(self.tabs.count()))
        for i in range(self.tabs.count()):
            n = self.tabs.tabText(i)
            a = m.addAction(n)
            a.setCheckable(True)
            a.setChecked(self.tabs.isTabVisible(i))
            a.setEnabled(not (shown == 1 and self.tabs.isTabVisible(i)))
            a.toggled.connect(lambda on, n=n: self.set_tab_visible(n, on))
        m.addSeparator()
        m.addAction("Show all", self.show_all_tabs)
        self._tabmenu = m
        m.popup(at or QCursor.pos())
        return m

    # ---- data -------------------------------------------------------------------------------
    def set_result(self, result, meta: dict, keep_view: bool = False):
        """meta: label (e.g. "Tier 1 · half space"), xmax {driver: m}, line_labels {line: name}, tier0 {driver:
        textbook curves}, markers [(label, Hz)], stale (bool), design (the project: the SPL level axis is held while
        the same design is re-solved). keep_view: the same analysis through another signal chain (B-219): the
        plots' zoom and the probes stay."""
        old, design = self.result, meta.get("design")
        same = old is not None and design is not None and design == self.meta.get("design")
        if not same:
            self._yhold = None
        if result is not self.result and not keep_view:  # the probes belong to the result they were drawn from
            self._probe_shown = self._probe_stored = None
            for pt in self.plots.values():               # a new result: every plot at its whole range (B-130)
                pt.view = None
        self.result, self.meta = result, dict(meta)
        self._line_due = False                           # (the redraw below says again if the Line tab waits)
        self._tier2_check()                              # B-238: the accuracy band from a Tier 2 result if one exists
        self.run_btn.setVisible(False)
        self.set_match("")                               # (the window says it once it has compared the settings)
        self.ctrl.setVisible(True)
        self.corner.setVisible(True)
        self._tab_changed(self.tabs.currentIndex())
        for combo, names in ((self.ear, list(result.p)), (self.driver, list(result.Z) + self.amp_entries(result))):
            cur = combo.currentText()
            combo.blockSignals(True)
            combo.clear()
            combo.addItems(names)
            for i, n in enumerate(names):
                combo.setItemData(i, n, Qt.ToolTipRole)
            if cur in names:
                combo.setCurrentText(cur)
            combo.blockSignals(False)
        for b in (self.frd, self.zma):
            b.setEnabled(True)
        fl = (self.meta.get("accuracy") or {}).get("f")
        if fl and not getattr(self, "_pol_typed", False):    # polars where Tier 1 is reliable: up to the limit
            nice = [x for x in (20, 25, 31.5, 40, 50, 63, 80, 100, 125, 160, 200, 250, 315, 400, 500, 630, 800, 1000,
                                1250, 1600, 2000) if result.f[0] <= x <= fl]
            pick = nice[-1::-2][:4][::-1] if nice else []
            if pick:
                self.pol_freqs.setText(", ".join(f"{x:g}" for x in pick))
        self.drive.blockSignals(True)
        self.drive.setEnabled(bool(result.E))
        self.drive.setValue(self._e_ref() * self.gain)
        self.drive.blockSignals(False)
        self.redraw()
        self.resultShown.emit()

    def clear(self):
        """No results (a new model or project)."""
        self.result, self.meta, self.gain = None, {}, 1.0
        self._probe_shown = self._probe_stored = None
        self._yhold = None
        for pt in self.plots.values():                   # the keys back at their default corner, the whole range
            pt.leg_pos.clear()
            pt.view = None
        for combo in (self.ear, self.driver):
            combo.blockSignals(True)
            combo.clear()
            combo.blockSignals(False)
        for b in (self.frd, self.zma):
            b.setEnabled(False)
        self._clear_line_tab()
        self.drive.blockSignals(True)
        self.drive.setValue(2.83)
        self.drive.blockSignals(False)
        self.drive.setEnabled(False)
        self._empty()
        self.ctrl.setVisible(False)                      # no controls without a result (audit A4)
        self.corner.setVisible(False)
        self.tier0.setRowCount(0)
        self.t0_curves = None
        self._draw_tier0()
        self.pol_warn.setText("")
        self.tabs.setTabIcon(self.tab_index("Polar"), QIcon())
        self.status.setText("")                          # the plots say it (doc 3 R1: no "Run Tier 1" text twice)
        self.status.setStyleSheet(f"color:{theme.TXT2};")
        self.run_btn.setVisible(False)
        self.set_match("")
        self.kept, self.migrated = [], []
        self.t2_ref = None                               # (B-238: the session's last Tier 2 result, of that model)
        self._kept_n = 0                                 # B-159: a new project's analyses start at 1 again
        self.keptChanged.emit()

    def _clear_line_tab(self):
        """The Line tab without lines: no list, length, volume or λ/4, the frequency back to 50 Hz and no longer
        typed, Show in 3D view off (a new model or project kept the one before, VM round 8, V14)."""
        for wd, fn in ((self.line_pick, lambda: self.line_pick.clear()), (self.line_f, lambda: self.line_f.setValue(50.0)),
                       (self.show3d, lambda: self.show3d.setChecked(False))):
            wd.blockSignals(True)
            fn()
            wd.blockSignals(False)
        self._line_typed = False
        self._line_due = False
        self.line_len.setText("")
        self.line_vol.setText("")
        self._set_tune(None, None, "")

    def model_ready(self):
        """The model of the analysis shown is made (opened with the project, B-347): the Line tab's list again, with the
        line spaces the FEM covers, their length, volume and λ/4."""
        if self.result is not None:
            self._fill_lines()

    def paths_changed(self):
        """New paths (Check paths): a line space the FEM covers takes its centreline from them, its length, volume
        and λ/4 too (B-347). Other lines are drawn again in the spaces' new colours."""
        if self.result is None:
            return
        if self.line_pick.currentData() in self._fem_only():
            self._line_chosen()
        else:
            self._draw_line()

    def set_stale(self, text: str, tip: str = ""):
        """The results out of date: a short line in the title row (it fits beside the controls, VM 02.11.26), the
        whole reason in its tooltip."""
        self.meta["stale"] = True
        self.meta["stale_text"] = (text, tip or text)    # (a redraw keeps the line: a tick, the drive, B-162)
        self.status.setText(text)
        self.status.setToolTip(tip or text)
        self._stale_line()
        self.set_match("")

    def _stale_line(self):
        text, tip = self.meta.get("stale_text") or (self.status.text(), self.status.toolTip())
        self.status.setText(text)
        self.status.setToolTip(tip)
        self.status.setStyleSheet(f"color:{theme.WARN};")
        self.run_btn.setVisible(self.result is not None)

    def set_match(self, text: str, tip: str = ""):
        """B-116: a short note beside the Run button while the results shown match the current model and settings
        ("" hides it); set_stale and a new result hide it."""
        self.match_note.setText(text)
        self.match_note.setStyleSheet(f"color:{theme.OK};")
        self.match_note.setToolTip(tip or text)
        self.match_note.setVisible(bool(text) and self.result is not None)

    def set_space(self, n: int):
        """The space switch follows the definition (no signal)."""
        self.space.blockSignals(True)
        self.space.setCurrentIndex(max(0, min(3, n)))
        self.space.blockSignals(False)

    # ---- the analyses: one row per run (the Analysis tab) ------------------------------------------------
    def keep(self, result, meta: dict, label: str, pinned: bool = True, visible: bool | None = None):
        """An analysis row for `result`, named `label` and numbered on. Every row is saved with the project (7.12: no
        Save analysis, `pinned` is kept for older callers). visible: drawn dashed when another result is shown; by
        default ticked when kept by a call (a script's Keep), a run's own row (the Analysis tab) is not. The same
        result kept already: that row, ticked."""
        import datetime as _dt
        now = _dt.datetime.now().isoformat(timespec="seconds")
        same = next((k for k in self.kept if k["result"] is result), None)
        if same is not None:
            same["visible"] = True if visible is None else bool(visible)
            self._kept_changed()
            return same
        self._kept_n += 1
        entry = dict(label=f"{self._kept_n}: {label}", result=result, meta=dict(meta), gain=float(self.gain),
                     visible=bool(pinned) if visible is None else bool(visible), pinned=True, time=now)
        self.kept.append(entry)
        self._kept_changed()
        return entry

    def keep_current(self, label: str | None = None):
        """The shown result's row named `label` and ticked, drawn dashed once another result is shown (scripts and
        tests: before 7.12 Save analysis, which made the row). A result without a row gets one."""
        if self.result is None:
            return None
        k = next((k for k in self.kept if k["result"] is self.result), None)
        if k is None:
            if label is None:
                from .analysis_tab import default_name
                label = default_name(self.meta)
            return self.keep(self.result, self.meta, label or "Analysis")
        if label:
            k["label"] = k["label"].split(": ", 1)[0] + ": " + " ".join(label.split())
        k["visible"] = True
        self._kept_changed()
        return k

    def rename_kept(self, k, name: str):
        """A new name for an analysis; its number stays (the plots' key: '2: name')."""
        name = " ".join(name.split())
        if name:
            k["label"] = k["label"].split(": ", 1)[0] + ": " + name
            self._kept_changed()

    def remove_kept(self, k):
        if k in self.kept:
            self.kept.remove(k)
            if self.t2_ref is not None and self.t2_ref["result"] is k["result"]:
                self.t2_ref = None                   # (B-238: a deleted analysis checks nothing)
            self._kept_changed()

    def _kept_changed(self):
        self._tier2_check()                          # (B-238: a Tier 2 analysis added or deleted)
        self.redraw()
        self.keptChanged.emit()

    def _show_kept(self, k, on):
        for x in ([k] if k is not None else self.kept):
            x["visible"] = on
        self._kept_changed()

    def _clear_kept(self):
        self.kept = []
        self._kept_changed()

    def _kept_visible(self, drawn: bool = True):
        """The ticked analyses with their colours. The shown result is left out while its own curve is drawn (drawn).
        With Summed off it is drawn as a kept curve (B-102)."""
        rows = self.kept
        return [(KEPT[i % len(KEPT)], k) for i, k in enumerate(rows)
                if k["visible"] and (k["result"] is not self.result or not drawn)]

    # ---- the results saved with the project (B-099) ------------------------------------------------------------
    STORE_SKIP = ("model", "other", "design")        # the Tier 1 network, and "other" of a project saved before
    #                                                  30.11 (the other line mesh's run): not curves. "design": the
    #                                                  model's path on this computer, often the temporary folder of
    #                                                  the open project. Open sets it again (restore)

    def stored(self):
        """(index, arrays) of what the pane shows, for the project file: the shown result, the analyses with their
        names, ticks, times and drives, the drive, the out-of-date line and the probe curves. Version 3 (7.12): every
        analysis is a row, the shown result is one of them. Curves only: the FEM fields are the project's
        (Project.save_fields). None when there is no result."""
        if self.result is None:
            return None
        arrays, results = _Arrays(), []

        def res_id(r):
            for i, x in enumerate(results):
                if x is r:
                    return i
            results.append(r)
            return len(results) - 1

        def meta_of(m):
            out = {}
            for k, v in m.items():
                if k in self.STORE_SKIP:
                    continue
                try:
                    out[k] = _enc(v, arrays)
                except TypeError:                        # a value that is no curve or number: left out
                    continue
            return out

        def entry(k):
            return dict(label=k["label"], visible=bool(k["visible"]), pinned=bool(k["pinned"]), time=k.get("time"),
                        gain=float(k.get("gain", 1.0)), result=res_id(k["result"]), meta=meta_of(k["meta"]))
        cur = res_id(self.result)
        kept = [entry(k) for k in self.kept]
        index = dict(version=3, current=cur, meta=meta_of(self.meta), kept=kept, kept_n=int(self._kept_n),
                     gain=float(self.gain), stale=bool(self.meta.get("stale")),
                     status=self.status.text(), status_tip=self.status.toolTip(),
                     probes=_enc([{k: x for k, x in c.items() if k != "vel"}   # (as saved before B-362)
                                  for c in self._probe_shown or self._probe_stored or []], arrays))
        index["results"] = [_enc(r, arrays) for r in results]
        return index, arrays

    def restore(self, index: dict, arrays: dict, design=None) -> bool:
        """Show what stored() saved: the shown result, the analyses, the drive, the probes. design: the opened model
        (the level axis held while it is re-solved). False when the store is not readable.
        Saved by an earlier build (version 1 before the Analysis tab, version 2 before 7.12): every entry becomes a row
        saved with the project, and the shown result or the run not saved ("Current, not saved", B-365) not among them
        is added as a row of its own, numbered on, in the order of their runs. migrated: the numbers of the added rows
        (the window's Log line)."""
        try:
            results = [_dec(x, arrays) for x in index["results"]]
            meta = _dec(index["meta"], arrays)

            def entry(k):
                return dict(label=k["label"], visible=k["visible"], pinned=True, result=results[k["result"]],
                            meta=_dec(k["meta"], arrays), gain=float(k.get("gain", index.get("gain", 1.0))),
                            time=k.get("time"))
            kept = [entry(k) for k in index.get("kept", [])]
            latest = entry(index["latest"]) if index.get("latest") else None
            probes = _dec(index.get("probes") or [], arrays)
            current = results[index["current"]]
        except (KeyError, IndexError, TypeError, ValueError):
            return False
        self.clear()
        meta.pop("stale", None)
        if design is not None:
            meta["design"] = design
        self.gain = float(index.get("gain", 1.0))
        n = int(index.get("kept_n", len(kept)))
        added = []
        if int(index.get("version", 1)) < 3:             # an earlier build's file: its unsaved runs become rows
            from .analysis_tab import analysis_info, default_name
            if "analysis" not in meta:
                meta["analysis"] = analysis_info(None, current, meta)
            row_meta = {x: v for x, v in meta.items()
                        if x not in ("stale", "stale_edit", "stale_settings", "stale_text", "stale_chain", "design")}
            extra = [] if latest is None or any(k["result"] is latest["result"] for k in kept) else [latest]
            if not any(k["result"] is current for k in kept) and (latest is None or latest["result"] is not current):
                extra.append(dict(result=current, meta=row_meta, gain=self.gain, visible=False, pinned=True, time=None))
            run = lambda k: str((k["meta"].get("analysis") or {}).get("run") or "")   # noqa: E731
            for k in sorted(extra, key=run):
                n += 1
                k.update(label=f"{n}: {default_name(k['meta'])}", visible=False, time=k.get("time") or run(k) or None)
                kept.append(k)
                added.append(str(n))
        self.kept, self._kept_n = kept, n
        self.set_result(current, meta)                   # (its row is among the kept: no new one)
        self.migrated = added
        self._probe_stored = probes or None
        if index.get("stale"):
            self.set_stale(index.get("status", ""), index.get("status_tip", ""))
        self.draw_probe()
        self.keptChanged.emit()
        return True

    def _current_name(self, base: str) -> str:
        """The current curve's key text: `base`, with its row's name while that row is ticked for comparing ("Summed ·
        Yes", B-103). Every run is a row since 7.12: an unticked row's name would only repeat the header."""
        k = next((k for k in self.kept if k["visible"] and k["result"] is self.result), None)
        return f"{base} · {k['label'].split(': ', 1)[-1]}" if k is not None else base

    def set_tier0_curves(self, curves: dict | None):
        """The textbook curves of the Tier 0 tab's graph: dict(f, drivers {name: lumped result with label}, spl
        {ear: dict(p, label)}, E), or None."""
        self.t0_curves = curves
        self._draw_tier0()

    def _draw_tier0(self):
        t = self.plots["Tier 0"]
        t.clear()
        c = self.t0_curves
        if not c or not c.get("drivers"):
            t.placeholder(f"Not drawn. Driver data incomplete for {_names_text(sorted(c['refused']))}."
                          if c and c.get("refused") else "Define a driver for the Tier 0 curves")
            return
        f, view = c["f"], self.t0_view.currentText()
        ax = t.fig.add_subplot(111)
        if view == "SPL":
            _style(ax, "SPL [dB]")
            for k, (ear, d) in enumerate(c.get("spl", {}).items()):
                ax.plot(f, spl(d["p"]), **(_sum() if k == 0 else _curve(k)), lw=1.5,
                        label=f"{ear}: {d['label']}")
            if not c.get("spl"):
                for k, (n, d) in enumerate(c["drivers"].items()):
                    ax.plot(f, spl(d["p"]), **_curve(k), lw=1.4, label=f"{n}, 1 m: {d['label']}")
            L = np.concatenate([spl(d["p"]) for d in (c.get("spl") or c["drivers"]).values()])
            L = L[np.isfinite(L)]
            if L.size:
                top = np.ceil(L.max() / 5) * 5 + 5
                ax.set_ylim(top - 45, top)
        elif view == "Impedance":
            _style(ax, "|Z| [Ω]")
            for k, (n, d) in enumerate(c["drivers"].items()):
                ax.plot(f, np.abs(d["Zin"]), **_curve(k), lw=1.4, label=f"{n}: {d['label']}")
            for n, d in (c.get("amps") or {}).items():   # a group's load as the amplifier sees it
                ax.plot(f, np.abs(d["Zin"]), **_sum(), lw=1.6, label=f"{n}: {d['label']}")
        else:
            _style(ax, "Peak excursion [mm]")
            for k, (n, d) in enumerate(c["drivers"].items()):
                ax.plot(f, np.sqrt(2) * np.abs(d["x"]) * 1e3, **_curve(k), lw=1.4,
                        label=f"{n}: {d['label']}")
        ax.set_xlim(f[0], f[-1])
        _legend(ax, fontsize=6.5)
        t.title = f"Tier 0 {view}"
        t.draw()

    def set_tier0(self, rows: list[dict]):
        """Text only, grouped under headings: indicator, value with unit, the formula / assumption behind it."""
        groups = []
        for r in rows:
            g = r.get("group", "")
            if not groups or groups[-1][0] != g:
                groups.append((g, []))
            groups[-1][1].append(r)
        self.tier0.setRowCount(sum(len(g[1]) + (1 if g[0] else 0) for g in groups))
        i = 0
        bold = QFont()
        bold.setBold(True)
        for g, rs in groups:
            if g:
                it = QTableWidgetItem(g)
                it.setFont(bold)
                it.setForeground(QBrush(QColor(theme.ACC)))
                self.tier0.setItem(i, 0, it)
                for c in (1, 2):
                    self.tier0.setItem(i, c, QTableWidgetItem(""))
                i += 1
            owner = None                                 # a driver's rows under its first row, without "Driver 1:" on
            for r in rs:                                 # each (audit B6)
                text = "   " + r["item"]
                if g == "Driver" and ": " in r["item"]:
                    who, rest = r["item"].split(": ", 1)
                    if who == owner:
                        text = "      " + rest
                    else:
                        owner = who
                it0 = QTableWidgetItem(text)
                it0.setToolTip(r["item"])
                self.tier0.setItem(i, 0, it0)
                val = QTableWidgetItem(r["text"] if r.get("text") else f"{plain(r['value'])} {r['unit']}"
                                       if np.isfinite(r["value"]) else "")
                note = QTableWidgetItem(r.get("note", ""))
                note.setToolTip(r.get("note", ""))
                if r.get("level") == "error":            # a driver not simulated (driver_check): the check's text
                    for x in (it0, val, note):
                        x.setForeground(QBrush(QColor(theme.ERR)))
                self.tier0.setItem(i, 1, val)
                self.tier0.setItem(i, 2, note)
                i += 1

    # ---- drive level and limits -----------------------------------------------------------------
    def _e_ref(self) -> float:
        r = self.result
        return max(r.E.values()) if r is not None and r.E else 2.83

    def _drive_changed(self, value):
        self.gain = value / self._e_ref()
        self.redraw()

    def line_label(self, ln):
        return self.meta.get("line_labels", {}).get(ln, ln)

    AMP = " (amplifier)"

    @staticmethod
    def amp_entries(result) -> list:
        """The Driver list's entries for outputs that drive a group: "Out 1 (amplifier)", the load the amplifier
        channel sees."""
        outs = getattr(result, "outputs", None) or {}
        return [f"{o}{ResultsPane.AMP}" for o in (getattr(result, "Z_out", None) or {}) if len(outs.get(o, [])) > 1]

    @staticmethod
    def z_of(result, name):
        """The impedance of a driver or of an output's group ("Out 1 (amplifier)"), or None."""
        if name in result.Z:
            return result.Z[name]
        if name.endswith(ResultsPane.AMP):
            return (getattr(result, "Z_out", None) or {}).get(name[:-len(ResultsPane.AMP)])
        return None

    def limits(self) -> dict:
        """Drive level (V) at which each driver reaches Xmax and each port the velocity limit, with the
        frequency where it happens; and the level-independent shape of the limited SPL (gain per frequency)."""
        r, e0 = self.result, self._e_ref()
        out = dict(xmax={}, velocity={})
        g = np.full(len(r.f), np.inf)
        for d, xm in self.meta.get("xmax", {}).items():
            if xm and d in r.x:
                xp = np.sqrt(2) * np.abs(r.x[d])
                i = int(np.argmax(xp))
                out["xmax"][d] = (e0 * xm / xp[i], float(r.f[i]))
                g = np.minimum(g, xm / np.maximum(xp, 1e-30))
        vl = self.vlim.value()
        for ln in r.lines:
            v = r.velocity(ln)
            i = int(np.argmax(v))
            out["velocity"][ln] = (e0 * vl / v[i], float(r.f[i]))
            g = np.minimum(g, vl / np.maximum(v, 1e-30))
        pe = {}
        for d, (P, R) in self.meta.get("power", {}).items():   # rated power into the nominal impedance
            if P and R and d in r.E:
                vs = (getattr(r, "V_string", None) or {}).get(d)    # in a series string: its share of the voltage
                pe[d] = np.sqrt(P * R) / (float(np.max(np.abs(vs))) if vs is not None else r.E[d])
                g = np.minimum(g, pe[d])
        out["thermal"] = pe
        out["gain"] = g                                    # the most the level can be raised at each frequency
        return out

    # ---- plots ------------------------------------------------------------------------------
    def redraw(self):
        r = self.result
        if r is None:
            self._draw_crossover()
            return
        label = self.meta.get("label", "Tier 1")
        if self.meta.get("invalid"):
            label = "Invalid: " + " · ".join(self.meta["invalid"]) + " · " + label
        self.status.setText(label if abs(self.gain - 1) < 1e-9 else f"{label} · drive {self._e_ref() * self.gain:.2f} V")
        self.status.setStyleSheet(f"color:{theme.ERR if self.meta.get('invalid') else theme.TXT2};")
        if self.meta.get("stale") and self.meta.get("stale_text"):
            self._stale_line()                           # out of date: the line stays until Run (B-162)
        f, g = r.f, self.gain
        gdb = 20 * np.log10(g)
        ear, drv = self.ear.currentText(), self.driver.currentText()
        t0 = self.meta.get("tier0", {}).get(drv) if self.show_t0.isChecked() else None
        lim = self.limits()
        # SPL
        t = self.plots["SPL"]
        t.clear()
        drv_p = (getattr(r, "drivers", None) or {}).get(ear)
        e = self.spl_entries(r, ear)
        multi, groups, singles, rad = e["multi"], e["groups"], e["singles"], e["rad"]
        keys = self.driver_keys(singles)
        sum_on = e["sum_on"]
        ax = t.fig.add_subplot(111)
        _style(ax, "SPL [dB]")
        if ear in r.p:
            L = spl(r.p[ear]) + gdb
            if sum_on:
                ax.plot(f, L, **_sum(), lw=1.8 if multi else 1.6,
                        label=self._current_name(self.sum_label(r, ear) if multi else "total"),
                        zorder=5)[0]._swv_join = "sum"         # smoothed as one curve with its FRD extension
            for col, k in self._kept_visible(drawn=sum_on):
                if ear in k["result"].p:
                    ax.plot(k["result"].f, spl(k["result"].p[ear]) + gdb, color=col, lw=1.3, ls="--", label=k["label"])
            if multi:                                    # several drivers: one curve per output (B-039), each
                if self.show_outputs.isChecked():          # driver's own under Show > Drivers
                    for k, (key, members, lab, tip, cv) in enumerate(groups):
                        ln_ = ax.plot(f, spl(cv) + gdb, **_curve(k), lw=1.4, label=lab)[0]
                        ln_._swv_join, ln_._swv_tip = f"drv:{key}", tip
                if self.show_drivers.isChecked():
                    for (name, lab, cv, _tip, *_m), (k, key, klab, ktip) in zip(singles, keys):
                        ln_ = ax.plot(f, spl(cv) + gdb, **_curve(k + len(groups)), lw=0.9, ls="--", label=lab)[0]
                        ln_._swv_join, ln_._swv_tip = f"drv:{name}", ktip
                        ln_._swv_key, ln_._swv_keylab = key, klab   # equal drivers: one key entry (B-327)
            k0 = len(groups) + _slots(keys)              # B-187: what radiates out of the cabinet, by kind
            for cat, items in rad.items():
                if not e["parts"] or not items or (cat == "Drivers" and (multi or not self.show_drivers.isChecked())) \
                        or (cat != "Drivers" and not self.show_rad[cat].isChecked()):
                    continue
                for name, lab, pp in items:
                    ax.plot(f, spl(pp) + gdb, **_curve(k0), lw=0.9, ls="--", label=lab)
                    k0 += 1
            Lf = L[np.isfinite(L)]
            top = np.ceil(Lf.max() / 5) * 5 + 5 if Lf.size else 100.0   # no output at all (sealed): a fixed range
            bottom = top - 45                            # the top 45 dB of the response, like a measurement plot
            t0s = self.meta.get("tier0_spl", {}).get(ear) if self.show_t0.isChecked() and not drv_p else None
            # (the Tier 0 box curve has no chain: hidden while one is active)
            if t0s is not None:
                ax.plot(f, spl(t0s["p"]) + gdb, color=T0, lw=1.1, ls=":", label=t0s["label"])
            if self.show_max.isChecked():
                gl = lim["gain"]
                if not lim["thermal"]:                   # no power rating: show it only where a limit bites
                    gl = np.where(gl < 100.0, gl, np.nan)
                if np.any(np.isfinite(gl)):
                    Lmax = spl(r.p[ear]) + 20 * np.log10(gl)
                    why = "Xmax / port velocity" + (" / rated power" if lim["thermal"] else ", no power rating")
                    ax.plot(f, Lmax, color=theme.ERR, lw=1.1, ls="-.", label=f"max SPL: {why}")
                    top = max(top, np.ceil(np.nanmax(Lmax) / 5) * 5 + 5)   # the response stays in view
            xhi = f[-1]
            ext = self._frd_ext(r, ear)                  # above the run: the drivers' FRD data (right-click >
            if ext is not None and not ext["drivers"] and ext["sum"] is None:   # Frequency range), shaded and
                if ext["missing"]:                       # labelled; no FRD at all: the axis is not extended
                    _note(ax, "No FRD in the library for " + ", ".join(ext["missing"]) + ": not extended")
                ext = None
            if ext is not None:
                xhi = float(ext["f"][-1])
                if ext["sum"] is not None and sum_on:
                    ax.plot(ext["f"], spl(ext["sum"]) + gdb, **_sum(), lw=1.6, alpha=0.85, label="_frd",
                            zorder=6)[0]._swv_join = "sum"
                if multi and self.show_outputs.isChecked():
                    for k, (key, members, *_g) in enumerate(groups):
                        if all(m in ext["drivers"] for m in members):
                            cv = np.sum([np.asarray(ext["drivers"][m], complex) for m in members], axis=0)
                            ax.plot(ext["f"], spl(cv) + gdb, **_curve(k),
                                    lw=1.2, alpha=0.75, label="_frd")[0]._swv_join = f"drv:{key}"
                if multi and self.show_drivers.isChecked():
                    for (name, *_x), (k, *_y) in zip(singles, keys):
                        if name in ext["drivers"]:
                            ax.plot(ext["f"], spl(ext["drivers"][name]) + gdb, **_curve(k + len(groups)),
                                    lw=0.9, ls="--", alpha=0.75, label="_frd")[0]._swv_join = f"drv:{name}"
                ax.axvspan(ext["fj"], xhi, facecolor=theme.TXT2, alpha=0.07, lw=0, hatch="//", edgecolor=theme.TXT2)
                ax.annotate("FRD data, not simulated", xy=(np.sqrt(ext["fj"] * xhi), 0.03),
                            xycoords=("data", "axes fraction"), ha="center", color=theme.TXT2, fontsize=7,
                            annotation_clip=True).set_in_layout(False)   # B-129: hidden off the zoomed axis
                ev = [spl(v) + gdb for v in ([ext["sum"]] if ext["sum"] is not None else []) + list(ext["drivers"].values())]
                ev = np.concatenate(ev) if ev else np.zeros(0)
                if np.any(np.isfinite(ev)):              # the extension stays in view
                    top = max(top, float(np.ceil(np.nanmax(ev[np.isfinite(ev)]) / 5) * 5 + 5))
                if ext["missing"]:
                    _note(ax, "No FRD in the library for " + ", ".join(ext["missing"]) + ": not extended"
                          + (", no sum" if ext["sum"] is None and multi else ""))
                if ext.get("modelled"):                  # B-018: a driver without an FRD goes on with its model
                    _note(ax, "No FRD in the library for " + ", ".join(ext["modelled"]) + ": its driver model above "
                          "the run")
            hold = self._yhold                           # the same design re-solved (wiring, chain): the axis stays
            if hold is not None and Lf.size:             # so a level change reads as one (VM 09.11, item 7); a
                t2 = max(hold[1], top)                   # curve outside it widens the held range (a rise widens
                b2 = hold[0] if Lf.max() >= hold[0] + 10 else min(hold[0], bottom)   # the top, a deep drop the
                if t2 - b2 <= 90:                        # bottom), it never shifts; past 90 dB span: autoscale
                    bottom, top = b2, t2
            self._yhold = (bottom, top)
            ax.set_ylim(bottom, top)
            ax.set_xlim(f[0], xhi)
            t.title = f"SPL re 20 µPa at {ear}, {self._volts()}"   # exported images only (audit B3)
            if self.show_marks.isChecked():
                self._markers(ax, bottom)
        _legend(ax, outside=multi)                       # several curves: the key beside the plot, never on them
        self._bands(ax)
        self._smooth_spl()                               # display only: every curve on the plot, the readout too
        t.draw()
        # impedance
        t = self.plots["Impedance"]
        t.clear()
        ax = t.fig.add_subplot(111)
        _style(ax, "|Z| [Ω]")
        Z = self.z_of(r, drv)
        if Z is not None:
            amp = drv.endswith(self.AMP)
            ax.plot(f, np.abs(Z), **(_sum() if amp else _curve(0)), lw=1.4, label="|Z|")
            for col, k in self._kept_visible():
                zk = self.z_of(k["result"], drv)
                if zk is not None:
                    ax.plot(k["result"].f, np.abs(zk), color=col, lw=1.2, ls="--", label=k["label"])
            if t0 is not None and t0.get("Zin") is not None:
                ax.plot(f, np.abs(t0["Zin"]), color=T0, lw=1.1, ls=":", label=t0["label"])
            ax2 = ax.twinx()
            ax2.plot(f, np.degrees(np.angle(Z)), **_curve(1), lw=0.9, ls="-.", label="phase")   # kept runs are dashed
            ax2.set_ylabel("Phase [°]", color=FG, fontsize=8)
            ax2.tick_params(colors=FG, labelsize=8)
            ax2.set_ylim(-90, 90)
            ax.set_xlim(f[0], f[-1])
            t.title = f"Impedance of {drv}"
            lo = min(np.abs(Z))
            o = drv[:-len(self.AMP)] if amp else None
            how = (getattr(r, "wiring", None) or {}).get(o) if amp else None
            _note(ax, (f"{len(r.outputs.get(o, []))} drivers, {how} · " if amp and how else "")
                  + f"min {lo:.2f} Ω at {f[np.argmin(np.abs(Z))]:.1f} Hz")
            if amp and lo < LOW_LOAD:
                _note(ax, f"Load {lo:.2f} Ω: below the {LOW_LOAD:g} Ω rating of most amplifiers",
                      color=theme.ERR)
        _legend(ax, *([ax2] if Z is not None else []))
        t.draw()
        # excursion (peak, for an RMS drive voltage)
        t = self.plots["Excursion"]
        t.clear()
        ax = t.fig.add_subplot(111)
        _style(ax, "Peak excursion [mm]")
        if drv.endswith(self.AMP):                       # a group: each driver at its own share of the voltage
            o = drv[:-len(self.AMP)]
            ds = [d for d in (r.outputs or {}).get(o, []) if d in r.x]
            for k, d in enumerate(ds):
                ax.plot(f, np.sqrt(2) * np.abs(r.x[d]) * g * 1e3, **_curve(k), lw=1.3, label=d)
            xs = [(self.meta.get("xmax", {}).get(d), d) for d in ds if self.meta.get("xmax", {}).get(d)]
            if xs:
                xm = min(xs)[0]
                ax.axhline(xm * 1e3, color=theme.ERR, lw=1, ls=":", label=f"Xmax {xm * 1e3:.2f} mm")
                v, fx = min(lim["xmax"][d] for _, d in xs)
                _note(ax, f"Xmax is reached at {v:.1f} V, {fx:.0f} Hz")
            if ds:
                ax.set_xlim(f[0], f[-1])
        elif drv in r.x:
            ax.plot(f, np.sqrt(2) * np.abs(r.x[drv]) * g * 1e3, **_curve(2), lw=1.4, label=f"{drv}, {self._volts()}")
            for col, k in self._kept_visible():
                if drv in k["result"].x:
                    ax.plot(k["result"].f, np.sqrt(2) * np.abs(k["result"].x[drv]) * g * 1e3, color=col, lw=1.2,
                            ls="--", label=k["label"])
            if t0 is not None:
                ax.plot(f, np.sqrt(2) * np.abs(t0["x"]) * g * 1e3, color=T0, lw=1.1, ls=":", label=t0["label"])
            xm = self.meta.get("xmax", {}).get(drv)
            if xm:
                ax.axhline(xm * 1e3, color=theme.ERR, lw=1, ls=":", label=f"Xmax {xm * 1e3:.2f} mm")
                v, fx = lim["xmax"][drv]
                _note(ax, f"Xmax is reached at {v:.1f} V, {fx:.0f} Hz")
            prs = [n for n in r.x if n not in r.Z]       # passive radiators: their excursion and Xmech
            for k, pn in enumerate(prs):
                col = _curve(k + 3)
                ax.plot(f, np.sqrt(2) * np.abs(r.x[pn]) * g * 1e3, **col, lw=1.3, label=pn)
                pm = self.meta.get("xmax", {}).get(pn)
                if pm and k == 0:
                    ax.axhline(pm * 1e3, **col, lw=1, ls=":", label=f"Xmech {pm * 1e3:.1f} mm")
                    v, fx = lim["xmax"][pn]
                    _note(ax, f"Xmech is reached at {v:.1f} V, {fx:.0f} Hz", 0.88)
            ax.set_xlim(f[0], f[-1])
        _legend(ax)
        t.draw()
        # air velocity in ports and lines (peak, at the narrowest section)
        t = self.plots["Air velocity"]
        t.clear()
        ax = t.fig.add_subplot(111)
        _style(ax, "Peak air velocity [m/s]")
        first, vmax = None, 0.0
        for k, ln in enumerate(r.lines):
            v = r.velocity(ln) * g
            vmax = max(vmax, float(np.max(v)))
            d = r.lines[ln]
            where = (f"narrowest {d['S_min'] * 1e4:.0f} cm²" if "S_min" in d else f"end {d['S_b'] * 1e4:.0f} cm²")
            ax.plot(f, v, **_curve(k), lw=1.4, label=f"{self.line_label(ln)}, {where}")
            vv, fv = lim["velocity"][ln]
            if first is None or vv < first[1]:
                first = (ln, vv, fv)
        if r.lines:
            # one short note (the line that reaches the limit first): the long list of every line squeezed the plot
            # to a corner (VM5); the limit drawn only when it is on the scale of the curves
            vl = self.vlim.value()
            if vl <= 3 * vmax:
                ax.axhline(vl, color=theme.ERR, lw=1, ls=":", label=f"limit {vl:.0f} m/s")
            off = "" if vl <= 3 * vmax else " (off scale)"
            _note(ax, f"Limit {vl:.0f} m/s{off}: first reached in {self.line_label(first[0])} at {first[1]:.1f} V, "
                      f"{first[2]:.0f} Hz")
            t.title = f"Air velocity, {self._volts()}"
            ax.set_xlim(f[0], f[-1])
            ax.set_ylim(0, max(vmax, vl if vl <= 3 * vmax else 0) * 1.15 or 1)
        else:
            _note(ax, "No ports or lines in this model.", 0.5)
        _legend(ax, ncol=2 if len(r.lines) > 4 else 1, loc="upper right")
        t.draw()
        # phase or group delay (one plot, chosen beside the tabs)
        t = self.plots["Phase / GD"]
        t.clear()
        gd_on = self.gd_view.currentText() == "Group delay"
        ax = t.fig.add_subplot(111)
        _style(ax, "Group delay [ms]" if gd_on else "Phase [°]")
        if ear in r.p:
            tof = self._flight(ear)                      # the time of flight to the ear taken out: the phase no
            rot = np.exp(2j * np.pi * f * tof)          # longer wraps every few Hz
            e = self.spl_entries(r, ear)
            multi, sum_on = e["multi"], e["sum_on"]

            def curve(p, ff=f, rr=rot):
                if gd_on:
                    return -np.gradient(np.unwrap(np.angle(p * rr)), 2 * np.pi * ff) * 1e3
                return np.degrees(np.angle(p * rr))
            if sum_on:
                ax.plot(f, curve(r.p[ear]), **(_sum() if multi else _curve(0)), lw=1.6,
                        label=self._current_name(self.sum_label(r, ear) if multi else "current"), zorder=5)
            groups, keys = e["groups"], self.driver_keys(e["singles"])
            if multi and self.show_outputs.isChecked():  # the SPL tab's entries: one curve per output (B-039)
                for k, (key, members, lab, tip, cv) in enumerate(groups):
                    ax.plot(f, curve(cv), **_curve(k), lw=1.1, label=lab)[0]._swv_tip = tip
            if multi and self.show_drivers.isChecked():
                for (name, lab, cv, _tip, *_m), (k, key, klab, ktip) in zip(e["singles"], keys):
                    ln_ = ax.plot(f, curve(cv), **_curve(k + len(groups)), lw=0.8, ls="--", label=lab)[0]
                    ln_._swv_tip, ln_._swv_key, ln_._swv_keylab = ktip, key, klab
            k0 = len(groups) + _slots(keys)              # B-187: the radiating parts, as on the SPL tab
            for cat, items in e["rad"].items():
                if not e["parts"] or not items or (cat == "Drivers" and (multi or not self.show_drivers.isChecked())) \
                        or (cat != "Drivers" and not self.show_rad[cat].isChecked()):
                    continue
                for name, lab, pp in items:
                    ax.plot(f, curve(pp), **_curve(k0), lw=0.8, ls="--", label=lab)
                    k0 += 1
            kv = self._kept_visible(drawn=sum_on)
            for col, k in kv:
                if ear in k["result"].p:
                    kf = k["result"].f
                    ax.plot(kf, curve(k["result"].p[ear], kf, np.exp(2j * np.pi * kf * tof)), color=col, lw=1.0,
                            ls="--", label=k["label"])
            if not gd_on:
                ax.set_ylim(-185, 185)
                ax.set_yticks([-180, -90, 0, 90, 180])
            ax.set_xlim(f[0], f[-1])
            if tof:
                _note(ax, f"time of flight to the nearest source, {tof * 1e3:.2f} ms, taken out")
            if multi or kv or k0:
                _legend(ax, outside=multi)
            self._bands(ax)
        t.draw()
        self._draw_time()
        self._fill_lines()
        self._draw_crossover()
        self._draw_polar()
        self._marks = []                                 # (the plots were drawn anew)
        self._draw_marks()
        self.draw_probe()

    def driver_groups(self, r, ear, every=False) -> list:
        """The key entries for the drivers at `ear`: [(id, members, label, tooltip, curve)]. One entry per output, the
        sum of its drivers through their chains, "Out 2: 9 x DCS165-4" (B-039, the user 12.11.26; it was one entry per
        set of equal curves, so drivers at different taps on one output made "6 x" and "3 x"); a driver on no output
        one entry of its own. Not offered when one output carries every driver (its sum is the Summed curve)."""
        drv_p = (getattr(r, "drivers", None) or {}).get(ear) or {}
        outs = {o: [d for d in ds if d in drv_p] for o, ds in (getattr(r, "outputs", None) or {}).items()}
        outs = {o: ds for o, ds in outs.items() if ds}
        on_out = {d for ds in outs.values() for d in ds}
        if len(outs) == 1 and on_out == set(drv_p) and not every:
            return []
        dfn = self.meta.get("definition")
        model = {}
        for d in (dfn.of_kind("driver") if dfn is not None else []):
            model[d.name] = str((d.params.get("driver") or {}).get("name") or "").strip() or "Driver"
        out = []
        for o, ds in outs.items():
            curve = np.sum([np.asarray(drv_p[d][0], complex) for d in ds], axis=0)
            mdl = {model.get(d, "Driver") for d in ds}
            if len(ds) == 1:                             # B-131: the driver's own curve, drawn once: named after
                import re                                # it; a named output of the chain keeps its name ("Low · Out
                plain = re.fullmatch(r"Out \d+", o) is not None   # 1: Driver 1"); a plain "Out 2" adds nothing
                out.append((f"out:{o}", ds, ds[0] if plain else f"{o}: {ds[0]}", f"{ds[0]} on {o}",
                            curve))
                continue
            what = f"{len(ds)} x {next(iter(mdl))}" if len(mdl) == 1 else _names_text(ds)
            out.append((f"out:{o}", ds, f"{o}: {what}", f"{o}: {_names_text(ds)}, summed at the ear", curve))
        for d, (pf, _raw) in drv_p.items():
            if d not in on_out:
                out.append((d, [d], d, "", np.asarray(pf, complex)))
        return out

    def spl_entries(self, r, ear) -> dict:
        """What the SPL and phase plots draw at the ear, and the Show entries offered for it (B-187, the user 22.11:
        only what radiates out of the cabinet). Drivers behind a mouth radiate through it: no curve of their own, no
        output's share. multi: several drivers; groups / singles: the outputs' and the drivers' shares (drivers that
        radiate themselves); rad: the radiating parts by kind; parts: more than one of them; sum_on: the total
        drawn."""
        drv_p = (getattr(r, "drivers", None) or {}).get(ear)
        multi = bool(drv_p) and len(drv_p) > 1
        rad = radiator_kinds(r, ear, self.meta.get("definition"))
        n = sum(len(v) for v in rad.values())
        direct = bool(rad["Drivers"]) or not n           # (a result without its parts: as before)
        groups = self.driver_groups(r, ear) if multi and direct else []
        singles = self.single_drivers(r, ear) if multi and direct else []
        parts = n > 1                                    # one part (a mouth alone) is the total itself
        self.offer(self.show_outputs, bool(groups))      # B-131: not when each output has one driver
        self.offer(self.show_drivers, bool(singles) or (not multi and parts and bool(rad["Drivers"])))
        for cat, cb in self.show_rad.items():
            self.offer(cb, parts and bool(rad[cat]))
        self.offer(self.show_sum, multi and bool(groups or singles or parts))
        sum_on = not self.offered(self.show_sum) or self.show_sum.isChecked()
        return dict(multi=multi, groups=groups, singles=singles, rad=rad, parts=parts, sum_on=sum_on)

    def sum_label(self, r, ear) -> str:
        """"Summed", or "Summed · Out 2: 9 x DCS165-4" when one output carries every driver (its own entry would
        repeat the curve)."""
        if self.driver_groups(r, ear):
            return "Summed"
        g = self.driver_groups(r, ear, every=True)
        return f"Summed · {g[0][2]}" if len(g) == 1 else "Summed"

    def single_drivers(self, r, ear) -> list:
        """The drivers' own curves under Show > Drivers: [(name, label, curve, tooltip)], the output in brackets. Only
        drivers that share an output with others: a driver alone on its output, or on none, is already that output's
        or its own entry (B-131: it was drawn twice). Drivers of one output with the same curve are one entry, its
        tooltip says so (VM 21.11: "Driver 1-3 · Out 2" read as a grouping of its own)."""
        drv_p = (getattr(r, "drivers", None) or {}).get(ear) or {}
        out = []
        for o, ds in (getattr(r, "outputs", None) or {}).items():
            ds = [d for d in ds if d in drv_p]
            if len(ds) < 2:
                continue
            same = []                                    # [(members, curve)]: equal curves together
            for d in ds:
                cv = np.asarray(drv_p[d][0], complex)
                tol = 1e-6 * float(np.nanmax(np.abs(cv))) if cv.size else 0.0
                hit = next((g for g in same if g[1].shape == cv.shape and np.nanmax(np.abs(g[1] - cv)) <= tol), None)
                if hit is None:
                    same.append(([d], cv))
                else:
                    hit[0].append(d)
            out += [(m[0], f"{_names_text(m)} · {o}", cv, same_curve_tip(m, o), m, o) for m, cv in same]
        return out

    def driver_keys(self, singles) -> list:
        """Per entry of single_drivers: (colour slot, key, key label, key tooltip). The curves of one output's equal
        drivers, same model, share one colour and one key entry, "Driver 1-9 · Out 1" (B-327, the AUT array's nine
        drivers took nine entries of twelve). The values readout still names each curve."""
        dfn = self.meta.get("definition") if getattr(self, "meta", None) else None
        model = {d.name: str((d.params.get("driver") or {}).get("name") or "").strip()
                 for d in (dfn.of_kind("driver") if dfn is not None else [])}
        sets: dict = {}                                  # (output, model) -> the entries' indices
        for i, (_n, _lab, _cv, _tip, members, o) in enumerate(singles):
            mdl = {model.get(m, "") for m in members}
            key = (o, next(iter(mdl))) if len(mdl) == 1 and "" not in mdl else (o, f"#{i}")
            sets.setdefault(key, []).append(i)
        out = [None] * len(singles)
        for slot, (key, idx) in enumerate(sets.items()):
            if len(idx) == 1:
                i = idx[0]
                out[i] = (slot, f"drvkey:{i}", singles[i][1], singles[i][3])
                continue
            members = [m for i in idx for m in singles[i][4]]
            lab = f"{_names_text(members)} · {key[0]}"
            tip = f"{len(members)} x {key[1]}. One curve per driver."
            for i in idx:
                out[i] = (slot, f"drvkey:{key[0]}:{key[1]}", lab, tip)
        return out

    def _draw_time(self):
        """The Time tab: impulse, step or spectral decay at the ear, from the result's band (time of flight out)."""
        from ..engine.timedomain import decay_time, impulse, pre_time, spectral_decay, step
        t = self.plots["Time"]
        r = self.result
        if r is None:
            t.placeholder(EMPTY)
            return
        ear = self.ear.currentText()
        if ear not in r.p:
            t.placeholder("No listening point")
            return
        t.clear()
        f, g = r.f, self.gain
        tof = self._flight(ear)
        view = self.time_view.currentText()
        H = r.p[ear] * g * np.exp(2j * np.pi * f * tof)
        if np.count_nonzero(np.isfinite(H) & (np.abs(H) > 0)) < 8:
            t.placeholder("No finite response at this ear: the time view needs one")
            return
        note = f"band {f[0]:g}-{f[-1]:g} Hz" + (f" · time of flight {tof * 1e3:.2f} ms taken out" if tof else "")
        if view == "Spectral decay":
            ax = t.fig.add_subplot(111)
            _style(ax, "Time [ms]")
            fr, st, L = spectral_decay(f, H)
            pcm = ax.pcolormesh(fr, st * 1e3, np.clip(L, -40, 0), cmap="magma", vmin=-40, vmax=0, shading="auto",
                                rasterized=True)
            cb = t.fig.colorbar(pcm, ax=ax, pad=0.01, fraction=0.035, aspect=30)
            cb.set_label("Level [dB]", color=FG, fontsize=8)
            cb.ax.tick_params(colors=FG, labelsize=7)
            cb.outline.set_edgecolor(GRID)
            ax.grid(False, which="both")
            ax.set_xlim(f[0], f[-1])
            ax.set_ylim(0, st[-1] * 1e3)
            t.title = f"Spectral decay at {ear}"
            self._bands(ax)
        else:
            ax = t.fig.add_subplot(111)
            imp = view == "Impulse"
            _style_lin(ax, "Impulse, peak = 1" if imp else "Step response [Pa]", "Time [ms]")
            tt, y = (impulse if imp else step)(f, H)
            th, hh = impulse(f, H) if not imp else (tt, y)
            end = decay_time(th, hh)
            scale = 1 / max(float(np.max(np.abs(y))), 1e-30) if imp else 1.0
            ax.axhline(0, color=GRID, lw=0.8)
            ax.plot(tt * 1e3, y * scale, **_curve(0), lw=1.3, label=self._current_name("current"), zorder=5)
            kv = self._kept_visible()
            for col, k in kv:
                if ear in k["result"].p:
                    kr = k["result"]
                    Hk = kr.p[ear] * g * np.exp(2j * np.pi * kr.f * tof)
                    if np.count_nonzero(np.isfinite(Hk) & (np.abs(Hk) > 0)) < 8:
                        continue
                    tk, yk = (impulse if imp else step)(kr.f, Hk)
                    ax.plot(tk * 1e3, yk * scale, color=col, lw=1.0, ls="--", label=k["label"])
            ax.set_xlim(-pre_time(f) * 1e3 / 2, end * 1e3)
            if kv:
                _legend(ax, loc="upper right")
            t.title = f"{view} response at {ear}, {self._volts()}"
        _note(ax, note)
        t.draw()

    def _fill_lines(self):
        """The Line tab's list of lines (a new result)."""
        r = self.result
        names = list(r.lines) if r is not None else []
        names += [n for n in self._fem_only() if n not in names]   # B-337: from the FEM field, no Tier 1 line
        cur = self.line_pick.currentData()
        self.line_pick.blockSignals(True)
        self.line_pick.clear()
        for ln in names:
            self.line_pick.addItem(self.line_label(ln), ln)
        if cur in names:
            self.line_pick.setCurrentIndex(names.index(cur))
        self.line_pick.blockSignals(False)
        self._line_chosen(redraw=False)
        self._draw_line()

    def _line_chosen(self, redraw=True):
        """A new line: its length, volume and own frequency (λ/4, a port's fb); the frequency starts there unless one
        was typed or the 3D field is open (the field and the Line tab keep one frequency, VM round 8, V11)."""
        r, ln = self.result, self.line_pick.currentData()
        prof = self._line_profile(ln)
        if prof is None:
            self.line_len.setText("")
            self.line_vol.setText("")
            self._set_tune(None, None, "")
        else:
            L = prof["length"]
            self.line_len.setText(f"{L * 1e3:.0f} mm")
            self.line_vol.setText(f"{prof['volume'] * 1e3:.2f} L")
            ft = self._set_tune(*self._line_tuning(ln, L))
            if not self._line_typed and not self.show3d.isChecked() and r is not None and ft:
                self.line_f.blockSignals(True)
                self.line_f.setValue(float(np.clip(ft, r.f[0], r.f[-1])))
                self.line_f.blockSignals(False)
        if redraw:
            self._draw_line()

    def _line_tuning(self, ln, L):
        """(label, Hz or None, tooltip) of a line's own frequency. A port: fb, its Tier 0 tuning (Helmholtz, or the
        coupled tuning between two chambers), else where its air velocity peaks in the run (below the Tier 1 limit).
        A line: c/4L of its centre length, no end correction; a piece of a line cut by interfaces: the whole line's
        first resonance (tier0.whole_lines, as the SPL marks), the piece's c/4L in the tooltip."""
        r = self.result
        ports = self.meta.get("ports") or {}
        if ln in ports:
            if ports[ln]:
                alone = ln in (self.meta.get("ports_alone") or ())   # a bandpass: Tier 0's figure for this port
                return "fb", float(ports[ln]), ("Tier 0 tuning of this port alone. The system's peaks lie either side"
                                                if alone else "The port's tuning from Tier 0, with both end corrections")
            if r is not None and ln in r.lines:
                v = np.nan_to_num(np.asarray(r.velocity(ln), float))
                fl = self.f_lim()
                ok = r.f <= fl if fl and fl > r.f[0] else np.ones(len(r.f), bool)
                k = int(np.flatnonzero(ok)[np.argmax(v[ok])])
                return "fb", float(r.f[k]), "Where the port's air velocity peaks in this run"
            return "fb", None, ""
        from ..engine.medium import AIR
        own = AIR.c / (4 * L) if L > 0 else None
        ch = next((c for c in self.meta.get("whole_lines") or () if ln in c["lines"] and c["f"]), None)
        if ch is not None:                               # a piece of a cut line: the whole line's, as the SPL marks
            return (f"{ch['name']} λ/4", float(ch["f"][0]),
                    f"Whole line, 1D lossless. This piece alone: c/4L {own:.0f} Hz" if own else "Whole line, 1D lossless")
        return "λ/4", own, "c/4L of this line alone, no end correction. Not the system's tuning"

    def _set_tune(self, label, ft, tip):
        """The λ/4 / fb row: the value as a flat button, clickable when it lies in the run."""
        r = self.result
        self.line_tune_lab.setText(label or "λ/4")
        self._line_tune_f = ft
        inside = bool(ft is not None and r is not None and r.f[0] <= ft <= r.f[-1])
        self.line_tune.setText(f"{ft:.1f} Hz" if ft else "")
        self.line_tune.setEnabled(inside)
        if ft and r is not None:
            tip += ". Click: go to it" if inside else f". Outside {r.f[0]:g}-{r.f[-1]:g} Hz"
        for wd in (self.line_tune, self.line_tune_lab):
            wd.setToolTip(tip)
        return ft

    def _line_tune_go(self):
        """The λ/4 / fb value clicked: the Line tab, and the 3D field when open, at that frequency."""
        if self._line_tune_f is None:
            return
        self._line_typed = False
        before = self.line_f.value()
        self.line_f.setValue(self._line_tune_f)
        if abs(self.line_f.value() - before) < 1e-9:     # already there: the 3D field follows all the same
            self.line_f.valueChanged.emit(self.line_f.value())

    def _fem_only(self) -> list:
        """The line spaces of the run the FEM covers over the whole run: no Tier 1 line, the Line tab reads the FEM
        field (B-337). Listed also before the model of an opened analysis is made (B-347)."""
        if self.result is None or self.fem_line is None:
            return []
        return list(self.meta.get("fem_lines") or ())

    def _line_shown(self) -> bool:
        """The Line tab is the one open: a FEM-only line's centreline may be made there (B-347, 1-2 s once per model)."""
        return self.tabs.currentWidget() is self.line_box

    def _fem_wait(self, ln) -> str:
        """Why a FEM-only line is not drawn before the model of an opened analysis is made (B-347)."""
        if (self.meta.get("analysis") or {}).get("fields"):
            return f"Loading the FEM field of {self.line_label(ln)}."
        from .field_view import FIELD_KEPT
        return f"No FEM field for {self.line_label(ln)}. {FIELD_KEPT}"

    def _line_profile(self, ln):
        m = self.meta.get("model")
        if ln is not None and ln in self._fem_only():
            if m is None:
                return None
            fl = self.fem_line(ln, None, self._line_shown())
            if fl is None:                               # (made when the Line tab opens)
                self._line_due = True
            return None if fl is None or isinstance(fl, str) else dict(length=fl["length"], volume=fl["volume"])
        if m is None or ln is None or ln not in getattr(m, "lines", {}):
            return None
        pr = m.lines[ln]["profile"]
        return dict(length=pr.length, volume=pr.volume_1d)

    def _draw_line(self):
        from ..engine.medium import spl as spl_
        t = self.plots["Line"]
        r = self.result
        if r is None:
            t.placeholder(EMPTY)
            return
        ln = self.line_pick.currentData()
        m, dfn = self.meta.get("model"), self.meta.get("definition")
        only = ln is not None and ln in self._fem_only()
        if only and m is None:                           # B-347: opened, its model not made (yet)
            t.placeholder(self._fem_wait(ln))
            return
        if r.lines and ln is not None and m is None:     # results opened with the project: no Tier 1 network
            t.placeholder("Run Analysis to draw the line")
            return
        if (not r.lines and not only) or ln is None or m is None or dfn is None:
            t.placeholder("No lines or ports in this model")
            return
        from ..engine.tier1 import line_field
        i = int(np.argmin(np.abs(r.f - self.line_f.value())))
        if not self.show3d.isChecked() and abs(self.line_f.value() - float(r.f[i])) > 0.05:
            self.line_f.blockSignals(True)               # B-347: the box at the frequency drawn, the nearest computed
            self.line_f.setValue(float(r.f[i]))          # one (it showed 50.0 Hz, the plot 49.7 Hz). The 3D field
            self.line_f.blockSignals(False)              # open: its bar sets the frequency
        view = self.line_view.currentText()
        if only:                                         # B-337: no Tier 1 line, the FEM field along the centreline
            try:
                fld = self.fem_line(ln, None if view == "Area" else i, self._line_shown())
            except Exception as ex:                      # noqa: BLE001 - shown in the plot
                fld = errors.failed("Reading the FEM field", errors.reason(ex))
            if fld is None:                              # B-347: its centreline is made when the Line tab opens
                self._line_due = True
                self.line_source = "none"
                t.placeholder(f"{self.line_label(ln)} is drawn when the Line tab opens.")
                return
            if isinstance(fld, str) or view == "Area":
                self.line_source = "none"
                t.placeholder(f"{self.line_label(ln)} at {r.f[i]:.1f} Hz, Tier 2: {fld}" if isinstance(fld, str) else
                              LINE_TIER2)
                return
            fem = (fld["p"], fld["u"])
        else:
            try:
                fld = line_field(m, dfn, r, ln, i)
            except Exception as ex:                      # noqa: BLE001 - shown in the plot
                t.placeholder(f"{self.line_label(ln)}: {ex}")
                return
            fem = None
        src = "tier1"
        if self.line_fem is not None and not only:       # a Tier 2 line inside its FEM range: the FEM field
            try:
                fem = self.line_fem(ln, i, fld)
            except Exception:                            # noqa: BLE001 - the Tier 1 line then (titled so)
                fem = None
            if isinstance(fem, str):                     # in the FEM range without its values: not the opened line
                self.line_source = src = "none"
                if self.line_view.currentText() != "Area":
                    t.placeholder(f"{self.line_label(ln)} at {r.f[i]:.1f} Hz, Tier 2: {fem}")
                    return
                fem = None
            elif fem is not None:
                fld = dict(fld, p=fem[0], u=fem[1])
        self.line_source = "fem" if fem is not None else src
        t.clear()
        x, S = fld["x"] * 1e3, (None if fld["S"] is None else fld["S"] * 1e4)
        lc = self._line_colour(ln)                   # the line's colour in the paths view
        ax = t.fig.add_subplot(111)
        g = self.gain
        if view == "Area":
            _style_lin(ax, "Area [cm²]", "Position along the line [mm]")
            ax.fill_between(x, S, color=lc, alpha=0.25, lw=0, step="mid")
            ax.step(x, S, color=lc, lw=1.3, where="mid")
            ax.set_ylim(0, float(S.max()) * 1.15)
            t.title = f"Area profile of {self.line_label(ln)}"
        else:
            if S is not None:                            # the area shaded behind the curve
                back = ax.twinx()
                back.set_facecolor(BG)
                back.fill_between(x, S, color=COLOURS[0], alpha=0.16, lw=0, step="mid")
                back.set_ylim(0, float(S.max()) * 1.6)
                back.set_ylabel("Area [cm²]", color=FG, fontsize=8, alpha=0.7)
                back.tick_params(colors=FG, labelsize=7)
                for sp in back.spines.values():
                    sp.set_color(GRID)
                ax.set_zorder(back.get_zorder() + 1)
                ax.patch.set_visible(False)
            if view == "Pressure":
                _style_lin(ax, "Pressure [dB SPL]", "Position along the line [mm]")
                y = spl_(fld["p"] * g)
            else:
                _style_lin(ax, "Peak air velocity [m/s]", "Position along the line [mm]")
                y = np.sqrt(2) * np.abs(fld["u"]) * g
            ax.plot(x, y, color=lc, lw=1.6)
            lo, hi = float(np.nanmin(y)), float(np.nanmax(y))
            pad = max(hi - lo, 1.0) * 0.15
            ax.set_ylim(lo - pad if view == "Pressure" else 0, hi + pad)
            t.title = f"{view} along {self.line_label(ln)} at {r.f[i]:.1f} Hz, {self._volts()}" + \
                (", Tier 2 FEM field" if fem is not None else "")
            rng = self.line_fem_range(ln) if self.line_fem_range is not None else None
            if fem is not None and rng:                  # the FEM's own limit, not Tier 1's (B-043, VM 12.11 S9): the
                lim_ = f"Tier 2 FEM {rng[2]}, mesh sized for {rng[1]:.0f} Hz. Tier 1 above it."
                t.title += f", FEM valid to {rng[1]:.0f} Hz"   # mesh is sized for its top frequency
                _note(ax, lim_, color=theme.TXT2)
            else:
                above = self.above_limit(r.f[i])         # N6: past what the 1D model holds, as the red band on SPL
                if above:
                    t.title += ", " + above
                    _note(ax, above, color=theme.ERR)
        ax.set_xlim(0, fld["length"] * 1e3)
        tr = ax.get_xaxis_transform()
        for name, xt in sorted(fld["taps"].items(), key=lambda kv: kv[1]):
            if ":" in name and name.split(":")[-1].startswith(("+", "-")):
                continue                                 # a brace's gradient taps: not places on the line
            ax.axvline(xt * 1e3, color=theme.TXT2, lw=0.8, ls=":")
            ax.text(xt * 1e3, 0.98, " " + name.replace("brace:", "").replace(":", " "), transform=tr, rotation=90,
                    color=theme.TXT2, fontsize=7, va="top", ha="right", clip_on=True)
        for key, xa, ha in (("a", 0.0, "left"), ("b", 1.0, "right")):
            end = fld.get(key)
            ax.annotate((end or "closed end").replace(":", " "), xy=(xa, 1.0), xycoords="axes fraction",
                        xytext=(3 if ha == "left" else -3, -3), textcoords="offset points", color=FG, fontsize=7,
                        va="top", ha=ha)
        t.draw()

    def _line_colour(self, ln) -> str:
        """A line's colour as the tree and the paths view show it when drawn (Settings > Colours, the theme: VM round
        8, N9, the Line tab kept the run's), else the one kept with the run."""
        c = None
        if self.line_colour is not None:
            try:
                c = self.line_colour(ln)
            except Exception:                            # noqa: BLE001 - the colour kept with the run
                c = None
        return c or (self.meta.get("line_colours") or {}).get(ln) or COLOURS[0]

    def _flight(self, ear) -> float:
        """Time of flight [s] from the nearest source to the ear (0 without positions)."""
        pt = (self.meta.get("ears") or {}).get(ear)
        srcs = self.meta.get("sources") or []
        if pt is None or not srcs:
            return 0.0
        from ..engine.medium import AIR
        return float(min(np.linalg.norm(np.asarray(s["position"], float) - np.asarray(pt, float)) for s in srcs)) / AIR.c

    def set_signal(self, sig):
        """The definition's DSP chain (the Crossover tab draws it before and after a run)."""
        self.signal = sig
        self._draw_crossover()

    def _draw_crossover(self):
        """The Crossover tab: each output's chain, magnitude and phase; it needs no Tier 1 result."""
        from ..engine import dsp
        t = self.plots["Crossover"]
        t.clear()
        sig = getattr(self, "signal", None)
        if not sig or not sig.get("outputs"):
            t.placeholder("No signal chain. Add one from the Crossover ribbon.")
            return
        f = self.result.f if self.result is not None else np.geomspace(10, 20000, 600)
        try:
            H = dsp.chain_responses(sig, f)
        except ValueError as ex:
            t.placeholder(f"Signal chain: {ex}")
            return
        ax = t.fig.add_subplot(111)                      # the chains' levels; the acoustic phase is the Phase / GD tab
        _style(ax, "Level [dB]")
        for k, o in enumerate(sig["outputs"]):
            h = H[o["id"]]
            lab = f"{o.get('name', o['id'])}: {', '.join(o.get('drivers', [])) or 'no driver'}"
            ax.plot(f, 20 * np.log10(np.maximum(np.abs(h), 1e-6)), **_curve(k), lw=1.3, label=lab)
        if len(H) > 1:
            tot = sum(H.values())
            ax.plot(f, 20 * np.log10(np.maximum(np.abs(tot), 1e-6)), color=FG, lw=0.9, ls=":", label="sum of the chains")
        ax.set_ylim(-48, 12)
        ax.set_xlim(f[0], f[-1])
        mode = sig.get("mode", "digital")
        _note(ax, ("digital, " + f"{float(sig.get('fs', 48000)) / 1000:g} kHz" if mode == "digital" else "analog")
              + (" · bypassed" if sig.get("bypass") else ""))
        _legend(ax, outside=True)
        t.title = "DSP chains"
        t.draw()

    # ---- accuracy limit and directivity ------------------------------------------------------------
    def _tier2_reference(self):
        """B-238: the Tier 2 result of all air spaces that checks the shown Tier 1 result: the same definition and air,
        its FEM range overlapping the run's. The session's last one or a saved analysis; the widest FEM range wins.
        (result, (lo, hi)) or None."""
        r, m = self.result, self.meta
        if r is None or run_kind(m) != "tier1":
            return None
        best = None
        for k in [self.t2_ref] + list(self.kept):
            if not k or k["result"] is r or run_kind(k["meta"]) != "whole" or not _same_model(m, k["meta"]):
                continue
            fem = fem_range(k["meta"])
            if fem is None or fem[1] <= float(r.f[0]) or fem[0] >= float(r.f[-1]):
                continue
            if best is None or fem[1] > best[1][1]:
                best = (k["result"], fem)
        return best

    def _tier2_check(self):
        """B-238: a Tier 1 result's accuracy from a Tier 2 result of the same model where one exists
        (engine.tier_check.checked): the inside spaces' limits replaced by the features' actual deviation. A Tier 2
        result of all air spaces is kept as the session's reference."""
        m, r = self.meta, self.result
        if r is None:
            return
        if run_kind(m) == "whole":
            self.t2_ref = dict(result=r, meta=m)
            return
        acc = m.get("accuracy")
        if not acc:
            return
        base = acc.get("geometric") or acc
        ref = self._tier2_reference()
        if ref is None:
            m["accuracy"] = base
            return
        from ..engine.tier_check import checked
        r2, fem = ref
        try:
            m["accuracy"] = dict(checked(base, r.f, r.Z, {e: spl(p) for e, p in r.p.items()},
                                         r2.f, r2.Z, {e: spl(p) for e, p in r2.p.items()}, fem), geometric=base)
        except Exception:                                # noqa: BLE001 - the geometric limit stays
            m["accuracy"] = base

    def f_lim(self):
        return (self.meta.get("accuracy") or {}).get("f")

    def above_limit(self, f) -> str:
        """'above Tier 1 limit 165 Hz' at a frequency above the run's accuracy limit, else '' (the Line tab, the
        key of the field in the 3D view)."""
        fl = self.f_lim()
        return f"above Tier 1 limit {fl:.0f} Hz" if fl and f is not None and float(f) > fl else ""

    def _bands(self, ax):
        """Red above the Tier 1 accuracy limit (cabinet diffraction not modelled), labelled; no unlabelled band below
        it (audit C6)."""
        fl, r = self.f_lim(), self.result
        if r is None:
            return
        lim = ax.get_xlim()                               # outside the computed range: grey, "Not simulated" (seen
        tr = ax.get_xaxis_transform()                     # x in data, y in axes fraction
        for a, b, x, ha in ((r.f[-1], 1e7, r.f[-1] * 1.03, "left"), (1e-3, r.f[0], r.f[0] / 1.03, "right")):
            ax.axvspan(a, b, color="#9aa0a6", alpha=0.10, lw=0)          # (seen when a pan or a kept run reaches
            ax.text(x, 0.5, "Not simulated", transform=tr, color=theme.TXT2, fontsize=8, ha=ha, va="center",
                    rotation=90, clip_on=True).set_in_layout(False)       # past the computed range)
        ax.set_xlim(*lim)
        if not fl or not self.show_band:
            return
        if fl < r.f[-1]:
            ax.axvspan(fl, r.f[-1], color=RED, alpha=0.08, lw=0)
            label, tip = band_text(self.meta.get("accuracy") or {}, fl, run_kind(self.meta) == "whole")   # B-238: what
            #                                             the limit means, from Tier 2 where a result of the model exists
            a = ax.annotate(label, xy=(fl, 1.0),
                            xycoords=("data", "axes fraction"), xytext=(3, -3), textcoords="offset points", color=RED,
                            fontsize=7, va="top", annotation_clip=True)
            a.set_in_layout(False)                        # B-129: off the zoomed axis it is hidden, and the layout
            a._swv_band = True                            # never makes room for it (the plot narrowed to no numbers)
            if tip:
                a._swv_tip = tip

    def _plane_axes(self) -> str:
        """' (X-Z, floor at y = 0 mm)': the axes of the polar plane for the up axis in use, and the floor."""
        m = self.meta
        up = int(np.argmax(np.abs(m.get("up", [0, 1, 0]))))
        srcs = m.get("sources") or []
        if not srcs:
            return ""
        ref = next((s for s in srcs if s["name"].endswith(":front")), srcs[0])
        if self.pol_plane.currentText().lower() == "horizontal":
            ax = [k for k in range(3) if k != up]
        else:
            n = np.abs(np.asarray(ref["normal"], float))
            n[up] = 0.0
            ax = sorted({int(np.argmax(n)), up})
        txt = "-".join("XYZ"[k] for k in ax)
        fl = [mi for mi in m.get("mirrors", ()) if mi.axis == up]
        if fl:
            txt += f", floor at {'xyz'[up]} = {fl[0].value * 1e3 + 0.0:.0f} mm"
        return f" ({txt})"

    def polar_field(self, angles):
        """SPL (dB, at the drive level) on the chosen arc: array (frequencies, angles)."""
        from ..engine.polar import arc, field
        r, m = self.result, self.meta
        srcs = m.get("sources") or []
        ref = next((s for s in srcs if s["name"].endswith(":front")), srcs[0])
        pts = arc(ref["position"], ref["normal"], m.get("up", [0, 1, 0]), self.pol_plane.currentText().lower(),
                  self.pol_dist.value(), angles)
        mode = {s["name"]: self.pol_mode.currentData() for s in srcs}
        mirrors = m.get("mirrors", ())
        p = field(r.f, r.U, srcs, pts, mirrors, mode) * self.gain
        L = spl(p)
        side = np.asarray(ref["position"], float)        # the cabinet's side of each wall / floor
        for mi in mirrors:
            behind = np.sign(pts[:, mi.axis] - mi.value) != np.sign(side[mi.axis] - mi.value)
            L[:, behind] = np.nan                        # inside the wall: no sound there
        return L

    def _planes_note(self) -> str:
        mirrors = self.meta.get("mirrors", ())
        if not mirrors:
            return ""
        return " · rigid planes " + ", ".join(f"{'xyz'[mi.axis]} = {mi.value * 1e3:.0f} mm" for mi in mirrors) + \
               ", blank behind them"

    def _draw_polar(self):
        r = self.result
        t = self.plots["Polar"]
        t.clear()
        if r is None or not self.meta.get("sources"):
            t.placeholder(EMPTY if r is None else "No sources for a polar plot")
            return
        f, fl = r.f, self.f_lim()
        view = self.pol_view.currentText()
        above = False
        if view == "Polar plot":
            ang = np.arange(-180, 181, 5)
            L = self.polar_field(ang)
            ax = t.fig.add_subplot(111, projection="polar")
            eng = t.fig.get_layout_engine()
            if eng is not None and hasattr(eng, "set"):  # the circle as large as the pane allows
                eng.set(h_pad=0.01, w_pad=0.01, hspace=0.0, wspace=0.0)
            ax.set_facecolor(BG)
            ax.set_theta_zero_location("N")
            ax.set_theta_direction(-1)
            ax.tick_params(colors=FG, labelsize=7)
            ax.grid(color=GRID)
            try:
                want = [float(x) for x in self.pol_freqs.text().replace(";", ",").split(",") if x.strip()]
            except ValueError:
                want = []
            curves = []
            for fw in want:
                i = int(np.argmin(np.abs(f - fw)))
                ref0 = L[i, list(ang).index(0)]
                curves.append((i, L[i] - (ref0 if np.isfinite(ref0) else np.nanmax(L[i]))))
            peak = max((float(np.nanmax(c)) for _i, c in curves if np.any(np.isfinite(c))), default=0.0)
            top = max(6, 3 * int(np.ceil((peak + 1) / 3)))  # the outer ring above the loudest angle: a wall's image
            #                                                 gives +7.5 dB at 160 Hz in quarter space (VM 08.11 P11)
            his = []                                       # above the accuracy limit: dashed, its key text red with
            for k, (i, curve) in enumerate(curves):        # the limit in a tooltip (VM 10.11 V2: no bracket text)
                hi = bool(fl and f[i] > fl)
                above |= hi
                his.append(hi)
                ax.plot(np.radians(ang), np.clip(curve, -30, top), **_curve(k), lw=1.3,
                        ls="--" if hi else "-", label=f"{f[i]:.0f} Hz")
            ax.set_ylim(-30, top)
            ax.set_rlabel_position(157.5)
            ax.set_yticks([-24, -18, -12, -6, 0])
            ax.set_yticklabels(["-24", "-18", "-12", "-6", "0 dB"], color=FG, fontsize=6)
            h, lab = ax.get_legend_handles_labels()
            ax.tick_params(axis="x", pad=1)
            if h:                                          # beside a wide pane, under a tall one: the circle keeps its size
                W, H = t.fig.get_size_inches()
                wide = W > 1.6 * H
                leg = t.fig.legend(h, lab, fontsize=7, facecolor=KEY, edgecolor=GRID, labelcolor=FG,
                                   loc="outside right center" if wide else "outside lower center",
                                   ncol=1 if wide else min(len(h), 4), frameon=True)
                leg.get_frame().set_alpha(0.9)
                leg._swv_src = list(h)
                for txt, hi in zip(leg.get_texts(), his):
                    if hi:
                        txt.set_color(RED)
                        txt._swv_tip = f"Above the Tier 1 accuracy limit, {fl:.0f} Hz"
        elif view == "Sonogram":
            ang = np.arange(-180, 181, 5)
            L = self.polar_field(ang)
            ref0 = L[:, [list(ang).index(0)]]
            rel = L - np.where(np.isfinite(ref0), ref0, np.nanmax(L, axis=1, keepdims=True))
            ax = t.fig.add_subplot(111)
            _style(ax, "Angle [°]")
            im = ax.pcolormesh(f, ang, np.clip(rel.T, -30, 3), shading="auto", cmap="magma", vmin=-30, vmax=3)
            cb = t.fig.colorbar(im, ax=ax, pad=0.01)
            cb.ax.tick_params(colors=FG, labelsize=7)
            cb.set_label("dB re 0°", color=FG, fontsize=8)
            ax.set_yticks(range(-180, 181, 45))
            self._bands(ax)
            above = bool(fl and fl < f[-1])
        else:
            L = self.polar_field(OFF_AXIS)
            ax = t.fig.add_subplot(111)
            _style(ax, "SPL [dB]")
            for k, a in enumerate(OFF_AXIS):
                ax.plot(f, L[:, k], **_curve(k), lw=1.2 if a else 1.6, label=f"{a}°")
            Lf = L[np.isfinite(L)]
            top = np.ceil(Lf.max() / 5) * 5 + 5 if Lf.size else 100.0   # no output at all (sealed): a fixed range
            ax.set_ylim(top - 45, top)
            ax.set_xlim(f[0], f[-1])
            self._bands(ax)
            _legend(ax)
            above = bool(fl and fl < f[-1])
        title = (f"{self.pol_plane.currentText()} plane{self._plane_axes()}, {self.pol_dist.value():g} m, {self._volts()} · "
                 f"{self.pol_mode.currentText()}{self._planes_note()}")
        self.pol_title = t.title = title                   # exported images only; the options say it in the app (R5)
        t.draw()
        acc = self.meta.get("accuracy") or {}
        if fl:
            text = (f"Tier 1 accuracy limit about {fl:.0f} Hz: {acc.get('reason', '')}. Above it, the cabinet's "
                    "diffraction is not modelled. Run Tier 2 for accurate directivity.")
            self.pol_warn.setText(text)
            self.pol_warn.setStyleSheet(f"color:{AMBER if above else theme.TXT2};")
            i = self.tab_index("Polar")
            self.tabs.setTabIcon(i, theme.icon("alert", theme.WARN) if above else QIcon())   # a mark only when it matters
            self.tabs.setTabToolTip(i, f"Tier 1 valid below about {fl:.0f} Hz. Above it, diffraction is not "
                                       "modelled")

    def fit_spl(self):
        """Fit on the SPL plot: the level axis follows the curves again."""
        self._yhold = None
        self.redraw()

    def _markers(self, ax, ymin):
        """Tier 0 frequencies as short labelled ticks along the bottom of the plot."""
        f0, f1 = self.result.f[0], self.result.f[-1]
        used = []
        tips = self.meta.get("marker_tips") or {}
        for text, fm in self.meta.get("markers", []):
            if not (f0 <= fm <= f1) or any(abs(np.log(fm / u)) < 0.04 for u in used):
                continue                                   # one label per spot: the plot stays readable
            used.append(fm)
            ax.axvline(fm, ymax=0.06, color=T0, lw=0.9)
            a = ax.annotate(text, xy=(fm, 0.0), xycoords=("data", "axes fraction"), xytext=(2, 14),
                            textcoords="offset points", rotation=90, color=T0, fontsize=6.5, va="bottom", ha="left",
                            annotation_clip=True)       # at the plot's foot whatever the level zoom; off the axis
            a.set_in_layout(False)                      # hidden, never counted by the layout (B-129)
            a._swv_tip = tips.get(text) or f"Tier 0: {text}"   # the tooltip over the label (PlotTab._motion)

    # ---- SPL smoothing (right-click > Smoothing; display only) ------------------------------------------------
    def _smoothing_choices(self):
        return [("None" if n == 0 else f"1/{n} octave", lambda n=n: self.set_smoothing(n), n == self.smoothing)
                for n in SMOOTHING]

    def set_smoothing(self, n: int, emit: bool = True):
        """The SPL plot's smoothing, 1/n octave (0 none): every curve on the plot as drawn, the readout with it; the
        result, the exports' data and the other tabs unchanged. emit: remembered in the settings."""
        n = int(n) if int(n or 0) in SMOOTHING else 0
        changed = n != self.smoothing
        self.smoothing = n
        self._smooth_spl()
        self.plots["SPL"].draw()
        if emit and changed:
            self.smoothingChanged.emit(n)

    def _smooth_spl(self):
        """Every line with more than 2 points on the SPL plot from its drawn (unsmoothed) values: the sum, the drivers,
        kept runs, max SPL, the FRD extension. The note under the plot and the exported title say it."""
        import re
        t = self.plots["SPL"]
        n = self.smoothing
        for ax in t.fig.axes:
            groups = {}                                  # a run's curve and its FRD extension: one curve (no step
            for ln in ax.lines:                          # at the join from two windows cut at their own ends)
                raw = getattr(ln, "_swv_raw", None)
                if raw is None:
                    x, y = np.asarray(ln.get_xdata(), float), np.asarray(ln.get_ydata(), float)
                    if x.shape != y.shape or (x.size <= 2 and not getattr(ln, "_swv_join", None)):
                        continue
                    raw = ln._swv_raw = (x, y)
                groups.setdefault(getattr(ln, "_swv_join", None) or id(ln), []).append(ln)
            for lines in groups.values():
                raws = [ln._swv_raw for ln in lines]
                x, y = np.concatenate([r[0] for r in raws]), np.concatenate([r[1] for r in raws])
                ys = smooth_octave(x, y, n) if n and x.size > 2 else y
                cut = np.cumsum([r[0].size for r in raws])[:-1]
                for ln, part in zip(lines, np.split(ys, cut)):
                    ln.set_ydata(part)
            for a in [a for a in ax.texts if getattr(a, "_swv_smooth", False)]:
                a.remove()
        if n and t.fig.axes:
            _note(t.fig.axes[0], smoothing_text(n))._swv_smooth = True
        title = re.sub(r" · 1/\d+ oct smoothing$", "", t.title)
        t.title = title + (f" · {smoothing_text(n)}" if n and title else "")

    def frequency_range(self):
        """Right-click > Frequency range on the SPL plot: extend it above the run with the drivers' FRD data, up to a
        frequency (VM 04.11: no new simulation, noted on the plot)."""
        from PySide6.QtWidgets import QDialog, QDialogButtonBox, QFormLayout
        r = self.result
        if r is None:
            return
        fj = float(r.f[-1])
        d = QDialog(self)
        d.setWindowTitle("Frequency range")
        place(d, "frequency_range")
        form = QFormLayout(d)
        on = QCheckBox("Extend with the drivers' FRD data")
        want_on, want_top = self.frd_choice if self.frd_choice is not None else (self.frd_top is not None, None)
        on.setChecked(bool(want_on or self.frd_top is not None))
        top = SnapSpin()                                 # a typed value out of range snaps to the limit
        top.setRange(float(round(fj)), 40000.0)          # Up to the run's top: no extension (VM 08.11 P21)
        top.setDecimals(0)
        top.setSuffix(" Hz")
        top.setValue(self.frd_top or want_top or 20000.0)
        top.setEnabled(on.isChecked())
        on.toggled.connect(top.setEnabled)
        form.addRow(on)
        form.addRow("Up to", top)
        note = QLabel(f"The run ends at {fj:.0f} Hz. Above it, the plots use each driver's library FRD, matched at "
                      f"{fj:.0f} Hz and passed through its signal chain. That part is shaded and has no cabinet, port "
                      "or line effects.")
        note.setWordWrap(True)
        note.setStyleSheet(f"color:{theme.TXT2};")
        form.addRow(note)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(d.accept)
        bb.rejected.connect(d.reject)
        form.addRow(bb)
        self.freq_dialog = d                             # (for tests)
        d.accepted.connect(lambda: self._frd_accept(on.isChecked(), top.value(), fj))
        d.open()

    def _frd_accept(self, on, f, fj):
        """OK in Frequency range: Up to at or near the run's top is no extension; the box stays as the user set it."""
        self.frd_choice = (on, f)
        self.set_frd_top(f if on and f > 1.01 * fj else None, keep_choice=True)

    def set_frd_top(self, f, keep_choice=False):
        self.frd_top = float(f) if f else None
        if not keep_choice:
            self.frd_choice = None
        self.redraw()

    def _frd_ext(self, r, ear):
        if not self.frd_top or self.meta.get("definition") is None:
            return None
        try:
            from ..engine.measured import frd_extension
            return frd_extension(self.meta["definition"], r, ear, self.frd_top)
        except Exception:                                # noqa: BLE001 - no extension then
            return None

    def _volts(self):
        r = self.result
        es = sorted(set(e * self.gain for e in r.E.values()))
        return ", ".join(f"{e:.3g} V" for e in es)

    # ---- export -------------------------------------------------------------------------------
    EXPORTS = (("frd", "SPL at each ear (FRD)", True), ("zma", "Impedance of each driver (ZMA)", True),
               ("frd_drivers", "SPL of each driver through its DSP chain (FRD)", False),
               ("excursion", "Excursion of each driver and radiator (CSV)", False),
               ("velocity", "Air velocity in each port and line (CSV)", False),
               ("csv", "All curves in one table (CSV)", False), ("images", "Plot images of every tab (PNG)", False))

    def export_to(self, folder, kinds, stem="result", progress=None) -> list[Path]:
        """The chosen exports into a folder: one file per ear / driver for FRD and ZMA, CSV tables, PNG images.
        progress(k, n, kind): called before each kind."""
        r, folder = self.result, Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        out = []
        todo = [k for k, _t, _o in self.EXPORTS if k in kinds]
        step = iter(range(len(todo)))

        def at(kind):
            if progress is not None and kind in kinds:
                progress(next(step, 0), len(todo), kind)
        safe = lambda n: "".join(c if c.isalnum() or c in "-_ " else "_" for c in n).strip().replace(" ", "_")  # noqa: E731
        at("frd")
        if "frd" in kinds:
            cur = self.ear.currentText()
            self.ear.blockSignals(True)
            try:                                         # a failed write leaves the choice as it was, live
                for ear in r.p:
                    self.ear.setCurrentText(ear)
                    out.append(self.write("frd", folder / f"{stem}_{safe(ear)}.frd"))
            finally:
                self.ear.setCurrentText(cur)
                self.ear.blockSignals(False)
        at("zma")
        if "zma" in kinds:
            cur = self.driver.currentText()
            self.driver.blockSignals(True)
            try:
                for drv in list(r.Z) + self.amp_entries(r):
                    self.driver.setCurrentText(drv)
                    out.append(self.write("zma", folder / f"{stem}_{safe(drv)}.zma"))
            finally:
                self.driver.setCurrentText(cur)
                self.driver.blockSignals(False)
        g = self.gain
        at("frd_drivers")
        if "frd_drivers" in kinds and getattr(r, "drivers", None):
            for ear, dd in r.drivers.items():
                for drv, (pf, _) in dd.items():
                    path = folder / f"{stem}_{safe(ear)}_{safe(drv)}.frd"
                    body = "".join(f"{fi:.4f} {m:.4f} {ph:.4f}\n" for fi, m, ph in
                                   zip(r.f, spl(pf) + 20 * np.log10(g), np.degrees(np.angle(pf))))
                    path.write_text(f"* SolidWaves Tier 1 SPL of {drv} through its DSP chain at {ear}, {self._volts()} in\n"
                                    "* Freq[Hz]  dB SPL  Phase[deg]\n" + body,   # text-rule: not shown
                                    encoding="ascii")
                    out.append(path)
        def table(path, cols):
            names = list(cols)
            rows = ["Freq[Hz]," + ",".join(names)]
            rows += [f"{fi:.4f}," + ",".join(f"{cols[n][i]:.6g}" for n in names) for i, fi in enumerate(r.f)]
            path.write_text("\n".join(rows) + "\n", encoding="utf-8")
            out.append(path)
        at("excursion")
        if "excursion" in kinds:
            table(folder / f"{stem}_excursion.csv",
                  {f"{d} peak [mm]": np.sqrt(2) * np.abs(r.x[d]) * g * 1e3 for d in r.x})
        at("velocity")
        if "velocity" in kinds and r.lines:
            table(folder / f"{stem}_air_velocity.csv",
                  {f"{self.line_label(ln)} peak [m/s]": r.velocity(ln) * g for ln in r.lines})
        at("csv")
        if "csv" in kinds:
            cols = {}
            for ear, pp in r.p.items():
                cols[f"SPL {ear} [dB]"] = spl(pp) + 20 * np.log10(g)
                cols[f"Phase {ear} [deg]"] = np.degrees(np.angle(pp))
            for d, Z in r.Z.items():
                cols[f"|Z| {d} [ohm]"] = np.abs(Z)
                cols[f"Phase Z {d} [deg]"] = np.degrees(np.angle(Z))
            for d in r.x:
                cols[f"Excursion {d} peak [mm]"] = np.sqrt(2) * np.abs(r.x[d]) * g * 1e3
            table(folder / f"{stem}_all.csv", cols)
        at("images")
        if "images" in kinds:
            cur = self.tabs.currentIndex()
            try:
                for name, t in self.plots.items():
                    i = self.tab_index(name)
                    self.tabs.setCurrentIndex(i)
                    path = folder / f"{stem}_{safe(name)}.png"
                    t.save_image(path)
                    out.append(path)
            finally:
                self.tabs.setCurrentIndex(cur)
        return out

    def export_dialog(self, stem="result"):
        """Export (the Results ribbon): what to write, and where."""
        from PySide6.QtWidgets import QDialog, QDialogButtonBox, QFileDialog
        if self.result is None:
            return None
        dlg = QDialog(self)
        dlg.setWindowTitle("Export results")
        place(dlg, "export_results")
        v = QVBoxLayout(dlg)
        boxes = {}
        for k, text, on in self.EXPORTS:
            cb = QCheckBox(text)
            cb.setChecked(on)
            boxes[k] = cb
            v.addWidget(cb)
        h = QHBoxLayout()
        folder = QLineEdit(str(Path.home()))
        pick = QPushButton("Folder…")
        pick.clicked.connect(lambda: folder.setText(QFileDialog.getExistingDirectory(dlg, "Export to", folder.text())
                                                    or folder.text()))
        h.addWidget(QLabel("Folder"))
        h.addWidget(folder, 1)
        h.addWidget(pick)
        v.addLayout(h)
        name = QLineEdit(stem)
        h2 = QHBoxLayout()
        h2.addWidget(QLabel("File names start with"))
        h2.addWidget(name, 1)
        v.addLayout(h2)
        note = QLabel(f"At the drive level shown ({self._volts()}).")
        note.setStyleSheet(f"color:{theme.TXT2};")
        v.addWidget(note)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.button(QDialogButtonBox.Ok).setText("Export")
        bb.accepted.connect(dlg.accept)
        bb.rejected.connect(dlg.reject)
        v.addWidget(bb)
        dlg.boxes, dlg.folder, dlg.stem = boxes, folder, name
        dlg.accepted.connect(lambda: setattr(dlg, "written", self._export_run(
            folder.text(), [k for k, cb in boxes.items() if cb.isChecked()], name.text().strip() or stem)))
        dlg.open()
        return dlg

    def _export_run(self, folder, kinds, stem) -> list[Path]:
        """Export with a progress bar; the files written, or the reason it failed, in the Log (a failure also in a
        message box)."""
        from PySide6.QtWidgets import QApplication, QMessageBox, QProgressDialog
        names = dict((k, t) for k, t, _o in self.EXPORTS)
        bar = QProgressDialog("Exporting results", None, 0, max(len(kinds), 1), self)
        bar.setWindowTitle("Export results")
        bar.setMinimumDuration(0)
        bar.setValue(0)
        self._export_bar = bar

        def step(k, n, kind):
            bar.setMaximum(n)
            bar.setValue(k)
            bar.setLabelText(f"Exporting: {names.get(kind, kind)}")
            QApplication.processEvents()
        try:
            out = self.export_to(folder, kinds, stem, progress=step)
        except Exception as ex:                          # noqa: BLE001 - any failure is reported, not swallowed
            bar.close()
            self.logMessage.emit(f"Export failed. {errors.reason(ex)}")
            if not getattr(self.window(), "_no_prompt", False):
                QMessageBox.warning(self, "Export results", f"Not written. {errors.reason(ex)}")
            return []
        bar.setValue(bar.maximum())
        bar.close()
        self.logMessage.emit(f"Exported {len(out)} file{'s' if len(out) != 1 else ''} to {folder}")
        return out

    def write(self, kind: str, path) -> Path:
        r = self.result
        path = Path(path)
        if kind == "frd":
            ear = self.ear.currentText()
            mag, ph = spl(r.p[ear]) + 20 * np.log10(self.gain), np.degrees(np.angle(r.p[ear]))
            head = f"* SolidWaves Tier 1 SPL at {ear}, {self._volts()}\n* Freq[Hz]  dB SPL  Phase[deg]\n"   # text-rule: not shown
            if self.f_lim():
                head += (f"* Tier 1 accuracy limit about {self.f_lim():.0f} Hz: "
                         f"{self.meta['accuracy'].get('reason', '')}. Above it, run Tier 2.\n")
        else:
            drv = self.driver.currentText()
            Z = self.z_of(r, drv)
            mag, ph = np.abs(Z), np.degrees(np.angle(Z))
            head = f"* SolidWaves Tier 1 impedance of {drv}\n* Freq[Hz]  Impedance[Ohm]  Phase[deg]\n"   # text-rule: not shown
        body = "".join(f"{fi:.4f} {m:.4f} {p:.4f}\n" for fi, m, p in zip(r.f, mag, ph))
        path.write_text(head + body, encoding="ascii")
        return path
