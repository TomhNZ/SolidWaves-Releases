"""The docked tools of the signal chain: a block's settings (filter type, slope, frequency, Q, EQ bands, gain,
delay, polarity, bypass), an output's drivers, an input's name. Every change previews live in the results; OK
keeps it as one undo step, Cancel / Esc goes back."""
from __future__ import annotations

import copy
import json

import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFormLayout,
                               QGridLayout, QGroupBox, QHBoxLayout, QLabel, QLineEdit, QListWidget, QListWidgetItem,
                               QPushButton, QVBoxLayout, QWidget)

from ..engine import dsp
from . import theme
from .dialog_base import _note, _spin
from .signal_editor import block_name

FAMILIES = (("BW", "Butterworth"), ("LR", "Linkwitz-Riley"), ("BES", "Bessel"), ("VQ", "Variable Q"))
SLOPES = {"BW": (1, 2, 3, 4, 5, 6, 7, 8), "LR": (2, 4, 6, 8), "BES": (1, 2, 3, 4, 5, 6), "VQ": (2,)}
BAND_TYPES = (("peak", "Peak"), ("notch", "Notch"), ("lowshelf", "Low shelf"), ("highshelf", "High shelf"),
              ("allpass", "All-pass"))


def _find(sig, nid):
    for kind, key in (("block", "blocks"), ("input", "inputs"), ("output", "outputs")):
        for x in sig.get(key, []):
            if x["id"] == nid:
                return kind, x
    return None, None


class BlockTool(QDialog):
    """Docked in the side pane like the element tools."""

    def __init__(self, window, nid: str):
        super().__init__(window)
        self.w, self.nid = window, nid
        self.orig = copy.deepcopy(window.definition.signal)
        self.sig = copy.deepcopy(self.orig)
        self.kind, self.item = _find(self.sig, nid)
        if self.item is None:
            raise KeyError(nid)
        what = {"input": "Input", "output": "Output"}.get(self.kind) or dsp.BLOCK_TYPES.get(self.item["type"], "Block")
        nm = (self.item.get("name") or block_name(self.item)) if self.kind == "block" else self.item.get("name", nid)
        self.setWindowTitle(what if nm == what else f"{what} · {nm}")
        v = QVBoxLayout(self)
        f = QFormLayout()
        self.name = QLineEdit(self.item.get("name") or (block_name(self.item) if self.kind == "block" else nid))
        self.name.textEdited.connect(lambda _t: self._changed())
        f.addRow("Name", self.name)
        v.addLayout(f)
        self._busy = True
        self.fields = {}
        if self.kind == "block":
            self._block_fields(v)
        elif self.kind == "output":
            self._output_fields(v)
        else:
            v.addWidget(_note("The program input: its level is the results' Drive (2.83 V = 0 dB)."))
        self._busy = False
        if self.kind == "block":
            from .results import PlotTab
            self.plot = PlotTab(static=True)              # a picture of the block: no zoom or pan
            self.plot.setFixedHeight(170)
            self.plot.curve_unit = "dB"                  # the readout: the curve at the cursor's frequency (N10)
            self.plot.reset = self._draw
            v.addWidget(self.plot)
            self._draw()
        v.addStretch(1)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.ok = bb.button(QDialogButtonBox.Ok)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        v.addWidget(bb)

    # ---- fields --------------------------------------------------------------------------------
    def _combo(self, items, cur):
        cb = QComboBox()
        for key, text in items:
            cb.addItem(text, key)
        cb.setCurrentIndex(max(0, cb.findData(cur)))
        cb.currentIndexChanged.connect(lambda _i: self._changed())
        return cb

    def _num(self, val, lo, hi, dec, unit, step=1.0):
        sp = _spin(float(val), lo, hi, dec, unit, step)
        sp.valueChanged.connect(lambda _v: self._changed())
        return sp

    def _block_fields(self, v):
        b, t = self.item, self.item["type"]
        g = QGroupBox(dsp.BLOCK_TYPES.get(t, t))
        f = QFormLayout(g)
        F = self.fields
        if t in ("hp", "lp", "bp", "xo"):
            F["family"] = self._combo(FAMILIES if t != "xo" else FAMILIES[:3], b.get("family", "LR"))
            F["order"] = QComboBox()
            F["family"].currentIndexChanged.connect(lambda _i: self._slopes())
            F["order"].currentIndexChanged.connect(lambda _i: self._changed())
            f.addRow("Type", F["family"])
            f.addRow("Slope", F["order"])
            self._slopes(int(b.get("order", 4)))
        if t in ("hp", "lp"):
            F["f"] = self._num(b["f"], 1, 40000, 1, " Hz", 10)
            F["Q"] = self._num(b.get("Q", 0.707), 0.1, 20, 3, "", 0.05)
            f.addRow("Frequency", F["f"])
            f.addRow("Q", F["Q"])
            self._q_row = (f, F["Q"])
        elif t == "bp":
            F["f_low"] = self._num(b["f_low"], 1, 40000, 1, " Hz", 10)
            F["f_high"] = self._num(b["f_high"], 1, 40000, 1, " Hz", 10)
            f.addRow("High-pass at", F["f_low"])
            f.addRow("Low-pass at", F["f_high"])
        elif t == "xo":
            fx = list(b["f"]) if isinstance(b["f"], (list, tuple)) else [b["f"]]
            F["fx"] = [self._num(x, 1, 40000, 1, " Hz", 10) for x in fx]
            for i, sp in enumerate(F["fx"]):
                f.addRow("Crossover" if len(fx) == 1 else ("Low / mid" if i == 0 else "Mid / high"), sp)
        elif t == "allpass":
            F["order"] = self._combo((("1", "1st order"), ("2", "2nd order")), str(b.get("order", 2)))
            F["f"] = self._num(b["f"], 1, 40000, 1, " Hz", 10)
            F["Q"] = self._num(b.get("Q", 0.707), 0.1, 20, 3, "", 0.05)
            f.addRow("Order", F["order"])
            f.addRow("Frequency", F["f"])
            f.addRow("Q", F["Q"])
        elif t in ("peq", "notch", "shelf"):              # the bands are their own groups (no empty box above)
            g.deleteLater()
            self._bands(v, b.get("bands") or [])
            self._bypass(v, b)
            return
        elif t == "gain":
            F["db"] = self._num(b.get("db", 0.0), -80, 40, 1, " dB", 0.5)
            f.addRow("Gain", F["db"])
        elif t == "delay":
            F["ms"] = self._num(b.get("ms", 0.0), 0, 1000, 3, " ms", 0.01)
            self.mm = QLabel("")
            f.addRow("Delay", F["ms"])
            f.addRow("", self.mm)
        elif t == "polarity":
            F["invert"] = QCheckBox("Inverted")
            F["invert"].setChecked(bool(b.get("invert")))
            F["invert"].toggled.connect(lambda _o: self._changed())
            f.addRow(F["invert"])
        elif t == "mix":
            f.addRow(_note("Sums every wire into it."))
        v.addWidget(g)
        self._bypass(v, b)
        if hasattr(self, "_q_row"):                      # Q only for the Variable Q family
            self._q_row[0].setRowVisible(F["Q"], F["family"].currentData() == "VQ")

    def _bypass(self, v, b):
        self.fields["bypass"] = QCheckBox("Bypass")
        self.fields["bypass"].setChecked(bool(b.get("bypass")))
        self.fields["bypass"].toggled.connect(lambda _o: self._changed())
        v.addWidget(self.fields["bypass"])

    def _slopes(self, want=None):
        F = self.fields
        cb = F["order"]
        cur = want or cb.currentData()
        cb.blockSignals(True)
        cb.clear()
        for o in SLOPES[F["family"].currentData()]:
            cb.addItem(f"{6 * o} dB/oct", o)
        i = cb.findData(cur)
        cb.setCurrentIndex(i if i >= 0 else min(1, cb.count() - 1))
        cb.blockSignals(False)
        if "Q" in F and hasattr(self, "_q_row"):
            self._q_row[0].setRowVisible(F["Q"], F["family"].currentData() == "VQ")
        self._changed()

    def _bands(self, v, bands):
        self.band_box = QVBoxLayout()
        v.addLayout(self.band_box)
        self.band_rows = []
        for bd in bands:
            self._add_band(bd)
        if self.item["type"] == "peq":
            add = QPushButton("Add band")
            add.clicked.connect(lambda: (self._add_band(dict(type="peak", f=1000.0, Q=1.0, gain=0.0, on=True)),
                                         self._changed()))
            v.addWidget(add)

    def _add_band(self, bd):
        t = self.item["type"]
        g = QGroupBox(f"Band {len(self.band_rows) + 1}")
        gl = QGridLayout(g)
        on = QCheckBox("On")
        on.setChecked(bd.get("on", True))
        on.toggled.connect(lambda _o: self._changed())
        types = BAND_TYPES if t == "peq" else ([x for x in BAND_TYPES if x[0] == "notch"] if t == "notch" else
                                               [x for x in BAND_TYPES if "shelf" in x[0]])
        ty = self._combo(types, bd.get("type", types[0][0]))
        fq = self._num(bd.get("f", 1000.0), 1, 40000, 1, " Hz", 10)
        q = self._num(bd.get("Q", 1.0), 0.1, 50, 3, "", 0.05)
        gn = self._num(bd.get("gain", 0.0), -40, 24, 1, " dB", 0.5)
        gl.addWidget(on, 0, 0)
        gl.addWidget(ty, 0, 1, 1, 2)
        if t == "peq":
            rm = QPushButton("Remove")
            rm.clicked.connect(lambda: self._remove_band(g))
            gl.addWidget(rm, 0, 3)
        for c, (lab, wdg) in enumerate((("f", fq), ("Q", q), ("Gain", gn))):
            gl.addWidget(QLabel(lab), 1 + c // 2, (c % 2) * 2)
            gl.addWidget(wdg, 1 + c // 2, (c % 2) * 2 + 1)
        self.band_box.addWidget(g)
        self.band_rows.append((g, on, ty, fq, q, gn))

    def _remove_band(self, g):
        self.band_rows = [r for r in self.band_rows if r[0] is not g]
        g.setParent(None)
        g.deleteLater()
        self._changed()

    DRV_COLS = 3                                         # the Out tool's driver list: columns

    def _output_fields(self, v):
        g = QGroupBox("Drivers on this output")
        gl = QGridLayout(g)                              # three columns (nine drivers: 3 x 3, VM 11.11, R19)
        self.drv_boxes = {}
        mine = set(self.item.get("drivers", []))
        where = {d: o.get("name", o["id"]) for o in self.sig.get("outputs", []) for d in o.get("drivers", [])}
        for k, d in enumerate(self.w.definition.of_kind("driver")):
            other = d.name not in mine and d.name in where
            cb = QCheckBox(d.name + (f" · now on {where[d.name]}" if other else ""))
            cb.setChecked(d.name in mine)
            cb.setToolTip(f"Ticked: moves {d.name} from {where[d.name]} to this output" if other else
                          "A driver plays from one output")
            cb.toggled.connect(lambda _o: self._changed())
            gl.addWidget(cb, k // self.DRV_COLS, k % self.DRV_COLS)
            self.drv_boxes[d.name] = cb
        v.addWidget(g)
        self.fields["invert"] = QCheckBox("Invert signal")
        self.fields["invert"].setChecked(bool(self.item.get("invert")))
        self.fields["invert"].toggled.connect(lambda _o: self._changed())
        v.addWidget(self.fields["invert"])
        self._wiring_box(v)

    def _wiring_box(self, v):
        """Wiring of the drivers on this output: parallel, series, series-parallel (drivers per string), the string
        order and reversed drivers, the amplifier load."""
        from ..engine import wiring
        from .results import LOW_LOAD
        g = QGroupBox("Wiring")
        self.wiring_group = g
        f = QFormLayout(g)
        F = self.fields
        F["wiring"] = self._combo(wiring.WIRINGS, self.item.get("wiring", "parallel"))
        F["wiring"].setToolTip("How the drivers on this output connect to the amplifier channel")
        f.addRow("Connection", F["wiring"])
        F["series"] = QComboBox()
        F["series"].setToolTip("Drivers in series within a string, strings in parallel")
        F["series"].currentIndexChanged.connect(lambda _i: self._changed())
        f.addRow("Drivers per string", F["series"])
        self._wiring_form = f
        self.load_line = QLabel("")                      # Re, min |Z|; the string voltages in its tooltip
        self.load_line.setWordWrap(True)
        self.load_warn = QLabel("")                      # "Load 0.39 Ω" in red below the rating of most amplifiers
        self.load_warn.setStyleSheet(f"color:{theme.ERR};")
        self.load_warn.setToolTip(f"Below the {LOW_LOAD:g} Ω rating of most amplifiers")
        self.differ_note = _note("")
        self.string_warn = QLabel("")
        self.string_warn.setWordWrap(True)
        self.string_warn.setStyleSheet(f"color:{theme.WARN};")
        for wd in (self.load_line, self.load_warn, self.string_warn, self.differ_note):
            f.addRow(wd)                                 # shown / hidden as rows (no gaps over the list, VM 09.11)
        self.string_list = QListWidget()
        self.string_list.setDragDropMode(QAbstractItemView.InternalMove)
        self.string_list.setToolTip("Strings are consecutive drivers. Drag to reorder. Tick to reverse polarity.")
        self.string_list.setStyleSheet(                  # the tick boxes readable on the dark theme too
            f"QListWidget::indicator {{ width: 12px; height: 12px; border: 1px solid {theme.FIELDHOVER};"
            f" border-radius: 2px; background: {theme.PANEL2}; }}"
            f" QListWidget::indicator:checked {{ background: {theme.WARN}; border-color: {theme.BRIGHT}; }}")
        later = lambda *_a: None if self._busy else QTimer.singleShot(0, self._changed)   # noqa: E731 - the list
        self.string_list.model().rowsMoved.connect(later)    # is rebuilt after the view has finished the drop
        self.string_list.itemChanged.connect(later)
        f.addRow(self.string_list)
        mv = QHBoxLayout()
        for text, fn in (("Move up", lambda: self._move_driver(-1)), ("Move down", lambda: self._move_driver(1)),
                         ("Reverse", self._reverse_driver)):
            b = QPushButton(text)
            b.clicked.connect(lambda _c=False, fn=fn: fn())
            mv.addWidget(b)
        mv.addStretch(1)
        f.addRow(mv)
        v.addWidget(g)
        self._wiring_fill()

    def _reverse_driver(self):
        x = self.string_list.currentItem()
        if x is not None:
            x.setCheckState(Qt.Unchecked if x.checkState() == Qt.Checked else Qt.Checked)

    def _wiring_fill(self):
        """The wiring widgets for the output's current drivers (after a tick in the driver list)."""
        from ..engine import wiring
        it, F = self.item, self.fields
        ds = list(it.get("drivers", []))
        n = len(ds)
        was = self._busy
        self._busy = True
        self.wiring_group.setEnabled(n > 1)
        divs = wiring.divisors(max(n, 1))
        cur = int(it.get("series") or 0) or min(divs, key=lambda k: (abs(k - np.sqrt(n)), k))   # 9 -> 3 x 3
        F["series"].clear()
        sizes = sorted(set(divs) | ({cur} if 1 <= cur <= n and it.get("wiring") == "sp" else set()))
        for k in sizes:                                  # a saved size that does not divide: shown as it solves
            F["series"].addItem(f"{k}  ({n // k} string{'s' if n // k != 1 else ''})" if n % k == 0 else
                                f"{k}  ({wiring.describe(dict(drivers=ds, wiring='sp', series=k))}, unequal)", k)
        i = F["series"].findData(cur)
        F["series"].setCurrentIndex(i if i >= 0 else max(0, F["series"].count() - 1))
        self._wiring_form.setRowVisible(F["series"], F["wiring"].currentData() == "sp")
        rev = set(it.get("reverse", []))
        row = self.string_list.currentRow()
        self.string_list.clear()
        st = wiring.strings(it) if n else []
        si = {d: k for k, s in enumerate(st) for d in s}
        for d in ds:
            x = QListWidgetItem((f"String {si.get(d, 0) + 1} · {d}" if 1 < len(st) < n else d)
                                + (" · reversed" if d in rev else ""))
            x.setData(Qt.UserRole, d)
            x.setFlags(x.flags() | Qt.ItemIsUserCheckable | Qt.ItemIsDragEnabled)
            x.setCheckState(Qt.Checked if d in rev else Qt.Unchecked)
            x.setToolTip("Ticked: connected with reversed polarity")
            self.string_list.addItem(x)
        h = self.string_list.sizeHintForRow(0) if n else 18
        self.string_list.setFixedHeight(min(max(n, 2), 9) * max(h, 16) + 6)   # all drivers of a 3 x 3 in view
        if 0 <= row < n:
            self.string_list.setCurrentRow(row)
        self._busy = was
        self._load_text()

    def _move_driver(self, k):
        lw = self.string_list
        r = lw.currentRow()
        if r < 0 or not 0 <= r + k < lw.count():
            return
        x = lw.takeItem(r)
        lw.insertItem(r + k, x)
        lw.setCurrentRow(r + k)
        self._changed()

    def _load_text(self):
        """The load line: Re of the group, Tier 1's min |Z| of the amplifier load, a warning below 2 ohm, the
        series voltage spread, a note when the drivers differ."""
        from ..engine import wiring
        from .results import LOW_LOAD
        it = self.item
        ds = list(it.get("drivers", []))
        defs = {d.name: d for d in self.w.definition.of_kind("driver")}
        Re = {d: (defs[d].params.get("driver") or {}).get("Re") for d in ds if d in defs}
        R = wiring.nominal(it, Re)
        name = it.get("name", it["id"])
        r = getattr(getattr(self.w, "results", None), "result", None)
        Z = (getattr(r, "Z_out", None) or {}).get(name) if r is not None else None
        parts = [f"{len(ds)} drivers, {wiring.describe(it)}"]
        if R:
            parts.append(f"Re {R:.2f} Ω")
        lo, at = None, ""
        if Z is not None and len(Z) == len(r.f):
            band = (r.f >= 20) & (r.f <= 500)
            band = band if band.any() else np.ones(len(r.f), bool)
            k = int(np.argmin(np.where(band, np.abs(Z), np.inf)))
            lo, at = float(np.abs(Z[k])), f" at {r.f[k]:.0f} Hz"
        low = lo if lo is not None else R
        warn = len(ds) > 1 and low is not None and low < LOW_LOAD
        if lo is not None and not warn:
            parts.append(f"min |Z| {lo:.2f} Ω{at}")
        elif lo is None and len(ds) > 1:
            parts.append("|Z| after Tier 1")
        self.load_line.setText(" · ".join(parts) if len(ds) > 1 else "")
        self.load_warn.setText(f"Load {low:.2f} Ω{at}" if warn else "")   # red, the rating in its tooltip
        sp = ""
        st = [s for s in wiring.strings(it) if len(s) > 1]
        vs = (getattr(r, "V_string", None) or {}) if r is not None else {}
        if st and all(d in vs for s in st for d in s):
            k = int(np.argmin(np.abs(r.f - 50)))
            rat = [abs(complex(vs[d][k])) / (2.83 / len(s)) for s in st for d in s]
            sp = (f"String voltages {min(rat):.2f}-{max(rat):.2f} × V/{max(len(s) for s in st)} at "
                  f"{r.f[k]:.0f} Hz")
        uneq = len(ds) > 1 and not wiring.equal(it)
        self.string_warn.setText(f"Unequal strings {wiring.describe(it)}: the shorter string's drivers take more "
                                 "voltage" if uneq else "")
        base = "Re of the group and min |Z| of the amplifier load, 20-500 Hz, after Tier 1"
        self.load_line.setToolTip(base + ("\n" + sp if sp else ""))   # both: the band matters most in series
        keys = {json.dumps({k: (defs[d].params.get("driver") or {}).get(k) for k in ("name", "Re", "Bl", "Fs", "Sd")},
                           sort_keys=True, default=str) for d in ds if d in defs}
        diff = len(keys) > 1 and len(ds) > 1
        self.differ_note.setText("Drivers differ: series voltages and currents unequal" if diff and st else
                                 "Drivers differ" if diff else "")
        for wd in (self.load_line, self.load_warn, self.string_warn, self.differ_note):
            self._wiring_form.setRowVisible(wd, bool(wd.text()))

    # ---- apply ---------------------------------------------------------------------------------
    def _changed(self):
        if self._busy:
            return
        it, F = self.item, self.fields
        it["name"] = self.name.text().strip() or it.get("name")
        if self.kind == "output":
            from ..engine import wiring
            n_before = len(it.get("drivers", []))
            ticked = [n for n, cb in self.drv_boxes.items() if cb.isChecked()]
            order = [self.string_list.item(k).data(Qt.UserRole) for k in range(self.string_list.count())]
            on = [d for d in order if d in ticked] + [d for d in ticked if d not in order]   # the user's order kept
            rev = [self.string_list.item(k).data(Qt.UserRole) for k in range(self.string_list.count())
                   if self.string_list.item(k).checkState() == Qt.Checked]
            it["drivers"] = on
            it["invert"] = F["invert"].isChecked()
            w = F["wiring"].currentData()
            if w == "parallel" and not rev and "wiring" not in it:
                pass                                     # an old output stays as it was saved
            else:
                it["wiring"] = w
            if w == "sp":                                # the combo lists the divisors of the previous count:
                k = int(F["series"].currentData() or 1)  # after a tick, the nearest divisor of the new one
                it["series"] = wiring.snap(len(on), k) if on and len(on) != n_before and len(on) % k else k
            else:
                it.pop("series", None)
            if [d for d in rev if d in on]:
                it["reverse"] = [d for d in rev if d in on]
            else:
                it.pop("reverse", None)
            for o in self.sig.get("outputs", []):
                if o["id"] != self.nid:
                    o["drivers"] = [d for d in o.get("drivers", []) if d not in on]
                    wiring.fit(o)                        # its strings equal again, reverse kept to its drivers
            self.w.preview_signal(self.sig)
            self._wiring_fill()                          # the list and the load line for the new drivers
            return
        elif self.kind == "block":
            t = it["type"]
            if "family" in F:
                it["family"] = F["family"].currentData()
                it["order"] = int(F["order"].currentData() or it.get("order", 4))
            if t in ("hp", "lp"):
                it["f"] = F["f"].value()
                if it.get("family") == "VQ":
                    it["Q"] = F["Q"].value()
            elif t == "bp":
                it["f_low"], it["f_high"] = F["f_low"].value(), F["f_high"].value()
            elif t == "xo":
                it["f"] = [sp.value() for sp in F["fx"]]
            elif t == "allpass":
                it["order"], it["f"], it["Q"] = int(F["order"].currentData()), F["f"].value(), F["Q"].value()
            elif t in ("peq", "notch", "shelf"):
                it["bands"] = [dict(type=ty.currentData(), f=fq.value(), Q=q.value(), gain=gn.value(), on=on.isChecked())
                               for _, on, ty, fq, q, gn in self.band_rows]
            elif t == "gain":
                it["db"] = F["db"].value()
            elif t == "delay":
                it["ms"] = F["ms"].value()
                from ..engine.medium import AIR
                self.mm.setText(f"= {it['ms'] * 1e-3 * AIR.c * 1e3:.0f} mm of air")
            elif t == "polarity":
                it["invert"] = F["invert"].isChecked()
            if "bypass" in F:
                it["bypass"] = F["bypass"].isChecked()
            if hasattr(self, "plot"):
                self._draw()
        self.w.preview_signal(self.sig)                  # live: the results follow every change

    def _draw(self):
        from .results import COLOURS, _style
        t = self.plot
        t.clear()
        f = np.geomspace(10, 20000, 400)
        try:
            r = dsp.block_response(self.item, f, self.sig.get("mode", "digital"), float(self.sig.get("fs", 48000)))
        except ValueError as ex:
            t.placeholder(str(ex))
            return
        ax = t.fig.add_subplot(111)
        _style(ax, "dB", xlabel="")
        for k, (port, h) in enumerate(r.items()):
            ax.plot(f, 20 * np.log10(np.maximum(np.abs(h), 1e-6)), color=COLOURS[k % len(COLOURS)], lw=1.3,
                    label=port or None)
        ax.set_xlim(f[0], f[-1])
        lo = min(-30.0, float(np.min([20 * np.log10(np.maximum(np.abs(h), 1e-6)).min() for h in r.values()])))
        ax.set_ylim(max(lo, -48), 15)
        t.draw()

    def label(self) -> str:
        return f"Edit {self.item.get('name') or self.nid}"
