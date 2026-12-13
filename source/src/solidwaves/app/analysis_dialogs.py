"""Analysis dialogs: stuffing materials and losses, Tier 1 settings, the large-model dialog."""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFormLayout,
                               QGroupBox, QHBoxLayout, QLabel, QPushButton, QRadioButton, QSizePolicy, QVBoxLayout)

from . import theme
from .dialog_base import _note, _spin, commit_typed, place  # noqa: F401


# ---- stuffing materials library --------------------------------------------------------------
def materials_file():
    from pathlib import Path
    from PySide6.QtCore import QStandardPaths
    base = QStandardPaths.writableLocation(QStandardPaths.AppDataLocation) or str(Path.home() / ".solidwaves")
    return Path(base) / "materials.json"


def load_materials() -> dict:
    """The user's own stuffing materials (materials.json in the app data folder), registered with the engine."""
    import json
    from ..engine.losses import register_materials
    try:
        own = {k: tuple(v) for k, v in json.loads(materials_file().read_text(encoding="utf-8")).items()}
    except Exception:                                    # noqa: BLE001 - no file yet / unreadable: built-in only
        own = {}
    register_materials(own)
    return own


class MaterialsDialog(QDialog):
    """Stuffing materials: the built-in ones (read only) and the user's own (name, fibre density, fibre diameter, the
    flow resistivity law); saved for every project on this computer."""

    def __init__(self, parent=None):
        from PySide6.QtWidgets import QHeaderView, QTableWidget, QTableWidgetItem
        from ..engine.losses import BUILTIN, LAWS
        super().__init__(parent)
        self.setWindowTitle("Stuffing materials")
        self.resize(640, 300)
        place(self, "materials")
        v = QVBoxLayout(self)
        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["Name", "Fibre kg/m³", "Fibre Ø µm", "Resistivity law"])
        for c, tip in enumerate(("", "Fibre material density: polyester 1380, glass 2500 kg/m³", "",
                                 "Density-to-resistivity law. Bies-Hansen fits loose fill, Garai-Pompoli dense panels")):
            self.table.horizontalHeaderItem(c).setToolTip(tip)
        hd = self.table.horizontalHeader()
        hd.setSectionResizeMode(0, QHeaderView.Stretch)
        for c, wd in ((1, 100), (2, 90), (3, 140)):
            hd.setSectionResizeMode(c, QHeaderView.Fixed)
            hd.resizeSection(c, wd)
        self.table.verticalHeader().setVisible(False)
        self.laws = LAWS
        for name, row in list(BUILTIN.items()) + list(load_materials().items()):
            self._add(name, row, builtin=name in BUILTIN)
        v.addWidget(self.table)
        h = QHBoxLayout()
        add = QPushButton("Add")
        add.clicked.connect(lambda: self._add(f"Material {self.table.rowCount() + 1}", BUILTIN["Polyester fibre"]))
        rem = QPushButton("Remove")
        rem.clicked.connect(self._remove)
        h.addWidget(add)
        h.addWidget(rem)
        h.addStretch(1)
        v.addLayout(h)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self._save)
        bb.rejected.connect(self.reject)
        v.addWidget(bb)
        self._QTableWidgetItem = QTableWidgetItem

    def _add(self, name, row, builtin=False):
        from PySide6.QtWidgets import QTableWidgetItem
        r = self.table.rowCount()
        self.table.insertRow(r)
        it = QTableWidgetItem(name)
        self.table.setItem(r, 0, it)
        dens, diam = _spin(float(row[0]), 10, 10000, 0, "", 10), _spin(float(row[1]) * 1e6, 0.5, 500, 1, "", 1)
        law = QComboBox()
        for k, t in self.laws.items():
            law.addItem(t, k)
        law.setCurrentIndex(max(0, law.findData(row[2])))
        self.table.setCellWidget(r, 1, dens)
        self.table.setCellWidget(r, 2, diam)
        self.table.setCellWidget(r, 3, law)
        if builtin:
            it.setFlags(it.flags() & ~Qt.ItemIsEditable)
            it.setToolTip("Built in")
            for w in (dens, diam, law):
                w.setEnabled(False)
        it.setData(Qt.UserRole, builtin)

    def _remove(self):
        r = self.table.currentRow()
        if r >= 0 and not self.table.item(r, 0).data(Qt.UserRole):
            self.table.removeRow(r)

    def own(self) -> dict:
        out = {}
        for r in range(self.table.rowCount()):
            it = self.table.item(r, 0)
            name = it.text().strip()
            if it.data(Qt.UserRole) or not name:
                continue
            out[name] = (self.table.cellWidget(r, 1).value(), self.table.cellWidget(r, 2).value() * 1e-6,
                         self.table.cellWidget(r, 3).currentData())
        return out

    def _save(self):
        import json
        from ..engine.losses import register_materials
        own = self.own()
        try:
            materials_file().parent.mkdir(parents=True, exist_ok=True)
            materials_file().write_text(json.dumps({k: list(v) for k, v in own.items()}, indent=1), encoding="utf-8")
        except OSError:
            pass
        register_materials(own)
        self.accept()


# ---- losses ----------------------------------------------------------------------------------
def last_stuffing(window) -> dict:
    """The stuffing last set with OK: {stuffing: {density, material, diameter, sigma, frame, ...}, fill}, from this
    session or an earlier one (the window's user settings; {} when none)."""
    s = getattr(window, "user_settings", None) or {}
    v = s.get("stuffing_last")
    return dict(v) if isinstance(v, dict) and isinstance(v.get("stuffing"), dict) else {}


def remember_stuffing(window, values: dict) -> None:
    """The stuffing just set with OK kept for the session and in the user's settings (settings.json)."""
    window.user_settings = {**(getattr(window, "user_settings", None) or {}), "stuffing_last": dict(values)}
    if getattr(window, "_no_prompt", False) and "settings_file" not in vars(window):
        return                                           # (tests leave the user's settings file alone)
    from . import settings as S
    try:
        S.save(window.settings_file(), {"stuffing_last": dict(values)})
    except OSError:
        pass


class LossesDialog(QDialog):
    """Losses of one air space: box loss Q and stuffing for a chamber; stuffing over a stretch for a line."""

    FRAME_TEXT = {"rigid": "Fixed", "limp": "Moving"}

    def __init__(self, window, caps: list[str], name: str, kind: str, losses: dict | None):
        from ..engine.losses import ALIASES, BUILTIN, FRAME_DEFAULT, FRAMES, MATERIALS, Stuffing
        load_materials()
        super().__init__(window)
        self.setWindowTitle(f"Stuffing and losses: {name}")
        place(self, "losses")
        self.caps, self.kind, self.w = caps, kind, window
        lo = dict(losses or {})
        st = lo.get("stuffing") or {}
        if not st.get("density"):                        # a new stuffing: the values last set with OK (the user, 7.12:
            last = last_stuffing(window)                 # "I keep having to re-type 15")
            st = dict(last.get("stuffing") or {})
            if "fill" in last and "fill" not in lo:
                lo["fill"] = last["fill"]
        f = QFormLayout(self)
        head = _note("Modelled as a 1D line." if kind == "line" else "Modelled as a chamber.")
        head.setToolTip("Without stuffing: wall losses only." if kind == "line" else   # the user 3.12: the result
                        "Without stuffing or box loss: lossless in Tier 1, wall losses only in Tier 2.")   # shown,
        f.addRow("", head)                                                           # the rest in the tooltip
        self.qb_on = QGroupBox("Enable box loss Q")
        theme.title_tip(self.qb_on, "Leakage and absorption of the chamber as one Thiele/Small loss Q")
        self.qb_on.setCheckable(True)
        self.qb_on.setChecked(bool(lo.get("QB")))
        g = QFormLayout(self.qb_on)
        self.qb = _spin(float(lo.get("QB") or 10.0), 1, 1000, 1, "", 1.0)
        g.addRow("QB", self.qb)
        self.qb.setToolTip("Typical QB: 5-7 leaky or heavily damped box, 10-20 well built")
        self.qb_on.setVisible(kind != "line")
        f.addRow(self.qb_on)
        self.st_on = QGroupBox("Enable stuffing")
        self.st_on.setCheckable(True)
        # a space with no losses yet: opened to stuff it, so OK stuffs it (VM5); a set space keeps its state
        self.st_on.setChecked(bool((lo.get("stuffing") or {}).get("density")) or not (losses or {}))
        g = QFormLayout(self.st_on)
        self.mat = QComboBox()
        self.mat.addItems(list(MATERIALS))
        cur = ALIASES.get(st.get("material"), st.get("material"))
        if cur and cur not in MATERIALS and st.get("fibre_density"):   # a material from another computer's library
            MATERIALS[cur] = (float(st["fibre_density"]), float(st.get("diameter") or BUILTIN["Polyester fibre"][1]),
                              st.get("law") or "garai")
            self.mat.addItem(cur)
        if cur in MATERIALS:
            self.mat.setCurrentText(cur)
        lib = QPushButton("Library…")
        lib.setToolTip("Your own materials: name, fibre density and diameter")
        lib.clicked.connect(self._library)
        h = QHBoxLayout()
        h.addWidget(self.mat, 1)
        h.addWidget(lib)
        g.addRow("Material", h)
        self.dens = _spin(float(st.get("density") or 8.0), 0.1, 100, 2, " g/L", 0.5)   # (3.06 g/L kept: B-098)
        self.dens.setToolTip("Packed density. 1 g/L = 1 kg/m³")
        g.addRow("Packed density", self.dens)
        self.diam = _spin((st.get("diameter") or MATERIALS[self.mat.currentText()][1]) * 1e6, 1, 200, 1, " µm", 1)
        g.addRow("Fibre diameter", self.diam)
        self.frame = QComboBox()                         # B-098 part 2: the fibre frame (engine.losses.Stuffing.frame)
        for fr in FRAMES:
            self.frame.addItem(self.FRAME_TEXT[fr], fr)
        self.frame.setCurrentIndex(FRAMES.index(st.get("frame") if st.get("frame") in FRAMES else FRAME_DEFAULT))
        self.frame.setToolTip("Fixed: fibres held by the walls. Moving: loose fill that follows the air at low frequency.")
        g.addRow("Fibre frame", self.frame)
        self.sig_on = QRadioButton("Flow resistivity given")
        self.sig_on.setAutoExclusive(False)
        self.sig_on.setChecked(bool(st.get("sigma")))
        self.sig = _spin(float(st.get("sigma") or 2000), 10, 1e6, 0, " N·s/m⁴", 100)
        h = QHBoxLayout()
        h.addWidget(self.sig_on)
        h.addWidget(self.sig)
        g.addRow("", h)
        if kind == "line":
            self.ref = QComboBox()
            self.ref.addItems(caps)
            if lo.get("from") in caps:
                self.ref.setCurrentText(lo["from"])
            g.addRow("Measured from", self.ref)
            self.start = _spin(float(lo.get("start", 0.0)) * 100, 0, 100, 0, " %", 5)
            self.end = _spin(float(lo.get("end", 1.0)) * 100, 0, 100, 0, " %", 5)
            h = QHBoxLayout()
            h.addWidget(self.start)
            h.addWidget(QLabel("to"))
            h.addWidget(self.end)
            g.addRow("Stuffed stretch", h)
        else:
            self.fill = _spin(float(lo.get("fill", 0.5)) * 100, 1, 100, 0, " % of the volume", 5)
            g.addRow("Filled", self.fill)
        self.info = _note("")
        g.addRow("", self.info)
        f.addRow(self.st_on)
        for w in (self.dens, self.diam, self.sig):
            w.valueChanged.connect(self._update)
        self.mat.currentTextChanged.connect(lambda t: (self.diam.setValue(MATERIALS[t][1] * 1e6), self._update()))
        self.sig_on.toggled.connect(self._update)
        for w_ in (self.dens, self.diam, self.sig) + ((self.start, self.end) if kind == "line" else (self.fill,)):
            w_.valueChanged.connect(lambda _v: self.st_on.setChecked(True))   # a value entered: stuffing on
        self.mat.activated.connect(lambda _i: self.st_on.setChecked(True))
        self.frame.currentIndexChanged.connect(self._update)
        self.frame.activated.connect(lambda _i: self.st_on.setChecked(True))
        self.qb.valueChanged.connect(lambda _v: self.qb_on.setChecked(True))
        self._Stuffing = Stuffing
        self._update()
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        f.addRow(bb)

    def accept(self):
        commit_typed(self)                               # a value typed, not yet entered (B-078)
        out = self.losses() or {}
        if out.get("stuffing"):                          # the next new stuffing starts from these
            keep = {"stuffing": dict(out["stuffing"])}
            if "fill" in out:
                keep["fill"] = out["fill"]
            remember_stuffing(self.w, keep)
        super().accept()

    def _stuffing(self):
        return self._Stuffing(self.dens.value(), self.mat.currentText(), self.diam.value() * 1e-6,
                              self.sig.value() if self.sig_on.isChecked() else None, self.frame.currentData())

    def _update(self):
        p = self._stuffing().params()
        self.sig.setEnabled(self.sig_on.isChecked())
        if not self.sig_on.isChecked():
            self.sig.blockSignals(True)
            self.sig.setValue(p["sigma"])
            self.sig.blockSignals(False)
        self.info.setText(f"Flow resistivity {p['sigma']:.0f} N·s/m⁴ · porosity {p['phi'] * 100:.1f} %")
        self.info.setToolTip("Random-fibre model: viscous and thermal exchange, slower sound"
                             + (", fibre mass at LF" if self.frame.currentData() == "limp" else ""))

    def _library(self):
        """The materials library: the user's own materials next to the built-in ones."""
        from ..engine.losses import MATERIALS
        cur = self.mat.currentText()
        if MaterialsDialog(self).exec():
            self.mat.blockSignals(True)
            self.mat.clear()
            self.mat.addItems(list(MATERIALS))
            self.mat.setCurrentText(cur if cur in MATERIALS else next(iter(MATERIALS)))
            self.mat.blockSignals(False)
            self.diam.setValue(MATERIALS[self.mat.currentText()][1] * 1e6)
            self._update()

    def losses(self) -> dict | None:
        out = {}
        if self.kind != "line" and self.qb_on.isChecked():
            out["QB"] = self.qb.value()
        if self.st_on.isChecked():
            s = self._stuffing()
            rho_f, _, law = s.material_data()
            out["stuffing"] = dict(density=s.density, material=s.material, diameter=s.diameter, sigma=s.sigma,
                                   frame=s.frame, fibre_density=rho_f, law=law)
            if self.kind == "line":
                out.update({"from": self.ref.currentText(), "start": self.start.value() / 100,
                            "end": self.end.value() / 100})
            else:
                out["fill"] = self.fill.value() / 100
        return out or None


# ---- Tier 1 for large models ------------------------------------------------------------------------
class Tier1SettingsDialog(QDialog):
    """Simulation settings: a Tier 1 tab (frequency range and braces) and a Tier 2 tab (the FEM of the spaces set to Tier 2: range, points, mesh, elements)."""

    def __init__(self, window, s, s2=None):
        super().__init__(window)
        self.setWindowTitle("Simulation settings")
        place(self, "tier1_settings")
        from PySide6.QtWidgets import QTabWidget, QVBoxLayout, QWidget
        outer = QVBoxLayout(self)
        self.tabs = QTabWidget()
        outer.addWidget(self.tabs)
        t1 = QWidget()
        self.tabs.addTab(t1, "Tier 1")
        t2 = QWidget()
        self.tabs.addTab(t2, "Tier 2")
        self._tier2_tab(t2, s2, window)
        self.tabs.setTabVisible(1, s2 is not None)
        ta = QWidget()
        self.tabs.addTab(ta, "Air")
        self._air_tab(ta, window)
        self._outer = outer
        f = QFormLayout(t1)
        self.fmin, self.fmax = _spin(s.fmin, 1, 20000), _spin(s.fmax, 1, 20000)
        for sp in (self.fmin, self.fmax):
            sp.setSuffix(" Hz")
        self.n = QDoubleSpinBox()
        self.n.setDecimals(0)
        self.n.setRange(10, 5000)
        self.n.setValue(s.n)
        f.addRow("f min", self.fmin)
        f.addRow("f max", self.fmax)
        f.addRow("Frequencies", self.n)
        self.braces = QComboBox()
        self.braces.addItem("As defined", "defined")
        self.braces.addItem("All ignored", "ignore")
        self.braces.setItemData(0, "Each brace with its own Keep / Ignore setting", Qt.ToolTipRole)
        self.braces.setItemData(1, "Every brace and sensed plate filled with air: a quick preview", Qt.ToolTipRole)
        self.braces.setCurrentIndex(1 if s.braces == "ignore" else 0)
        f.addRow("Braces", self.braces)
        for sp in (self.fmin, self.fmax):                # the Tier 2 tab's Auto values follow the Tier 1 range
            sp.valueChanged.connect(lambda *_: self._t2_refresh_auto())
        self._t2_refresh_auto()
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        self._outer.addWidget(bb)

    def accept(self):
        commit_typed(self)                               # a value typed, not yet entered (B-078)
        super().accept()

    AIR_FIELDS = (("T", "Temperature", -30, 60, 1, " °C", "Sets the speed of sound. Tunings shift about 1 % per 5 °C"),
                  ("alt", "Altitude", 0, 5000, 0, " m", "Sets the air pressure and with it the density"),
                  ("rh", "Relative humidity", 0, 100, 0, " %", "A small effect on the speed of sound"))

    def _air_tab(self, ta, window):
        """Air tab: the program's air (File > Settings > Air, the default) or the project's own, saved with the
        project (a measured case's conditions travel with its file)."""
        from ..engine.medium import STANDARD, local_air
        f = QFormLayout(ta)
        own = getattr(window, "project_air", None)
        us = getattr(window, "user_settings", None) or {}
        self.air_source = QComboBox()
        self.air_source.addItem("Program air", None)
        self.air_source.addItem("This project", "project")
        self.air_source.setItemData(0, "The air set in File > Settings > Air", Qt.ToolTipRole)
        self.air_source.setItemData(1, "This project only, for the conditions of a measurement", Qt.ToolTipRole)
        self.air_source.setToolTip("Program air: File > Settings > Air. This project: its own air, in its file")
        self.air_source.setCurrentIndex(1 if own else 0)
        f.addRow("Air", self.air_source)
        start = own or dict(T=float(us.get("air_T", 20.0)), alt=float(us.get("air_alt", 0.0)),
                            rh=float(us.get("air_rh", 50.0)))
        self.air_spins = {}
        for key, label, lo, hi, dec, suffix, tip in self.AIR_FIELDS:
            sp = _spin(float(start.get(key, 0.0)), lo, hi, dec, suffix)
            sp.setToolTip(tip)
            self.air_spins[key] = sp
            f.addRow(label, sp)
            sp.valueChanged.connect(lambda *_: self._air_refresh())
        self.air_note = _note("")
        f.addRow("", self.air_note)
        self._air_program = (local_air(us["air_T"], us["air_alt"], us["air_rh"]) if us.get("air_local") else STANDARD)
        self.air_source.currentIndexChanged.connect(lambda *_: self._air_refresh())
        self._air_refresh()

    def _air_refresh(self):
        from ..engine.medium import local_air
        own = self.air_source.currentData() == "project"
        for sp in self.air_spins.values():
            sp.setEnabled(own)
        v = self.air_values()
        a = local_air(v["T"], v["alt"], v["rh"]) if own else self._air_program
        self.air_note.setText(f"Speed of sound {a.c:.1f} m/s · density {a.rho:.3f} kg/m³")

    def air_values(self) -> dict | None:
        """The project's air {T, alt, rh}, or None for the program air."""
        if self.air_source.currentData() != "project":
            return None
        return {k: float(sp.value()) for k, sp in self.air_spins.items()}

    def values(self) -> dict:
        return dict(fmin=self.fmin.value(), fmax=self.fmax.value(), n=int(self.n.value()), braces=self.braces.currentData())

    # the automatic Tier 2 fields: (attribute, label, lowest user value, highest, decimals, suffix, tooltip)
    T2_FIELDS = (("t2_fmin", "f min", 1, 20000, 0, " Hz", "Auto: the Tier 1 f min"),
                 ("t2_fmax", "f max", 1, 20000, 0, " Hz", "Auto: the Tier 1 f max, at most {fmax:.0f} Hz"),
                 ("t2_n", "Frequencies", 2, 2000, 0, "", "Auto: {ppo} per octave, at least {nmin}."),
                 ("t2_h", "Mesh size", 1, 500, 1, " mm", "Auto: 18 elements per wavelength, at most 1/15 of the space "
                  "and 150,000 mesh points"))

    def _tier2_tab(self, t2, s2, window):
        """Tier 2 tab: f min, f max, frequencies and mesh size each with an Auto box (ticked: the value in use shown
        greyed, from the Tier 1 range and the rules; unticked: the user's value), the element order, the self-check.
        Saved as before: 0 = auto."""
        from PySide6.QtWidgets import QHBoxLayout, QWidget
        from ..engine.tier2 import FMAX_AUTO, N_MIN, POINTS_PER_OCTAVE, Tier2Settings
        s2 = s2 or Tier2Settings()
        self._t2_window = window
        f = QFormLayout(t2)
        stored = dict(t2_fmin=s2.fmin, t2_fmax=s2.fmax, t2_n=s2.n, t2_h=s2.h * 1e3)
        self.t2_auto = {}
        for attr, label, lo, hi, dec, suffix, tip in self.T2_FIELDS:
            spin = _spin(0, 0, hi, dec, suffix)
            box = QCheckBox("Auto")
            tip = tip.format(fmax=FMAX_AUTO, ppo=POINTS_PER_OCTAVE, nmin=N_MIN)
            box.setToolTip(tip)
            spin.setToolTip(tip)
            row = QWidget()
            h = QHBoxLayout(row)
            h.setContentsMargins(0, 0, 0, 0)
            h.addWidget(box)
            h.addWidget(spin, 1)
            setattr(self, attr, spin)
            self.t2_auto[attr] = box
            spin._lo, spin._user, spin._tip = lo, float(stored[attr]) or None, tip
            box.setChecked(not stored[attr])
            if stored[attr]:
                spin.setRange(lo, hi)
                spin.setValue(stored[attr])
            box.toggled.connect(lambda on, attr=attr: self._t2_auto_toggled(attr, on))
            spin.valueChanged.connect(lambda *_: self._t2_refresh_auto())
            f.addRow(label, row)
        self.t2_order = QComboBox()                      # SolidWorks' names; the data is the element order
        self.t2_order.addItem("High", 2)
        self.t2_order.addItem("Draft", 1)
        self.t2_order.setItemData(0, "Quadratic elements. Accurate on a coarse mesh", Qt.ToolTipRole)
        self.t2_order.setItemData(1, "Linear elements. Faster per point, but needs a finer mesh", Qt.ToolTipRole)
        self.t2_order.setToolTip("High: accurate on a coarse mesh. Draft: faster per point, needs a finer mesh")
        self.t2_order.setCurrentIndex(0 if int(s2.order) == 2 else 1)
        f.addRow("Mesh quality", self.t2_order)
        self.t2_solver = QComboBox()
        self.t2_solver.addItem("Reduced model", "reduced")
        self.t2_solver.addItem("Direct", "direct")
        self.t2_solver.setItemData(0, "Solves a few frequencies fully and fits the rest. Checked at every frequency.",
                                   Qt.ToolTipRole)
        self.t2_solver.setItemData(1, "A full solve at every frequency. Slower, same result.", Qt.ToolTipRole)
        self.t2_solver.setToolTip("Reduced model: fast. Direct: slower, same result")
        self.t2_solver.setCurrentIndex(1 if getattr(s2, "solver", "reduced") == "direct" else 0)
        f.addRow("Solver", self.t2_solver)
        self._mkl_row(f, window)
        self.t2_losses = QCheckBox("Wall, stuffing, QB, QP")
        self.t2_losses.setToolTip("Wall boundary layer, stuffing, QB and QP at the port's outer end. Off: lossless air")
        self.t2_losses.setChecked(bool(getattr(s2, "losses", True)))
        f.addRow("Losses", self.t2_losses)
        f.addRow("", _note("Used by Analysis > Tier 2 and by spaces set to Tier 2."))
        self.t2_check = QPushButton("Self-check")
        self.t2_check.setToolTip("Runs a small test FEM to check the installation")
        if hasattr(window, "tier2_self_check"):
            self.t2_check.clicked.connect(window.tier2_self_check)
        f.addRow("", self.t2_check)

    def _mkl_row(self, f, window):
        """Fast solver: PARDISO when Intel MKL is installed, else SuperLU. SolidWaves never downloads anything (the user, 19.11):
        "Get Intel MKL" asks the system to open Intel's page in the browser; the user installs it; SolidWaves finds it in
        Intel's folders, or in the folder chosen with "Locate MKL"."""
        from PySide6.QtWidgets import QHBoxLayout, QWidget
        self.mkl_text = _note("")
        self.mkl_text.setWordWrap(True)
        self.mkl_get = QPushButton("Get Intel MKL...")
        self.mkl_get.setToolTip("Opens Intel's download page in your browser. SolidWaves does not connect to the internet")
        self.mkl_get.clicked.connect(self._mkl_open_page)
        self.mkl_locate = QPushButton("Locate MKL...")
        self.mkl_locate.setToolTip("Intel's folder or any folder above it. SolidWaves finds oneMKL 2026 below it")
        self.mkl_locate.clicked.connect(lambda: self._mkl_locate(window))
        row = QWidget()
        h = QHBoxLayout(row)
        h.setContentsMargins(0, 0, 0, 0)
        h.addWidget(self.mkl_get)
        h.addWidget(self.mkl_locate)
        h.addStretch(1)
        f.addRow("Fast solver", self.mkl_text)
        f.addRow("", row)
        self._mkl_refresh()

    def _mkl_refresh(self):
        from ..engine.sparse_solve import mkl_status
        state, folder, text = mkl_status()
        self.mkl_text.setText(text)
        self.mkl_text.setToolTip(folder or "Intel's install folders searched")
        self.mkl_get.setVisible(state != "ok")
        self.mkl_state = state

    def _mkl_open_page(self):
        """Intel's oneMKL page in the system's browser (QDesktopServices: the operating system opens it, SolidWaves makes no
        connection)."""
        from PySide6.QtCore import QUrl
        from PySide6.QtGui import QDesktopServices
        from ..engine.sparse_solve import MKL_URL
        QDesktopServices.openUrl(QUrl(MKL_URL))

    def _mkl_locate(self, window):
        """Intel MKL in the folder chosen or below it (Intel, oneAPI, mkl or its bin folder: the user, 20.11). The
        complete oneMKL 2026 found there is saved in the user settings and used by every Tier 2 process. None found:
        a message says so and nothing is saved."""
        from PySide6.QtWidgets import QFileDialog, QMessageBox
        from ..engine.sparse_solve import find_mkl
        from . import settings as S
        from ..engine.sparse_solve import intel_start
        from .dialog_base import dialog_dir, remember_dir
        root = QFileDialog.getExistingDirectory(self, "Folder with Intel MKL", dialog_dir(window, "mkl", intel_start()))
        remember_dir(window, "mkl", root, persist=False)   # (saved with the MKL found below)
        if not root:
            return
        d = find_mkl(root)
        if d is None:
            QMessageBox.information(self, "Locate MKL", f"No complete Intel MKL found in {root}. "
                                    "Install oneMKL 2026, or choose its bin folder.")
            return
        s = getattr(window, "user_settings", None)
        if s is None:
            s = {}
        s["mkl_dir"] = d
        remember_dir(window, "mkl", root)
        S.apply(window, s, {"mkl_dir"})
        if hasattr(window, "settings_file"):
            S.save(window.settings_file(), {"mkl_dir": d})
        self._mkl_refresh()

    def _t2_auto_toggled(self, attr, on):
        """Auto ticked: the field greyed with the value in use; unticked: the user's value (first: the value in use)."""
        spin = getattr(self, attr)
        if on:
            if spin.isEnabled() and spin.value() >= spin._lo:
                spin._user = spin.value()
        else:
            start = spin._user or getattr(spin, "_auto_value", None) or spin._lo
            spin.blockSignals(True)
            spin.setSpecialValueText("")
            spin.setRange(spin._lo, spin.maximum())
            spin.setValue(start)
            spin.blockSignals(False)
        self._t2_refresh_auto()

    def _t2_settings_now(self):
        """Tier2Settings from the fields as they stand (Auto: 0)."""
        from ..engine.tier2 import Tier2Settings
        v = self.values2() if hasattr(self, "t2_order") else {}
        return Tier2Settings(**v)

    def _t2_refresh_auto(self):
        """The greyed values of the Auto fields from the Tier 1 tab's range and the rules (Tier 2 spaces' sizes)."""
        from types import SimpleNamespace
        from ..engine.tier2 import auto_h
        if not hasattr(self, "fmin") or not hasattr(self, "t2_order"):
            return
        t1 = SimpleNamespace(fmin=self.fmin.value(), fmax=self.fmax.value())
        s2 = self._t2_settings_now()
        lo, hi = s2.range(t1)
        hs = []
        try:                                             # B-315: the auto size with its mesh-point cap, as the run's
            w = self._t2_window
            groups, _ = w._t2_build_groups()
            nf = s2.count(t1)
            hs = [(" + ".join(g), s2.mesh_size(vol, t1, points=w._t2_points(g, vol, s2, nf, "space", w.definition)))
                  for g, _c, vol, _t in groups]
        except Exception:                                # noqa: BLE001 - no build / no window: the rule only
            hs = []
        if hs:
            h_text = " / ".join(f"{h * 1e3:.0f}" for _, h in hs) + " mm"
            h_tip = "\n".join(f"{n}: {h * 1e3:.0f} mm" for n, h in hs)
            h_val = hs[0][1] * 1e3
        else:
            h_val = auto_h(1e3, hi) * 1e3
            h_text, h_tip = f"≤ {h_val:.0f} mm", ("No space set to Tier 2: wavelength rule only. Analysis > Tier 2 "
                                                   "sizes each space by volume")
        n = s2.count(t1) if hi > lo else 0
        ext = hi > lo and (lo < t1.fmin or hi > t1.fmax)  # B-115: a Tier 2 range beyond Tier 1's is said, not clipped
        extend = f"Runs with Tier 2 extend Tier 1 to {min(lo, t1.fmin):g}-{max(hi, t1.fmax):g} Hz." if ext else ""
        for attr, on in (("t2_fmin", ext and lo < t1.fmin), ("t2_fmax", ext)):   # B-140: in the tooltip of f max, of
            spin = getattr(self, attr)                   # f min too when it is below (the user 20.11: "tool tip is good")
            spin.setToolTip(f"{spin._tip}. {extend}" if on else spin._tip)
        auto = dict(t2_fmin=(lo, f"{lo:g} Hz", ""), t2_fmax=(hi, f"{hi:g} Hz", ""),
                    t2_n=(n, f"{n}" if n else "none: range empty", ""), t2_h=(h_val, h_text, h_tip))
        for attr, (val, text, tip) in auto.items():
            spin, box = getattr(self, attr), self.t2_auto[attr]
            spin._auto_value = val
            spin.setEnabled(not box.isChecked())
            if box.isChecked():
                spin.blockSignals(True)
                spin.setRange(0, spin.maximum())
                spin.setSpecialValueText(text)
                spin.setValue(0)
                spin.blockSignals(False)
                if tip:
                    spin.setToolTip(tip)

    def values2(self) -> dict:
        def val(attr, scale=1.0):
            return 0.0 if self.t2_auto[attr].isChecked() else getattr(self, attr).value() * scale
        return dict(fmin=val("t2_fmin"), fmax=val("t2_fmax"), n=int(val("t2_n")), h=val("t2_h", 1e-3),
                    order=int(self.t2_order.currentData()), solver=str(self.t2_solver.currentData()),
                    losses=bool(self.t2_losses.isChecked()))


class LargeModelDialog(QDialog):
    """Before a long Tier 1 run: the estimate, the setup checks and the options that shorten it."""
    SPLIT, DEFINE_BRACES = 2, 3

    def __init__(self, window, est: dict, checks: list, settings):
        super().__init__(window)
        self.setWindowTitle("Tier 1: large model")
        place(self, "large_model")
        v = QVBoxLayout(self)
        rows = QFormLayout()
        n3 = est["n_3d"]
        rows.addRow("Lines meshed in 3D", QLabel(f"{n3}"))
        rows.addRow("Cells", QLabel(f"{est['cells'] / 1e6:.2f} M"))
        rows.addRow("Est. time", QLabel(_minutes(est['seconds'])))
        rows.addRow("Processes", QLabel(f"{est['workers']}"))
        ram = est.get("ram") or 0
        mem = QLabel(f"{est['memory'] / 1e9:.1f} GB" + (f" of {ram / 1e9:.0f} GB installed" if ram else ""))
        if ram and est["memory"] > MEMORY_SHARE * ram:
            mem.setText(mem.text() + f". Above {MEMORY_SHARE:.0%} the run may swap or be stopped.")
            mem.setStyleSheet("color: #b3261e")
        rows.addRow("Est. memory", mem)
        runs = est.get("measured_runs", 0)
        rows.addRow("Estimate from", QLabel(f"{runs} measured job{'s' if runs != 1 else ''} on this machine" if runs
                                            else "default rates. No run measured on this computer yet."))
        if est.get("braces_detected"):
            nb = est["braces_detected"]
            rows.addRow("Braces", QLabel(f"{nb} plate{'s' if nb != 1 else ''} sensed, not defined"))
        v.addLayout(rows)
        if checks:
            v.addWidget(_note("<br>".join(f"{c.level.capitalize()}: {c.subject}: {c.text}" for c in checks)))
        v.addWidget(_note("These choices apply to this run only. The Tier 1 settings keep their values."))
        self.ignore = QCheckBox("Ignore braces")
        self.ignore.setToolTip("Defined and sensed braces filled with air. Lines may become 2.5D")
        self.ignore.setChecked(settings.braces == "ignore")
        self.ignore.setVisible(bool(est.get("braces_detected") or est.get("braces_defined")))
        v.addWidget(self.ignore)
        bb = QDialogButtonBox()
        run = bb.addButton("Run", QDialogButtonBox.AcceptRole)
        run.setDefault(True)
        if est.get("braces_detected"):
            bb.addButton("Define braces...", QDialogButtonBox.ActionRole).clicked.connect(lambda: self.done(self.DEFINE_BRACES))
        if est.get("split_region"):
            bb.addButton("Check paths...", QDialogButtonBox.ActionRole).clicked.connect(lambda: self.done(self.SPLIT))
        bb.addButton(QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        v.addWidget(bb)

    def options(self) -> dict:
        return dict(braces="ignore" if self.ignore.isChecked() else "defined")


MEMORY_SHARE = 0.7                   # an estimate above this share of the installed memory opens the dialog


def _minutes(sec: float) -> str:
    return f"{sec:.0f} s" if sec < 90 else f"{sec / 60:.0f} min"



class Tier2ConfirmDialog(QDialog):
    """Before a Tier 2 (FEM) run: per space the mesh size, DOFs and time (engine.tier2.estimate); Run / Settings /
    Cancel. A stored space with the same key is reused (B-116: no Re-run)."""
    SETTINGS = 2

    def __init__(self, window, plan: dict):
        super().__init__(window)
        self.setWindowTitle("Tier 2 FEM")
        place(self, "tier2_confirm")
        from PySide6.QtWidgets import QGridLayout
        v = QVBoxLayout(self)
        rows = QFormLayout()
        lo, hi = plan["range"]
        self.range_lab = QLabel(f"{lo:g}-{hi:g} Hz, {plan['n']} frequencies")   # B-150: the count set
        self.range_lab.setToolTip(plan.get("edge_note", ""))                    # the edge band, B-066
        rows.addRow("Range", self.range_lab)
        rows.addRow("Mesh quality", QLabel(quality_text(plan["order"])))
        v.addLayout(rows)
        g = QGridLayout()
        for c, t in enumerate(("Space", "Volume", "Mesh", "Mesh points", "Est. time")):
            lab = QLabel(f"<b>{t}</b>")
            g.addWidget(lab, 0, c)
        from ..engine.compute import gb, memory_budget, memory_text
        from ..engine.tier2 import solver_memory
        budget, over, need = memory_budget(), [], 0.0
        for r, j in enumerate(plan["jobs"], 1):
            e = j["estimate"]
            vals = (j["name"], f"{j['volume'] * 1e3:.2f} L", f"{j['h'] * 1e3:.0f} mm" + (" auto" if j["auto"] else ""),
                    f"{e['dofs'] / 1e3:.0f} k", _minutes(e['seconds']))
            for c, t in enumerate(vals):
                lab = QLabel(t)
                if c == 4:
                    lab.setToolTip(f"{e['per_f']:.1f} s per frequency, plus meshing")
                mem = solver_memory(e["dofs"], not plan.get("lossy", True))
                if c == 3 and mem > budget:
                    lab.setStyleSheet("color: #d03030; font-weight: bold")
                    lab.setToolTip(f"Memory {gb(mem)}, limit {gb(budget)}")
                    over.append(j["name"])
                    need = max(need, mem)
                g.addWidget(lab, r, c)
        v.addLayout(g)
        total = sum(j["estimate"]["seconds"] for j in plan["jobs"])
        self.total = QLabel(f"Total {_minutes(total)}. Tier 1 runs first. Stop keeps the Tier 1 result.")
        self.total.setToolTip("Formula estimate. The Log gives the real values after the run")
        v.addWidget(self.total)
        if plan.get("cached"):
            v.addWidget(_note(f"Stored result reused: {', '.join(plan['cached'])}."))
        if plan.get("extended"):
            v.addWidget(_note(plan["extended"]))
        applied, missing = losses_text(plan)
        self.losses = _note(applied + (f" {missing}" if missing else ""))
        self.losses.setToolTip("Simulation settings > Tier 2 > Losses")
        v.addWidget(self.losses)
        self.over = None
        if over:
            from ..engine.definition import names_text
            self.over = QLabel(memory_text(need, budget, names_text(over), len(over) > 1))
            self.over.setStyleSheet("color: #d03030")
            v.addWidget(self.over)
        bb = QDialogButtonBox()
        self.run_btn = bb.addButton("Run", QDialogButtonBox.AcceptRole)
        self.run_btn.setDefault(not over)
        self.run_btn.setEnabled(not over)
        bb.addButton("Settings...", QDialogButtonBox.ActionRole).clicked.connect(lambda: self.done(self.SETTINGS))
        bb.addButton(QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        v.addWidget(bb)
        self.plan = plan




# ---- the whole-interior Tier 2 run (design 7) ----------------------------------------------------------------
WARN_MINUTES = 10.0                  # a longer whole-interior run gets the amber warning
from ..engine.compute import MEMORY_SHARE as LU_SHARE   # peak memory above this share of the free memory: red,
#                                                           Run disabled (compute: the one rule for every run)
WORKER_START = 3.0                   # s to start the FEM's worker process (spawn, imports; tier2.GROUP_START)
GREY, AMBER, RED = "#808080", "#b36b00", "#b3261e"
SPLIT_WIDTH = 260                    # px: the "Split drivers" cell wraps beyond this (9 drivers: one short line)
LOSSES_TIP = "Settings > Tier 2 > Losses. Exterior from Tier 1. Openings and cones move as pistons."   # B-325
STORED_TIP = "Stored result reused. Same geometry, range and settings"   # B-116: why a row is not solved again
PER_F_TIP = "Solve time per frequency on this computer"             # B-117: the column once headed "s/f"
LOSSES_OFF = "Losses off: no wall, stuffing or port loss in the FEM. Peaks come out too high and dips too deep."
QUALITY = {2: "High", 1: "Draft"}    # Tier2Settings.order: SolidWorks' mesh quality names (quadratic, linear elements)


def quality_text(order) -> str:
    return QUALITY.get(int(order), "High")


def losses_text(plan: dict) -> tuple[str, str]:
    """(losses applied, not modelled) of a Tier 2 run for the popup: plan["lossy"] (Tier2Settings.losses) and
    plan["losses"] {applied: texts, qp_inside: ports} (window._t2_plan_losses)."""
    if not plan.get("lossy", True):
        return LOSSES_OFF, ""
    lo = plan.get("losses") or {}
    applied = " ".join(f"{t}." for t in ["Losses: wall boundary layer"] + list(lo.get("applied") or []))
    inside = lo.get("qp_inside") or []
    return applied, (f"QP of {', '.join(inside)} not applied. Both port ends are inside the FEM." if inside else "")


def _duration(sec: float) -> str:
    """'40 s', '12 min', '3.4 h'."""
    return f"{sec:.0f} s" if sec < 90 else f"{sec / 60:.0f} min" if sec < 5400 else f"{sec / 3600:.1f} h"


def _mb(b: float) -> str:
    return f"{b / 1e9:.1f} GB" if b >= 1e9 else f"{b / 1e6:.0f} MB"


def split_text(names) -> str:
    """The drivers and passive radiators split in a component, short: 'Driver 1-9 front/rear', 'Driver 1, PR 2
    front/rear' (numbered runs of one kind joined, engine.definition.names_text)."""
    from ..engine.definition import names_text
    groups = {}
    for n in names:
        groups.setdefault(n.rpartition(" ")[0] or n, []).append(n)
    return (", ".join(names_text(v) for v in groups.values()) + " front/rear") if names else "none"


class Tier2WholeDialog(QDialog):
    """Before a whole-interior Tier 2 run (design 7): the range, one row per FEM component (its spaces, the drivers and
    passive radiators split inside, the ports whose bore is air in it, mesh, DOFs, LU
    memory, seconds per frequency, time), the totals, the warnings, the checks and the limitations. It opens with
    the formula estimate (grey, Run disabled); the window's measurement replaces it as it arrives: each component
    meshed with a P1 factorisation of its mesh (the DOFs, LU memory and time extrapolated, "≈", within seconds; the
    warnings from then on), then one P2 factorisation timed where predicted short ("measured"). While it measures a
    bar left of the buttons fills by time (B-117), the step beside it (B-140: "Meshing Air 1...", not in a top line).
    Run / Settings... / Cancel: a stored component with the same key is reused (B-116: no Re-run); the note beside Run
    says when the results shown match the model and the settings. phase: "estimate", "measuring", "stored",
    "measured" (every row timed), "scaled" (meshed, some rows not timed) or "failed" (a row's measurement failed,
    failed_text)."""
    SETTINGS = 2
    COLS = ("Component", "Volume", "Inside (split)", "Ports", "Mesh", "DOFs", "LU memory", "s/f", "Time")   # cell keys
    HEADS = {"Component": "FEM group", "Inside (split)": "Split drivers", "DOFs": "Mesh points",
             "LU memory": "Memory", "s/f": "Time per freq.", "Time": "Est. time"}                           # shown
    HEAD_TIPS = {"s/f": PER_F_TIP}
    BAR_TICK_MS = 100                    # B-117: the measuring bar's clock

    def __init__(self, window, plan: dict):
        super().__init__(window)
        self.setWindowTitle("Tier 2: all air spaces")
        place(self, "tier2_whole", fit=True)
        from PySide6.QtCore import QTimer
        from PySide6.QtWidgets import QGridLayout, QWidget
        v = QVBoxLayout(self)
        self.head = QFormLayout()
        self.range_lab, self.interior_lab, self.solver_lab = QLabel(""), QLabel(""), QLabel("")
        self.head.addRow("Range:", self.range_lab)       # B-140: the user's labels with a colon
        self.head.addRow("Air spaces:", self.interior_lab)
        self.head.addRow("Solver:", self.solver_lab)
        self.solver_lab.setToolTip("PARDISO: Intel MKL's fast solver. SuperLU: the slower one, used when PARDISO "
                                   "is missing")
        v.addLayout(self.head)
        self.table_box = QWidget()
        self.grid = QGridLayout(self.table_box)
        self.grid.setHorizontalSpacing(14)
        v.addWidget(self.table_box)
        self.total = QLabel("")
        self.memory = QLabel("")
        self.field = QLabel("")
        for lab in (self.total, self.memory, self.field):
            v.addWidget(lab)
        self.warning = QLabel("")
        self.warning.setWordWrap(True)
        v.addWidget(self.warning)
        self.checks = _note("")
        v.addWidget(self.checks)
        self.losses = _note("")                          # B-325: the ports note and the limits line gone, the
        self.losses.setToolTip(LOSSES_TIP)               # limits in the tooltip
        v.addWidget(self.losses)
        from PySide6.QtWidgets import QProgressBar
        bottom = QHBoxLayout()                           # [bar] [state] [note] ... [Run] [Settings...] [Cancel]
        self.bar = QProgressBar()                        # B-117: as the status bar's, filled by time while measuring
        self.bar.setFixedSize(160, 16)
        self.bar.setTextVisible(False)
        self.bar.setRange(0, 1000)
        self.bar.setVisible(False)
        bottom.addWidget(self.bar)
        self.state = QLabel("")                          # B-140: what the popup does or where its values come from,
        self.state.setVisible(False)                     # beside the bar (before: a top line)
        self.state.setWordWrap(True)                     # B-286: a long reason wraps in the width the table leaves
        self.state.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)   # and never widens the popup
        bottom.addWidget(self.state, 1)
        self.match = QLabel("")                          # B-116: the results shown match the model and the settings
        self.match.setVisible(False)
        bottom.addWidget(self.match)
        bottom.addStretch(1)
        bb = QDialogButtonBox()
        self.run_btn = bb.addButton("Run", QDialogButtonBox.AcceptRole)
        self.run_btn.setDefault(True)
        self.settings_btn = bb.addButton("Settings...", QDialogButtonBox.ActionRole)
        self.settings_btn.clicked.connect(lambda: self.done(self.SETTINGS))
        bb.addButton(QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        bottom.addWidget(bb)
        v.addLayout(bottom)
        self._bar_timer = QTimer(self)
        self._bar_timer.setInterval(self.BAR_TICK_MS)
        self._bar_timer.timeout.connect(self._bar_tick)
        self._bar_t0, self._bar_s, self._bar_base, self._bar_fill = 0.0, 1.0, 0.0, 0.0
        self._colw, self._rowh, self._table_h = {}, 0, 0   # B-117: widths and heights only grow (no jump on a tick)
        self.port_names = []
        self.cells = {}
        self.measuring = False
        self.phase = "estimate"
        self.over_memory = self.over_dofs = self.long = self.unmeasured = False
        self.set_plan(plan)

    # ---- the plan and its rows ------------------------------------------------------------------------------
    def set_plan(self, plan: dict):
        """A new plan: the rows rebuilt."""
        self.plan = plan
        lo, hi = plan["range"]
        how = (", reduced model" if plan.get("solver") == "reduced" and plan["n"] > 2
               else ", direct solver" if plan.get("solver") == "direct" else "")
        applied, missing = losses_text(plan)
        self.losses.setText(applied + (f" {missing}" if missing else ""))
        self.range_lab.setText(f"{lo:g}-{hi:g} Hz, {plan['n']} frequencies, mesh quality {quality_text(plan['order'])}"
                               f"{how}." + (f" {plan['extended']}" if plan.get("extended") else ""))
        self.range_lab.setToolTip(plan.get("edge_note", ""))   # B-150: the count set above, the edge band (B-066) here
        k = len(plan["rows"])
        self.interior_lab.setText(f"{plan['spaces']} in {k} FEM group{'s' if k != 1 else ''}")
        while self.grid.count():
            old = self.grid.takeAt(0).widget()
            if old is not None:                          # (held: the item has no widget once it is reparented)
                old.hide()
                old.setParent(None)                      # (out of the layout's size now, not at the next event)
                old.deleteLater()
        for c, t in enumerate(self.COLS):
            head = QLabel(f"<b>{self.HEADS.get(t, t)}</b>")
            if t in self.HEAD_TIPS:
                head.setToolTip(self.HEAD_TIPS[t])
            self.grid.addWidget(head, 0, c)
        self.cells, self.port_names = {}, []
        for r, row in enumerate(plan["rows"], 1):
            cells = {}
            for c, name in enumerate(self.COLS):
                if name == "Ports":
                    w = self._ports_cell(row)
                else:
                    w = QLabel("")
                    w.setTextFormat(Qt.PlainText)
                    if name == "Inside (split)":         # (many split drivers: wrapped, never wider than this)
                        w.setWordWrap(True)
                        w.setMaximumWidth(SPLIT_WIDTH)
                self.grid.addWidget(w, r, c, Qt.AlignTop)
                cells[name] = w
            self.cells[row["key"]] = cells
        self.refresh()

    def _ports_cell(self, row):
        from PySide6.QtWidgets import QWidget
        box = QWidget()
        lay = QVBoxLayout(box)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(2)
        items = sorted(row.get("ports_air", []), key=self._port_rank)   # B-140: in the order they were made
        lay.addWidget(QLabel("\n".join(items) if items else "none"))
        self.port_names += items
        return box

    def _port_rank(self, port):
        """A port's place in the Ports cells: the order the ports were made in (the definition's), then by name."""
        import re
        d = self.plan.get("definition")
        order = [e.name for e in d.of_kind("port")] if d is not None else []
        num = [int(x) for x in re.findall(r"\d+", port)]
        return (order.index(port) if port in order else len(order), num, port)

    # ---- values ----------------------------------------------------------------------------------------------
    @staticmethod
    def row_values(row: dict, n: int) -> dict:
        """The shown values of a row: from the cache (no FEM), measured on this computer (the mesh and one P2
        factorisation), extrapolated (the mesh and its DOFs; LU memory and time from the P1 factorisation of the same
        mesh) or the estimate (the formula before meshing)."""
        from ..engine.tier2 import MESH_SECONDS, PER_F_PER_FACTOR, group_estimate, planned_sweep, solver_memory
        if row.get("cached"):
            c = row["cached"]
            return dict(src="cached", tets=c.get("tets", 0), dofs=c.get("ndof", 0), lu=0.0, per_f=0.0, seconds=0.0,
                        factorisations=0)
        solver, nt = row.get("solver", "direct"), len(row.get("terminals", [])) or 1
        band = dict(Tier2WholeDialog._band(row), lossy=bool(row.get("lossy")))
        m = row.get("measured")
        if m and "error" not in m:                       # (per_f: the direct rate, 1.1 x the factorisation timed)
            g = group_estimate(m, n, solver, nt, rom=row.get("rom"), free=row.get("free"),
                               terms=row.get("loss_terms"), **band)   # B-343, B-332: the run's numbers
            return dict(src="measured" if m.get("factored") else "extrapolated", tets=m["tets"], dofs=m["dofs"],
                        lu=m["lu_bytes"], per_f=g["per_f"], seconds=g["seconds"], factorisations=g["factorisations"],
                        basis=g["basis"], check=g["check"], memory=g["memory"])
        e = row["estimate"]
        sw = planned_sweep(e["per_f"] / PER_F_PER_FACTOR, n, solver, e["dofs"], nt, lib=row.get("lib"),
                           lu_bytes=e["memory"], rom=row.get("rom"), free=row.get("free"),
                           terms=row.get("loss_terms"), **band)
        basis, lossy = float(sw["basis_bytes"]) + float(sw["check_bytes"]), bool(band["lossy"])
        return dict(src="estimate", tets=e["tets"], dofs=e["dofs"], lu=e["memory"], per_f=sw["per_f"],
                    seconds=MESH_SECONDS + sw["seconds"], factorisations=sw["factorisations"], basis=sw["basis_bytes"],
                    check=sw["check_bytes"],
                    memory=solver_memory(e["dofs"], not lossy, row.get("lib"), lu=e["memory"], basis=basis))

    @staticmethod
    def _lib(rec: dict) -> str | None:
        """The sparse solver of a measurement ("PARDISO", "SuperLU"; None: not named)."""
        lib = str(rec.get("solver") or "")
        return "PARDISO" if lib.startswith("PARDISO") else lib or None

    def solver_text(self, workers: int) -> str:
        """The Solver row: the sparse solver the FEM runs with (the measurement's, else the expected one) and the FEM
        groups in parallel."""
        libs = {self._lib(r.get("measured") or {}) for r in self.plan["rows"]} - {None}
        lib = sorted(libs)[0] if len(libs) == 1 else self.plan.get("lib") or "SuperLU"
        par = f", {workers} FEM groups in parallel" if workers > 1 else ""
        return f"{lib}{par}." if lib == "PARDISO" else f"SuperLU{par}. Faster with Intel MKL: Settings > Tier 2."

    @staticmethod
    def _band(row: dict) -> dict:
        """The row's volume and frequency band (tier2.sweep_seconds: the cavity modes the reduced model resolves)."""
        f = row.get("f")
        has = f is not None and len(f) > 0
        return dict(volume=float(row.get("volume", 0.0)), f_lo=float(f[0]) if has else 0.0,
                    f_hi=float(f[-1]) if has else 0.0)

    @staticmethod
    def _expected(row: dict) -> int:
        """The reduced model's expected factorisations for the row (tier2_rom.expected_factorisations)."""
        from ..engine.tier2_rom import expected_factorisations
        return expected_factorisations(nt=len(row.get("terminals", [])) or 1, **Tier2WholeDialog._band(row))

    @staticmethod
    def _geometry(row: dict) -> str:
        """'curved' / 'straight' after the element count (the measurement's own order once meshed: a curved mesh with
        a folded cell is meshed again straight, 'straight fallback')."""
        m = row.get("measured") or {}
        planned = row.get("geometry")
        if "geometry_order" in m:
            got = "curved" if m["geometry_order"] == 2 else "straight"
            return got + (" fallback" if planned == "curved" and got == "straight" else "")
        return planned or ""

    @staticmethod
    def _method(row: dict) -> str:
        """How the time follows from one solve, for the row's solver."""
        if row.get("solver") == "reduced":
            return f"Reduced model: about {Tier2WholeDialog._expected(row)} solves."
        return "Direct: one solve per frequency."

    @staticmethod
    def _basis(row: dict) -> str:
        """The Time cell's tip: where the row's values come from."""
        m = row.get("measured") or {}
        if row.get("cached"):
            return "Stored result reused"
        if "error" in m:
            return f"Formula estimate. Measuring failed: {m['error']}"
        if m.get("factored"):
            return (f"Measured {'with losses' if row.get('lossy') else 'lossless'}: one solve {m['factor_s']:.1f} s, "
                    f"{_mb(m['lu_bytes'])}. " + Tier2WholeDialog._method(row))
        if m:
            why = m.get("skipped") or "solve being timed"
            if not m.get("p1_lu"):                       # (too large for the P1 proxy as well)
                return f"Scaled from the mesh size. Not timed: {why}"
            return f"Scaled from a Draft solve. Not timed: {why}"
        return "Formula estimate from the volume and mesh size. Measuring next"

    def refresh(self):
        """Every cell, the totals, the warnings and the checks from the plan as it stands."""
        from ..engine.compute import memory_share, memory_text, rule_text
        from ..engine.definition import names_text
        from ..engine.tier2 import GROUP_MEMORY, group_schedule
        from ..engine.tier2_field import FIELD_CAP, field_bytes
        plan = self.plan
        n = int(plan.get("n_fem") or plan["n"])         # B-150: the time counts every frequency solved, the band too
        total, peak, fld, srcs, checks = 0.0, 0.0, 0.0, set(), list(plan.get("checks", []))
        free = plan.get("free_ram") or 0.0
        share = memory_share()                           # Settings > Tier 2 > Memory cap (75 % Auto)
        big, times, mems, need = [], [], [], 0.0
        for row in plan["rows"]:
            cells = self.cells.get(row["key"])
            if cells is None:
                continue
            val = self.row_values(row, n)
            srcs.add(val["src"])
            grey = val["src"] == "estimate"
            cells["Component"].setText(row["name"])
            cells["Volume"].setText(f"{row['volume'] * 1e3:.2f} L")
            sp = cells["Inside (split)"]
            sp.setText(split_text(row.get("split", [])))
            sp.setMinimumWidth(min(sp.fontMetrics().horizontalAdvance(sp.text()) + 4, SPLIT_WIDTH))   # one line if short
            m = row.get("measured") or {}
            hm = float(m.get("h", row["h"]) if m.get("h_asked") else row["h"])   # B-315: the size the cap meshed
            mesh = [f"h {hm * 1e3:.0f} mm"] + [f"{k} {v * 1e3:.0f} mm" for k, v in row.get("refine", [])]
            mesh += [f"{val['tets']:,.0f} elements"] + [g for g in (self._geometry(row),) if g]
            cells["Mesh"].setText(", ".join(mesh))
            cells["Mesh"].setToolTip(f"Auto size {row['h'] * 1e3:.0f} mm meshed coarser to stay near "
                                     f"{int(m.get('cap', 0)):,} mesh points" if m.get("h_asked") else "")
            cells["DOFs"].setText(f"{val['dofs']:,.0f}")
            basis = val.get("basis", 0.0)                # the reduced model's V (DOFs x columns, float64)
            mem = float(val.get("memory", 0.0)) - GROUP_MEMORY   # B-343: tier2.solver_memory, the run's own need
            cells["LU memory"].setText("-" if val["src"] == "cached" else _mb(GROUP_MEMORY + mem))
            cells["s/f"].setText("-" if val["src"] == "cached" else f"{val['per_f']:.2f} s")
            m = row.get("measured") or {}
            cells["Time"].setText("Stored, 0 s" if val["src"] == "cached" else _duration(val['seconds']))
            cells["Time"].setToolTip(STORED_TIP if val["src"] == "cached" else self._basis(row))
            italic = val["src"] in ("estimate", "extrapolated")     # not measured: italic, the reason in the tip
            for w in cells.values():
                if isinstance(w, QLabel):
                    w.setStyleSheet("; ".join(([f"color: {GREY}"] if grey else [])   # not-text: a style sheet
                                              + (["font-style: italic"] if italic else [])))
            if val["src"] != "cached":
                times.append(val["seconds"])
                mems.append(mem)
            if val["src"] != "cached":
                fld += basis if basis else field_bytes(int(val["dofs"]), len(row["terminals"]), n)
            if val["src"] in ("measured", "extrapolated") and free and mem + GROUP_MEMORY > share * free:
                big.append(row["name"])                  # B-343: the run would refuse it, by the same rule
                need = max(need, mem + GROUP_MEMORY)
            for t in m.get("checks", []):
                checks.append(f"{row['name']}: {t}")
            if m.get("dropped"):
                d = m["dropped"]
                checks.append(f"{row['name']}: {len(d)} sealed sliver{'s' if len(d) != 1 else ''} of "
                              f"{sum(d) * 1e6:.0f} cm³ left out")
        sched = group_schedule(times, mems, int(plan.get("workers", 0) or 0), plan.get("free_ram") or None)
        total, peak = sched["seconds"], sched["peak"]    # (FEM groups in parallel: the largest ones at once)
        self.solve_seconds = total                       # B-367: the solve, the Log names it beside the total
        if times:                                        # the FEM's process started (spawn, imports): counts next to
            total += WORKER_START                        # PARDISO's short sweeps
        self.tier1_seconds = float(plan.get("tier1_s") or 0.0)   # B-385: the port lines Tier 1 makes first, 0 when
        total += self.tier1_seconds                      # stored by an earlier Tier 1 run
        self.workers = int(sched["workers"])
        self.solver_lab.setText(self.solver_text(self.workers))
        measured = srcs <= {"measured", "cached"}
        meshed = "estimate" not in srcs                  # every row meshed on this computer (or cached)
        self._set_state(srcs, measured, meshed, self.failed_text(plan["rows"]))
        self.total.setText(f"Total: {_duration(total)}.")   # B-189: only the port lines run first in Tier 1
        self.total.setToolTip(f"Includes {_duration(self.tier1_seconds)} for the Tier 1 port lines."
                              if self.tier1_seconds >= 0.5 else "")
        rom = plan.get("solver") == "reduced" and n > 2
        self.memory.setText(f"Peak memory: {_mb(peak)} of {_mb(free)} free.")
        self.memory.setToolTip(rule_text())
        stored = srcs == {"cached"}                      # B-325: a stored result says only "Stored result reused."
        self.total.setVisible(not stored)
        self.memory.setVisible(not stored)
        where = "in memory" if fld <= FIELD_CAP else "on disk"
        self.field.setText(f"Field {where}: {_mb(fld)}." if fld else "")
        self.field.setVisible(bool(fld))
        self.total_seconds, self.peak = total, peak
        # the red and amber decisions: from the meshed DOFs on (measured or extrapolated), not the formula estimate
        self.over_memory = bool(free and peak > share * free and meshed)
        self.over_dofs = bool(big)
        self.long = total > WARN_MINUTES * 60
        self.unmeasured = self.measuring and not meshed
        if self.over_dofs or self.over_memory:
            self.warning.setText(memory_text(need, share * free, names_text(big), len(big) > 1) if big else
                                 memory_text(peak, share * free))
            self.warning.setStyleSheet(f"color: {RED}")
        elif self.long:
            shorter = "a coarser mesh or a lower top frequency" if rom else "fewer frequencies or a coarser mesh"
            self.warning.setText(f"To shorten the run: {shorter} in Settings. Stop keeps the Tier 1 result."
                                 + ("" if meshed else " " + plan.get("slow_note", "")))
            self.warning.setStyleSheet(f"color: {AMBER}")
        else:
            self.warning.setText("")
        self.warning.setVisible(bool(self.warning.text()))
        ready = not (self.over_memory or self.over_dofs or self.unmeasured)
        self.run_btn.setEnabled(ready)
        match = bool(plan.get("match")) and srcs == {"cached"}
        self.match.setText("Results match the current model and settings." if match else "")
        self.match.setStyleSheet(f"color: {theme.OK}")
        self.match.setVisible(match)
        self.checks.setText(" ".join(c if c.endswith(".") else c + "." for c in checks))
        self.checks.setVisible(bool(checks))
        self._fit_table()

    @staticmethod
    def failed_text(rows) -> str:
        """B-164: the rows whose measurement failed, in one line: "Measuring Air 1 failed. Reason: Mesh with a flat
        element. Its values are from the formula." ("" when none failed; rows with the same reason named together)."""
        from ..engine.definition import names_text
        why = {}
        for r in rows:
            m = r.get("measured") or {}
            if "error" in m and not r.get("cached"):
                why.setdefault(str(m["error"]).rstrip(".") or "unknown error", []).append(r["name"])
        if not why:
            return ""
        k = sum(len(v) for v in why.values())
        out = [f"Measuring {names_text(v)} failed. Reason: {w}." for w, v in why.items()]
        return " ".join(out + [f"{'Its' if k == 1 else 'Their'} values are from the formula."])

    def _set_state(self, srcs, measured, meshed, failed=""):
        """B-140: the line beside the bar. While measuring the step that runs, "Meshing Air 1..." then "Timing one
        solve of Air 1..."; then where the values come from, when that is not plain: stored, scaled, the formula. Fully
        measured: nothing (before: "Measured on this computer.", which said nothing to the user). B-164: a measurement
        that failed says so and why, failed_text, in place of the line (before: the grey estimate without a word)."""
        rows = [r for r in self.plan["rows"] if not r.get("cached")]
        grey = False
        if failed and not self.measuring:
            self.phase = "failed"
            self.state.setText(failed)
            self.state.setStyleSheet(f"color: {AMBER}")
            self.state.setVisible(True)
            return
        if self.measuring:
            self.phase = "measuring"
            mesh = [r for r in rows if not r.get("measured")]
            timing = [r for r in rows if (r.get("measured") or {}) and "error" not in r["measured"]
                      and not r["measured"].get("factored") and not r["measured"].get("skipped")]
            text = (f"Meshing {mesh[0]['name']}..." if mesh else f"Timing one solve of {timing[0]['name']}..."
                    if timing else "Meshing...")
            grey = not meshed
        elif srcs == {"cached"}:
            self.phase = "stored"
            k = len(self.plan["rows"])
            text = "Stored result reused." if k == 1 else f"Stored results reused for {k} FEM groups."
        elif measured:
            self.phase, text = "measured", ""
        elif meshed:
            self.phase, text = "scaled", "Values in italics are scaled from the mesh, not timed."
        else:
            self.phase, text = "estimate", f"Estimate from {self.plan.get('rate_note', 'a formula')}."
            grey = True
        self.state.setText(text)
        self.state.setStyleSheet(f"color: {GREY}" if grey else "")
        self.state.setVisible(bool(text))

    def _fit_table(self):
        """The rows never squeezed by the notes: the table's minimum height from its layout once the new cells are
        laid out (set_plan rebuilds them; reading sizeHint before that drew a port's two boxes on top of each other).
        B-117: each column keeps the widest width it had and every row the tallest height, so a port tick or a new
        value never makes the table jump; it only grows when a row is added."""
        g = self.grid
        rows = {}
        for i in range(g.count()):
            it = g.itemAt(i)
            w = it.widget()
            if w is None or w.isHidden():
                continue
            r, c, _rs, _cs = g.getItemPosition(i)
            hint = w.sizeHint()
            self._colw[c] = max(self._colw.get(c, 0), hint.width())
            if r > 0:
                rows[r] = max(rows.get(r, 0), hint.height())
        self._rowh = max([self._rowh] + list(rows.values()))
        for c, wd in self._colw.items():
            g.setColumnMinimumWidth(c, wd)
        for r in range(1, g.rowCount()):
            g.setRowMinimumHeight(r, self._rowh if r in rows else 0)
        g.invalidate()
        g.activate()
        self._table_h = max(self._table_h, g.totalMinimumSize().height())
        self.table_box.setMinimumHeight(self._table_h)
        self.table_box.updateGeometry()
        self.layout().activate()
        from .dialog_base import grow_to_content
        grow_to_content(self)

    def set_measured(self, key, rec: dict):
        for row in self.plan["rows"]:
            if row["key"] == key:
                row["measured"] = rec
        self.refresh()

    def set_measuring(self, on: bool):
        """The window's measurement started or ended: the bar left of the buttons shows it (B-117)."""
        on = bool(on)
        if on and not self.measuring:
            if self._bar_fill >= 1.0:                    # a new measurement after one that completed starts empty
                self._bar_fill = 0.0
            self._bar_start()
        was = self.measuring
        self.measuring = on
        if on:
            self.bar.setVisible(True)
            self._bar_timer.start()
        else:
            self._bar_timer.stop()
            if was:                                      # completed: full, then gone a moment later
                from PySide6.QtCore import QTimer
                self._bar_fill = 1.0
                self.bar.setValue(1000)
                QTimer.singleShot(400, self, lambda: self.isVisible() and not self.measuring   # self: dropped once the
                                  and self.bar.setVisible(False))                     # popup is deleted
            else:
                self.bar.setVisible(False)
        self.refresh()

    def _bar_seconds(self) -> float:
        """The expected time of the measurement (s): per row not stored or measured, building and meshing plus one
        solve timed within the window's budget (from the row's estimate)."""
        from ..engine.tier2 import PER_F_PER_FACTOR
        budget = float(self.plan.get("budget_s") or 8.0)
        t = 0.0
        for row in self.plan["rows"]:
            if row.get("cached") or row.get("measured"):
                continue
            e = row.get("estimate") or {}
            t += 2.0 + float(e.get("dofs", 0.0)) / 15000.0 + min(float(e.get("per_f", 0.0)) / PER_F_PER_FACTOR, budget)
        return max(t, 1.0)

    def _bar_start(self):
        """A measurement starts: the bar goes on from where it stands (a re-plan never sends it back)."""
        import time
        self._bar_t0, self._bar_s, self._bar_base = time.time(), self._bar_seconds(), self._bar_fill

    def _bar_tick(self):
        """The fill by time: 90 % at the expected time, then slowly towards the end; never back."""
        import math
        import time
        x = (time.time() - self._bar_t0) / self._bar_s
        g = 0.9 * x if x <= 1.0 else 0.9 + 0.09 * (1.0 - math.exp(-(x - 1.0)))
        self._bar_fill = max(self._bar_fill, self._bar_base + (1.0 - self._bar_base) * g)
        self.bar.setValue(int(round(1000 * self._bar_fill)))

    def done(self, r):
        self._bar_timer.stop()
        super().done(r)
