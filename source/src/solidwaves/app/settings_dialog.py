"""File > Settings: sections on the left (with a search field), short rows on the right, each row's explanation in
its tooltip; Restore defaults per section, OK / Cancel / Apply. The rows are data (SECTIONS)."""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox,
                               QFormLayout, QHBoxLayout, QLabel, QLineEdit, QListWidget, QListWidgetItem, QPushButton,
                               QSlider, QSpinBox, QStackedWidget, QVBoxLayout, QWidget)

from . import settings as S
from . import theme
from .dialog_base import commit_typed, place

# (key, label, kind, options, tooltip); kind: combo [(value, text)], check, num (lo, hi, decimals, suffix, scale[, the
# lowest value's word]), auto_num (as num, with an Auto box: ticked, the number greyed shows the automatic value and 0
# is saved), air (derived values), tabs (the results tabs: shown and in order)
SECTIONS = {
    "Appearance": [
        ("theme", "Theme", "combo", [("dark", "Dark"), ("light", "Light"), ("system", "Follow the system")],
         "Follow the system: light or dark with Windows or macOS"),
        ("scale", "Interface scale", "combo", [(1.0, "100 %"), (1.1, "110 %"), (1.25, "125 %"), (1.5, "150 %")],
         "Text and controls larger on high-resolution screens"),
        ("view_bg", "3D background", "combo", [("gradient", "Gradient"), ("dark", "Plain dark"),
                                               ("light", "Plain light"), ("white", "White")],
         "White suits screenshots and prints"),
        ("path_thick", "Check paths line thickness", "slider", (1, 100),
         "Path line thickness in the 3D view. 25 is standard and scales with the model"),
        ("edge_px", "Edge pick sensitivity", "num", (2, 30, 0, " px", 1),
         "Pick distance to an edge on screen. Tab cycles through the edges in range"),
        ("origin", "Origin and axes", "check", None, "The X / Y / Z triad at the model's origin"),
    ],
    "Air": [
        ("air_local", "Local air", "check", None,
         "Off: standard air, 1.20 kg/m³ and 343 m/s, as in Hornresp. On: the conditions below"),
        ("air_T", "Temperature", "num", (-30, 60, 1, " °C", 1),
         "Sets c, about 0.6 m/s per °C. Tunings shift about 1 % per 5 °C"),
        ("air_alt", "Altitude", "num", (0, 5000, 0, " m", 1), "Sets the air pressure and with it the density"),
        ("air_rh", "Relative humidity", "num", (0, 100, 0, " %", 1), "A small effect on the speed of sound"),
        ("_air", "", "air", None, ""),
    ],
    "Results": [                                         # (B-162, 21.11: no run kept automatically, so no "Compare
        #                                                   keeps" and "Show the run before": saved analyses compare)
        ("markers", "Markers", "check", None, "Box resonances, line quarter-waves and the baffle step on the plots"),
        ("max_spl", "Max SPL", "check", None, "The limit curve on the SPL tab"),
        ("acc_band", "Accuracy band", "check", None, "The red band above the Tier 1 accuracy limit"),
        ("_tabs", "Results tabs", "tabs", None, "Tabs shown and their order. Drag to reorder, or right-click the tab bar"),
    ],
    "Geometry": [
        ("replace_geometry", "Replace geometry", "check", None,
         "File > Replace geometry: a new STEP of the same cabinet, the definition kept"),
        ("watch_step", "Watch the STEP file", "check", None, "A new export from CAD to the same file loads by itself"),
        ("tol_mm", "Distance", "num", (1, 500, 0, " mm", 1),
         "How far a cut-out, port end or face may move and still be found"),
        ("tol_area", "Area change", "num", (1, 200, 0, " %", 1), "How much an opening or face may grow or shrink"),
        ("tol_deg", "Angle", "num", (0.5, 45, 1, " °", 1), "How much a face may tilt"),
    ],
    "Tier 2": [                                          # (after Geometry: the pages before keep their places)
        ("field_budget_mb", "Memory for 3D fields", "auto_num", (1, 65536, 0, " MB", 1),   # B-166: an Auto box, not
         "Auto: a quarter of the free memory, at most 2 GB. Other fields stay on disk"),   # a word in the number
        ("memory_cap", "Memory cap", "auto_num", (25, 95, 0, " %", 1),                     # the user, 7.12
         "Largest share of the free memory a run may take. Auto: 75 %. Above it the run is refused"),
    ],
    "Controls": [                                        # the 3D view's mouse (the user, 22.11 and 8.12)
        ("orbit_button", "Orbit", "combo", [("middle", "Middle button"), ("left", "Left button"),
                                            ("right", "Right button")],
         "Drag with this button to turn the view. A left click still selects"),
        ("pan_button", "Pan", "combo", [("shift_left", "Shift + left button"), ("middle", "Middle button"),
                                        ("right", "Right button")],
         "Drag with this to move the view. Ctrl + middle button pans as well, as in SolidWorks"),
        ("orbit_invert_y", "Invert orbit up and down", "check", None, "Dragging up turns the model the other way"),
        ("zoom_invert", "Invert zoom direction", "check", None,
         "Off: the wheel forward zooms in. On: it zooms out"),
        ("zoom_step", "Zoom step", "auto_num", (1, 50, 0, " %", 1), "Zoom per wheel notch. Auto: 15 %"),
        ("zoom_to_pointer", "Zoom toward the pointer", "check", None,
         "The point under the pointer stays in place. Off: zoom about the view centre"),
    ],
    "Colours": [
        ("colours", "", "colours", None, ""),           # the page itself has no tip: its buttons have theirs
    ],
}
GEOMETRY_DEPENDENT = ("watch_step", "tol_mm", "tol_area", "tol_deg")
OUTSIDE = ("colour_custom", "stuffing_last")            # saved by their own dialogs while Settings is open


class SettingsDialog(QDialog):
    FIELD_W, FIELD_H = 200, 26                           # one size for every field: one orderly column

    def __init__(self, window):
        super().__init__(window)
        self.w = window
        self.setWindowTitle("Settings")
        place(self, "settings")
        self.values = S.load(window.settings_file())
        self.controls, self.labels, self.rows = {}, {}, {}
        self.autos = {}                                  # key -> the Auto box of an auto_num row
        v = QVBoxLayout(self)
        h = QHBoxLayout()
        v.addLayout(h, 1)
        left = QVBoxLayout()
        h.addLayout(left)
        self.search = QLineEdit()
        self.search.setPlaceholderText("Search settings")
        self.search.setMaximumWidth(190)
        self.search.textChanged.connect(self._search)
        left.addWidget(self.search)
        self.sections = QListWidget()
        self.sections.setMaximumWidth(190)
        self.sections.setStyleSheet("QListWidget::item{padding:6px 10px;}")
        left.addWidget(self.sections, 1)
        self.stack = QStackedWidget()
        h.addWidget(self.stack, 1)
        for name, rows in SECTIONS.items():
            self.sections.addItem(name)
            self.stack.addWidget(self._page(name, rows))
        self.sections.currentRowChanged.connect(self.stack.setCurrentIndex)
        self.sections.setCurrentRow(0)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel | QDialogButtonBox.Apply)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        bb.button(QDialogButtonBox.Apply).clicked.connect(self.apply)
        self.buttons = bb
        v.addWidget(bb)
        self._geometry_enabled()
        self._pan_choices()
        self.resize(700, 460)

    # ---- pages ---------------------------------------------------------------------------------
    def _page(self, name, rows):
        page = QWidget()
        pv = QVBoxLayout(page)
        t = QLabel(name)
        t.setStyleSheet(f"color:{theme.ACC}; font-weight:bold; font-size:13px;")
        pv.addWidget(t)
        f = QFormLayout()
        f.setFieldGrowthPolicy(QFormLayout.FieldsStayAtSizeHint)   # every control one width, in one column
        f.setLabelAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        f.setHorizontalSpacing(18)
        f.setVerticalSpacing(9)
        pv.addLayout(f)
        for key, label, kind, opt, tip in rows:
            w = self._control(key, kind, opt)
            if tip:                                      # on the control itself (a slider's, not its box's)
                self.controls.get(key, w).setToolTip(tip)
                if key in self.autos:
                    self.autos[key].setToolTip(tip)
            if kind in ("air", "colours"):
                f.addRow(w)
                continue
            lab = QLabel(label)
            lab.setToolTip(tip)
            self.labels[key] = lab
            self.rows[key] = (name, label, tip)
            f.addRow(lab, w)
        pv.addStretch(1)
        rd = QPushButton("Restore defaults")
        rd.clicked.connect(lambda _c=False, rows=rows: self._defaults(rows))
        pv.addWidget(rd, 0, Qt.AlignRight)
        return page

    def _control(self, key, kind, opt):
        val = self.values.get(key, S.DEFAULTS.get(key))
        if kind == "combo":
            cb = QComboBox()
            for data, text in opt:
                cb.addItem(text, data)
            i = next((k for k, (d, _) in enumerate(opt) if d == val), 0)
            cb.setCurrentIndex(i)
            cb.setFixedSize(self.FIELD_W, self.FIELD_H)
            cb.currentIndexChanged.connect(self._changed)
            self.controls[key] = cb
            return cb
        if kind == "check":
            c = QCheckBox()
            c.setChecked(bool(val))
            c.toggled.connect(self._changed)
            self.controls[key] = c
            return c
        if kind == "num":
            lo, hi, dec, suf, sc, *special = opt
            sp = QDoubleSpinBox()
            sp.setRange(lo, hi)
            sp.setDecimals(dec)
            sp.setSuffix(suf)
            if special:                                  # the lowest value shown as a word ("Automatic")
                sp.setSpecialValueText(special[0])
            sp.setKeyboardTracking(False)
            sp.setValue(float(val) / sc if sc != 1 else float(val))
            sp.setFixedSize(self.FIELD_W, self.FIELD_H)
            sp.valueChanged.connect(self._changed)
            sp.setProperty("scale", sc)
            self.controls[key] = sp
            return sp
        if kind == "auto_num":                           # B-166 (VM 21.11: "Automatic" in a number field)
            lo, hi, dec, suf, sc = opt
            box = QWidget()
            h = QHBoxLayout(box)
            h.setContentsMargins(0, 0, 0, 0)
            auto = QCheckBox("Auto")
            sp = QDoubleSpinBox()
            sp.setRange(lo, hi)
            sp.setDecimals(dec)
            sp.setSuffix(suf)
            sp.setKeyboardTracking(False)
            sp.setProperty("scale", sc)
            v = float(val or 0) / sc
            auto.setChecked(v <= 0)
            sp.setValue(v if v > 0 else self._auto_value(key))
            sp.setEnabled(v > 0)
            sp.valueChanged.connect(self._changed)
            auto.toggled.connect(lambda on, key=key: self._auto_toggled(key, on))
            h.addWidget(auto)
            h.addWidget(sp, 1)
            box.setFixedSize(self.FIELD_W, self.FIELD_H)
            self.controls[key], self.autos[key] = sp, auto
            return box
        if kind == "int":                                # a count with step arrows
            lo, hi = opt
            sp = QSpinBox()
            sp.setObjectName("stepped")
            sp.setRange(lo, hi)
            sp.setValue(int(val))
            sp.setKeyboardTracking(False)
            sp.setFixedSize(self.FIELD_W // 2, self.FIELD_H)
            sp.valueChanged.connect(self._changed)
            self.controls[key] = sp
            return sp
        if kind == "slider":                             # a slider with its value beside it
            lo, hi = opt
            box = QWidget()
            h = QHBoxLayout(box)
            h.setContentsMargins(0, 0, 0, 0)
            sl = QSlider(Qt.Horizontal)
            sl.setRange(lo, hi)
            sl.setValue(int(val))
            lab = QLabel(str(int(val)))
            lab.setFixedWidth(28)
            sl.valueChanged.connect(lambda x, lab=lab: lab.setText(str(x)))
            sl.valueChanged.connect(self._changed)
            h.addWidget(sl, 1)
            h.addWidget(lab)
            box.setFixedSize(self.FIELD_W, self.FIELD_H)
            self.controls[key] = sl
            return box
        if kind == "air":
            self.air_info = QLabel("")
            self.air_info.setStyleSheet(f"color:{theme.TXT2};")
            return self.air_info
        if kind == "colours":
            self.colour_page = ColourList(val or {})
            self.colour_page.changed.connect(self._changed)
            return self.colour_page
        if kind == "tabs":
            lw = QListWidget()
            lw.setDragDropMode(QAbstractItemView.InternalMove)
            lw.setFixedWidth(self.FIELD_W)
            self._fill_tabs(lw)
            lw.setFixedHeight(lw.sizeHintForRow(0) * lw.count() + 2 * lw.frameWidth() + 4)   # every tab, no scrolling
            lw.itemChanged.connect(self._changed)
            lw.model().rowsMoved.connect(lambda *_: self._changed())
            self.tabs_list = lw
            return lw
        raise ValueError(kind)

    def _fill_tabs(self, lw, order=None, hidden=None):
        r = self.w.results
        names = r.tab_names()
        order = order if order is not None else (self.values.get("tabs_order") or names)
        hidden = set(hidden if hidden is not None else (self.values.get("tabs_hidden") or []))
        seq = [n for n in order if n in names] + [n for n in names if n not in order]
        lw.blockSignals(True)
        lw.clear()
        for n in seq:
            it = QListWidgetItem(n)
            it.setFlags(it.flags() | Qt.ItemIsUserCheckable | Qt.ItemIsDragEnabled)
            it.setCheckState(Qt.Unchecked if n in hidden else Qt.Checked)
            lw.addItem(it)
        lw.blockSignals(False)

    # ---- values ---------------------------------------------------------------------------------
    def current(self) -> dict:
        out = {k: v for k, v in self.values.items() if k not in OUTSIDE}   # (the snapshot would undo them)
        for key, c in self.controls.items():
            if isinstance(c, QComboBox):
                out[key] = c.currentData()
            elif isinstance(c, QCheckBox):
                out[key] = c.isChecked()
            elif isinstance(c, (QSlider, QSpinBox)):
                out[key] = int(c.value())
            elif key in self.autos and self.autos[key].isChecked():
                out[key] = 0.0                           # Auto: saved as 0, as before
            else:
                sc = c.property("scale") or 1
                out[key] = c.value() * sc if sc != 1 else (int(c.value()) if c.decimals() == 0 and key in
                                                           ("edge_px",) else c.value())
        if hasattr(self, "colour_page"):
            out["colours"] = self.colour_page.overrides()
        if hasattr(self, "tabs_list"):
            items = [self.tabs_list.item(i) for i in range(self.tabs_list.count())]
            out["tabs_order"] = [it.text() for it in items]
            out["tabs_hidden"] = [it.text() for it in items if it.checkState() != Qt.Checked]
        return out

    def _changed(self, *_):
        self._geometry_enabled()
        self._pan_choices()
        c = self.current()
        from ..engine.medium import STANDARD, local_air
        a = local_air(c["air_T"], c["air_alt"], c["air_rh"]) if c["air_local"] else STANDARD
        own = "\nThis project has its own air in Simulation settings > Air." if getattr(self.w, "project_air", None) \
            else ""
        self.air_info.setText(f"Speed of sound {a.c:.1f} m/s · density {a.rho:.3f} kg/m³{own}")
        for k in ("air_T", "air_alt", "air_rh"):
            self.controls[k].setEnabled(bool(c["air_local"]))

    def _geometry_enabled(self):
        on = self.controls["replace_geometry"].isChecked()
        for k in GEOMETRY_DEPENDENT:
            self.controls[k].setEnabled(on)
            self.labels[k].setEnabled(on)

    def _pan_choices(self):
        """Controls: the orbit's button is not offered for Pan. A pan on it moves to Shift + left button."""
        orbit, pan = self.controls["orbit_button"], self.controls["pan_button"]
        m = pan.model()
        for i in range(pan.count()):
            m.item(i).setEnabled(pan.itemData(i) != orbit.currentData())
        if pan.currentData() == orbit.currentData():
            pan.setCurrentIndex(pan.findData("shift_left"))   # (its signal calls _changed again, then all is well)

    def _auto_value(self, key) -> float:
        """The value an Auto box stands for, in the field's unit: Memory for 3D fields, the Analysis tab's automatic
        budget in MB (a quarter of the free memory at start, at most 2 GB). Memory cap: 75 %."""
        if key == "zoom_step":
            from .viewer import ZOOM_STEP_AUTO
            return ZOOM_STEP_AUTO
        if key == "memory_cap":
            from ..engine.compute import MEMORY_SHARE
            return round(MEMORY_SHARE * 100)
        if key == "field_budget_mb":
            an = getattr(self.w, "analyses", None)
            if an is not None:
                return round(float(an.auto_budget) / 1e6)
            from ..engine.tier2_field import default_budget
            return round(default_budget() / 1e6)
        return 0.0

    def _auto_toggled(self, key, on):
        """Auto ticked: the number greyed, showing the automatic value; unticked: the user's last value (first: the
        automatic one), to type over."""
        sp = self.controls[key]
        sp.blockSignals(True)
        if on:
            if sp.isEnabled():
                sp.setProperty("user", sp.value())
            sp.setValue(self._auto_value(key))
        else:
            sp.setValue(float(sp.property("user") or self._auto_value(key)))
        sp.blockSignals(False)
        sp.setEnabled(not on)
        self._changed()

    def _defaults(self, rows):
        for key, _l, kind, _o, _t in rows:
            if key in self.autos and key in S.DEFAULTS:
                val = float(S.DEFAULTS[key] or 0)
                self.autos[key].setChecked(val <= 0)
                if val > 0:
                    self.controls[key].setValue(val)
                continue
            if key in self.controls and key in S.DEFAULTS:
                c, val = self.controls[key], S.DEFAULTS[key]
                if isinstance(c, QComboBox):
                    c.setCurrentIndex(max(0, c.findData(val)))
                elif isinstance(c, QCheckBox):
                    c.setChecked(bool(val))
                elif isinstance(c, (QSlider, QSpinBox)):
                    c.setValue(int(val))
                else:
                    sc = c.property("scale") or 1
                    c.setValue(float(val) / sc if sc != 1 else float(val))
            elif kind == "tabs":
                self._fill_tabs(self.tabs_list, [], [])
            elif kind == "colours":
                self.colour_page.set_overrides({})
        self._changed()

    def _search(self, text):
        t = text.strip().lower()
        first = None
        for key, lab in self.labels.items():
            name, label, tip = self.rows[key]
            hit = bool(t) and (t in label.lower() or t in tip.lower())
            lab.setStyleSheet(f"color:{theme.ACC}; font-weight:600;" if hit else "")
            if hit and first is None:
                first = name
        for i in range(self.sections.count()):
            n = self.sections.item(i).text()
            self.sections.item(i).setHidden(bool(t) and not any(
                self.rows[k][0] == n and (t in self.rows[k][1].lower() or t in self.rows[k][2].lower()) for k in self.rows))
        if first is not None:
            self.sections.setCurrentRow(list(SECTIONS).index(first))

    def apply(self):
        new = self.current()
        changed = {k for k in new if new.get(k) != self.values.get(k)}
        S.save(self.w.settings_file(), new)
        self.w.user_settings = {**(getattr(self.w, "user_settings", None) or {}), **new}
        if changed:
            S.apply(self.w, new, changed)
        self.values = new
        return changed

    def accept(self):
        commit_typed(self)                               # a value typed, not yet entered (B-078)
        self.apply()
        super().accept()


class ColourList(QWidget):
    """Settings > Colours: the items in groups, each with its swatch and value; Edit... (or a double-click) picks a
    colour, Default takes the theme's again (as SolidWorks' Colors page)."""
    from PySide6.QtCore import Signal as _Signal
    changed = _Signal()

    def __init__(self, overrides: dict):
        from PySide6.QtWidgets import QTreeWidget, QTreeWidgetItem
        super().__init__()
        from . import colours
        self._ov = dict(overrides)
        v = QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        self.tree = QTreeWidget()
        self.tree.setHeaderLabels(["Item", "Colour"])
        self.tree.setRootIsDecorated(True)
        self.tree.setMinimumSize(420, 380)
        groups = {}
        self.items = {}
        for key, group, label in colours.ITEMS:
            g = groups.get(group)
            if g is None:
                g = groups[group] = QTreeWidgetItem(self.tree, [group])
                g.setFlags(g.flags() & ~Qt.ItemIsSelectable)
                g.setExpanded(True)
            it = QTreeWidgetItem(g, [label, ""])
            it.setData(0, Qt.UserRole, key)
            self.items[key] = it
        self.tree.setColumnWidth(0, 230)
        self.tree.itemDoubleClicked.connect(lambda it, _c: it.data(0, Qt.UserRole) and self.edit(it.data(0, Qt.UserRole)))
        v.addWidget(self.tree)
        h = QHBoxLayout()
        self.edit_btn = QPushButton("Edit...")
        self.edit_btn.clicked.connect(lambda: self._sel() and self.edit(self._sel()))
        self.default_btn = QPushButton("Default")
        self.default_btn.setToolTip("Back to the theme's colour")
        self.default_btn.clicked.connect(lambda: self._sel() and self.set_colour(self._sel(), None))
        h.addWidget(self.edit_btn)
        h.addWidget(self.default_btn)
        h.addStretch(1)
        v.addLayout(h)
        self._paint()

    def _sel(self):
        it = self.tree.currentItem()
        return it.data(0, Qt.UserRole) if it is not None else None

    def _paint(self):
        from PySide6.QtGui import QColor, QIcon, QPixmap
        from . import colours
        d = colours.defaults()
        for key, it in self.items.items():
            c = self._ov.get(key, d[key])
            pm = QPixmap(34, 14)
            pm.fill(QColor(c))
            it.setIcon(1, QIcon(pm))
            it.setText(1, c + ("" if key not in self._ov else " · changed"))

    def edit(self, key):
        from . import colours
        dlg = colours.colour_dialog(self, self._ov.get(key, colours.defaults()[key]),
                                    f"Colour: {self.items[key].text(0)}")
        dlg.colorSelected.connect(lambda c, key=key: self.set_colour(key, c.name()))
        self.colour_dialog = dlg                         # (for tests)
        dlg.open()

    def set_colour(self, key, hexc):
        from . import colours
        if hexc is None or hexc.lower() == colours.defaults()[key]:
            self._ov.pop(key, None)
        else:
            self._ov[key] = hexc.lower()
        self._paint()
        self.changed.emit()

    def overrides(self) -> dict:
        return dict(self._ov)

    def set_overrides(self, ov: dict):
        self._ov = dict(ov)
        self._paint()
        self.changed.emit()
