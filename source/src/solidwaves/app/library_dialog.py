"""The driver and passive radiator library: one window instead of a long drop-down.

Filters (type, size in inch or cm, a text search), a table with the columns the user chooses (sortable). New, Edit or
a double-click on a row open the entry in its own window over the library (window modal; Back, Esc or its X return to
the library, Save stores it and selects it in the table). Use, or a row clicked and Enter, fills the tool that opened
the library and closes it. Both windows open centred on the main window, then where the user left them
(dialog_base.place); the entry's form scrolls when the screen is too small.
Import reads WinISD .wdr, DATS / CLIO exports (.txt) and Hornresp record files, one or several (Ctrl / Shift in the
file dialog); an entry with missing or inconsistent values is imported and marked with the warning sign
(driver_check), and a run refuses it until it is corrected. Bundled entries are read-only: editing one saves a copy
in the user's library under the same name, which then takes its place. The entry page's Import fills the form from
one such file; a measured impedance (ZMA, or the curve in a DATS export) is fitted at once: Le, L2, R2 (into their
fields; L2 and R2 can also be typed, a published LR-2 set, B-077) and, for typed datasheet values, Re, Fs, Qms and Bl
corrected to the measurement. The fit's line beside the buttons is one line (fit error, L2, R2); a corrected field is
tinted in the accent colour, its tooltip giving the datasheet and the measured value.
L2 and R2 sit after Re and Le. The Measurements section holds the measured impedance in one place (B-369): Import ZMA…
fits the whole curve at once (measured.fit_zma); below it "Fit Le, L2, R2 only…" fits the coil alone at 300-3000 Hz
with Re held (measured.fit_coil, B-007, 23.11) and "Fit Fs, Qms, Qes only…" the resonance alone (measured.
fit_resonance), each from the entry's ZMA, or an impedance file in free air (the coil: or in the cabinet) when no ZMA is
attached: an attached ZMA that cannot serve a fit opens no file dialog (B-378). Data that
stop below the band, and a curve that is no impedance (an SPL file, measured.impedance_problem, B-358), are refused
with the reason on the fit's line and in the button's tooltip. A measured value that replaces a typed one drops the
file's stated values that follow from it (_drop_stated, B-356).
A Dayton Audio data package (the .zip, or any file of the unpacked folder) is one entry (driver_import.read_dayton_zip):
the DATS T/S, the ZMA, the 0° FRD; imported alone it opens on the entry page, the fields the package does not give
(Xmax, power; Sd without a piston diameter) red, Mms and Bl estimated from Sd and the response level (no added-mass
measurement) tinted in the warning colour until typed over.
Qes and Vas are fields too: Bl and Mms missing are derived from them (driver_check.complete_entry), Qes and Vas shown
from Bl and Mms otherwise; a derived value is grey and italic, its tooltip says from what. Save updates every element
of the open project using the entry (main_window.library_entries_saved, one undo step). The import's line under the
table gives counts only, the details go to the Log. The sort (column, order) is kept in the settings file."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QDialog, QDoubleSpinBox, QFileDialog,
                               QGridLayout, QHBoxLayout, QHeaderView, QLabel, QLineEdit, QMenu, QMessageBox,
                               QPushButton, QTableWidget, QTableWidgetItem, QToolButton, QVBoxLayout, QWidget)

from . import errors
from ..engine.driver import (DRIVER_TYPES, driver_from_entry, entry_size_inch, entry_type, load_library_entries,
                             remove_user_entry, save_user_entry, sealed_default, user_entry_names)
from ..engine.driver_check import UNITS, complete_entry, entry_problems, problem_fields, stated_from, summary
from ..engine.passive import load_pr_entries, pr_from_entry
from . import theme
from .dialog_base import FitScroll, _note, _spin, grow_to_content, place


def _num(v):
    return None if v is None else float(v)


SEALED_TIP = "Rear closed in the driver: dome, sealed-back mid, compression driver"   # the entry's Sealed rear
COIL_TIP = "Le, L2, R2 fitted to |Z| at 300-3000 Hz, Re held. Uses the ZMA, else opens a file."
TS_TIP = "Fs, Qms, Qes fitted at the resonance. Re, coil, Mms held. Uses the ZMA, else opens a file."
ZMA_TIP = "Free-air impedance, .zma or a DATS / CLIO export. Fits Re, Fs, Qms, Bl, Le, L2, R2."
COIL_LABEL, TS_LABEL = "Fit Le, L2, R2 only…", "Fit Fs, Qms, Qes only…"     # the two partial fits (B-369)
ZMA_ONLY = "Remove the ZMA to use a file."    # B-378: with a ZMA attached the partial fits open no file dialog


MEASUREMENT_FILES = {"impedance": "Impedance (*.zma *.txt *.csv)",   # the file dialogs of the measured curves
                     "response": "Response (*.frd *.txt *.csv)"}
DRIVER_FILES = ("Driver data (*.txt *.wdr *.zip);;Dayton Audio package (*.zip *.txt *.frd *.zma);;"
                "DATS / CLIO export (*.txt);;WinISD driver (*.wdr);;Hornresp record (*.txt);;All files (*)")


def _section(text: str) -> QLabel:
    """A section title on the entry page: bold on a band with the accent bar."""
    lab = QLabel(text)
    lab.setStyleSheet(f"color:{theme.TITLE}; font-weight:700; font-size:10.5pt; background:{theme.HEAD}; "
                      f"border-left:3px solid {theme.ACC}; padding:4px 8px; margin-top:8px;")
    return lab


MAKERS = ("Dayton Audio", "FaitalPRO", "Faital Pro", "Lavoce", "B&C", "Eminence", "18 Sound", "RCF", "Beyma", "SB Acoustics",
          "Scan-Speak", "SEAS", "Peerless", "Tang Band", "Celestion", "JBL", "Precision Devices", "Sica", "Ciare",
          "Oberton", "Volt", "PHL", "ScanSpeak", "Purifi", "Generic")


def maker_model(e: dict) -> tuple[str, str]:
    """(manufacturer, model) of an entry: its own fields, else split off a known maker at the start of the name."""
    if e.get("maker"):
        return e["maker"], e.get("model") or e["name"][len(e["maker"]):].strip() or e["name"]
    n = e.get("name", "")
    for m in MAKERS:
        if n.lower().startswith(m.lower() + " "):
            return n[:len(m)], n[len(m):].strip()
    return "", n


def _derived(e: dict) -> dict:
    """Table values of an entry (drivers and PRs side by side: Fs / Fp, Qts / Qmp, Vas / Vap, Mms / Mmp, Xmax /
    Xmech)."""
    mk, md = maker_model(e)
    out = dict(Name=md, Maker=mk, Type=entry_type(e), Size=entry_size_inch(e), Source=e.get("source", ""))
    try:
        if e.get("type") == "passive_radiator":
            pr = pr_from_entry(e)
            out.update(Fs=pr.fp(), Qts=pr.Qmp(), Vas=pr.Vap() * 1e3, Sd=pr.Sp * 1e4, Mms=pr.Mmp * 1e3,
                       Xmax=(pr.Xmech or 0) * 1e3 or None)
        else:
            d = driver_from_entry(e)
            out.update(Fs=d.Fs, Qts=d.Qts, Qes=d.Qes, Vas=d.Vas() * 1e3, Sd=d.Sd * 1e4, Mms=d.Mms * 1e3, Re=d.Re,
                       Bl=d.Bl, Le=d.Le * 1e3, Xmax=(e.get("Xmax") or 0) * 1e3 or None, Power=_num(e.get("pe")),
                       EBP=d.Fs / d.Qes if d.Qes else None)
    except (KeyError, ValueError, ZeroDivisionError, TypeError):
        pass
    return out


# column: (header, unit, decimals, shown by default)
COLUMNS = {"Maker": ("Manufacturer", "", 0, True), "Name": ("Model", "", 0, True), "Type": ("Type", "", 0, True),
           "Size": ("Size", "inch", 1, True),
           "Fs": ("Fs / Fp", "Hz", 1, True), "Qts": ("Qts / Qmp", "", 2, True), "Vas": ("Vas / Vap", "L", 1, True),
           "Sd": ("Sd / Sp", "cm²", 0, True), "Xmax": ("Xmax / Xmech", "mm", 1, True), "Power": ("Power", "W", 0, False),
           "Re": ("Re", "Ω", 2, False), "Bl": ("Bl", "T·m", 2, False), "Mms": ("Mms / Mmp", "g", 1, False),
           "Qes": ("Qes", "", 2, False), "Le": ("Le", "mH", 2, False), "EBP": ("EBP", "", 0, False),
           "Source": ("Notes", "", 0, False)}


def _not_read(path, why: str) -> str:
    """A driver file the import could not read, as one Log text: "broken.txt not read. The Hornresp record lacks ...".
    The reason's own leading file name is dropped (B-301: "not read: broken.txt: broken.txt: ..." was a colon chain)."""
    name = Path(path).name
    why = why[len(name) + 2:] if why.startswith(f"{name}: ") else why
    why = why.strip().rstrip(".")
    return f"{name} not read. {why[:1].upper() + why[1:]}." if why else f"{name} not read."


class _Item(QTableWidgetItem):
    """Sorts by number where the column holds numbers (empty cells last)."""
    def __lt__(self, other):
        a, b = self.data(Qt.UserRole), other.data(Qt.UserRole)
        num = lambda x: isinstance(x, (int, float)) and not isinstance(x, bool)  # noqa: E731
        if num(a) or num(b):                         # a number column: the empty cells last
            return bool((float(a) if num(a) else np.inf) < (float(b) if num(b) else np.inf))
        return str(a or "") < str(b or "")


class LibraryDialog(QDialog):
    """Browse, filter, edit and import the library; `kind` "driver" or "passive_radiator" sets the type shown first
    (the tool that opened it), None shows all."""
    chosen = Signal(str, dict)                   # Use: (name, entry)
    saved = Signal(str, dict)                    # an entry saved to the user's library: (name, entry)

    def __init__(self, window, kind: str | None = None, current: str | None = None):
        super().__init__(window)
        self.w, self.kind = window, kind
        self.setWindowTitle("Driver library")
        self.resize(860, 520)                            # compact (doc 3 D4); columns sized to their contents
        v = QVBoxLayout(self)
        v.addWidget(self._browse_page())
        self.editor = self._editor_window()
        self.use_btn.setDefault(True)                    # set once in the dialog: Enter on a clicked row is Use
        self._restore_filters()
        self._restore_sort()
        self.table.horizontalHeader().sortIndicatorChanged.connect(self._sort_changed)
        self.reload(current)
        self.finished.connect(lambda _: self._keep_filters())
        self.finished.connect(lambda _: self.editor.reject())
        place(self, "library")

    # ---- filters kept between openings (doc 3 D3): until a new project or the program restarts -------------
    def _keep_filters(self):
        self.w.library_filters = dict(type=self.type.currentText(), unit=self.unit.currentText(),
                                      smin=self.smin.value(), smax=self.smax.value(), search=self.search.text(),
                                      shown=sorted(self.shown))

    def _restore_filters(self):
        st = getattr(self.w, "library_filters", None)
        if not st:
            return
        for wdg in (self.type, self.unit, self.smin, self.smax, self.search):
            wdg.blockSignals(True)
        if not self.kind or st["type"] in ("All", "Drivers") and self.kind == "driver" or \
                (st["type"] == "Passive radiator") == (self.kind == "passive_radiator"):
            self.type.setCurrentText(st["type"])         # the tool's kind wins over a filter for the other kind
        self.unit.setCurrentText(st["unit"])
        self.smin.setRange(0.0, 100.0 * (2.54 if st["unit"] == "cm" else 1.0))
        self.smax.setRange(0.0, 100.0 * (2.54 if st["unit"] == "cm" else 1.0))
        self.smin.setValue(st["smin"])
        self.smax.setValue(st["smax"])
        self.search.setText(st["search"])
        for wdg in (self.type, self.unit, self.smin, self.smax, self.search):
            wdg.blockSignals(False)
        self.shown = set(st["shown"]) | {"Name"}
        for i, k in enumerate(COLUMNS):
            self.table.setColumnHidden(i, k not in self.shown)
        for a, k in zip(self.col_menu.actions(), COLUMNS):
            a.blockSignals(True)
            a.setChecked(k in self.shown)
            a.blockSignals(False)

    # ---- sort kept in the settings store (09.11 item 2): column by key, order; first start Manufacturer A-Z ----
    def _restore_sort(self):
        st = (getattr(self.w, "user_settings", None) or {}).get("library_sort") or {}
        key = st.get("key") if st.get("key") in COLUMNS else "Maker"
        order = Qt.DescendingOrder if st.get("order") == "desc" else Qt.AscendingOrder
        self.table.sortItems(list(COLUMNS).index(key), order)

    def _sort_changed(self, col, order):
        from . import settings as S
        val = dict(key=list(COLUMNS)[col], order="desc" if order == Qt.DescendingOrder else "asc")
        self.w.user_settings = {**(getattr(self.w, "user_settings", None) or {}), "library_sort": val}
        if getattr(self.w, "_no_prompt", False) and "settings_file" not in vars(self.w):
            return                                       # tests leave the user's settings file alone
        try:
            S.save(self.w.settings_file(), {"library_sort": val})
        except OSError as ex:
            if hasattr(self.w, "work"):
                self.w.work.message(f"Library sort not saved. {errors.reason(ex)}")

    # ---- data ---------------------------------------------------------------------------------
    def reload(self, select: str | None = None):
        f = self.w.user_library_file()
        self.entries = dict(load_library_entries(f))
        self.entries.update(load_pr_entries(f))
        self.own = user_entry_names(f)
        self.project = self._project_entries()          # drivers of the open project not in the library (22.11)
        self.entries.update(self.project)
        self._fill(select)

    def _project_entries(self) -> dict:
        """{name: entry} of the open project's drivers and passive radiators whose entry is not in the library (a
        project from another computer, a file imported for it only): listed so they can be edited and saved to the
        library like any entry. The tools have no fields of their own (the user, 22.11)."""
        out = {}
        d = getattr(self.w, "definition", None)
        for el in (d.elements if d is not None else []):
            key = {"driver": "driver", "passive_radiator": "pr"}.get(el.kind)
            e = (el.params or {}).get(key) if key else None
            n = (e or {}).get("name") or ""
            base = n[:-len(" (modified)")] if n.endswith(" (modified)") else n
            if base and base not in self.entries and base not in out:
                out[base] = dict(e, name=base, **({"type": "passive_radiator"} if key == "pr" else {}))
        return out

    # ---- browse page ----------------------------------------------------------------------------
    def _browse_page(self):
        page = QWidget()
        v = QVBoxLayout(page)
        v.setContentsMargins(0, 0, 0, 0)
        row = QHBoxLayout()
        self.type = QComboBox()
        self.type.addItems(["All", "Drivers"] + list(DRIVER_TYPES))
        if self.kind == "passive_radiator":
            self.type.setCurrentText("Passive radiator")
        elif self.kind == "driver":
            self.type.setCurrentText("Drivers")
        self.unit = QComboBox()
        self.unit.addItems(["inch", "cm"])
        self.smin, self.smax = (QDoubleSpinBox() for _ in range(2))
        for sp, val in ((self.smin, 0.0), (self.smax, 100.0)):
            sp.setRange(0.0, 100.0)
            sp.setDecimals(1)
            sp.setValue(val)
            sp.setKeyboardTracking(False)
            sp.valueChanged.connect(lambda _: self._fill())
        self.search = QLineEdit()
        self.search.setPlaceholderText("Search manufacturer or model")
        self.search.textChanged.connect(lambda _: self._fill())
        self.type.currentTextChanged.connect(lambda _: self._fill())
        self.unit.currentTextChanged.connect(self._unit_changed)
        cols = QToolButton()
        cols.setText("Columns")
        cols.setPopupMode(QToolButton.InstantPopup)
        self.col_menu = QMenu(cols)
        self.shown = {k for k, c in COLUMNS.items() if c[3]}
        for k, c in COLUMNS.items():
            a = self.col_menu.addAction(c[0])
            a.setCheckable(True)
            a.setChecked(k in self.shown)
            a.setEnabled(k != "Name")
            a.toggled.connect(lambda on, k=k: self._column(k, on))
        cols.setMenu(self.col_menu)
        for wdg in (QLabel("Type"), self.type, QLabel("Size"), self.smin, QLabel("to"), self.smax, self.unit,
                    self.search, cols):
            row.addWidget(wdg, 1 if wdg is self.search else 0)
        v.addLayout(row)
        self.table = QTableWidget(0, len(COLUMNS))
        self.table.setHorizontalHeaderLabels([f"{c[0]}\n[{c[1]}]" if c[1] else c[0] for c in COLUMNS.values()])
        # the unit under the name: narrow columns, no horizontal scrolling at the window's size (audit C2)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.verticalHeader().setVisible(False)
        self.table.setSortingEnabled(True)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Interactive)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setColumnWidth(0, 110)
        self.table.setColumnWidth(1, 170)
        self.table.doubleClicked.connect(self._double_click)     # not activated: a double-click emits both
        self.table.itemSelectionChanged.connect(self._selected)
        v.addWidget(self.table, 1)
        self.info = _note("")
        v.addWidget(self.info)
        btns = QHBoxLayout()
        self.new_btn, self.edit_btn, self.del_btn = QPushButton("New"), QPushButton("Edit"), QPushButton("Delete")
        imp = QPushButton("Import...")
        imp.setToolTip("WinISD .wdr, DATS / CLIO .txt, Hornresp, a Dayton package .zip or a file in it")
        imp.clicked.connect(self.import_files)
        self.import_btn = imp
        self.use_btn = QPushButton("Use")
        close = QPushButton("Close")
        self.new_btn.clicked.connect(lambda: self.edit(None))
        self.edit_btn.clicked.connect(lambda: self.edit(self.current()))
        self.del_btn.clicked.connect(self.delete)
        self.use_btn.clicked.connect(self.use)
        close.clicked.connect(self.reject)
        for b in (self.new_btn, self.edit_btn, self.del_btn, imp):
            b.setAutoDefault(False)                      # Enter stays with Use
            btns.addWidget(b)
        btns.addStretch(1)
        btns.addWidget(self.use_btn)
        btns.addWidget(close)
        v.addLayout(btns)
        for i, k in enumerate(COLUMNS):
            self.table.setColumnHidden(i, k not in self.shown)
        return page

    def _unit_changed(self, unit):
        k = 2.54 if unit == "cm" else 1 / 2.54
        for sp in (self.smin, self.smax):
            sp.blockSignals(True)
            sp.setRange(0.0, 100.0 * (2.54 if unit == "cm" else 1.0))
            sp.setValue(sp.value() * k)
            sp.blockSignals(False)
        self._fill()

    def _column(self, k, on):
        (self.shown.add if on else self.shown.discard)(k)
        self.table.setColumnHidden(list(COLUMNS).index(k), not on)

    def visible(self) -> list[str]:
        """Names passing the filters."""
        t, q = self.type.currentText(), self.search.text().strip().lower()
        f = 2.54 if self.unit.currentText() == "cm" else 1.0
        lo, hi = self.smin.value() / f, self.smax.value() / f
        out = []
        for n, e in self.entries.items():
            et = entry_type(e)
            if t == "Drivers" and et == "Passive radiator" or t not in ("All", "Drivers") and et != t:
                continue
            s = entry_size_inch(e)
            if s is not None and not lo - 1e-9 <= s <= hi + 1e-9:
                continue
            if q and q not in n.lower() and q not in " ".join(maker_model(e)).lower() \
                    and q not in str(e.get("source", "")).lower():
                continue
            out.append(n)
        return out

    def _fill(self, select=None):
        select = select or self.current()
        names = self.visible()
        tb = self.table
        tb.setSortingEnabled(False)
        tb.setRowCount(len(names))
        cm = self.unit.currentText() == "cm"
        for i, n in enumerate(names):
            vals = _derived(self.entries[n])
            for j, (k, (_, _, dec, _)) in enumerate(COLUMNS.items()):
                v = vals.get(k)
                if k == "Size" and v is not None and cm:
                    v = v * 2.54
                txt = "" if v is None else (f"{v:.{dec}f}" if isinstance(v, float) else str(v))
                it = _Item(txt)
                it.setData(Qt.UserRole, v if isinstance(v, (int, float)) else (txt.lower() or None))
                if j == 0:
                    it.setData(Qt.UserRole + 1, n)
                if k == "Name" and n in getattr(self, "project", {}):
                    it.setToolTip("In this project only. Edit, then Save to my library to keep it.")
                if k == "Name":
                    probs = entry_problems(self.entries[n])
                    if probs:
                        it.setIcon(theme.icon("alert", theme.WARN))
                        it.setToolTip("Not usable until corrected. " + summary(probs) + ".")
                        it.setData(Qt.UserRole + 2, summary(probs))
                tb.setItem(i, j, it)
        tb.setSortingEnabled(True)
        for j in range(2, tb.columnCount()):             # the figures as wide as their contents: no column cut off at
            tb.resizeColumnToContents(j)                 # the window's size (audit C2)
        self.info.setText(f"{len(names)} of {len(self.entries)} entries")
        if select:
            for i in range(tb.rowCount()):
                if tb.item(i, 0).data(Qt.UserRole + 1) == select:
                    tb.selectRow(i)
                    tb.scrollToItem(tb.item(i, 0))
                    break
        self._selected()

    def _double_click(self, index):
        it = self.table.item(index.row(), 0)
        if it is not None:
            self.edit(it.data(Qt.UserRole + 1))

    def current(self) -> str | None:
        rows = self.table.selectionModel().selectedRows() if hasattr(self, "table") else []
        return self.table.item(rows[0].row(), 0).data(Qt.UserRole + 1) if rows else None

    def _selected(self):
        n = self.current()
        self.edit_btn.setEnabled(n is not None)
        self.use_btn.setEnabled(n is not None)
        self.del_btn.setEnabled(n is not None and n in self.own)
        self.del_btn.setToolTip("Bundled entries cannot be deleted" if n and n not in self.own else "")

    # ---- actions --------------------------------------------------------------------------------
    def use(self):
        n = self.current()
        if n is None:
            return
        self.chosen.emit(n, dict(self.entries[n]))
        self.accept()

    def delete(self):
        n = self.current()
        if n is None or n not in self.own:
            return
        if QMessageBox.question(self, "Delete", f"Delete '{n}' from your library?") != QMessageBox.Yes:
            return
        remove_user_entry(self.w.user_library_file(), n)
        self.reload()

    def import_files(self):
        from .dialog_base import dialog_dir, remember_dir
        paths, _ = QFileDialog.getOpenFileNames(self, "Import driver files", dialog_dir(self.w, "driver_files"),
                                                DRIVER_FILES)
        remember_dir(self.w, "driver_files", paths)
        if paths:
            self.import_paths(paths)

    def import_paths(self, paths, skip_existing=False) -> tuple[list, list, list]:
        """Read driver files into the user's library: (added, skipped as already there, failed). Several files of
        one Dayton package are one entry; a package imported alone opens on its entry page for what it lacks."""
        from ..engine.driver_import import driver_source, import_driver_file
        ok, skip, bad, rep = [], [], [], []
        f = self.w.user_library_file()
        seen, pkg = set(), []
        prog = None
        if len(paths) > 1:                               # several files: a bar counting them, Cancel stops after one
            from PySide6.QtWidgets import QProgressDialog
            prog = QProgressDialog("Importing driver files", "Cancel", 0, len(paths), self)
            prog.setWindowTitle("Import driver files")
            prog.setWindowModality(Qt.WindowModal)
            prog.setMinimumDuration(300)
        stopped = None
        for k, p in enumerate(paths):
            if prog is not None:
                prog.setLabelText(f"Importing {Path(p).name}")
                prog.setValue(k)
                if prog.wasCanceled():
                    stopped = k
                    break
            try:
                src = driver_source(p)
                if src in seen:
                    continue
                seen.add(src)
                e = import_driver_file(src)
            except (OSError, ValueError) as ex:
                bad.append(_not_read(p, str(ex)))
                continue
            except Exception as ex:                      # noqa: BLE001 - any bad file: not read, the rest go on
                bad.append(_not_read(p, f"Reason: {type(ex).__name__} {ex}"))
                continue
            if skip_existing and e["name"] in self.entries:
                skip.append(e["name"])
                continue
            e.pop("check", None)
            save_user_entry(f, e)
            if e["name"] in self.entries and e["name"] not in ok:
                rep.append(e["name"])                    # an entry of that name replaced
            self.entries[e["name"]] = e
            if e["name"] not in ok:
                ok.append(e["name"])
            if e.get("not_given") is not None:
                pkg.append(e["name"])
        if prog is not None:
            prog.setValue(len(paths))
            prog.close()
        self.reload(ok[-1] if ok else None)
        marked = {n: summary(entry_problems(self.entries.get(n))) for n in ok}
        marked = {n: t for n, t in marked.items() if t}
        added = len(ok) - len(rep)
        msg = ", ".join(t for t in (f"{added} added" if added or not rep else "",
                                    f"{len(rep)} replaced" if rep else "",
                                    f"{len(skip)} already in the library" if skip else "",
                                    f"{len(bad)} not read" if bad else "") if t)   # counts only; the details: the Log
        self.info.setText(msg)
        if stopped is not None:
            msg = ", ".join(t for t in (msg, f"stopped, {len(paths) - stopped} not imported") if t)
            self.info.setText(msg)
        if hasattr(self.w, "work"):
            self.w.work.message(f"Driver library import: {msg}")
            for b in bad:
                self.w.work.message(f"Driver library import: {b}")
            for n, t in marked.items():
                self.w.work.message(f"Driver library import: {n} is not usable until corrected. {t}.")
            if rep:
                self.w.work.message("Driver library import: replaced " + ", ".join(rep) + ".")
            if skip:
                self.w.work.message("Driver library import: " + ", ".join(skip) + " already in the library.")
        for n in ok:
            self.saved.emit(n, dict(self.entries[n]))
        if ok and hasattr(self.w, "library_entries_saved"):
            self.w.library_entries_saved({n: self.entries[n] for n in ok})
        if len(ok) == 1 and pkg == ok:                   # one package: its page, what it lacks red
            self.edit(ok[0])
        return ok, skip, bad

    # ---- the entry's editor: its own window over the library ---------------------------------------------
    def _editor_window(self):
        """The form in a child window, window modal over the library; X, Esc and Back return to the library. The form's
        widgets stay attributes of the library (e_maker, e_fields, save_edit, ...)."""
        ed = QDialog(self)
        self.editor = ed
        ed.setWindowModality(Qt.WindowModal)
        outer = QVBoxLayout(ed)
        top = QHBoxLayout()
        self.edit_title = QLabel("")
        self.edit_title.setStyleSheet(f"color:{theme.ACC}; font-weight:bold; font-size:11pt;")
        top.addWidget(self.edit_title)
        top.addSpacing(12)
        self.e_import = QPushButton("Import...")
        self.e_import.setToolTip("Fill the form: DATS / CLIO .txt, WinISD .wdr, Hornresp record, Dayton package .zip")
        self.e_import.clicked.connect(lambda: self.import_into_form())
        self.e_import.setAutoDefault(False)              # Enter in a field does nothing
        top.addWidget(self.e_import)
        top.addStretch(1)
        outer.addLayout(top)
        form = QWidget()
        v = QVBoxLayout(form)
        v.setContentsMargins(0, 0, 0, 0)
        self.edit_note = _note("")                       # the entry's source (datasheet, file), read only
        v.addWidget(self.edit_note)
        self.problem_note = QLabel("")                   # what keeps the entry out of a simulation
        self.problem_note.setWordWrap(True)
        self.problem_note.setStyleSheet(f"color:{theme.ERR};")
        self.problem_note.hide()
        v.addWidget(self.problem_note)
        g = QGridLayout()                                # 2 x 2 (doc 3 D4)
        self.e_maker, self.e_model = QLineEdit(), QLineEdit()
        self.e_type = QComboBox()
        self.e_type.addItems(DRIVER_TYPES)
        self.e_size = QLineEdit()                        # empty until typed: no suggestion
        for i, (lab, wdg) in enumerate((("Manufacturer", self.e_maker), ("Model", self.e_model),
                                        ("Nominal size", self.e_size), ("Type", self.e_type))):
            g.addWidget(QLabel(lab), i // 2, (i % 2) * 2)
            g.addWidget(wdg, i // 2, (i % 2) * 2 + 1)
        v.addLayout(g)
        self.e_grid = QGridLayout()
        v.addLayout(self.e_grid)
        self.e_fields = {}
        v.addStretch(1)
        self.e_scroll = FitScroll(form)                  # scrolls at 125-150 % scaling on a small screen
        outer.addWidget(self.e_scroll, 1)
        b = QHBoxLayout()
        back, save = QPushButton("Back"), QPushButton("Save to my library")
        back.clicked.connect(ed.reject)
        save.clicked.connect(self.save_edit)
        for btn in (back, save):
            btn.setAutoDefault(False)
        self.back_btn, self.save_btn = back, save
        b.addStretch(1)
        b.addWidget(back)
        b.addWidget(save)
        outer.addLayout(b)
        self.e_type.currentTextChanged.connect(self._type_changed)
        self._edit_name, self._renamed = None, False
        for le in (self.e_maker, self.e_model):          # the title follows what is typed (New; an entry renamed)
            le.textEdited.connect(lambda _t: setattr(self, "_renamed", True))
            le.textChanged.connect(lambda _t: self._title())
        ed.resize(760, 640)
        place(ed, "library_editor", fit=True)
        self._editing = None
        self._marks = {}
        self._motor_auto = None
        self._sealed_user = False                       # Sealed rear ticked or cleared by hand in this form
        self.e_sealed = None
        self._estimating = False
        return ed

    def _title(self):
        """The editor's title: the entry's name; a new one 'New driver' / 'New passive radiator' until a manufacturer or
        model is typed, then what is typed."""
        if getattr(self, "e_type", None) is None:
            return
        typed = f"{self.e_maker.text().strip()} {self.e_model.text().strip()}".strip()
        if self._edit_name is not None and not self._renamed:
            t = self._edit_name
        elif typed:
            t = typed
        else:
            t = "New passive radiator" if self.e_type.currentText() == "Passive radiator" else "New driver"
        self.edit_title.setText(t)
        self.editor.setWindowTitle(t)

    DRIVER_FIELDS = (("Re", "Re", "Ω", 1.0, 2), ("Le", "Le", "mH", 1e-3, 3),
                     ("L2", "L2", "mH", 1e-3, 3), ("R2", "R2", "Ω", 1.0, 3), ("Bl", "Bl", "T·m", 1.0, 2),
                     ("Mms", "Mms", "g", 1e-3, 2), ("Sd", "Sd", "cm²", 1e-4, 1), ("Fs", "Fs", "Hz", 1.0, 2),
                     ("Qms", "Qms", "", 1.0, 2), ("Qes", "Qes", "", 1.0, 3), ("Vas", "Vas", "L", 1e-3, 2),
                     ("Xmax", "Xmax", "mm", 1e-3, 2), ("pe", "Power", "W", 1.0, 0), ("znom", "Impedance", "Ω", 1.0, 1))
    DERIVABLE = ("Bl", "Mms", "Qes", "Vas")              # filled from the others (driver_check.complete_entry)
    MOUNT_FIELDS = (("motor.diameter", "Motor Ø", "mm", 1e-3, 0), ("motor.length", "Motor length", "mm", 1e-3, 0),
                    ("motor.offset", "Motor offset from cut-out", "mm", 1e-3, 0),
                    ("dish_volume", "Cone air volume", "cm³", 1e-6, 0))
    MOTOR_KEYS = ("motor.diameter", "motor.length", "motor.offset")
    PR_FIELDS = (("Sp", "Sp", "cm²", 1e-4, 1), ("Mmp", "Mmp", "g", 1e-3, 1), ("Cmp", "Cmp", "mm/N", 1e-3, 3),
                 ("Rmp", "Rmp", "kg/s", 1.0, 2), ("Xmech", "Xmech", "mm", 1e-3, 1), ("disk_mass", "Disk mass", "g", 1e-3, 1),
                 ("disks", "Disks", "", 1.0, 0))
    TIPS = {"Qes": "Electrical Q. With Mms or Vas it gives Bl.", "Vas": "Equivalent compliance volume. It gives Mms.",
            "motor.diameter": "Magnet Ø. 0: no motor proxy.",
            "motor.offset": "From the cut-out's surface to the magnet's face",
            "dish_volume": "Air in the cone or under a dome. Added to the space in front, taken from the space behind.",
            "Le": "Voice-coil inductance in series with Re. With L2 and R2: the LR-2 coil model.",
            "L2": "Voice-coil loss, LR-2 model: L2 parallel to R2, in series with Le. 0: none.",
            "R2": "Voice-coil loss, LR-2 model: R2 parallel to L2. 0: none."}

    @staticmethod
    def _get(e, key):
        if key.startswith("motor."):
            return (e.get("motor") or {}).get(key[6:])
        return e.get(key)

    def _edit_fields(self, e):
        while self.e_grid.count():
            it = self.e_grid.takeAt(0)
            w = it.widget()
            if w is not None:
                w.deleteLater()
            elif it.layout() is not None:
                self._clear_layout(it.layout())
        pr = self.e_type.currentText() == "Passive radiator"
        self.e_fields = {}
        self._marks = {}                                 # field -> the measured value that replaced a typed one
        self._stated_out = {}                            # stated value -> what it was, before a measurement (B-356)
        self._derived = set(e.get("derived") or ()) & set(self.DERIVABLE)   # fields showing a derived value
        self._derived_tips = {}
        rows = list(self.PR_FIELDS if pr else self.DRIVER_FIELDS)
        r0 = 0

        def head(text, row):
            self.e_grid.addWidget(_section(text), row, 0, 1, 4)
        head("Passive radiator" if pr else "Thiele/Small parameters", r0)
        r0 += 1

        def put(fields, r0):
            for i, (key, label, unit, scale, dec) in enumerate(fields):
                sp = _spin(float(self._get(e, key) or 0.0) / scale, 0.0, 1e6, dec, f" {unit}" if unit else "", 0.1)
                sp.setToolTip(self.TIPS.get(key, ""))
                self.e_fields[key] = (sp, scale)
                self.e_grid.addWidget(QLabel(label), r0 + i // 2, (i % 2) * 2)
                self.e_grid.addWidget(sp, r0 + i // 2, (i % 2) * 2 + 1)
            return r0 + (len(fields) + 1) // 2
        r0 = put(rows, r0)
        self.e_coils = self.e_side = self.e_sealed = self.e_dish_est = None
        self.problem_note.hide()
        if not pr:
            self.e_coils = QComboBox()
            self.e_coils.addItem("Single", "single")
            self.e_coils.addItem("Dual", "dual")
            dual = e.get("coils", "single") in ("dual", "series", "parallel")
            self.e_coils.setCurrentIndex(1 if dual else 0)
            self.e_coils.setToolTip("Dual: enter one coil's Re, Le, Bl. The Driver tool sets series or parallel.")
            self.e_grid.addWidget(QLabel("Voice coils"), r0, 0)
            self.e_grid.addWidget(self.e_coils, r0, 1)
            r0 += 1
            head("Measurements", r0)
            r0 = self._measure_rows(e, r0 + 1)
            head("Mounting", r0)
            r0 = put(self.MOUNT_FIELDS, r0 + 1)
            self.e_side = QComboBox()
            self.e_side.addItems(["front", "rear"])
            self.e_side.setCurrentText(e.get("dish_side") or "front")
            self.e_side.setToolTip("Side the cone's air volume adds to: front for a cone facing out")
            self.e_grid.addWidget(QLabel("Air volume side"), r0, 0)
            self.e_grid.addWidget(self.e_side, r0, 1)
            self.e_sealed = QCheckBox("Sealed back")     # a driver parameter (H3): saved with the entry, the
            self.e_sealed.setChecked(sealed_default(dict(e, type=self.e_type.currentText())))   # Driver tool reads it
            self.e_sealed.setToolTip(SEALED_TIP)         # (a tweeter: ticked by its type)
            self.e_sealed.clicked.connect(lambda _=False: setattr(self, "_sealed_user", True))
            self.e_grid.addWidget(self.e_sealed, r0, 2, 1, 2)
            self.e_dish_est = QPushButton("Estimate cone volume")   # back to the estimate after a value or 0 typed
            self.e_dish_est.setToolTip("Cone air volume from Sd: 0.112·Sd^1.5. A typed 0 leaves it out.")
            self.e_dish_est.setAutoDefault(False)
            self.e_dish_est.clicked.connect(lambda: (self._dish_from_sd(force=True), self._check_fields()))
            self.e_grid.addWidget(self.e_dish_est, r0 + 1, 1)
            self._motor_auto = self._dish_auto = None
            if not float(self._get(e, "motor.diameter") or 0) and float(e.get("Sd") or 0) > 0:
                self._motor_from_sd(force=True)          # an assumption from the cone size, until the user types
            elif float(e.get("Sd") or 0) > 0:            # saved earlier as the assumption: still marked (B-107)
                self._motor_auto = self._motor_estimated_shown()
            if e.get("dish_volume") is None and float(e.get("Sd") or 0) > 0:   # (a stored 0 is "none", typed)
                self._dish_from_sd(force=True)           # the cone's air volume from Sd, until the user types (B-107)
            self.e_fields["Sd"][0].valueChanged.connect(lambda _: self._motor_from_sd())
            self.e_fields["Sd"][0].valueChanged.connect(lambda _: self._dish_from_sd())
            self.e_fields["Sd"][0].valueChanged.connect(lambda _: self._estimate_from_sd())
            for k in ("Re", "Bl", "Mms", "Sd", "Fs", "Qms", "Qes", "Vas"):
                self.e_fields[k][0].valueChanged.connect(lambda _, k=k: self._typed(k))
            for sp, _ in self.e_fields.values():
                sp.valueChanged.connect(lambda _: self._check_fields())
            self._rederive()
            est = [k for k in e.get("estimated") or () if k in self.e_fields and self._val(k) > 0]
            if est:                                      # saved as estimated: marked until typed over
                tip = self._estimate_tip(e)
                for k in est:
                    self._marks[k] = dict(shown=self.e_fields[k][0].value(), typed=0.0, tip=tip, kind="estimated")
            elif (e.get("frd") or {}).get("f"):          # Bl, Mms empty with an FRD: the estimate shown, tinted;
                self._estimate_from_sd()                 # the check and the simulation use it once saved
            self._check_fields()

    def _typed(self, key):
        """A T/S field changed by hand or by a fit: no longer derived; the derived fields follow."""
        self._derived.discard(key)
        self._rederive()

    def _rederive(self):
        """Bl, Mms from Qes, Vas where missing; Qes, Vas shown from the others (complete_entry). Derived fields grey
        and italic, their tooltip says from what; a field that can no longer be derived is cleared."""
        if not all(k in self.e_fields for k in self.DERIVABLE):
            return
        c, tips = complete_entry(dict(self._form_entry(), derived=sorted(self._derived)), estimate=False)
        for k in self.DERIVABLE:
            sp = self.e_fields[k][0]
            if k in tips:
                sp.blockSignals(True)
                self._set(k, float(c[k]))
                sp.blockSignals(False)
                self._derived.add(k)
            elif k in self._derived:
                sp.blockSignals(True)
                sp.setValue(0.0)
                sp.blockSignals(False)
                self._derived.discard(k)
        self._derived_tips = {k: t for k, t in tips.items() if k in self._derived}
        for k, v in getattr(self, "_stated_out", {}).items():   # the file's value the measurement replaced
            if k in self._derived_tips:
                u, sc = UNITS.get(k, ("", 1.0))
                self._derived_tips[k] += f". Was {v * sc:.3g}{' ' + u if u else ''} before the measurement."

    def _type_changed(self, _text=""):
        """The entry's type changed: the fields for it; Sealed rear follows the new type (a tweeter, a compression
        driver, a ribbon: ticked) unless the user ticked or cleared it by hand in this form."""
        keep = self.e_sealed.isChecked() if self.e_sealed is not None and self._sealed_user else None
        self._edit_fields(self._editing or {})
        if self.e_sealed is not None:
            self.e_sealed.setChecked(keep if keep is not None else
                                     sealed_default(dict(self._editing or {}, type=self.e_type.currentText(),
                                                         sealed_rear=None)))
        self._title()
        grow_to_content(self.editor)                     # a driver's form is longer than a passive radiator's

    @staticmethod
    def _clear_layout(lay):
        while lay.count():
            it = lay.takeAt(0)
            if it.widget() is not None:
                it.widget().deleteLater()
            elif it.layout() is not None:
                LibraryDialog._clear_layout(it.layout())

    def _val(self, key) -> float:
        sp, sc = self.e_fields[key]
        return sp.value() * sc

    def _set(self, key, value):
        sp, sc = self.e_fields[key]
        sp.setValue(value / sc)

    EXACT = ("Re", "Le", "L2", "R2", "Bl", "Mms", "Sd", "Fs", "Qms", "Qes", "Vas", "Xmax")   # kept as stored when shown

    def _exact(self, key, value):
        """A fitted value into its field and, unrounded, into the entry: saved as fitted while the field shows it."""
        self._set(key, value)
        if self._editing is not None:
            self._editing[key] = float(value)

    def _shows(self, key, value) -> bool:
        """The field shows `value` (SI) at its decimals."""
        sp, sc = self.e_fields[key]
        return abs(sp.value() - round(float(value) / sc, sp.decimals())) <= 0.51 * 10.0 ** -sp.decimals()

    def _motor_from_sd(self, force=False):
        """Motor Ø, length and offset assumed from the cone size (driver_import.motor_estimate) while the fields are
        empty or still hold the last assumption."""
        from ..engine.driver_import import motor_estimate
        if not all(k in self.e_fields for k in self.MOTOR_KEYS + ("Sd",)):
            return
        cur = tuple(round(self.e_fields[k][0].value(), 3) for k in self.MOTOR_KEYS)
        if not force and not (all(c == 0 for c in cur) or cur == self._motor_auto):
            return
        sd = self._val("Sd")
        if sd <= 0:
            return
        m = motor_estimate(sd)
        for k, x in zip(self.MOTOR_KEYS, (m["diameter"], m["length"], m["offset"])):
            self._set(k, x)
        self._motor_auto = tuple(round(self.e_fields[k][0].value(), 3) for k in self.MOTOR_KEYS)

    def _motor_estimated_shown(self):
        """The motor fields as shown when they hold the estimate from Sd, else None."""
        from ..engine.driver_import import motor_estimate
        sd = self._val("Sd")
        if sd <= 0:
            return None
        m = motor_estimate(sd)
        cur = tuple(round(self.e_fields[k][0].value(), 3) for k in self.MOTOR_KEYS)
        want = tuple(round(x / self.e_fields[k][1], 3) for k, x in
                     zip(self.MOTOR_KEYS, (m["diameter"], m["length"], m["offset"])))
        return cur if all(abs(a - b) <= 0.51 for a, b in zip(cur, want)) else None

    def _dish_from_sd(self, force=False):
        """The cone's air volume from Sd (driver_import.dish_estimate, 0.112·Sd^1.5) while the field is empty or still
        holds the last estimate (B-107)."""
        from ..engine.driver_import import dish_estimate
        if "dish_volume" not in self.e_fields or "Sd" not in self.e_fields:
            return
        cur = round(self.e_fields["dish_volume"][0].value(), 3)
        if not force and not (cur == self._dish_auto or (cur == 0 and self._dish_auto is None)):
            return                                       # typed, a typed 0 included: kept when Sd changes
        sd = self._val("Sd")
        if sd <= 0:
            return
        sp = self.e_fields["dish_volume"][0]
        sp.blockSignals(True)
        self._set("dish_volume", dish_estimate(sd))
        sp.blockSignals(False)
        self._dish_auto = round(sp.value(), 3)

    def _assumed(self) -> dict:
        """{field: tooltip} of the mounting fields that still hold their estimate from Sd: grey, italic (B-107)."""
        out = {}
        if not all(k in self.e_fields for k in self.MOTOR_KEYS + ("Sd",)) or self._val("Sd") <= 0:
            return out
        dc = 2 * np.sqrt(self._val("Sd") / np.pi) * 1e3
        cur = tuple(round(self.e_fields[k][0].value(), 3) for k in self.MOTOR_KEYS)
        if getattr(self, "_motor_auto", None) is not None and cur == self._motor_auto and any(cur):
            for k in self.MOTOR_KEYS:
                out[k] = f"Estimated from Sd, cone Ø {dc:.0f} mm. Type the datasheet value."
        dish = getattr(self, "_dish_auto", None)
        if dish is not None and "dish_volume" in self.e_fields and round(self.e_fields["dish_volume"][0].value(), 3) == dish:
            out["dish_volume"] = "Estimated from Sd as 0.112·Sd^1.5, within about 15 %. Type the measured value."
        return out

    @staticmethod
    def _estimate_tip(e, r=None) -> str:
        from ..engine.driver_import import estimate_mms_bl
        r = r or estimate_mms_bl(e)
        if not r:
            return "Estimated from Sd, Qes and the 0° response level"
        return (f"Estimated from Sd, Qes {r['Qes']:.3g} and the 0° response: {r['level_db']:.1f} dB at "
                f"{r['band'][0]:.0f}-{r['band'][1]:.0f} Hz")

    def _estimable(self) -> bool:
        """Mms and Bl both empty, or both still the last estimate: Sd typed estimates them (_estimate_from_sd)."""
        if not all(k in self.e_fields for k in ("Mms", "Bl", "Sd")):
            return False
        return all(self._val(k) <= 0 for k in ("Mms", "Bl")) or all(
            self._marks.get(k, {}).get("kind") == "estimated" and self._holds(k) for k in ("Mms", "Bl"))

    def _estimate_from_sd(self):
        """Mms and Bl estimated from Sd, Qes and the 0° response's level (driver_import.estimate_mms_bl: a DATS
        export without added mass) while both are empty or still hold the last estimate; tinted in the warning
        colour, the tooltip says from what."""
        from ..engine.driver_import import estimate_mms_bl
        if self._estimating or not self._estimable():
            return
        fe = self._form_entry()
        if self._val("Qes") > 0:                         # the Qes shown (typed, the file's or the fit's)
            fe["given"] = dict(fe.get("given") or {}, Qes=self._val("Qes"))
        r = estimate_mms_bl(fe) if self._val("Sd") > 0 else None
        if r is None:
            return
        tip = self._estimate_tip(None, r)
        self._estimating = True
        try:
            for k in ("Mms", "Bl"):
                sp = self.e_fields[k][0]
                sp.blockSignals(True)
                self._set(k, r[k])
                sp.blockSignals(False)
                self._marks[k] = dict(shown=sp.value(), typed=0.0, tip=tip, kind="estimated")
            self._rederive()                             # Vas, Qes follow the estimate
        finally:
            self._estimating = False
        self._check_fields()

    # ---- measurements: ZMA (fitted to the electrical model), FRD (a correction of the simulation) -------------
    def _measure_rows(self, e, r0):
        g = self.e_grid
        self.zma_info, self.frd_info = QLabel(""), QLabel("")
        for lab in (self.zma_info, self.frd_info):
            lab.setStyleSheet(f"color:{theme.TXT2};")
        bz = QPushButton("Import ZMA…")
        self.zma_btn, self.zma_rm = bz, QPushButton("Remove")
        bz.clicked.connect(lambda: self.import_zma())
        self.zma_rm.clicked.connect(lambda: self._drop("zma"))
        bz.setToolTip(ZMA_TIP)
        g.addWidget(QLabel("Impedance"), r0, 0)
        g.addWidget(self.zma_info, r0, 1, 1, 3)
        row = QHBoxLayout()
        for b in (bz, self.zma_rm):
            row.addWidget(b)
        self.fit_note = theme.elided_label("")           # the fit, right of the buttons: one line, never wraps
        self.fit_note.setStyleSheet(f"color:{theme.TXT2};")
        self.fit_note.setFixedHeight(self.fit_note.fontMetrics().height() + 4)
        row.addSpacing(8)
        row.addWidget(self.fit_note, 1)
        g.addLayout(row, r0 + 1, 0, 1, 4)
        # the two partial fits under the impedance they fit (B-369: they sat in the T/S section, one of them beside a
        # "Fit voice coil" that refitted the whole curve, as Import ZMA does)
        self.coil_btn, self.ts_btn = QPushButton(COIL_LABEL), QPushButton(TS_LABEL)
        self.coil_btn.setToolTip(COIL_TIP)
        self.ts_btn.setToolTip(TS_TIP)
        self.coil_btn.clicked.connect(lambda _=False: self.fit_coil())
        self.ts_btn.clicked.connect(lambda _=False: self.fit_ts())
        row = QHBoxLayout()
        row.addWidget(self.coil_btn)
        row.addWidget(self.ts_btn)
        row.addStretch(1)
        g.addLayout(row, r0 + 2, 0, 1, 4)
        self.frd_btn = bf = QPushButton("Import FRD…")
        self.frd_rm = QPushButton("Remove")
        bf.clicked.connect(lambda: self.import_frd())
        self.frd_rm.clicked.connect(lambda: self._drop("frd"))
        g.addWidget(QLabel("Response"), r0 + 3, 0)
        g.addWidget(self.frd_info, r0 + 3, 1, 1, 3)
        row = QHBoxLayout()
        row.addWidget(bf)
        row.addWidget(self.frd_rm)
        row.addStretch(1)
        g.addLayout(row, r0 + 4, 0, 1, 4)
        for btn in (bz, self.zma_rm, self.coil_btn, self.ts_btn, bf, self.frd_rm):
            btn.setAutoDefault(False)                    # Enter in a field does nothing
        fr = e.get("frd") or {}
        self.frd_cond = QComboBox()
        self.frd_cond.addItem("Infinite baffle", "baffle")
        self.frd_cond.addItem("Free field", "free field")
        self.frd_cond.setToolTip("Where the response was measured. Infinite baffle: half space. Free field: full space.")
        self.frd_cond.setCurrentIndex(max(0, self.frd_cond.findData(fr.get("condition", "baffle"))))
        self.frd_dist = _spin(float(fr.get("distance") or 1.0), 0.05, 20.0, 2, " m", 0.1)
        self.frd_volt = _spin(float(fr.get("voltage") or 2.83), 0.01, 100.0, 2, " V", 0.1)
        self.frd_ft = _spin(float(fr.get("transition") or 300.0), 20.0, 5000.0, 0, " Hz", 10.0)
        self.frd_ft.setToolTip("Below it the simulation, above it the measurement. Blended over one octave.")
        for i, (lab, wdg) in enumerate((("Condition", self.frd_cond), ("Distance", self.frd_dist),
                                        ("Drive", self.frd_volt), ("Transition", self.frd_ft))):
            g.addWidget(QLabel(lab), r0 + 5 + i // 2, (i % 2) * 2)
            g.addWidget(wdg, r0 + 5 + i // 2, (i % 2) * 2 + 1)
        self._fit_text(e)
        self._measure_text()
        return r0 + 7

    def _measure_text(self):
        e = self._editing or {}
        z, fr = e.get("zma"), e.get("frd")
        self.zma_info.setText(f"{len(z['f'])} points, {z['f'][0]:.0f}–{z['f'][-1]:.0f} Hz" if z else "none")
        self.frd_info.setText(f"{len(fr['f'])} points, {fr['f'][0]:.0f}–{fr['f'][-1]:.0f} Hz" if fr else "none")
        self.zma_rm.setVisible(bool(z))                  # nothing to remove before a measurement
        if not z:
            self._fit_text(e)                            # a coil fitted from a file keeps its line
        self.frd_rm.setVisible(bool(fr))
        for wdg in (self.frd_cond, self.frd_dist, self.frd_volt, self.frd_ft):
            wdg.setEnabled(bool(fr))

    def _note_fit(self, text, tip=""):
        self.fit_note.setText(text)
        self.fit_note.setToolTip(tip)

    def _fit_text(self, e):
        """The voice coil from the measurement in one line, only what has no field: the fit's error, L2, R2; then
        the fields the measurement replaced (tinted, see _mark). The fit's own Fs, Qms, Qes in the tooltip. A coil
        fitted above the resonances (Fit Le, L2, R2 only) gives its band, error, L2 and R2."""
        cf = e.get("coil_fit")
        if cf and e.get("L2") and e.get("R2"):
            lo, hi = cf["band"]
            self._note_fit(f"Coil fit {lo:.0f}–{hi:.0f} Hz {cf['err_db']:.2f} dB · L2 {e['L2'] * 1e3:.3f} mH · "
                           f"R2 {e['R2']:.2f} Ω",
                           f"Fitted to {cf.get('source') or 'the impedance'}, Re held. Le alone: "
                           f"{cf.get('err_db_le', float('nan')):.2f} dB rms.")
            return
        if not (e.get("zma") and e.get("L2") and e.get("R2")):
            self._note_fit("")
            return
        ft = e.get("fit") or {}
        parts = ([f"Fit {ft['err_db']:.2f} dB"] if ft.get("err_db") is not None else []) + [
            f"L2 {e['L2'] * 1e3:.3f} mH", f"R2 {e['R2']:.2f} Ω"]
        keys = [k for k in self.MARKED if self._marks.get(k, {}).get("kind") == "measured"]   # not the estimated
        if keys:
            parts.append(", ".join(keys) + " from the measurement")
        tip = []
        if ft.get("err_db") is not None:
            tip.append(f"Fit to the measured impedance, Re held: {ft['err_db']:.2f} dB rms")
        if ft.get("Fs"):
            tip.append(f"Fit's resonance: Fs {ft['Fs']:.1f} Hz · Qms {ft['Qms']:.2f} · Qes {ft['Qes']:.3f}")
        tip.append(f"L2 {e['L2'] * 1e3:.3f} mH, R2 {e['R2']:.2f} Ω: voice-coil loss, kept in the entry")
        if keys:
            tip.append(", ".join(keys) + ": the tinted fields, typed values replaced by the measured ones")
        if self._stated_text():
            tip.append(self._stated_text())
        self._note_fit(" · ".join(parts), "\n".join(tip))

    # fields the measurement can replace, in the fit line's order: (unit, decimals) for the field's tooltip
    MARKED = {"Re": (" Ω", 2), "Fs": (" Hz", 1), "Qms": ("", 2), "Bl": (" T·m", 2), "Mms": (" g", 2)}

    def _holds(self, key) -> bool:
        """The field still holds the value the measurement put in it."""
        m, sp = self._marks.get(key), self.e_fields.get(key, (None,))[0]
        return m is not None and sp is not None and abs(sp.value() - m["shown"]) <= 0.51 * 10.0 ** -sp.decimals()

    def _mark(self, key, value, note=None):
        """Set field `key` to the measured `value` (SI) in place of the typed one; the field is tinted and its tooltip
        gives both ("datasheet 50.5 Hz, measured 48.0 Hz", or `note`) until it is changed by hand. A field set again
        keeps the first typed value."""
        sp = self.e_fields[key][0]
        typed = self._marks[key]["typed"] if self._holds(key) else sp.value()
        self._exact(key, value)
        unit, dec = self.MARKED[key]
        tip = note or f"datasheet {typed:.{dec}f}{unit}, measured {sp.value():.{dec}f}{unit}"
        self._marks[key] = dict(shown=sp.value(), typed=typed, tip=tip, kind="measured")

    def _drop(self, key):
        if self._editing is not None:
            self._editing.pop(key, None)
            if key == "zma":                             # the loss and the marks belong to the measurement
                self.coil_btn.setToolTip(COIL_TIP)       # a refusal of the ZMA said "Remove the ZMA" there
                self.ts_btn.setToolTip(TS_TIP)
                cf = self._editing.get("coil_fit") or {}
                if cf and cf.get("source") != "the ZMA":     # a coil fitted to a file stays
                    self._editing.pop("fit", None)
                else:
                    for k in ("L2", "R2"):               # the fields cleared where they still hold the fit
                        v = self._editing.get(k)
                        if v and k in self.e_fields and self._shows(k, v):
                            self._set(k, 0.0)
                    for k in ("L2", "R2", "fit", "coil_fit"):
                        self._editing.pop(k, None)
                self._marks = {k: m for k, m in self._marks.items() if m.get("kind") == "estimated"}
                self._check_fields()
                self._fit_text(self._editing)
        self._measure_text()

    def _read(self, path, title, kind="impedance"):
        """A measured curve from `path`, else from the file dialog. kind "impedance" (Import ZMA and the two fits)
        lists impedance files, "response" (Import FRD) response files: an impedance never shows .frd files, a
        response never .zma files (the user, 8.12). .txt and .csv hold either: the curve's check decides."""
        from ..engine.measured import read_curve
        if path is None:
            from .dialog_base import dialog_dir, remember_dir
            path, _ = QFileDialog.getOpenFileName(self.editor, title, dialog_dir(self.w, "measurement"),
                                                  MEASUREMENT_FILES[kind])
            remember_dir(self.w, "measurement", path)
            if not path:
                return None
        self._read_path = Path(path)
        try:
            return read_curve(Path(path).read_text(encoding="utf-8", errors="replace"))
        except (OSError, ValueError) as ex:
            QMessageBox.warning(self.editor, title, f"{Path(path).name}: {ex}")
            return None

    def import_zma(self, path=None):
        """A measured free-air impedance (frequency, ohm, phase) into the entry being edited, fitted at once."""
        from ..engine.measured import impedance_problem
        c = self._read(path, "Import ZMA")
        if c is None:
            return None
        f, m, ph = c
        why = impedance_problem(f, m, self._val("Re") or None, self._read_path.name)
        if why:                                          # an SPL file picked (B-358): not attached, not fitted
            self._note_fit(f"{self._read_path.name} not imported. {why}", why)
            return None
        self._editing["zma"] = dict(f=f.tolist(), ohm=m.tolist(), phase=ph.tolist() if ph is not None else None)
        self._measure_text()
        self.fit_zma()
        return self._editing["zma"]
    def import_frd(self, path=None):
        """A measured on-axis response (frequency, dB SPL, phase) into the entry being edited. An impedance picked
        here is refused (measured.response_problem, the reverse of B-358's guard)."""
        from ..engine.measured import response_problem
        c = self._read(path, "Import FRD", "response")
        if c is None:
            return None
        f, m, ph = c
        why = response_problem(f, m, self._read_path.name)
        if why:                                          # not attached: the entry keeps its earlier response
            self._note_fit(f"{self._read_path.name} not imported. {why}", why)
            return None
        self._editing["frd"] = dict(f=f.tolist(), db=m.tolist(), phase=ph.tolist() if ph is not None else None)
        volt, dist = 2.83, 1.0                           # a new file: its own conditions, not the previous curve's
        try:                                             # (the header's "1 m, 2.83 V" when it has one)
            import re
            head = " ".join(ln for ln in Path(path).read_text(encoding="utf-8", errors="replace").splitlines()[:12]
                            if not re.match(r"^\s*[\d.+-]", ln)) if path else ""
            mv = re.search(r"(\d+(?:\.\d+)?)\s*V\b", head)
            md = re.search(r"(\d+(?:\.\d+)?)\s*m\b", head)
            volt = float(mv.group(1)) if mv else volt
            dist = float(md.group(1)) if md else dist
        except (OSError, ValueError):
            pass
        if hasattr(self, "frd_volt"):
            self.frd_volt.setValue(volt)
            self.frd_dist.setValue(dist)
            self.frd_cond.setCurrentIndex(max(0, self.frd_cond.findData("baffle")))
        self._measure_text()
        return self._editing["frd"]

    def fit_zma(self):
        """Le, L2, R2 fitted to the ZMA with Re held (L2, R2 into their fields). Measured values win: for
        typed (datasheet) values, Re read off the curve's low end, and Fs, Qms and Bl (from the measured Qes with the
        entry's Mms; Mms from Qes and Bl when only Bl is given) replace values that differ by more than 2 %; for a
        DATS export (measured itself) only empty fields are filled. A replaced value is marked in its field (_mark),
        not listed. The file's stated values that follow from a replaced one go (_drop_stated, B-356)."""
        from ..engine.measured import fit_zma, re_from_zma
        z = (self._editing or {}).get("zma")
        if not z or "Re" not in self.e_fields:
            return None
        f, ohm = np.asarray(z["f"], float), np.asarray(z["ohm"], float)
        ph = np.asarray(z["phase"], float) if z.get("phase") is not None else None
        measured = (self._editing or {}).get("ts_source") == "measured"

        replaced = set()

        def put(k, v):                                   # a typed value replaced: marked; an empty field: filled
            if self._val(k) > 0:
                self._mark(k, v)
                replaced.add(k)
            else:
                self._exact(k, v)
        Re = self._val("Re")
        Rz = re_from_zma(f, ohm, ph, self._val("Fs") or None)
        if Rz and (Re <= 0 or (not measured and abs(Rz / Re - 1) > 0.02)):
            put("Re", Rz)
            Re = Rz
        start = {k: self._val(k) or None for k in ("Le", "Fs", "Qms")}
        Mms, Bl, Fs = self._val("Mms"), self._val("Bl"), self._val("Fs")
        if Mms > 0 and Bl > 0 and Re > 0 and Fs > 0:
            start["Qes"] = 2 * np.pi * Fs * Mms * Re / Bl ** 2
        try:
            r = fit_zma(f, ohm, ph, dict(start, Re=Re or None), Re=Re or None)
        except (ValueError, RuntimeError, np.linalg.LinAlgError) as ex:
            self._note_fit(f"No fit: {ex}", f"No fit: {ex}")
            return None
        if Re <= 0:
            self._exact("Re", r["Re"])
        self._exact("Le", r["Le"])
        self._set("L2", r["L2"])                         # the fitted loss shown in its fields (B-077)
        self._set("R2", r["R2"])
        self._editing.update(L2=r["L2"], R2=r["R2"], fit=dict(err_db=r["err_db"], Fs=r["Fs"], Qms=r["Qms"],
                                                              Qes=r["Qes"], Re=r["Re"]))
        self._editing.pop("coil_fit", None)              # the whole curve's fit replaces a coil fit
        for k in ("Fs", "Qms"):
            cur = self._val(k)
            if cur <= 0 or (not measured and abs(r[k] / cur - 1) > 0.02):
                put(k, r[k])
        ws, Re = 2 * np.pi * self._val("Fs"), self._val("Re")
        Mms, Bl = self._val("Mms"), self._val("Bl")
        if Mms > 0 and Re > 0:
            bl = float(np.sqrt(ws * Mms * Re / r["Qes"]))
            if Bl <= 0 or (not measured and abs(bl / Bl - 1) > 0.02):
                put("Bl", bl)
        elif Bl > 0 and Re > 0:
            self._mark("Mms", r["Qes"] * Bl ** 2 / (ws * Re), note=f"From the measured Qes {r['Qes']:.3f} and Bl")
            replaced.add("Mms")
        self._fit = r
        self._drop_stated(replaced)
        self._check_fields()
        self._fit_text(self._editing)
        return r

    def fit_coil(self, path=None):
        """Fit Le, L2, R2 only: Le, L2, R2 fitted to |Z| at 300-3000 Hz with the form's Re held
        (measured.fit_coil), from the entry's ZMA, or from a file when the entry has none (`path`, else the file
        dialog). An attached ZMA that stops below the band is refused on the fit's line, no file dialog (B-378). Free-air and in-box data both serve: above the resonances the motional
        part is the entry's own mass-controlled driver. The fitted values go into the fields. The user saves."""
        from ..engine.measured import coil_fit_problem, fit_coil, impedance_problem
        if self._editing is None or "Re" not in self.e_fields:
            return None
        z = self._editing.get("zma") or {}
        f = mag = None
        if z.get("f") and path is None:                  # B-378: an attached ZMA serves, or the line says why
            why = self._zma_problem(z) or coil_fit_problem(z["f"], attached=True)
            if why:
                self._coil_why(why, ZMA_ONLY)
                return None
            f, mag, src = np.asarray(z["f"], float), np.asarray(z["ohm"], float), "the ZMA"
        if f is None:
            c = self._read(path, COIL_LABEL.rstrip("…"))
            if c is None:
                return None
            f, mag, _ = c
            src = self._read_path.name
            why = impedance_problem(f, mag, self._val("Re") or None, src) or coil_fit_problem(f)
            if why:
                self._coil_why(f"{src}: {why}")
                return None
        e = {k: v for k, v in self._form_entry().items() if k not in ("L2", "R2", "zma", "frd")}
        e.setdefault("name", "new entry")                # text-rule: not shown (a new entry has no name yet)
        try:
            r = fit_coil(f, mag, e, Re=self._val("Re") or None)
        except (ValueError, KeyError, TypeError, ZeroDivisionError, FloatingPointError) as ex:
            self._coil_why(f"No coil fit. {ex}" if isinstance(ex, ValueError) else
                           "No coil fit. Fill in Re, Fs, Qms and Bl or Qes first.")
            return None
        for k in ("Le", "L2", "R2"):
            self._exact(k, r[k])
        self._editing.update(L2=r["L2"], R2=r["R2"], coil_fit=dict(band=r["band"], err_db=r["err_db"],
                                                                   err_db_le=r["err_db_le"], source=src))
        self.coil_btn.setToolTip(COIL_TIP)
        self._check_fields()
        self._fit_text(self._editing)
        return r

    def fit_ts(self, path=None):
        """Fit Fs, Qms, Qes only: the suspension from a free-air |Z| near its resonance (measured.
        fit_resonance), Re, the coil and Mms held. The entry's ZMA, or a file when it has none (`path`, else the file
        dialog). An attached ZMA that cannot serve is refused on the fit's line, no file dialog (B-378). Fs, Qms and Bl go into their fields, tinted with the datasheet and the measured value
        (_mark). The user saves."""
        from ..engine.measured import fit_resonance, impedance_problem, ts_fit_problem
        if self._editing is None or "Fs" not in self.e_fields:
            return None
        z = self._editing.get("zma") or {}
        f = mag = None
        if z.get("f") and path is None:                  # B-378: an attached ZMA serves, or the line says why
            why = self._zma_problem(z) or ts_fit_problem(z["f"], z["ohm"], attached=True)
            if why:
                self._ts_why(why, ZMA_ONLY)
                return None
            f, mag, src = np.asarray(z["f"], float), np.asarray(z["ohm"], float), "the ZMA"
        if f is None:
            c = self._read(path, TS_LABEL.rstrip("…"))
            if c is None:
                return None
            f, mag, _ = c
            src = self._read_path.name
            why = impedance_problem(f, mag, self._val("Re") or None, src) or ts_fit_problem(f, mag)
            if why:
                self._ts_why(f"{src}: {why}")
                return None
        e = {k: v for k, v in self._form_entry().items() if k not in ("zma", "frd")}
        e.setdefault("name", "new entry")                # text-rule: not shown (a new entry has no name yet)
        try:
            r = fit_resonance(f, mag, e, Re=self._val("Re") or None)
        except (ValueError, KeyError, TypeError, ZeroDivisionError, FloatingPointError) as ex:
            self._ts_why(f"No fit. {ex}" if isinstance(ex, ValueError) else
                         "No fit. Fill in Re, Mms and Bl or Qes first.")
            return None
        for k in ("Fs", "Qms", "Bl"):
            self._mark(k, r[k])
        self._editing["ts_fit"] = dict(band=r["band"], err_db=r["err_db"], Qes=r["Qes"], source=src)
        self.ts_btn.setToolTip(TS_TIP)
        self._drop_stated({"Fs", "Qms", "Bl"})
        self._check_fields()
        self._note_fit(f"Fs, Qms, Qes fit {r['band'][0]:.0f}–{r['band'][1]:.0f} Hz {r['err_db']:.2f} dB · "
                       f"Qes {r['Qes']:.3f}",
                       "\n".join(t for t in (f"Fitted to {src}. Re, the coil and Mms held. The tinted fields hold the "
                                              "measured values.", self._stated_text()) if t))
        return r

    def _ts_why(self, text, more=""):
        """Why Fs, Qms, Qes were not fitted: on the fit's line and in the button's tooltip, with `more` there."""
        tip = f"{text} {more}".strip()
        self._note_fit(text, tip)
        self.ts_btn.setToolTip(tip)

    def _coil_why(self, text, more=""):
        """Why the coil was not fitted: on the fit's line and in the button's tooltip, with `more` there."""
        tip = f"{text} {more}".strip()
        self._note_fit(text, tip)
        self.coil_btn.setToolTip(tip)

    def _zma_problem(self, z) -> str | None:
        """Why the attached ZMA is no impedance for the form's Re, in one sentence (B-378). It passed the check when
        it was imported: only a changed Re or a curve from an older library fails here."""
        from ..engine.measured import impedance_problem
        Re = self._val("Re") or None
        if impedance_problem(z["f"], z["ohm"], Re) is None:
            return None
        return f"The ZMA's lowest value does not match Re {Re:.3g} Ω." if Re else "The ZMA is not an impedance."

    STATED_FROM = {"Qes": "Bl", "Vas": "Mms"}           # a stated value a derived field comes from

    def _drop_stated(self, replaced):
        """B-356: measured values replaced the typed `replaced` fields. The values the file stated (its Qes, Qts, Vas,
        Cms, Rms: "given") and a Qes or Vas typed in the form that follow from them were the datasheet's set: they no
        longer check the entry, so they go. Qes and Vas then show what the measured values give, their tooltips what
        they were. A stated value a derived field still comes from stays (a WinISD file without Bl: Bl from its Qes)."""
        if not replaced or self._editing is None:
            return
        keep = {k for k, f in self.STATED_FROM.items() if f in self._derived}
        given = dict(self._editing.get("given") or {})
        out = {k: float(given.pop(k)) for k in stated_from(given, replaced) if k not in keep}
        if given:
            self._editing["given"] = given
        else:
            self._editing.pop("given", None)
        for k in stated_from({"Qes": 1, "Vas": 1}, replaced):
            if k not in keep and k not in self._derived and k in self.e_fields and self._val(k) > 0:
                out.setdefault(k, self._val(k))          # typed in the form: cleared, shown from the measured values
                self._set(k, 0.0)
        if out:
            self._stated_out.update(out)
            self._rederive()

    def _stated_text(self) -> str:
        """The stated values the measurement replaced that have no field, for the fit line's tooltip."""
        gone = [k for k in self._stated_out if k not in self.e_fields]
        if not gone:
            return ""
        names = gone[0] if len(gone) == 1 else ", ".join(gone[:-1]) + " and " + gone[-1]
        return f"The file's {names} no longer apply. The measured values replace them."

    def _form_entry(self) -> dict:
        """The entry as the form holds it now (the edited entry with the fields' values)."""
        e = {k: v for k, v in (self._editing or {}).items() if k not in ("check",)}
        for key, (sp, sc) in self.e_fields.items():
            val = int(sp.value()) if key == "disks" else sp.value() * sc
            if key.startswith("motor."):
                e.setdefault("motor", {})
                e["motor"] = dict(e["motor"], **{key[6:]: val})
            elif key in self.EXACT and isinstance(e.get(key), (int, float)) and e[key] > 0 and self._shows(key, e[key]):
                pass                                     # unchanged: the stored value, not the field's rounding
                #                                          (B-210; a dome's Mms 0.0666 g shows 0.07 g)
            else:
                e[key] = val
        if "dish_volume" in getattr(self, "_assumed", lambda: {})() and "dish_volume" in e:
            e["dish_volume"] = None                      # still the estimate: the simulation estimates it the same
        est = [k for k, m in self._marks.items() if m.get("kind") == "estimated" and self._holds(k)]
        if est:
            e["estimated"] = est
        else:
            e.pop("estimated", None)
        der = sorted(getattr(self, "_derived", set()) & set(self.e_fields))
        if der:
            e["derived"] = der
        else:
            e.pop("derived", None)
        if "not_given" in e:                             # what the package did not give and is still empty
            e["not_given"] = [k for k in e["not_given"] if not e.get(k)]
        return e

    def _check_fields(self):
        """Fields with a missing or impossible value, or one that disagrees with the file's own figures, red (with the
        reason); the entry can still be saved, a run refuses it. Fields the measurement replaced are tinted in the
        accent colour (_mark) until changed by hand."""
        if self.e_type.currentText() == "Passive radiator" or "Re" not in self.e_fields:
            self.problem_note.hide()
            return []
        probs = entry_problems(self._form_entry())
        fresh = getattr(self, "_edit_name", None) is None and not (self._editing or {}).get("source")
        if fresh:                                        # a new entry being typed: gaps are not errors yet
            probs = [x for x in probs if not x["text"].endswith("missing")]
        pf = problem_fields(probs)
        asked = [k for k in (self._editing or {}).get("not_given") or () if k in self.e_fields and self._val(k) <= 0]
        gone = [k for k in self._marks if not self._holds(k)]
        for k in gone:                                   # typed over: no longer the measured value
            del self._marks[k]

        def look(col):
            c = col.lstrip("#")
            return (f"QDoubleSpinBox {{ border: 1px solid {col}; "
                    f"background: rgba({int(c[0:2], 16)},{int(c[2:4], 16)},{int(c[4:6], 16)},0.18); }}")
        der = getattr(self, "_derived", set())
        assumed = self._assumed()
        then = (" Mms and Bl are then estimated." if "Sd" in asked and (self._editing or {}).get("frd")
                and self._estimable() else "")   # a missing field says so in its red and its tooltip (the user, 16.11)
        for key, (sp, _) in self.e_fields.items():
            mark = self._marks.get(key)
            est = bool(mark) and mark.get("kind") == "estimated"
            ask = "Not in the package. Type the datasheet value." + (then if key == "Sd" else "")
            if key in pf:
                sp.setStyleSheet(look(theme.ERR))
                sp.setToolTip("\n".join(pf[key] + ([ask] if key in asked else []) + ([mark["tip"]] if mark else [])))
            elif key in der:                             # derived from the other fields: grey, italic
                sp.setStyleSheet(f"QDoubleSpinBox {{ color: {theme.TXT2}; font-style: italic; }}")
                sp.setToolTip(self._derived_tips.get(key, "Derived"))
            elif key in assumed:                         # estimated from Sd: grey, italic (B-107)
                sp.setStyleSheet(f"QDoubleSpinBox {{ color: {theme.TXT2}; font-style: italic; }}")
                sp.setToolTip(assumed[key])
            elif key in asked:
                sp.setStyleSheet(look(theme.ERR))
                sp.setToolTip(ask)
            elif mark:
                sp.setStyleSheet(look(theme.WARN if est else theme.ACC))
                sp.setToolTip(mark["tip"])
            elif sp.property("problem") or sp.property("measured") or sp.property("asked") or sp.property("estimated") \
                    or sp.property("derived"):
                sp.setStyleSheet("")
                sp.setToolTip(self.TIPS.get(key, ""))
            sp.setProperty("problem", key in pf)
            sp.setProperty("asked", key in asked)
            sp.setProperty("measured", bool(mark) and not est)
            sp.setProperty("estimated", est)
            sp.setProperty("derived", (key in der or key in assumed) and key not in pf)
        if gone:
            self._fit_text(self._editing or {})
        lines = []
        if probs:
            lines.append("Not usable in a simulation until corrected. " + summary(probs) + ".")
        self.problem_note.setText("\n".join(lines))
        self.problem_note.setVisible(bool(lines))
        return probs

    def import_into_form(self, path=None):
        """The page's Import: a driver file (DATS / CLIO export, WinISD, Hornresp record) fills the form; values the
        file does not give stay 0 (and red where the simulation needs them)."""
        from ..engine.driver_import import import_driver_file
        if path is None:
            from .dialog_base import dialog_dir, remember_dir
            path, _ = QFileDialog.getOpenFileName(self.editor, "Import driver data", dialog_dir(self.w, "driver_files"),
                                                  DRIVER_FILES)
            remember_dir(self.w, "driver_files", path)
            if not path:
                return None
        try:
            e = import_driver_file(path)
        except (OSError, ValueError) as ex:
            QMessageBox.warning(self.editor, "Import driver data", f"{Path(path).name}: {ex}")
            return None
        e.pop("check", None)
        self._editing = e
        mk, md = maker_model(e)
        self.e_maker.setText(e.get("maker") or mk)
        self.e_model.setText(e.get("model") or md)
        self.e_type.blockSignals(True)
        self.e_type.setCurrentText(entry_type(e))
        self.e_type.blockSignals(False)
        self.e_size.setText(str(e.get("nominal_size") or ""))
        self.edit_note.setText(str(e.get("source") or ""))
        self.edit_note.setVisible(bool(e.get("source")))
        self._sealed_user = False                        # a new entry in the form: its own setting, then its type's
        self._edit_fields(e)
        self._renamed = True                             # saved under the file's name: the title shows it
        self._title()
        grow_to_content(self.editor)
        return e

    def edit(self, name):
        """New (name None) or Edit: the entry in the editor window over the library."""
        e = dict(self.entries.get(name) or {})
        self._editing = e
        self._edit_name = name
        new_type = ("Passive radiator" if self.type.currentText() == "Passive radiator" or self.kind == "passive_radiator"
                    else "Woofer")
        mk, md = maker_model(e) if e else ("", "")
        self.e_maker.setText(mk)
        self.e_model.setText(md)
        self.e_type.blockSignals(True)
        self.e_type.setCurrentText(entry_type(e) if e else new_type)
        self.e_type.blockSignals(False)
        self.e_size.setText(str(e.get("nominal_size") or ""))
        self.edit_note.setText(str(e.get("source") or ""))
        self.edit_note.setVisible(bool(e.get("source")))
        self._sealed_user = False                        # a new entry in the form: its own setting, then its type's
        self._edit_fields(e)
        self._renamed = False
        self._title()
        self.save_btn.setToolTip("Saved as a copy in your library. The bundled entry stays."
                                 if name is not None and name not in self.own else "")
        if self.editor.isVisible():
            grow_to_content(self.editor)
        else:
            self.editor.open()

    def save_edit(self):
        maker, model = self.e_maker.text().strip(), self.e_model.text().strip()
        name = f"{maker} {model}".strip() if model else ""
        if not name:
            QMessageBox.warning(self.editor, "Library", "Give the entry a model name.")
            return
        e = self._form_entry()
        pr = self.e_type.currentText() == "Passive radiator"
        if not pr and e.get("frd"):                      # the measurement's condition
            e["frd"] = dict(e["frd"], condition=self.frd_cond.currentData(), distance=self.frd_dist.value(),
                            voltage=self.frd_volt.value(), transition=self.frd_ft.value())
        if not pr:
            cf = (self._editing or {}).get("coil_fit")
            if cf and not all(self._shows(k, (self._editing or {}).get(k) or 0.0) for k in ("L2", "R2")):
                e.pop("coil_fit", None)                  # typed over: no longer the fit
            for k in ("L2", "R2"):
                e[k] = e.get(k) or None                  # 0: no loss branch
            e["coils"] = self.e_coils.currentData() if self.e_coils is not None else "single"
            mo = e.get("motor") or {}
            mo["enabled"] = bool(mo.get("diameter"))     # a motor of 0 mm: none
            e["motor"] = mo
            e["dish_volume"] = e.get("dish_volume")       # a typed 0: no cone volume. Still the estimate: None
            # the side also for the estimate: its volume is added to that side all the same (the tools have no
            # side field of their own, 22.11)
            e["dish_side"] = self.e_side.currentText() if self.e_side is not None else None
            if self.e_sealed is not None:
                e["sealed_rear"] = self.e_sealed.isChecked()
        e.update(name=name, maker=maker or None, model=model, nominal_size=self.e_size.text().strip() or None,
                 source=e.get("source") or "", type="passive_radiator" if pr else self.e_type.currentText().lower())
        need = ("Sp", "Mmp", "Cmp")                      # a driver is saved as it is: marked until corrected
        if pr and any(not e.get(k) for k in need):
            QMessageBox.warning(self.editor, "Library", "Fill in " + ", ".join(k for k in need if not e.get(k)) + ".")
            return
        gone = self._edit_name if self._edit_name and self._edit_name != name and self._edit_name in self.own else None
        if gone:                                         # renamed: the old entry removed
            remove_user_entry(self.w.user_library_file(), gone)
        save_user_entry(self.w.user_library_file(), e)
        self.editor.accept()
        self.entries[name] = e
        self.saved.emit(name, dict(e))
        if hasattr(self.w, "library_entries_saved"):    # every element using it takes the new values (one undo step);
            self.w.library_entries_saved({name: e}, renamed={gone: name} if gone else None)  # renamed: the old name
        if name not in self.visible():                   # the filters would hide what was just saved: clear them
            for wdg in (self.type, self.smin, self.smax, self.search):
                wdg.blockSignals(True)
            self.type.setCurrentText("All")
            self.smin.setValue(0.0)
            self.smax.setValue(self.smax.maximum())
            self.search.clear()
            for wdg in (self.type, self.smin, self.smax, self.search):
                wdg.blockSignals(False)
        self.reload(name)
