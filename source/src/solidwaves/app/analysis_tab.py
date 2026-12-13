"""The Analysis tab of the Analysis pane: the analyses, one row each (VM uplink 7, the user's spec; reworked 7.12).

A SolidWorks Simulation user keeps studies and their results side by side. Here every run that computes a new result
adds a row (the user, 7.12: "Running new analyses shall no longer overwrite old analyses"). There is no "Current, not
saved" any more (B-365) and no Save analysis: every row is part of the project and saved with it. One row per analysis:
number and tick box, the up-to-date tick, name, time, kind (Tier 1, Tier 2 all air spaces, Tier 2 per space), range,
mesh, losses, drive; the rest in the row's tooltip. A Run with nothing changed adds no row and shows the row it matches
(B-219, B-348). One list for everything that can be compared:
- a click on a row shows that analysis: its curves in the Results pane, its model in the 3D view (the field along the
  paths, the section plot of a Tier 2 analysis), its settings as the shown ones, so the out-of-date line and Run
  judge it as the shown result;
- the tick box draws it dashed in the plots (the way to compare: the Results title row has no Compare button, 20.11);
- the green tick (its own column) marks the analysis that matches the model and the settings as they are now: at most
  one Tier 1 row (the Tier 1 button's run, its Tier 2 spaces included) and one Tier 2 row (Analysis > Tier 2), the
  shown one when it matches, else the newest. It is computed by comparing the row's definition, air, geometry and run
  settings with the window's, so an edit takes it away and Ctrl+Z brings it back. The results header's "Up to date"
  is the shown row's tick (window_tier2._t2_mark_stale);
- double-click, a slow double-click on the shown name or F2 renames, Del deletes (Ctrl+Z restores) and shows the row
  below it, or the one above when it was the last (B-158), the right-click menu has Rename, Delete, Show in 3D, Keep
  curves only.

The data are ResultsPane.kept; the project file keeps every row with its curves (ResultsPane.stored) and the FEM fields
of the rows listed by field_keys (Project.save_fields, B-099). A project saved by an earlier build (a shown result
"Current, not saved" besides the saved analyses, earlier runs kept automatically) opens with those as rows
(ResultsPane.restore, one Log line). After Open, the shown analysis gets its model back from the stored path
measurements and FEM results, without a solve, so the 3D field and the section plot show without a run. An analysis
solved on an earlier definition gets its model from its own saved definition (B-156, the user's option A, 21.11): its
build and its model made in the background with the bar, its FEM records found by the keys of that definition.

Many rows without a memory or file size penalty (block 2, docs/proposals/analysis_results_storage.md, the user 19.11;
7.12 for every run a row):
- Open reads the rows and their curves only. A row's FEM field loads when the row is shown: at once when small
  (SMALL_LOAD), else in the background with one status-bar bar filled by bytes read; another click cancels it. The
  shown analysis after Open loads the same way, so its 3D field follows without a click (B-099).
- One memory budget for the fields held (default: a quarter of the free memory, at most 2 GB; Settings > Tier 2).
  Over it, the field shown least recently goes from memory (one the project keeps is written to disk first); the
  shown one, the last run's and the one loading stay. The tab's tooltip says what is held.
- The project keeps the 3D fields of the FIELD_ROWS newest rows with a field, the shown one and the up-to-date ones.
  An older row keeps its curves only from the next save on (one Log line). A field above LARGE_FIELD is saved at half
  precision. A field per frequency (direct solver) is read memory-mapped from the project's folder.
- Each row has an icon: field in memory, on disk, curves only; an info icon when the field at full precision would be
  above LARGE_FIELD. Right-click > Keep curves only drops a row's field from the project at the next save (Ctrl+Z
  takes it back before that save). The section plot of such a row closes at once and says why (B-157).
- Above LARGE_PROJECT a warning line tops the tab; above BACKGROUND_SAVE the project file is written in the background
  (wait_saved: Save, Save as, Open, Run and closing wait for it).
"""
from __future__ import annotations

import datetime as _dt
import threading
import time

import numpy as np
from PySide6.QtCore import QEvent, QEventLoop, QObject, QRect, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QFont, QIcon, QKeySequence, QUndoCommand
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QHBoxLayout, QHeaderView, QLabel, QLineEdit, QMenu,
                               QMessageBox, QProgressBar, QSizePolicy, QStyle, QStyledItemDelegate,
                               QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget)

from . import theme

KIND_TEXT = {"tier1": "Tier 1", "whole": "Tier 2 all air spaces", "space": "Tier 2 per space"}
COLUMNS = ("#", "", "Name", "Time", "Kind", "Range", "Mesh", "Losses", "Drive")   # "": the up-to-date tick
C_NUM, C_TICK, C_NAME, C_TIME = 0, 1, 2, 3          # the columns the code reads (the tick box: C_NUM)
WIDTHS = (64, 26, 0, 82, 132, 76, 56, 58, 58)      # 0: the name takes the rest
RIGHT = (5, 7, 8)                                   # right-aligned: range, losses, drive
FIELD_ROWS = 4                                      # the newest rows with a 3D field that keep it in the project
SMALL_LOAD = 20e6                                   # bytes to read: a smaller field loads at once, no bar
LARGE_FIELD = 50e6                                  # bytes at full precision: the row's info icon above
LARGE_PROJECT = 500e6                               # bytes: the warning line above
BACKGROUND_SAVE = 100e6                             # bytes: the project file written in the background above
LARGE_TEXT = "Large result: 3D field saved at half precision."
STORE_ICON = {"memory": "memory", "disk": "harddisk", "curves": "chart-line"}
HEAD_TIPS = {"#": "Ticked: drawn dashed in the plots", "": "Green tick: solved with the model and the settings as they are now",
             "Time": "When the analysis was run",
             "Mesh": "Tier 1: line mesh. Tier 2: mesh quality", "Losses": "Tier 2 losses",
             "Drive": "Voltage per amplifier channel"}
UP_TO_DATE = "Matches the model and the settings as they are now."


# ---- what a row says ----------------------------------------------------------------------------------------------
def analysis_info(w, result, meta: dict) -> dict:
    """What an analysis was run with, for its row and its name: kind, line mesh, Tier 2 settings, FEM range and
    spaces, the Tier 1 settings of the run, the FEM fields it uses (cache keys), the run's time.
    From the run's model when the window has it, else (a project saved before the Analysis tab) from its label."""
    m = meta.get("model")
    label = meta.get("label", "") or ""
    info = dict(range=[float(result.f[0]), float(result.f[-1])] if result is not None and len(result.f) else None)
    if m is None:
        info["kind"] = "whole" if "Tier 2: all air spaces" in label else "space" if " · Tier 2: " in label \
            and "not used" not in label else "tier1"
        return info
    info["run"] = _dt.datetime.now().isoformat(timespec="seconds")
    ri = getattr(m, "run_info", None) or {}
    used = w._tier2_used(m) if hasattr(w, "_tier2_used") else []
    whole = ri.get("tier2_rule") == "whole"
    info["kind"] = "whole" if whole and used else "space" if used else "tier1"   # B-163: from what ran
    if whole and not used:
        info["t2_failed"] = True                         # Analysis > Tier 2 ran, its FEM did not: Tier 1 results
    st = getattr(m, "tier2", None)                       # a space set to Tier 2 fell back to Tier 1 (failed, stopped,
    from ..engine.tier2 import NO_OPENING                # not stored): never up to date (B-116)
    if any(t != NO_OPENING for t in ((getattr(st, "reasons", None) or {}) if st is not None else {}).values()):
        info["fallback"] = True
    geo = geometry_sig(getattr(w, "doc", None))
    if geo is not None:
        info["geo"] = geo
    s1 = w._model_settings() if hasattr(w, "_model_settings") else None
    if s1 is not None:
        info["t1"] = dict(s1.__dict__)
    if used or whole:
        info["t2"] = w._t2_shown_settings().to_dict()
    if used:
        from ..engine.tier2 import group_name
        info["fem"] = [min(u["lo"] for u in used), max(u["hi"] for u in used)]
        info["spaces"] = [group_name(u["group"]) for u in used]
        info["ndof"] = int(sum(int(u["rec"].get("ndof", 0) or 0) for u in used))
        info["nf"] = int(max(np.count_nonzero((np.asarray(u["rec"]["f"], float) >= u["lo"] * (1 - 1e-9))   # inside
                                              & (np.asarray(u["rec"]["f"], float) <= u["hi"] * (1 + 1e-9)))   # the
                             for u in used))     # range set: not the edge band above it (B-066; 21 typed read 24)
        fields = getattr(w, "tier2_fields", None) or {}
        disk = getattr(getattr(w, "analyses", None), "on_disk", lambda _x: None)   # (a stored FEM reused: its field
        info["fields"] = sorted({u["key"] for u in used if u["key"] is not None   # saved with the project)
                                 and (u["key"] in fields or disk(u["key"]) is not None)})
    return info


def geometry_sig(doc) -> list | None:
    """The geometry a run was made on, short: faces, bounding box (0.01 mm), surface area (mm²). A replaced or healed
    geometry with the same definition is another model (the up-to-date tick)."""
    if doc is None:
        return None
    try:
        c = getattr(doc, "_sw_geo_sig", None)
        if c is None:
            box = np.round(np.asarray(doc.bbox, float).ravel() * 1e5) / 100.0
            area = round(float(sum(f.area for f in doc.faces.values())) * 1e6)
            c = [int(doc.n_faces)] + [float(x) for x in box] + [float(area)]
            doc._sw_geo_sig = c
        return list(c)
    except (AttributeError, TypeError, ValueError):
        return None


def _info(meta) -> dict:
    return (meta or {}).get("analysis") or {}


def shown_fields(w) -> dict:
    """{cache key: FemField} the 3D view may draw for the analysis shown: the session's fields that analysis lists
    (B-157: after Keep curves only a field stays in memory for Ctrl+Z, but is no longer drawn). A result without the
    Analysis tab's details: every field of the session."""
    fields = getattr(w, "tier2_fields", None) or {}
    info = (getattr(getattr(w, "results", None), "meta", None) or {}).get("analysis")
    if not isinstance(info, dict) or "fields" not in info or info.get("kind", "tier1") == "tier1":
        return fields
    keep = set(info.get("fields") or [])
    return {x: f for x, f in fields.items() if x in keep}


def _class(k) -> str:
    """The run a row comes from: "t2" Analysis > Tier 2, "t1" the Tier 1 button (its Tier 2 spaces included)."""
    return "t2" if _info(k["meta"]).get("kind") == "whole" else "t1"


def _t2(info) -> dict:
    return info.get("t2") or {}


def _mesh_text(info) -> str:
    if info.get("kind", "tier1") == "tier1":
        return ""                                        # one line mesh: not named (an old analysis's quality ignored)
    from .analysis_dialogs import quality_text
    return quality_text(_t2(info).get("order", 2))


def _range_text(info) -> str:
    lo, hi = (info.get("fem") if info.get("kind", "tier1") != "tier1" and info.get("fem") else
              info.get("range") or (None, None))
    return f"{lo:.0f}-{hi:.0f} Hz" if lo is not None else ""


def default_name(meta) -> str:
    """'Tier 1', 'Tier 2 all air spaces, High, 10-500 Hz', 'Tier 2 per space, Draft, 20-200 Hz'."""
    info = _info(meta)
    kind = info.get("kind", "tier1")
    if kind == "tier1":
        return "Tier 1"
    return ", ".join(t for t in (KIND_TEXT[kind], _mesh_text(info), _range_text(info)) if t)


def _when(iso) -> str:
    try:
        return _dt.datetime.fromisoformat(iso).strftime("%d.%m %H:%M")
    except (TypeError, ValueError):
        return ""


def _drive(k) -> float | None:
    E = getattr(k["result"], "E", None) or {}
    return max(E.values()) * float(k.get("gain", 1.0)) if E else None


def row_texts(k) -> list[str]:
    """The cells of an entry's row (COLUMNS; the tick column has no text)."""
    info = _info(k["meta"])
    kind = info.get("kind", "tier1")
    num, _, name = k["label"].partition(": ")
    if not name:
        num, name = "", num
    t2 = _t2(info)
    losses = "" if kind == "tier1" or not t2 else ("on" if t2.get("losses", True) else "off")
    e = _drive(k)
    return [num, "", name, _when(k.get("time") or info.get("run")), KIND_TEXT.get(kind, ""), _range_text(info),
            _mesh_text(info), losses, f"{e:.2f} V" if e is not None else ""]


def size_text(b) -> str:
    """'4.1 MB', '210 MB', '2 GB', '1.5 GB'."""
    b = float(b)
    if b >= 1e9:
        return f"{b / 1e9:.2g} GB"
    return f"{b / 1e6:.0f} MB" if b >= 10e6 else f"{b / 1e6:.1f} MB"


def store_text(store, size) -> str:
    """The row tooltip's line on its FEM field."""
    if store == "memory":
        return f"3D field in memory, {size_text(size)}."
    if store == "disk":
        return f"3D field on disk, {size_text(size)}. A click loads it."
    return "Curves only. The section plot needs a new run."


def row_tip(k, store=None, size: float = 0.0, large: bool = False) -> str:
    """The row's details, one short sentence a line. store: where its FEM field is ("memory", "disk", "curves"), size
    its bytes; large: the field saved at half precision is above LARGE_FIELD at full precision."""
    info = _info(k["meta"])
    kind = info.get("kind", "tier1")
    t2 = _t2(info)
    when = _when(k.get("time") or info.get("run"))
    out = [f"Solved {when}."] if when else []
    if kind != "tier1":
        from .analysis_dialogs import quality_text
        sp = info.get("spaces") or []
        out.append(f"{KIND_TEXT[kind]}: {', '.join(sp)}." if sp and kind == "space" else f"{KIND_TEXT[kind]}.")
        if info.get("fem"):
            out.append(f"FEM {_range_text(info)}, {info.get('nf', 0)} frequencies, {info.get('ndof', 0):,} mesh points.")
        if t2:
            out.append(f"Mesh quality {quality_text(t2.get('order', 2))}. "
                       + ("Direct solver. " if t2.get("solver") == "direct" else "Reduced model. ")
                       + f"Losses {'on' if t2.get('losses', True) else 'off'}.")
        if store in STORE_ICON:
            out.append(store_text(store, size))
        elif not info.get("fields"):
            out.append("No FEM field kept. The section plot needs a new run.")
        if large:
            out.append(LARGE_TEXT)
    elif info.get("t2_failed"):
        out.append("Tier 2 did not run. The results are Tier 1.")
    rng = info.get("range")
    if rng:
        out.append(f"Tier 1, {rng[0]:g}-{rng[1]:g} Hz, {len(k['result'].f)} frequencies.")
    e = _drive(k)
    if e is not None:
        out.append(f"Drive {e:.2f} V.")
    return "\n".join(out)


WHY = {"": UP_TO_DATE, "model": "The model changed since this run.", "air": "The air changed since this run.",
       "geometry": "The geometry changed since this run.",
       "t1": "Simulation settings > Tier 1 changed since this run.",
       "t2": "Simulation settings > Tier 2 changed since this run.",
       "fallback": "A space set to Tier 2 ran as Tier 1 in this run.",
       "unknown": "Solved before the run settings were kept with the analysis."}


def tick_tip(why: str, holder: str = "") -> str:
    """The tick column's tooltip: why the row is up to date, or in one sentence why not. holder: the number of the
    row that has the tick when this one matches as well (an older run of the same model and settings)."""
    if not why and holder:
        return f"Same model and settings as analysis {holder}, which has the tick."
    return WHY.get(why, WHY["model"])


# ---- the tab ------------------------------------------------------------------------------------------------------
class _NameDelegate(QStyledItemDelegate):
    """The name editor fits its row (B-138: the field's padding clipped the text): a thin frame, no padding, the row's
    full height, and rows tall enough for the text in it."""
    EDITOR = "QLineEdit { padding: 0px 2px; border-width: 1px; border-radius: 2px; }"

    def createEditor(self, parent, option, index):
        ed = super().createEditor(parent, option, index)
        if isinstance(ed, QLineEdit):
            ed.setStyleSheet(self.EDITOR)
            ed.setTextMargins(0, 0, 0, 0)
        return ed

    def updateEditorGeometry(self, editor, option, index):
        super().updateEditorGeometry(editor, option, index)
        g = editor.geometry()                            # (the item's padding took it off the row's height)
        g.setTop(option.rect.top())
        g.setBottom(option.rect.bottom())
        editor.setGeometry(g)

    def sizeHint(self, option, index):
        s = super().sizeHint(option, index)
        return QSize(s.width(), max(s.height(), option.fontMetrics.height() + 6))


class _Table(QTreeWidget):
    """The rows: a click on the tick box only ticks (the shown analysis stays); Del and F2 reach the list before the
    window's shortcuts. A second click on the name of the shown row, after a pause, renames it (SolidWorks' slow
    double-click)."""
    tickToggled = Signal(object)                    # the row's key
    keyAction = Signal(str)                         # "delete" / "rename"

    def __init__(self):
        super().__init__()
        self._slow_key = self._slow_target = None   # the row of a slow double-click (its key): pressed, then released
        self._slow = QTimer(self)                   # the pause: a double-click within it renames at once
        self._slow.setSingleShot(True)
        self._slow.timeout.connect(self._slow_rename)

    def _check_rect(self, item) -> QRect:
        """The tick box of the row (column 0's left end), a little larger than drawn."""
        r = self.visualItemRect(item)
        x0 = self.header().sectionViewportPosition(0)
        wd = self.style().pixelMetric(QStyle.PM_IndicatorWidth) + 2 * self.style().pixelMetric(QStyle.PM_FocusFrameHMargin)
        return QRect(x0, r.top(), wd + 6, r.height())

    def mousePressEvent(self, ev):
        self._slow.stop()
        pos = ev.position().toPoint()
        it = self.itemAt(pos)
        if it is not None and ev.button() == Qt.LeftButton and it.flags() & Qt.ItemIsUserCheckable \
                and self._check_rect(it).contains(pos):
            self.tickToggled.emit(it.data(0, Qt.UserRole))
            ev.accept()
            return
        slow = (it is not None and ev.button() == Qt.LeftButton and ev.modifiers() == Qt.NoModifier
                and it is self.currentItem() and it.isSelected() and self.columnAt(pos.x()) == C_NAME and self.hasFocus()
                and bool(it.flags() & Qt.ItemIsEditable) and self.state() != QAbstractItemView.EditingState)
        key = it.data(0, Qt.UserRole) if slow else None
        super().mousePressEvent(ev)
        self._slow_key = key

    def mouseReleaseEvent(self, ev):
        key, self._slow_key = self._slow_key, None
        super().mouseReleaseEvent(ev)
        pos = ev.position().toPoint()
        it = self.itemAt(pos)
        if key is not None and it is not None and it.data(0, Qt.UserRole) == key and self.columnAt(pos.x()) == C_NAME:
            self._slow_target = key
            self._slow.start(QApplication.doubleClickInterval())

    def _slow_rename(self):
        it = self.currentItem()
        if it is not None and it.data(0, Qt.UserRole) == self._slow_target and self.hasFocus() \
                and self.state() != QAbstractItemView.EditingState:
            self.keyAction.emit("rename")

    def mouseDoubleClickEvent(self, ev):
        self._slow.stop()
        it = self.itemAt(ev.position().toPoint())
        if it is not None and it.flags() & Qt.ItemIsUserCheckable and self._check_rect(it).contains(ev.position().toPoint()):
            ev.accept()                                  # (a quick second tick: not a rename)
            return
        super().mouseDoubleClickEvent(ev)

    def focusOutEvent(self, ev):
        self._slow.stop()
        super().focusOutEvent(ev)

    def event(self, ev):
        if ev.type() == QEvent.ShortcutOverride and ev.key() in (Qt.Key_Delete, Qt.Key_F2) and self.state() != \
                QAbstractItemView.EditingState:
            ev.accept()
            return True
        return super().event(ev)

    def keyPressEvent(self, ev):
        self._slow.stop()
        if self.state() != QAbstractItemView.EditingState and ev.key() in (Qt.Key_Delete, Qt.Key_F2):
            self.keyAction.emit("delete" if ev.key() == Qt.Key_Delete else "rename")
            return
        super().keyPressEvent(ev)


class AnalysisList(QWidget):
    """The Analysis tab's widgets: the warning line of a large project on top, the rows below. The window's
    AnalysisController fills them and answers their signals."""
    rowChosen = Signal(object)                       # a row's key: its entry's id
    tickToggled = Signal(object)
    renamed = Signal(object, str)
    deleteRequested = Signal(object)
    show3dRequested = Signal(object)
    keepCurvesRequested = Signal(object)

    def __init__(self):
        super().__init__()
        v = QVBoxLayout(self)
        v.setContentsMargins(0, 2, 0, 0)
        v.setSpacing(3)
        top = QHBoxLayout()
        top.setContentsMargins(4, 0, 2, 0)
        self.warning = QLabel("")                    # a project above LARGE_PROJECT (set_warning)
        self.warning.setWordWrap(True)
        self.warning.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.warning.setVisible(False)
        top.addWidget(self.warning, 1)
        v.addLayout(top)
        t = self.table = _Table()
        t.setColumnCount(len(COLUMNS))
        t.setHeaderLabels(list(COLUMNS))
        for i, c in enumerate(COLUMNS):
            if c in HEAD_TIPS:
                t.headerItem().setToolTip(i, HEAD_TIPS[c])
        t.setRootIsDecorated(False)
        t.setUniformRowHeights(True)
        t.setAllColumnsShowFocus(True)
        t.setSelectionMode(QAbstractItemView.SingleSelection)
        t.setEditTriggers(QAbstractItemView.NoEditTriggers)
        t.setContextMenuPolicy(Qt.CustomContextMenu)
        t.setItemDelegateForColumn(C_NAME, _NameDelegate(t))
        h = t.header()
        h.setStretchLastSection(False)
        h.setMinimumSectionSize(20)
        for i, wd in enumerate(WIDTHS):
            if wd:
                t.setColumnWidth(i, wd)
                h.setSectionResizeMode(i, QHeaderView.Fixed if i == C_TICK else QHeaderView.Interactive)
            else:
                h.setSectionResizeMode(i, QHeaderView.Stretch)
        t.itemClicked.connect(lambda it, _c: self.rowChosen.emit(it.data(0, Qt.UserRole)))
        t.currentItemChanged.connect(self._current_changed)
        t.itemDoubleClicked.connect(lambda it, _c: self.rename(it.data(0, Qt.UserRole)))
        t.itemChanged.connect(self._item_changed)
        t.customContextMenuRequested.connect(self._menu)
        t.tickToggled.connect(lambda key: self.tickToggled.emit(key))
        t.keyAction.connect(self._key)
        self._filling = False
        self.menu = None
        v.addWidget(t, 1)

    # ---- filled by the controller -------------------------------------------------------------------
    def set_warning(self, text: str):
        """The warning line at the top of the tab ("" hides it)."""
        self.warning.setText(text)
        self.warning.setStyleSheet(f"color:{theme.WARN};")
        self.warning.setVisible(bool(text))

    def fill(self, rows: list, shown):
        """rows [(key, texts, tip, ticked, up_to_date, tick_tip, store, large)]; shown: the key of the shown row (bold,
        selected). ticked: drawn dashed (the box); up_to_date: the green tick, tick_tip its tooltip. store: where the
        row's FEM field is ("memory", "disk", "curves"; None: a Tier 1 row), its icon beside the name; large: the info
        icon beside the number.
        B-137: the same rows in the same order are updated in place, so a click, its scroll position and an open
        name editor stay. Rows added, removed or moved: the list is made anew at the same scroll position."""
        t = self.table
        keys = [r[0] for r in rows]
        bar = t.verticalScrollBar()
        pos = bar.value()
        same = keys == [t.topLevelItem(i).data(0, Qt.UserRole) for i in range(t.topLevelItemCount())]
        self._filling = True
        try:
            if not same:
                t.clear()
                for key in keys:
                    it = QTreeWidgetItem()
                    it.setData(0, Qt.UserRole, key)
                    for c in range(len(COLUMNS)):
                        if c == C_NUM:
                            it.setTextAlignment(c, Qt.AlignLeft | Qt.AlignVCenter)
                        elif c in RIGHT:
                            it.setTextAlignment(c, Qt.AlignRight | Qt.AlignVCenter)
                    t.addTopLevelItem(it)
            editing = t.currentItem() if t.state() == QAbstractItemView.EditingState else None
            for i, row in enumerate(rows):
                self._set_row(t.topLevelItem(i), row, shown, skip_name=t.topLevelItem(i) is editing)
            if not same:
                t.doItemsLayout()                        # (the scroll range of the new rows)
                bar.setValue(min(pos, bar.maximum()))
            cur = self.item(shown) if shown is not None else None
            if cur is None:
                t.setCurrentItem(None)
                t.clearSelection()
            elif t.currentItem() is not cur or not cur.isSelected():
                t.setCurrentItem(cur)
                if not same:
                    t.scrollToItem(cur)                  # (a new run's row at the bottom: in view)
        finally:
            self._filling = False

    def _set_row(self, it, row, shown, skip_name: bool = False):
        """A row's texts, icons, tick, fonts and tooltips, each set only when it changed (a cell set while its name is
        edited would put the old name back into the editor). skip_name: the name cell is being edited."""
        key, texts, tip, ticked, fresh, ftip, store, large = row
        t = self.table
        fl = Qt.ItemIsEnabled | Qt.ItemIsSelectable | Qt.ItemIsUserCheckable | Qt.ItemIsEditable
        if it.flags() != fl:
            it.setFlags(fl)
        ck = Qt.Checked if ticked else Qt.Unchecked
        if it.data(0, Qt.CheckStateRole) is None or it.checkState(0) != ck:   # B-220: a new item reads Unchecked
            it.setCheckState(0, ck)                      # with no state set, and Qt draws no box for it
        f = QFont(t.font())
        f.setBold(key == shown)
        icons = {C_NAME: STORE_ICON.get(store), C_NUM: "information-outline" if large else None,
                 C_TICK: "check-circle" if fresh else None}
        colours = {C_NUM: theme.NOTE, C_TICK: theme.OK}
        for c in range(len(COLUMNS)):
            if c == C_NAME and skip_name:
                continue
            if it.text(c) != texts[c]:
                it.setText(c, texts[c])
            if it.font(c) != f:
                it.setFont(c, f)
            tp = ftip if c == C_TICK else tip
            if it.toolTip(c) != tp:
                it.setToolTip(c, tp)
            if c in icons and it.data(c, Qt.UserRole + 1) != icons[c]:
                name = icons[c]
                it.setIcon(c, QIcon() if name is None else theme.icon(name, colours.get(c)) if c in colours
                           else theme.icon(name))
                it.setData(c, Qt.UserRole + 1, name)
        if it.data(C_TIME, Qt.UserRole) != store:
            it.setData(C_TIME, Qt.UserRole, store)
        if it.data(C_TICK, Qt.UserRole) != bool(fresh):
            it.setData(C_TICK, Qt.UserRole, bool(fresh))

    def item(self, key):
        t = self.table
        for i in range(t.topLevelItemCount()):
            it = t.topLevelItem(i)
            if it.data(0, Qt.UserRole) == key:
                return it
        return None

    def rename(self, key):
        """The name editor on the row `key` (F2, double-click, right-click > Rename). The row is shown first: that may
        fill the list again, so the row is looked up again by its key (B-137: an item held across it was deleted)."""
        t = self.table
        it = self.item(key)
        if it is None or not it.flags() & Qt.ItemIsEditable:
            return
        if t.currentItem() is not it:
            t.setCurrentItem(it)
            it = self.item(key)
            if it is None or not it.flags() & Qt.ItemIsEditable:
                return
        t.scrollToItem(it)
        t.editItem(it, C_NAME)

    # ---- user actions -------------------------------------------------------------------------------
    def _current_changed(self, cur, _prev):
        if not self._filling and cur is not None and self.table.state() != QAbstractItemView.EditingState:
            self.rowChosen.emit(cur.data(0, Qt.UserRole))

    def _item_changed(self, it, col):
        if not self._filling and col == C_NAME:           # (after the editor has closed: the rows are made anew)
            key, text = it.data(0, Qt.UserRole), it.text(C_NAME)
            QTimer.singleShot(0, lambda: self.renamed.emit(key, text))

    def _key(self, what):
        it = self.table.currentItem()
        if it is None:
            return
        key = it.data(0, Qt.UserRole)
        if what == "rename":
            self.rename(key)
        else:
            self.deleteRequested.emit(key)

    def _menu(self, pos):
        it = self.table.itemAt(pos)
        if it is None:
            return None
        key = it.data(0, Qt.UserRole)
        m = QMenu(self)
        a = m.addAction("Rename", lambda: self.rename(key))
        a.setShortcut(QKeySequence("F2"))
        a = m.addAction("Delete", lambda: self.deleteRequested.emit(key))
        a.setShortcut(QKeySequence("Del"))
        m.addAction("Show in 3D", lambda: self.show3dRequested.emit(key))
        a = m.addAction("Keep curves only", lambda: self.keepCurvesRequested.emit(key))
        a.setToolTip("Drops the 3D field from the project at the next save. The curves stay")
        a.setEnabled(it.data(C_TIME, Qt.UserRole) in ("memory", "disk"))
        self.menu = m
        m.popup(self.table.viewport().mapToGlobal(pos))
        return m


class _DeleteAnalysis(QUndoCommand):
    """Delete an analysis from the list (Ctrl+Z puts it back where it was, shown again when it was). The shown one
    deleted: the row below it is shown, or the one above when it was the last (B-158, VM 21.11: it stayed as "Current,
    not saved" with the time of its run, a stale result). No row left: no result shown."""

    def __init__(self, ctl, k):
        super().__init__(f"Delete analysis {k['label'].partition(': ')[2] or k['label']}")
        self.ctl, self.k = ctl, k
        self.i = ctl.res.kept.index(k) if k in ctl.res.kept else len(ctl.res.kept)
        self.shown = False

    def redo(self):
        ctl, res = self.ctl, self.ctl.res
        self.shown = res.result is self.k["result"]
        rows = ctl.rows()
        nxt = None
        if self.shown and self.k in rows:
            j = rows.index(self.k)
            nxt = rows[j + 1] if j + 1 < len(rows) else rows[j - 1] if j > 0 else None
        res.remove_kept(self.k)
        if self.shown:
            if nxt is not None:
                ctl.show_entry(nxt)
            else:
                ctl.show_none()
        ctl.changed()

    def undo(self):
        ctl, res = self.ctl, self.ctl.res
        res.kept.insert(min(self.i, len(res.kept)), self.k)
        res._kept_changed()
        if self.shown:
            ctl.show_entry(self.k)
        ctl.changed()


class _KeepCurves(QUndoCommand):
    """Keep curves only: the analysis no longer uses its FEM field, so the next save leaves the field out of the project
    (a field another saved analysis uses stays). Ctrl+Z before that save takes it back."""

    def __init__(self, ctl, k):
        super().__init__(f"Keep curves only of {k['label'].partition(': ')[2] or k['label']}")
        self.ctl, self.k = ctl, k
        self.fields = list(_info(k["meta"]).get("fields") or [])

    def _set(self, fields):
        info = self.k["meta"].setdefault("analysis", {})
        info["fields"] = list(fields)
        shown = self.ctl.res.result is self.k["result"]
        if shown:                                        # (the shown one's meta is a copy)
            self.ctl.res.meta.setdefault("analysis", {})["fields"] = list(fields)
        self.ctl.changed()
        self.ctl.refresh()
        fv = getattr(self.ctl.w, "field", None)
        if shown and fv is not None and fv.mode:         # B-157: the field goes from the view at once (it stayed
            from .slice_view import CURVES_ONLY          # drawn after the save, VM 21.11)
            was = fv.mode
            fv.result_changed()                          # (closes the section plot: available() says why; the
            if was == "section" and fv.mode != "section":   # paths drawn again without the FEM field)
                self.ctl.w.st_main.setText(CURVES_ONLY)

    def redo(self):
        self._set([])

    def undo(self):
        self._set(self.fields)


class _Reader:
    """Saved FEM fields read in a thread: items [(key, folder, index entry)]; read counts the bytes (the bar); cancel()
    stops it at the next read. out {key: field data}, error, done."""

    def __init__(self, k, items, fields):
        from ..project import Cancelled
        self.k, self.items, self.fields = k, items, fields   # fields: the window's dict when it started (a new project:
        self.total = max(sum(int(e.get("read", 0)) for _x, _b, e in items), 1)   # another dict, the result dropped)
        self.read, self.cancelled, self.out, self.error, self.done = 0, False, {}, None, False
        self._stop = Cancelled
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _count(self, n):
        if self.cancelled:
            raise self._stop()
        self.read += int(n)

    def _run(self):
        from ..project import read_field
        try:
            for x, base, e in self.items:
                self.out[x] = read_field(base, x, e, progress=self._count)
        except self._stop:
            pass
        except Exception as ex:                          # noqa: BLE001 - said in the Log
            self.error = f"{type(ex).__name__}: {ex}"
        finally:
            self.done = True

    def cancel(self):
        self.cancelled = True


class _Saver:
    """The project file written in a thread (Project._pack), done and total in bytes."""

    def __init__(self, project):
        self.project, self.done_b, self.total, self.error, self.done = project, 0, 1, None, False
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _progress(self, done, total):
        self.done_b, self.total = int(done), max(int(total), 1)

    def _run(self):
        try:
            self.project._pack(progress=self._progress)
        except Exception as ex:                          # noqa: BLE001 - said in the window
            self.error = f"{type(ex).__name__}: {ex}" if not isinstance(ex, PermissionError) else str(ex)
        finally:
            self.done = True


class AnalysisController(QObject):
    """The Analysis tab's behaviour in the window: rows from ResultsPane.kept, the shown analysis, the up-to-date
    ticks, the project file's analyses and FEM fields, the model of a reopened analysis."""

    def __init__(self, w):
        super().__init__(w)
        from ..engine.tier2_field import default_budget
        self.w, self.res, self.ui = w, w.results, w.work.analyses
        self._showing = False
        self._job = None                             # the model of an opened analysis being made (tier1_job)
        self.auto_budget = default_budget()          # bytes: a quarter of the free memory at start, at most 2 GB
        self.budget = self.auto_budget               # (Settings > Tier 2: set_budget)
        self._spill = None                           # the fields' folder before the first save (no project yet)
        self._used, self._n = {}, 0                  # field key -> when last shown (the budget drops the oldest)
        self._reader = None                          # a field loading in the background (_Reader)
        self._saver = None                           # the project file being written in the background (_Saver)
        self.background_saves = 0
        self.bar = QProgressBar()                    # the status bar's bar of a load or a save
        self.bar.setRange(0, 1000)
        self.bar.setFixedSize(160, 16)
        self.bar.setTextVisible(False)
        self.bar.setVisible(False)
        if hasattr(w, "statusBar"):
            w.statusBar().addPermanentWidget(self.bar)
        self._timer = QTimer(self)
        self._timer.setInterval(100)
        self._timer.timeout.connect(self._poll)
        self.ui.keepCurvesRequested.connect(lambda key: self.keep_curves(self.entry(key)))
        self.res.resultShown.connect(self._result_shown)
        self.res.keptChanged.connect(self.refresh)
        ui = self.ui
        ui.rowChosen.connect(lambda key: self.show_entry(self.entry(key)))
        ui.tickToggled.connect(self._tick)
        ui.renamed.connect(self._renamed)
        ui.deleteRequested.connect(lambda key: self.delete(self.entry(key)))
        ui.show3dRequested.connect(lambda key: self.show_3d(self.entry(key)))

    # ---- rows -----------------------------------------------------------------------------------------
    def entry(self, key):
        return next((k for k in self.res.kept if id(k) == key), None)

    def key(self, k):
        return id(k)

    def rows(self) -> list:
        """The analyses, oldest first (their numbers)."""
        return list(self.res.kept)

    def shown_entry(self):
        r = self.res.result
        if r is None:
            return None
        return next((k for k in self.res.kept if k["result"] is r), None)

    def refresh(self):
        rows = []
        ticks, why = self.ticks()
        holder = {c: k["label"].partition(": ")[0] for c, k in ticks.items()}
        for k in self.rows():
            store, size, large = self.store_state(k)
            fresh = any(t is k for t in ticks.values())
            w = why.get(id(k), "model")
            rows.append((self.key(k), row_texts(k), row_tip(k, store, size, large), bool(k["visible"]), fresh,
                         tick_tip(w if not fresh else "", "" if fresh or w else holder.get(_class(k), "")),
                         store, large))
        sh = self.shown_entry()
        self.ui.fill(rows, self.key(sh) if sh is not None else None)
        self._header(sh, ticks)
        self._tab_tip()

    # ---- up to date: the green tick ---------------------------------------------------------------------------
    def _now(self) -> dict | None:
        """The window's model and settings as they are now, for comparing with a row's run."""
        w = self.w
        d = getattr(w, "definition", None)
        if d is None:
            return None
        from ..engine.medium import AIR
        from .window_analysis import _without_signal
        inp = w._t2_inputs() if hasattr(w, "_t2_inputs") else None
        return dict(defn=_without_signal(d), air=(float(AIR.c), float(AIR.rho)), inputs=inp,
                    geo=geometry_sig(getattr(w, "doc", None)), signal=d.signal)

    def why_not(self, k, now=None) -> str:
        """"" when the row's run matches the window's model and settings as they are now, else what differs first:
        "fallback" (a Tier 2 space ran as Tier 1), "unknown" (no definition or run settings kept), "model", "geometry",
        "air", "t2" (a Tier 2 row), "t1". The DSP chain apart: a row shown follows the chain without a solve (B-219)."""
        now = now if now is not None else self._now()
        if now is None:
            return "unknown"
        meta, info = k["meta"], _info(k["meta"])
        if info.get("t2_failed") or info.get("fallback"):
            return "fallback"
        d, inp = meta.get("definition"), info.get("inputs")
        if d is None or not inp:
            return "unknown"
        c = k.get("_defn")
        if c is None or c[0] is not d:                   # (the definition's text once per row, not on every refresh)
            from .window_analysis import _without_signal
            c = k["_defn"] = (d, _without_signal(d))
        if c[1] != now["defn"]:
            return "model"
        r = k["result"]
        if getattr(r, "units", None) is None:            # (saved before 28.11: its curves cannot follow the chain)
            from ..engine.dsp import same_chain
            if not same_chain(getattr(r, "signal", None) or d.signal, now["signal"]):
                return "model"
        geo = info.get("geo")
        if geo is not None and now["geo"] is not None and list(geo) != list(now["geo"]):
            return "geometry"
        air = meta.get("air")
        if air is not None and (abs(float(air[0]) - now["air"][0]) > 1e-9 or abs(float(air[1]) - now["air"][1]) > 1e-12):
            return "air"
        cur = now["inputs"]
        if cur is None:
            return "unknown"
        from .window_tier2 import t1_inputs
        if info.get("kind", "tier1") != "tier1":
            from ..engine.tier2 import Tier2Settings
            try:
                if cur["t2"] != Tier2Settings.from_dict(inp.get("t2") or {}).to_dict():
                    return "t2"
            except (TypeError, ValueError):
                return "unknown"
        if cur["t1"] != t1_inputs(inp.get("t1")):
            return "t1"
        return ""

    def ticks(self) -> tuple[dict, dict]:
        """({class: the row with the green tick}, {id(row): why_not}). Classes: "t1" (the Tier 1 button's run, its
        Tier 2 spaces included) and "t2" (Analysis > Tier 2). Of the rows that match, the shown one, else the newest."""
        now = self._now()
        why = {id(k): self.why_not(k, now) for k in self.rows()}
        sh = self.shown_entry()
        out = {}
        for k in self.rows():
            if why[id(k)]:
                continue
            c = _class(k)
            if out.get(c) is not sh:
                out[c] = k
        return out, why

    def up_to_date(self, k=None) -> bool:
        """The row (the shown one by default) has the green tick."""
        k = k if k is not None else self.shown_entry()
        return k is not None and any(t is k for t in self.ticks()[0].values())

    def _header(self, sh, ticks):
        """The results header's "Up to date" follows the shown row's tick (B-116). Its out-of-date lines are the
        window's (an edit: _tier1_follow, a settings change: _t2_mark_stale)."""
        res, w = self.res, self.w
        if sh is None or res.result is None or not hasattr(w, "MATCH_SHORT"):
            return
        on = any(t is sh for t in ticks.values()) and not res.meta.get("stale")
        if on and res.match_note.text() != w.MATCH_SHORT:
            res.set_match(w.MATCH_SHORT, w.MATCH)
        elif not on and res.match_note.text():
            res.set_match("")

    # ---- where the FEM fields are: memory, the project's folder, none --------------------------------------------
    def _fields(self) -> dict:
        return getattr(self.w, "tier2_fields", None) or {}

    def _bases(self) -> list:
        """The folders that hold saved fields: the project's, and the session's before the first save."""
        p = getattr(self.w, "project", None)
        out = [p.fields_dir] if p is not None else []
        if self._spill is not None:
            out.append(self._spill)
        return out

    def _base(self):
        """Where a field goes on disk before a save: the project's folder, or the session's without a project."""
        p = getattr(self.w, "project", None)
        if p is not None:
            return p.fields_dir
        if self._spill is None:
            from ..project import work_dir
            self._spill = work_dir() / "fields"
        return self._spill

    def on_disk(self, x):
        """(folder, index entry) of a field saved on disk, or None."""
        from ..project import field_index
        for b in self._bases():
            e = field_index(b).get(x)
            if e is not None:
                return b, e
        return None

    def store_state(self, k) -> tuple:
        """(where the analysis's FEM field is: "memory", "disk", "curves" or None for Tier 1; its bytes there; large:
        above LARGE_FIELD at full precision)."""
        from ..project import full_precision_bytes
        info = _info(k["meta"])
        keys = list(info.get("fields") or [])
        if not keys:
            return (None if info.get("kind", "tier1") == "tier1" else "curves"), 0, False
        fields = self._fields()
        mem, disk, size, full = [], [], 0, 0
        for x in keys:
            f = fields.get(x)
            d = self.on_disk(x)
            if f is not None:
                mem.append(x)
                size += f.nbytes
                arrs = {a: v for a, v in f.data.items() if isinstance(v, np.ndarray) and a not in ("elements",)}
                store = int(f.data.get("disk_bytes", 0))         # a session's store on disk: complex64 U, float64 V
                full += (full_precision_bytes(arrs) + (2 * store if f.data.get("mode") == "disk" else store)) \
                    if d is None else int(d[1].get("full", 0))
            elif d is not None:
                disk.append(x)
                size += int(d[1].get("disk", 0))
                full += int(d[1].get("full", 2 * int(d[1].get("disk", 0))))   # (saved before 19.11: about)
        if not mem and not disk:
            return "curves", 0, False
        return ("memory" if not disk else "disk"), size, full > LARGE_FIELD

    def memory(self) -> tuple:
        """(fields in memory, their bytes)."""
        fields = self._fields()
        return len(fields), int(sum(f.nbytes for f in fields.values()))

    def _tab_tip(self):
        wk = getattr(self.w, "work", None)
        if wk is None or not hasattr(wk, "analysis_tab"):
            return
        n, b = self.memory()
        wk.setTabToolTip(wk.analysis_tab, f"Fields in memory: {n}, {size_text(b)} of {size_text(self.budget)}.")

    def set_budget(self, mb):
        """Settings > Tier 2 > Memory for 3D fields: MB, 0 automatic. Over it, fields go from memory at once."""
        mb = float(mb or 0)
        self.budget = mb * 1e6 if mb > 0 else self.auto_budget
        self.fit_budget()
        self._tab_tip()

    def _touch(self, keys):
        self._n += 1
        for x in keys:
            self._used[x] = self._n

    def _protected(self, extra=()) -> set:
        """The fields never dropped: the running or last run's, the shown one's, the one loading. Every row is saved
        since 7.12: a row's field the project keeps goes to disk before it leaves memory (fit_budget)."""
        w = self.w
        keys = set(extra) | {j["key"] for j in getattr(w, "_tier2_jobs", None) or [] if j.get("key") is not None}
        for k in (self.shown_entry(), self._reader.k if self._reader is not None else None):
            if k is not None:
                keys |= set(_info(k["meta"]).get("fields") or [])
        m = getattr(w, "tier1_model", None)
        keys |= {x for x in (getattr(m, "tier2_keys", None) or {}).values() if x is not None}
        return keys

    def fit_budget(self, extra=()) -> list:
        """Fields over the budget go from memory, the one shown least recently first (fields no row uses before
        them). A field the project keeps (field_keys) not on disk yet is written there first; another row's field goes,
        that row keeps its curves. Returns the keys dropped."""
        w, fields = self.w, self._fields()
        total = sum(f.nbytes for f in fields.values())
        if total <= self.budget:
            return []
        keep = self._protected(extra)
        pinned = self.field_keys()
        used = {x for k in self.rows() for x in (_info(k["meta"]).get("fields") or [])}
        dropped = []
        for x in sorted((x for x in fields if x not in keep), key=lambda x: (x in used, self._used.get(x, -1))):
            if total <= self.budget:
                break
            fld = fields[x]
            if x in pinned and self.on_disk(x) is None and not self._write(x, fld):
                continue
            fields.pop(x)
            total -= fld.nbytes
            dropped.append(x)
            if hasattr(w, "_t2_drop_fields"):
                w._t2_drop_fields({x: fld})
        if dropped:
            self.refresh()
        return dropped

    def _write(self, x, fld) -> bool:
        """A field written to disk (the project's folder) before it goes from memory."""
        from ..project import add_field
        self.wait_saved()
        try:
            add_field(self._base(), x, fld.data)
            return True
        except (OSError, ValueError):
            return False

    def changed(self):
        """A change the project file keeps: the window marked unsaved."""
        self.w.dirty = True
        if hasattr(self.w, "_update_title"):
            self.w._update_title()

    # ---- a result shown by a run -----------------------------------------------------------------------
    def _result_shown(self):
        """ResultsPane.set_result: what the run was made with goes into its meta (its row, its name, the project).
        A new run's result is a new row, named after its run, at the end of the list (the user, 7.12: a run never
        overwrites an earlier analysis). A result shown again (a row clicked, a chain edit) adds none."""
        res = self.res
        r, meta = res.result, res.meta
        if r is None:
            return
        if "analysis" not in meta:
            try:
                meta["analysis"] = analysis_info(self.w, r, meta)
            except Exception:                            # noqa: BLE001 - a row without its details
                meta["analysis"] = {}
        if not self._showing and not any(k["result"] is r for k in res.kept):
            res.keep(r, meta, default_name(meta), visible=False)   # (keptChanged: refresh)
            self.changed()
            return
        self.refresh()

    # ---- user actions -----------------------------------------------------------------------------------
    def _tick(self, key):
        k = self.entry(key)
        if k is not None:
            self.res._show_kept(k, not k["visible"])

    def _renamed(self, key, text):
        k = self.entry(key)
        if k is None:
            return self.refresh()
        old = k["label"]
        self.res.rename_kept(k, text)
        if k["label"] != old:
            self.changed()
        else:
            self.refresh()

    def rename(self, k, name: str):
        """Rename (as the in-place edit does)."""
        self._renamed(self.key(k), name)

    def delete(self, k):
        if k is None:
            return
        self.w.undo.push(_DeleteAnalysis(self, k))

    def show_none(self):
        """No analysis left to show (the last row deleted): the results pane empty, the 3D field closed. The numbering
        goes on (Ctrl+Z brings the row back with its number)."""
        w, res = self.w, self.res
        n = res._kept_n
        res.clear()
        res._kept_n = n
        w.tier1_result = w._result_definition = None
        w._run_inputs = None
        fv = getattr(w, "field", None)
        if fv is not None and fv.mode:
            fv.set_mode(None)
        if hasattr(w, "work"):
            w.work.set_stage(7, None, "waiting")
            w._tier1_steps_reset()

    # ---- the shown analysis ---------------------------------------------------------------------------
    def show_entry(self, k):
        """A row clicked: its result shown with its drive, the window's shown model and settings set to it (the
        out-of-date line, Run, the 3D view), the 3D field drawn again."""
        w, res = self.w, self.res
        if k is None:
            return
        if res.result is k["result"] and w.tier1_result is k["result"]:
            self.refresh()                               # shown already (a click and its selection change)
            self.want_field(k)
            return
        if res.result is not k["result"]:
            meta = {x: v for x, v in k["meta"].items() if x not in ("stale", "stale_edit", "stale_settings", "stale_text")}
            if getattr(w, "doc", None) is not None:
                meta["design"] = str(w.doc.path)
            self._showing = True
            try:
                res.gain = float(k.get("gain", res.gain))
                res.set_result(k["result"], meta)
            finally:
                self._showing = False
        self._adopt(k)
        self.refresh()
        self.want_field(k)

    # ---- a row's FEM field into memory -------------------------------------------------------------------
    def _name(self, k) -> str:
        return k["label"].partition(": ")[2] or k["label"]

    def want_field(self, k):
        """The shown analysis's FEM field in memory, then its model (_field_ready): a field on disk is read at once
        when small, else in the background with the bar (another row shown cancels it)."""
        from ..project import read_field
        w = self.w
        keys = list(_info(k["meta"]).get("fields") or [])
        self._touch(keys)
        if self._reader is not None and self._reader.k is not k:
            self._cancel_read()
        fields = self._fields()
        need = [(x, d) for x in keys if x not in fields for d in [self.on_disk(x)] if d is not None]
        if not need:
            return self._field_ready(k, False)
        if self._reader is not None:                     # (this one loading already)
            return None
        items = [(x, b, e) for x, (b, e) in need]
        if sum(int(e.get("read", 0)) for _x, _b, e in items) < SMALL_LOAD:
            out = {}
            try:
                for x, b, e in items:
                    out[x] = read_field(b, x, e)
            except (OSError, ValueError, KeyError) as ex:
                w.work.message(f"The 3D field of {self._name(k)} could not be read. {type(ex).__name__}: {ex}")
                return None
            return self._loaded(k, out)
        w._t2()
        self._reader = _Reader(k, items, w.tier2_fields)
        w.st_main.setText(f"Loading the 3D field of {self._name(k)}")
        self._bar_on()
        return None

    def _cancel_read(self):
        r, self._reader = self._reader, None
        if r is not None:
            r.cancel()
            if self._saver is None:
                self.bar.setVisible(False)

    def _loaded(self, k, out: dict):
        """Fields read: into the session's fields (the budget kept), then the analysis's model or 3D view."""
        from ..engine.tier2_field import FemField
        w = self.w
        w._t2()
        for x, data in out.items():
            if x not in w.tier2_fields:
                w.tier2_fields[x] = FemField(data)
        self._touch(list(out))
        self.fit_budget()
        self.refresh()
        if self.res.result is k["result"]:
            self._field_ready(k, True)

    def _field_ready(self, k, loaded: bool):
        """The field in memory: an analysis opened with the project gets its model made again (_load_model); one with
        its model has its 3D field drawn again."""
        if k["meta"].get("model") is None:
            return self._load_model(k)
        fv = getattr(self.w, "field", None)
        if loaded and fv is not None and self.res.result is k["result"]:
            fv.result_changed()
        return None

    def _bar_on(self):
        self.bar.setValue(0)
        self.bar.setVisible(True)
        if not self._timer.isActive():
            self._timer.start()

    def _poll(self):
        """The bar and the end of a background load or save."""
        r, s = self._reader, self._saver
        if s is not None:
            self.bar.setValue(int(1000 * min(s.done_b / s.total, 1.0)))
            if s.done:
                self._saved()
        elif r is not None:
            self.bar.setValue(int(1000 * min(r.read / r.total, 1.0)))
        if r is not None and r.done:
            self._reader = None
            if r.error:
                self.w.work.message(f"The 3D field of {self._name(r.k)} could not be read. {r.error}")
            elif not r.cancelled and r.fields is getattr(self.w, "tier2_fields", None):
                self._loaded(r.k, r.out)
            if self._job is None and self.w.st_main.text().startswith("Loading the 3D field"):
                self.w.st_main.setText("Ready")
        if self._reader is None and self._saver is None and self._job is None:
            self.bar.setVisible(False)
            self._timer.stop()

    def loading(self) -> bool:
        """A field or the model of an analysis loading."""
        return self._job is not None or self._reader is not None

    def _bar_job(self, text=None):
        """The bar while an analysis's model is made (B-156): busy until its steps are known, then filled by them
        ("Tier 1 [k/n]: ..."). A field read or a save in the background keeps the bar for itself."""
        import re
        if self._reader is not None or self._saver is not None:
            return
        m = re.match(r"Tier 1 \[(\d+)/(\d+)\]", text or "")
        if m and int(m.group(2)):
            self.bar.setRange(0, 1000)
            self.bar.setValue(int(1000 * int(m.group(1)) / int(m.group(2))))
        elif text is None:
            self.bar.setRange(0, 0)                      # (no known length yet)
        self.bar.setVisible(True)

    def _bar_off(self):
        self.bar.setRange(0, 1000)
        if self._reader is None and self._saver is None and self._job is None:
            self.bar.setVisible(False)
            self._timer.stop()

    # ---- the project file in the background -----------------------------------------------------------------------
    def pack(self, project) -> bool:
        """The project file written (Project._pack): at once, or in the background with the bar above BACKGROUND_SAVE.
        True when in the background (Save, Save as, Open, Run and closing wait for it: wait_saved)."""
        if project.file is None:
            return False
        self.wait_saved()
        if project.size_bytes() <= BACKGROUND_SAVE:
            project._pack()
            self.set_warning(project)
            return False
        self._saver = _Saver(project)
        self.background_saves += 1
        self.w.st_main.setText(f"Saving {project.file.name}")
        self._bar_on()
        return True

    def saving(self) -> bool:
        return self._saver is not None

    def wait_saved(self):
        """A background save finished first (the bar moves meanwhile, clicks wait)."""
        s = self._saver
        while s is not None and not s.done:
            QApplication.processEvents(QEventLoop.ExcludeUserInputEvents, 50)
            s.thread.join(0.05)
        if self._saver is not None:
            self._poll()

    def _saved(self):
        s, self._saver = self._saver, None
        w = self.w
        if s.error:
            w.dirty = True
            if hasattr(w, "_update_title"):
                w._update_title()
            w.work.message(f"Save project failed. {s.error}")
            if not getattr(w, "_no_prompt", False):
                QMessageBox.warning(w, "Save project", f"Save project failed:\n{s.error}")
        else:
            self.set_warning(s.project)
        if w.st_main.text().startswith("Saving "):
            w.st_main.setText("Ready")

    def set_warning(self, project=None):
        """The warning line of a project above LARGE_PROJECT (the user decides what to drop)."""
        p = project if project is not None else getattr(self.w, "project", None)
        try:
            b = p.size_bytes() if p is not None else 0
        except OSError:
            b = 0
        self.ui.set_warning(f"Project {size_text(b)}. Saves and opens take longer. Delete analyses you no longer "
                            "need, or keep their curves only." if b > LARGE_PROJECT else "")
        return b

    # ---- Keep curves only ----------------------------------------------------------------------------------------
    def keep_curves(self, k):
        """Right-click > Keep curves only: the row's FEM field leaves the project at the next save (Ctrl+Z)."""
        if k is None or not _info(k["meta"]).get("fields"):
            return
        self.w.undo.push(_KeepCurves(self, k))

    def _adopt(self, k):
        """The window's shown result is this analysis: tier1_result, its definition, model, key and settings."""
        from ..engine.tier1 import Tier1Settings, geometry_key
        w, meta = self.w, k["meta"]
        info = _info(meta)
        d = meta.get("definition")
        w.tier1_result = k["result"]
        w._result_definition = d.copy() if d is not None else w.definition.copy()
        import copy                                      # B-116: this analysis's run settings; none known (an older
        w._run_inputs = copy.deepcopy(info.get("inputs"))   # save): no "Up to date" note
        w._run_inputs_pending = None
        if info.get("t2"):
            from ..engine.tier2 import Tier2Settings
            w._t2_shown = Tier2Settings.from_dict(info["t2"])
        w._units_cache = None
        m = meta.get("model")
        if m is not None:
            s = Tier1Settings.from_dict(info["t1"]) if info.get("t1") \
                else w._model_settings()
            w.tier1_model, w.run_settings = m, s
            w.tier1_key = geometry_key(w._result_definition, s)
            w._restored_geometry = None
            why = w._stale_reason() if hasattr(w, "_stale_reason") else ""
            if why:                                      # (an edit back to its definition: up to date again, B-162)
                w.mark_out_of_date("Out of date: Run to update", why, stage=False)
            if hasattr(w, "follow_chain"):               # B-219: shown through the current signal chain, no run
                w.follow_chain()
            if not why and hasattr(w, "_t2_mark_stale"):
                w._t2_mark_stale()
        else:
            w.tier1_model = w.tier1_key = None
            w._restored_geometry = str(w.doc.path) if getattr(w, "doc", None) is not None else None
            if hasattr(w, "_restored_follow"):
                w._restored_follow()
            if hasattr(w, "follow_chain"):
                w.follow_chain()
        if hasattr(w, "_refresh") and getattr(w, "doc", None) is not None:
            w._refresh()                                 # the tree: the spaces as this analysis solved them
        fv = getattr(w, "field", None)
        if fv is not None:
            fv.result_changed()

    def show_3d(self, k):
        """Show in 3D: the analysis shown, then its section plot (a Tier 2 analysis with its FEM field) or the
        pressure along the paths."""
        if k is None:
            return
        self.show_entry(k)
        fv = getattr(self.w, "field", None)
        if fv is None:
            return
        if self.loading():
            self.w.st_main.setText("The 3D field of this analysis is loading.")
            return
        fv.set_mode("section" if _info(k["meta"]).get("fields") else "pressure")

    # ---- the model of an analysis opened with the project ----------------------------------------------------
    def _load_model(self, k):
        """An analysis shown without its model (opened with the project) whose FEM field is loaded: the model made
        again from the stored path measurements and FEM results, in the background with the bar, no solve. An analysis
        solved on an earlier definition (B-156, the user's option A, 21.11): its model and its build made from its own
        saved definition, its FEM records found by that definition's keys (_attach_own). Before, only the definition
        as it is now: the section plot of FINAL's analyses 7 and 8, solved before the main space was split, said
        "The section plot needs a Tier 2 result"."""
        w = self.w
        info = _info(k["meta"])
        keys = [x for x in info.get("fields") or [] if x in (getattr(w, "tier2_fields", None) or {})]
        if k["meta"].get("model") is not None or not keys or not info.get("t1") or getattr(w, "doc", None) is None:
            return
        d = k["meta"].get("definition")
        if d is None or getattr(w, "build", None) is None:
            return
        if self._job is not None and self._job["k"] is k:
            return
        self._stop_job()
        from ..engine.tier1 import Tier1Settings
        from .jobs import build_job, tier1_job
        s = Tier1Settings.from_dict(info["t1"])
        own = d.to_json() != w.definition.to_json()      # solved on an earlier definition
        job = tier1_job(w.doc.path, d if own else w.definition, s, parent=w, cache=getattr(w, "extraction_cache", None))
        st = dict(k=k, s=s, job=job, own=own, model=None, build=None, bjob=None)
        if own:                                          # its build: the window's cache, else in a worker beside
            st["build"] = (getattr(w, "_cache", None) or {}).get(d.build_json())   # the model
            if st["build"] is None and d.build_json() == w.definition.build_json():
                st["build"] = w.build                    # (models or stuffing changed: the same build)
            if st["build"] is None:
                st["bjob"] = build_job(w.doc.path, d, parent=w)
                st["bjob"].finished.connect(lambda b, st=st: self._part_done(st, build=b))
                st["bjob"].failed.connect(lambda t, st=st: self._model_failed(st, t))
        self._job = st
        job.progress.connect(lambda t, st=st: self._job is st and self._bar_job(t))
        job.finished.connect(lambda m, st=st: self._part_done(st, model=m))
        job.failed.connect(lambda t, st=st: self._model_failed(st, t))
        job.start()
        if st["bjob"] is not None:
            st["bjob"].start()
        w.st_main.setText(f"Loading the 3D field of {self._name(k)}")
        self._bar_job()

    def stop(self):
        """Closing, a new project: the model being made and the field being read stopped, a save finished."""
        self._stop_job()
        self._cancel_read()
        self.wait_saved()

    def _stop_job(self):
        st, self._job = self._job, None
        if st is not None:
            for job in (st["job"], st["bjob"]):
                try:
                    if job is not None:
                        job.cancel()
                except Exception:                        # noqa: BLE001 - already ended
                    pass
            self._bar_off()

    def _model_failed(self, st, text=""):
        if self._job is st:
            self._stop_job()
            self.w.st_main.setText("The 3D field of this analysis needs a run.")
            if st["own"] and text:                       # (its own definition no longer builds on this geometry)
                self.w.work.message(f"The 3D field of {self._name(st['k'])} could not be loaded. {text}")

    def _part_done(self, st, model=None, build=None):
        """The model or the build of an analysis's own definition ready: both there, the model is attached."""
        if self._job is not st:
            return
        if model is not None:
            st["model"] = model
        if build is not None:
            st["build"] = build
            cache_put = getattr(self.w, "_cache_put", None)
            if cache_put is not None:                    # (a second click needs no build)
                cache_put(st["k"]["meta"]["definition"].build_json(), build)
        if st["model"] is None or (st["own"] and st["build"] is None):
            return
        self._job = None
        self._bar_off()
        self._model_made(st["k"], st["s"], st["model"], st if st["own"] else None)

    def _attach_own(self, m, d, b):
        """B-156: the stored FEM records of an analysis solved on an earlier definition `d` (its build `b`) on its
        model, found by that definition's keys: its Tier 2 groups and openings from its model and `d`, the keys as the
        run computed them (window._t2_job_list with `b` as the build). No Log line: the analysis says what it is."""
        from ..engine import tier2 as T2
        w = self.w
        roles = d.surface_roles()
        regs = {n: r.surfaces for n, r in m.regions.items()}
        groups, reasons = [], {}
        for g in T2.groups(regs, T2.model_kinds(m), set(m.drivers), T2.cap_walls(roles)):
            terms = [t["surface"] for t in T2.group_terminals(m, g, roles)]
            if not terms:
                reasons[g] = T2.NO_OPENING
                continue
            groups.append((g, [sorted(regs[n]) for n in g], sum(m.regions[n].volume for n in g), terms))
        ri = getattr(m, "run_info", None) or {}
        whole = ri.get("tier2_rule") == "whole"
        dd = T2.whole_interior_definition(b, d) if whole else d
        before = w.build
        w.build = b                                      # (the keys need the build of that definition: cuts,
        try:                                             # pistons; nothing else runs meanwhile)
            jobs = w._t2_job_list(groups, w._t2_range(m), w._t2_shown_settings(), rule="whole" if whole else "space",
                                  definition=dd)
        finally:
            w.build = before
        records = {}
        m.tier2_keys = {}
        for j in jobs:
            records[j["group"]] = w.tier2_cache.get(j["key"])
            m.tier2_keys[j["group"]] = j["key"]
            if records[j["group"]] is None:
                reasons[j["group"]] = "not stored"
        T2.attach(m, records, reasons)
        return m.tier2_keys

    def _attach_saved(self, m, info, d) -> bool:
        """Groups of the model without a record: the record of one of the analysis's own field keys with the same
        openings (FINAL's analysis 9, 21.11: solved with the direct solver before B-142 put the solver in the key, so
        the key computed now differs from the one it was stored under). True when one was found."""
        from ..engine import tier2 as T2
        st = getattr(m, "tier2", None)
        if st is None:
            return False
        cache = getattr(self.w, "tier2_cache", None) or {}
        roles = d.surface_roles()
        records, keys = dict(st.records), dict(getattr(m, "tier2_keys", None) or {})
        found = False
        for g, rec in list(records.items()):
            if rec is not None:
                continue
            terms = [t["surface"] for t in T2.group_terminals(m, g, roles)]
            for x in info.get("fields") or []:
                r = cache.get(x)
                if r is not None and list(r.get("terminals") or []) == terms and x not in keys.values():
                    records[g], keys[g], found = r, x, True
                    break
        if found:
            m.tier2_keys = keys
            T2.attach(m, records, {g: t for g, t in st.reasons.items() if records.get(g) is None})
        return found

    def _model_made(self, k, s, m, own=None):
        w = self.w
        if self.res.result is not k["result"] or getattr(w, "tier1_model", None) is not None:
            return                                       # another result shown, or a run made the model meanwhile
        info = _info(k["meta"])
        before = getattr(w, "_t2_shown", None)
        if info.get("t2"):
            from ..engine.tier2 import Tier2Settings
            w._t2_shown = Tier2Settings.from_dict(info["t2"])
        try:
            if own is not None:                          # B-156: by its own definition's keys
                self._attach_own(m, k["meta"]["definition"], own["build"])
            else:
                w._tier2_attach(m)                       # the stored FEM results on the model (no FEM solved)
            self._attach_saved(m, info, k["meta"].get("definition") or w.definition)   # (keys of an older build)
            m.network(k["meta"].get("definition") or w.definition)   # its openings and end masses (the field)
        except Exception as ex:                          # noqa: BLE001 - the curves stay; the 3D field says so
            w._t2_shown = before
            w.work.message(f"The 3D field of {k['label']} could not be loaded. {type(ex).__name__}: {ex}")
            w.st_main.setText("Ready")
            return
        for x, v in getattr(m, "extractions", {}).items():
            w.extraction_cache.pop(x, None)
            w.extraction_cache[x] = v
        k["meta"]["model"] = m
        self.res.meta["model"] = m
        self._adopt(k)
        self.res.model_ready()                           # B-347: the Line tab's list with the model (filled before it)
        w.st_main.setText("Ready")

    # ---- the project file ------------------------------------------------------------------------------------
    def field_keys(self) -> set:
        """The FEM fields kept with the project: those of the FIELD_ROWS newest rows with a field, the shown row and the
        up-to-date ones. Every row keeps its curves (7.12: every run is a row, so the fields of all of them would make
        the project grow with each Tier 2 run)."""
        rows = self.rows()
        flds = lambda k: list(_info(k["meta"]).get("fields") or [])   # noqa: E731
        keep = [k for k in rows if flds(k)][-FIELD_ROWS:] + list(self.ticks()[0].values())
        sh = self.shown_entry()
        if sh is not None:
            keep.append(sh)
        return {x for k in keep for x in flds(k)}

    def _drop_old_fields(self, keys: set) -> list:
        """Rows whose 3D field the project no longer keeps (field_keys): their curves only from this save on. Returns
        their numbers."""
        out = []
        for k in self.rows():
            info = _info(k["meta"])
            fl = list(info.get("fields") or [])
            if fl and any(x not in keys for x in fl):
                info["fields"] = [x for x in fl if x in keys]
                out.append(k["label"].partition(": ")[0])
        return out

    def to_project(self, project):
        """Before Save: the stored FEM results of the kept fields moved to the newest place (the project keeps the
        newest), the fields written into the project's folder. An older row's field left out (field_keys): one Log
        line names those rows."""
        w = self.w
        keys = self.field_keys()
        old = self._drop_old_fields(keys)
        if old:
            from .panes import count
            nums = old[0] if len(old) == 1 else ", ".join(old[:-1]) + " and " + old[-1]
            w.work.message(f"{'Analysis' if len(old) == 1 else 'Analyses'} {nums} keep{'s' if len(old) == 1 else ''} "
                           f"curves only. The project keeps the 3D fields of the {count(FIELD_ROWS, 'newest analysis', 'newest analyses')}, "
                           "the shown one and the ones up to date.")
        cache = getattr(w, "tier2_cache", None) or {}
        for x in [x for x in cache if x in keys]:
            cache[x] = cache.pop(x)
        from ..project import copy_field, field_index
        fields, pdir = self._fields(), project.fields_dir
        on = field_index(pdir)
        data = {}
        for x in sorted(keys):                           # on disk already: kept as it is (no second write)
            if x in on or (self._spill is not None and copy_field(self._spill, pdir, x)):
                data[x] = None
            elif x in fields and fields[x].U is not None:
                data[x] = fields[x].data
        skipped = project.save_fields(data)
        skipped.update({x: "it is no longer in memory or on disk" for x in keys if x not in data})   # (was silent)
        names = {x: k["label"] for k in self.res.kept for x in (_info(k["meta"]).get("fields") or [])}
        for x, why in skipped.items():
            w.work.message(f"The FEM field of {names.get(x, 'the shown result')} is not saved with the project. "
                           f"Reason: {why}.")
        if skipped:                                      # the rows say what the project holds: their icon and tooltip
            for meta in [k["meta"] for k in self.res.kept] + [self.res.meta]:
                info = _info(meta)
                if info.get("fields"):
                    info["fields"] = [x for x in info["fields"] if x not in skipped]
        if skipped or old:
            self.refresh()

    def from_project(self, project):
        """After Open: the rows and their curves, no field read. The shown analysis's field then loads as on a click
        (its model made again), so its 3D field follows without a run (B-099). A large project: the warning line,
        and the Log says how long the open took."""
        w = self.w
        self._cancel_read()
        self._spill, self._used = None, {}
        self.refresh()
        b = self.set_warning(project)
        if b > LARGE_PROJECT:
            w.work.message(f"Project {size_text(b)} opened in {project.opened_s:.1f} s.")
        sh = self.shown_entry()
        if sh is not None:
            QTimer.singleShot(0, lambda: self.want_field(sh) if self.shown_entry() is sh else None)

    def reset(self):
        """A new model or project."""
        self.stop()
        self.refresh()
