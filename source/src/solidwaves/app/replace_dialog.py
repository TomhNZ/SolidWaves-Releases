"""File > Replace geometry: the Review box. One row per surface and brace: what was found on the new STEP and how
it changed; a row where two candidates fit equally offers both. Selecting a row shows the old place (red) and the
new one (accent) in the 3D view. Replace applies it as one undo step."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6.QtGui import QBrush, QColor
from PySide6.QtWidgets import (QAbstractItemView, QComboBox, QDialog, QDialogButtonBox, QHBoxLayout, QHeaderView,
                               QLabel, QTableWidget, QTableWidgetItem, QVBoxLayout)

from . import theme
from .dialog_base import place

STATUS_TIP = {
    "same": "Found where it was",
    "moved": "Found nearby, the same size",
    "resized": "Found nearby, larger or smaller",
    "choose": "Two places fit about equally well: pick one",
    "not found": "Kept with its old values: pick it again in its tool after Replace",
    "kept": "Unchanged: it did not build before the change either",
}
OLD_COL, NEW_COL = (0.92, 0.30, 0.30), (0.25, 0.62, 1.0)


def _colour(status: str) -> str:
    return {"same": theme.OK, "moved": theme.ACC, "resized": theme.ACC, "choose": theme.WARN,
            "not found": theme.ERR}.get(status, theme.TXT2)


def _disc(place: dict, n: int = 40) -> dict:
    """A flat disc of the surface's area at its centre: a mark for the old or new place."""
    c, nv = np.asarray(place["centre"], float), np.asarray(place["normal"], float)
    nv = nv / (np.linalg.norm(nv) or 1.0)
    a = np.cross(nv, [1.0, 0, 0] if abs(nv[0]) < 0.9 else [0, 1.0, 0])
    a /= np.linalg.norm(a)
    b = np.cross(nv, a)
    r = np.sqrt(max(place["area"], 1e-8) / np.pi)
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    pts = np.vstack([c, c + r * (np.outer(np.cos(t), a) + np.outer(np.sin(t), b))])
    tri = np.array([[0, 1 + k, 1 + (k + 1) % n] for k in range(n)])
    return dict(points=pts, triangles=tri)


class ReplaceDialog(QDialog):
    def __init__(self, window, old_path, new_path, definition, rows, names=None):
        super().__init__(window)
        self.w, self.definition, self.rows = window, definition, rows
        self.new_path = Path(new_path)
        self.setWindowTitle("Replace geometry")
        place(self, "replace")
        v = QVBoxLayout(self)
        head = QHBoxLayout()
        a, b = names or (Path(old_path).name, self.new_path.name)       # a healed export: named by the export
        files = QLabel(f"<b>{a}</b> → <b>{b}</b>")
        files.setToolTip(f"{old_path}\n→ {new_path}")
        head.addWidget(files, 1)
        counts = {}
        for r in rows:
            counts[r.status] = counts.get(r.status, 0) + 1
        order = ("same", "moved", "resized", "choose", "not found", "kept")
        summary = QLabel(" · ".join(f"<span style='color:{_colour(s)}'>{counts[s]} {s}</span>" for s in order
                                    if counts.get(s)))
        head.addWidget(summary)
        v.addLayout(head)
        t = QTableWidget(len(rows), 3)
        t.setHorizontalHeaderLabels(["Element", "Status", "Change"])
        t.verticalHeader().setVisible(False)
        t.setSelectionBehavior(QAbstractItemView.SelectRows)
        t.setSelectionMode(QAbstractItemView.SingleSelection)
        t.setEditTriggers(QAbstractItemView.NoEditTriggers)
        hh = t.horizontalHeader()
        hh.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        hh.setSectionResizeMode(1, QHeaderView.ResizeToContents)
        hh.setSectionResizeMode(2, QHeaderView.Stretch)
        t.verticalHeader().setDefaultSectionSize(26)
        self.combos = {}
        for i, r in enumerate(rows):
            name = r.element + (f" {r.part}" if r.part else "")
            it = QTableWidgetItem(name)
            it.setToolTip(name)
            t.setItem(i, 0, it)
            st = QTableWidgetItem(r.status)
            st.setForeground(QBrush(QColor(_colour(r.status))))
            st.setToolTip(STATUS_TIP.get(r.status, ""))
            t.setItem(i, 1, st)
            if r.options:
                cb = QComboBox()
                for k, (label, _p, _pl) in enumerate(r.options):
                    cb.addItem(f"{k + 1}: {label}")
                cb.setToolTip("Candidates, best first. The 3D view shows the one chosen.")
                cb.currentIndexChanged.connect(lambda k, i=i: self._choose(i, k))
                t.setCellWidget(i, 2, cb)
                self.combos[i] = cb
            else:
                dt = QTableWidgetItem(r.detail)
                dt.setToolTip(getattr(r, "tip", "") or r.detail)
                t.setItem(i, 2, dt)
        t.itemSelectionChanged.connect(self._show)
        self.table = t
        v.addWidget(t, 1)
        key = QLabel("The 3D view shows the selected row's place "
                     f"<span style='color:rgb({int(OLD_COL[0] * 255)},{int(OLD_COL[1] * 255)},{int(OLD_COL[2] * 255)})'>"
                     f"■ before</span> and <span style='color:rgb({int(NEW_COL[0] * 255)},{int(NEW_COL[1] * 255)},"
                     f"{int(NEW_COL[2] * 255)})'>■ after</span>")
        key.setStyleSheet(f"color:{theme.TXT2};")
        v.addWidget(key)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.button(QDialogButtonBox.Ok).setText("Replace")
        bb.button(QDialogButtonBox.Ok).setToolTip("Loads the new STEP in one undo step. The current result "
                                                 "stays in Compare.")
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        self.buttons = bb
        v.addWidget(bb)
        self.finished.connect(lambda _: self._clear_view())
        self.resize(640, min(160 + 26 * len(rows), 560))

    def _choose(self, i, k):
        from ..engine.rebind import apply_choice
        apply_choice(self.definition, self.rows[i], k)
        self._show()

    def _show(self):
        sel = self.table.selectionModel().selectedRows()
        if not sel or self.w.view is None:
            self._clear_view()
            return
        r = self.rows[sel[0].row()]
        marks = [(_disc(place), col) for place, col in ((r.old, OLD_COL), (r.new, NEW_COL)) if place is not None]
        self.w.view.show_marks(marks)                    # the colours say which is which (the key under the table)

    def _clear_view(self):
        try:
            self.w.view.show_marks([])
            self.w.view.show_labels([])
        except RuntimeError:                             # the window is closing
            pass
