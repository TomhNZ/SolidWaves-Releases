"""Assembly healing in the window: the dialog an import opens when the assembly has open joints between its bodies
(glue limit, screw-hole limit, through-holes, bodies to leave out, preview in the 3D view), and the marks the dialog
and the tree's Healing node draw. The work itself is engine.healing's, run in a worker process (app.jobs)."""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QGridLayout,
    QGroupBox,
    QHeaderView,
    QLabel,
    QProgressBar,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
)

from . import errors
from ..engine.healing import HealSettings, fills, fingerprint, same_body
from . import theme
from .dialog_base import _note, _spin

GLUE = (0.16, 0.78, 0.40)                    # joints to glue
FILL = (0.20, 0.60, 1.00)                    # holes to fill
OPEN = (0.95, 0.30, 0.25)                    # joints and holes left open
BODY = (1.00, 0.62, 0.10)                    # the body chosen in a list
GONE = (0.55, 0.57, 0.62)                    # bodies left out
SETTLE_MS = 200                              # the preview redrawn once the limits stop changing


def _rgb(c) -> str:
    return f"rgb({int(c[0] * 255)},{int(c[1] * 255)},{int(c[2] * 255)})"


# ---- texts ------------------------------------------------------------------------------------------------------
def body_name(n) -> str:
    return f"Body {int(n)}"


def volume_text(mm3: float) -> str:
    v = float(mm3) * 1e-6
    return f"{v:.2f} L" if v >= 0.01 else f"{float(mm3) * 1e-3:.1f} cm³"


def size_text(size) -> str:
    return " × ".join(f"{float(x):.0f}" for x in size) + " mm"


def gap_groups(joints) -> list[tuple[float, int]]:
    """(gap mm, count) of the joints, smallest gap first."""
    out: dict = {}
    for j in joints:
        g = round(float(j["gap"]), 2)
        out[g] = out.get(g, 0) + 1
    return sorted(out.items())


def gaps_text(joints, most: int = 5) -> str:
    """'0.5 mm × 8, 0.25 mm × 4'; with more sizes than `most`, the count and the range: '48 joints of 1.12-2.95 mm'.
    B-380: the commonest three and "and 18 other sizes" after it were excessive (the user, 8.12)."""
    gs = gap_groups(joints)
    if len(gs) <= most:
        return ", ".join(f"{g:g} mm × {n}" for g, n in gs)
    return f"{len(joints)} joints of {gs[0][0]:g}-{gs[-1][0]:g} mm"


def holes_text(holes) -> str:
    """'Ø8 mm × 3, Ø4 mm × 2' (a slot counted with its width)."""
    out: dict = {}
    for h in holes:
        d = round(float(h["diameter"]), 1)
        out[d] = out.get(d, 0) + 1
    return ", ".join(f"Ø{d:g} mm × {n}" for d, n in sorted(out.items(), reverse=True))


def joint_text(j) -> str:
    a = " – ".join(body_name(b) for b in j["bodies"])
    if j.get("kind") == "edge":
        return f"{float(j['gap']):g} mm along an edge, {float(j.get('length', 0)):.0f} mm · {a}"
    return f"{float(j['gap']):g} mm · {a}"


def hole_text(h) -> str:
    kind = ("frame screw hole" if h.get("frame") else "through to the outside" if h.get("outside")
            else "through" if h.get("through") else "dead end")
    shape = (f"slot {float(h['diameter']):g} × {float(h['length']):g} mm" if h.get("kind") == "slot"
             else f"Ø{float(h['diameter']):g} mm")
    return f"{shape} {kind}, {float(h['depth']):g} mm deep · {body_name(h['body'])}"


# ---- marks in the 3D view (meshes in m) -------------------------------------------------------------------------
_BOX_TRIS = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6],
                      [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])


def _prism(p0, u, v, w) -> dict:
    """The box p0 + [0,1] u + [0,1] v + [0,1] w (mm) as a mesh in m."""
    p0, u, v, w = (np.asarray(x, float) for x in (p0, u, v, w))
    P = np.array([p0 + i * u + j * v + k * w for i in (0, 1) for j in (0, 1) for k in (0, 1)])
    return dict(points=P * 1e-3, triangles=_BOX_TRIS.copy())


def _perp(d) -> tuple[np.ndarray, np.ndarray]:
    d = np.asarray(d, float) / (np.linalg.norm(d) or 1.0)
    a = np.cross(d, [1.0, 0, 0] if abs(d[0]) < 0.9 else [0, 1.0, 0])
    a /= np.linalg.norm(a)
    return a, np.cross(d, a)


def _cylinder(centre, axis, r, h, n: int = 24) -> dict:
    c, ax = np.asarray(centre, float), np.asarray(axis, float)
    ax = ax / (np.linalg.norm(ax) or 1.0)
    a, b = _perp(ax)
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ring = r * (np.outer(np.cos(t), a) + np.outer(np.sin(t), b))
    bot, top = c - ax * h / 2 + ring, c + ax * h / 2 + ring
    P = np.vstack([bot, top, [c - ax * h / 2], [c + ax * h / 2]])
    k = np.arange(n)
    k1 = (k + 1) % n
    tris = np.vstack([np.c_[k, k1, n + k1], np.c_[k, n + k1, n + k], np.c_[np.full(n, 2 * n), k1, k],
                      np.c_[np.full(n, 2 * n + 1), n + k, n + k1]])
    return dict(points=P * 1e-3, triangles=tris)


def visible_size(doc) -> float:
    """Smallest mark size (mm) that reads in the view: 0.3 % of the model's diagonal, at least 1 mm."""
    if doc is None:
        return 1.0
    return max(1.0, 0.003 * float(np.linalg.norm(np.asarray(doc.size)) * 1e3))


def joint_mesh(j, vis: float) -> dict:
    """A joint as a thin slab (face joint: the overlap, at least `vis` thick) or a square rod (edge joint)."""
    g = float(j.get("gap", 0.0))
    if j.get("outline"):
        c = np.asarray(j["outline"], float)
        n = np.asarray(j.get("normal", [0, 0, 1]), float)
        n = n / (np.linalg.norm(n) or 1.0)
        h = max(g / 2, vis / 2)
        return _prism(c[0] - h * n, c[1] - c[0], c[3] - c[0], 2 * h * n)
    if j.get("ends"):
        p0, p1 = (np.asarray(x, float) for x in j["ends"])
        a, b = _perp(p1 - p0)
        r = max(g, vis / 2)
        return _prism(p0 - r * a - r * b, p1 - p0, 2 * r * a, 2 * r * b)
    c = np.asarray(j["centre"], float)
    return _prism(c - vis, [2 * vis, 0, 0], [0, 2 * vis, 0], [0, 0, 2 * vis])


def hole_mesh(h, vis: float) -> dict:
    return _cylinder(h["centre"], h["axis"], max(float(h["diameter"]) / 2, vis / 2), max(float(h["depth"]), vis))


def body_box(b) -> dict:
    c, s = np.asarray(b["centre"], float), np.asarray(b["size"], float)
    lo = c - s / 2
    return _prism(lo, [s[0], 0, 0], [0, s[1], 0], [0, 0, s[2]])


def body_mesh(doc, b) -> dict:
    """The body's faces in the model shown (faces inside its box, 0.1 mm), else its box."""
    if doc is not None and b.get("size") is not None:
        c, s = np.asarray(b["centre"], float), np.asarray(b["size"], float)
        lo, hi = (c - s / 2 - 0.1) * 1e-3, (c + s / 2 + 0.1) * 1e-3
        tags = [t for t, f in doc.faces.items() if np.all(f.bbox[:3] >= lo) and np.all(f.bbox[3:] <= hi)]
        d = doc.display
        if tags and d is not None:
            m = np.isin(d["face"], tags)
            if m.any():
                return dict(points=np.asarray(d["points"], float), triangles=np.asarray(d["triangles"])[m])
    return body_box(b)


# ---- the dialog -------------------------------------------------------------------------------------------------
class FlatTree(QTreeWidget):
    """A list as tall as its rows, without a scroll bar of its own: the tool pane's page scrolls (P15: a list
    scrolling inside the scrolled pane)."""

    def __init__(self, *a):
        super().__init__(*a)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setSizeAdjustPolicy(QAbstractItemView.AdjustIgnored)

    def _rows_height(self) -> int:
        n = self.topLevelItemCount()
        row = max(self.sizeHintForRow(0), self.fontMetrics().height() + 4) if n else 0
        head = self.header().sizeHint().height() if not self.isHeaderHidden() else 0
        return head + n * row + 2 * self.frameWidth() + 2

    def sizeHint(self):
        sz = super().sizeHint()
        sz.setHeight(self._rows_height())
        return sz

    def minimumSizeHint(self):
        sz = super().minimumSizeHint()
        sz.setHeight(self._rows_height())
        return sz

    def wheelEvent(self, ev):                            # nothing to scroll here: the page takes the wheel
        ev.ignore()


class HealingDialog(QDialog):
    """Healing of an assembly (a docked tool): joints between different bodies glued up to a gap, dead-end, frame
    screw and outside holes filled up to a diameter (holes between two inner spaces too when ticked), bodies left
    out. The 3D view previews it while the tool is open, redrawn once a limit stops changing. OK asks the window to
    heal (healRequested); the tool stays open with the progress until the healed solid is in. A failure is shown at
    the top of the panel, scrolled into view."""
    healRequested = Signal(object)                       # HealSettings

    def __init__(self, window, report: dict, settings: HealSettings | None = None, assembly=None):
        super().__init__(window)
        self.w, self.report, self.assembly = window, report, assembly
        s = settings or HealSettings()
        self.bodies = list(report.get("bodies", []))
        self.joints = list(report.get("joints", []))
        self.holes = list(report.get("holes", []))
        nb, nj = len(self.bodies), len(self.joints)
        self.setWindowTitle(f"Assembly: {nb} bod{'y' if nb == 1 else 'ies'}, {nj} gap{'s' if nj != 1 else ''}")
        self.vis = visible_size(getattr(window, "doc", None))
        v = QVBoxLayout(self)
        self.error = _note("")                           # a failure: at the top, where it is seen (VM 08.11 P14)
        self.error.setStyleSheet(f"color:{theme.ERR};")
        self.error.setVisible(False)
        v.addWidget(self.error)
        v.addWidget(_note("Open joints between the bodies let the air through. Healing makes one closed solid. "
                          "The STEP file is not changed."))
        # joints
        g = QGroupBox("Glue joints")
        gl = QGridLayout(g)
        gl.addWidget(QLabel("Up to"), 0, 0)
        self.glue = _spin(float(s.glue_max), 0.0, 3.0, 2, " mm", 0.05)
        self.glue.setToolTip("Joints between different bodies up to this gap are glued")
        gl.addWidget(self.glue, 0, 1)
        gl.setColumnStretch(2, 1)
        self.glue_found = QLabel("")
        self.glue_found.setWordWrap(True)
        gl.addWidget(self.glue_found, 1, 0, 1, 3)
        self.glue_open = QLabel("")
        self.glue_open.setWordWrap(True)
        self.glue_open.setStyleSheet(f"color:{theme.WARN};")
        gl.addWidget(self.glue_open, 2, 0, 1, 3)
        v.addWidget(g)
        # holes
        g = QGroupBox("Fill screw holes")
        gl = QGridLayout(g)
        gl.addWidget(QLabel("Up to Ø"), 0, 0)
        self.hole = _spin(float(s.hole_max), 0.0, 30.0, 1, " mm", 1.0)
        self.hole.setToolTip("Dead-end holes, frame screw holes and holes to the outside up to this diameter filled")
        gl.addWidget(self.hole, 0, 1)
        gl.setColumnStretch(2, 1)
        self.through = QCheckBox("Fill through-holes too")
        self.through.setChecked(bool(s.fill_through))
        self.through.setToolTip("Also fills holes between two inner air spaces. Holes to the outside are always filled.")
        gl.addWidget(self.through, 1, 0, 1, 3)
        self.hole_found = QLabel("")
        self.hole_found.setWordWrap(True)
        gl.addWidget(self.hole_found, 2, 0, 1, 3)
        self.hole_frame = QLabel("")
        self.hole_frame.setWordWrap(True)
        gl.addWidget(self.hole_frame, 3, 0, 1, 3)
        self.hole_open = QLabel("")
        self.hole_open.setWordWrap(True)
        self.hole_open.setStyleSheet(f"color:{theme.WARN};")
        gl.addWidget(self.hole_open, 4, 0, 1, 3)
        v.addWidget(g)
        # bodies
        g = QGroupBox("Leave out bodies")
        gl = QVBoxLayout(g)
        t = FlatTree()
        t.setColumnCount(3)
        t.setHeaderLabels(["Body", "Volume", "Size"])
        t.setRootIsDecorated(False)
        t.setSelectionMode(QAbstractItemView.SingleSelection)
        t.setToolTip("Ticked bodies are left out. The selected body shows in the 3D view.")
        hh = t.header()
        hh.setStretchLastSection(True)
        hh.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        hh.setSectionResizeMode(1, QHeaderView.ResizeToContents)
        out = list(s.leave_out)
        self.body_items = []
        for b in self.bodies:
            it = QTreeWidgetItem(t, [body_name(b["body"]), volume_text(b["volume"]), size_text(b["size"])])
            it.setFlags(it.flags() | Qt.ItemIsUserCheckable)
            it.setCheckState(0, Qt.Checked if any(same_body(fp, b) for fp in out) else Qt.Unchecked)
            it.setData(0, Qt.UserRole, int(b["body"]))
            self.body_items.append(it)
        t.updateGeometry()                               # every row shown: the list's height follows them
        t.itemChanged.connect(lambda *_: self._changed())
        t.itemSelectionChanged.connect(self.preview)
        self.body_list = t
        gl.addWidget(t)
        self.body_note = QLabel("Every body is left out. Keep at least one.")
        self.body_note.setStyleSheet(f"color:{theme.WARN};")
        self.body_note.setVisible(False)
        gl.addWidget(self.body_note)
        v.addWidget(g)
        key = QLabel(f"<span style='color:{_rgb(GLUE)}'>■</span> glue &nbsp; <span style='color:{_rgb(FILL)}'>■</span>"
                     f" fill &nbsp; <span style='color:{_rgb(OPEN)}'>■</span> left open &nbsp; "
                     f"<span style='color:{_rgb(GONE)}'>■</span> left out")
        key.setToolTip("The preview in the 3D view, drawn through the cabinet")
        v.addWidget(key)
        self.progress_text = QLabel("")
        self.progress_text.setWordWrap(True)
        self.bar = QProgressBar()
        self.bar.setRange(0, 0)
        self.bar.setTextVisible(False)
        self.bar.setFixedHeight(12)
        for wdg in (self.progress_text, self.bar):
            wdg.setVisible(False)
            v.addWidget(wdg)
        v.addStretch(1)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.button(QDialogButtonBox.Ok).setToolTip("Heal in the background and load the healed solid")
        bb.button(QDialogButtonBox.Cancel).setToolTip("Keep the assembly as imported")
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        self.buttons = bb
        v.addWidget(bb)
        self._settle = QTimer(self)                      # limit edits (arrow keys, the wheel): one redraw at the end
        self._settle.setSingleShot(True)
        self._settle.setInterval(SETTLE_MS)
        self._settle.timeout.connect(self.preview)
        self.glue.valueChanged.connect(lambda _=0.0: self._changed(settle=True))
        self.hole.valueChanged.connect(lambda _=0.0: self._changed(settle=True))
        self.through.toggled.connect(lambda _=False: self._changed())
        self.finished.connect(lambda _: (self._settle.stop(), self._clear_view()))
        self.running = False
        self._changed()

    # ---- what the settings do --------------------------------------------------------------------------------
    def left_out(self) -> set:
        return {it.data(0, Qt.UserRole) for it in self.body_items if it.checkState(0) == Qt.Checked}

    def settings(self) -> HealSettings:
        out = self.left_out()
        return HealSettings(glue_max=float(self.glue.value()), hole_max=float(self.hole.value()),
                            leave_out=[fingerprint(b["volume"], b["centre"]) for b in self.bodies if b["body"] in out],
                            fill_through=self.through.isChecked())

    def plan(self) -> dict:
        """What OK would do with the settings shown: joints to glue / left open, holes to fill / left open, bodies
        left out (rows of the check report)."""
        out = self.left_out()
        s = self.settings()
        js = [j for j in self.joints if not out & set(j["bodies"])]
        hs = [h for h in self.holes if h["body"] not in out]
        fill = [h for h in hs if fills(h, s)]
        return dict(glue=[j for j in js if float(j["gap"]) <= s.glue_max + 1e-9],
                    open=[j for j in js if float(j["gap"]) > s.glue_max + 1e-9],
                    fill=fill, holes_open=[h for h in hs if not any(h is f for f in fill)],
                    left_out=[b for b in self.bodies if b["body"] in out])

    def _changed(self, *_, settle: bool = False):
        """The texts follow the settings at once; the 3D preview at once, or once the limits stop changing (settle)."""
        p = self.plan()
        self.glue_found.setText(f"Found: {gaps_text(p['glue'] + p['open'])}" if p["glue"] or p["open"] else
                                "No open joints between the bodies kept")
        self.glue_open.setText(f"Left open, above the limit: {gaps_text(p['open'])}" if p["open"] else "")
        self.glue_open.setVisible(bool(p["open"]))
        frame = [h for h in p["fill"] if h.get("frame")]
        out = [h for h in p["fill"] if h.get("outside") and not h.get("frame")]
        rest = [h for h in p["fill"] if not h.get("frame") and not h.get("outside")]
        self.hole_found.setText(f"Filled: {holes_text(rest)}" if rest else
                                ("No other holes to fill" if frame or out else "No holes to fill"))
        more = ([f"Frame screw holes round the cut-outs filled: {holes_text(frame)}"] if frame else []) + \
            ([f"Leaks to the outside filled: {holes_text(out)}"] if out else [])
        self.hole_frame.setText("\n".join(more))
        self.hole_frame.setVisible(bool(more))
        hmax = float(self.hole.value())
        big = [h for h in p["holes_open"] if float(h["diameter"]) > hmax + 1e-6]
        through = [h for h in p["holes_open"] if float(h["diameter"]) <= hmax + 1e-6]
        lines = []
        if through:
            lines.append(f"Through-holes left open: {holes_text(through)}. "
                         f"{'It joins' if len(through) == 1 else 'They join'} two inner air spaces")
        if big:
            lines.append(f"Left open, above the limit: {holes_text(big)}")
        self.hole_open.setText("\n".join(lines))
        self.hole_open.setVisible(bool(lines))
        self.body_note.setVisible(self._all_left_out())
        self._ok_state()
        if settle:
            self._settle.start()                         # restarted by each step: one redraw when they stop
        else:
            self._settle.stop()
            self.preview()

    def _all_left_out(self) -> bool:
        return bool(self.body_items) and len(self.left_out()) == len(self.body_items)

    def _ok_state(self):
        """OK only while nothing runs and at least one body is kept."""
        ok = self.buttons.button(QDialogButtonBox.Ok)
        none = self._all_left_out()
        ok.setEnabled(not self.running and not none)
        ok.setToolTip("Keep at least one body" if none else "Heal in the background and load the healed solid")

    def preview(self):
        """The plan in the 3D view: joints to glue, holes to fill, what stays open, bodies left out, the body
        selected in the list."""
        self._settle.stop()                              # drawn now: no redraw pending
        if self.w is None or getattr(self.w, "view", None) is None:
            return
        p, vis, doc = self.plan(), self.vis, getattr(self.w, "doc", None)
        items = [(body_mesh(doc, b), GONE, 0.35) for b in p["left_out"]]
        items += [(joint_mesh(j, vis), GLUE, 0.9) for j in p["glue"]]
        items += [(joint_mesh(j, vis), OPEN, 0.9) for j in p["open"]]
        items += [(hole_mesh(h, vis), FILL, 0.9) for h in p["fill"]]
        items += [(hole_mesh(h, vis), OPEN, 0.9) for h in p["holes_open"]]
        sel = self.body_list.selectedItems()
        if sel:
            n = sel[0].data(0, Qt.UserRole)
            b = next((b for b in self.bodies if b["body"] == n), None)
            if b is not None:
                items.append((body_mesh(doc, b), BODY, 0.55))
        try:
            self.w.view.show_heal(items)
        except RuntimeError:                             # the window is closing
            pass

    def _clear_view(self):
        try:
            self.w.view.show_heal([])
        except (RuntimeError, AttributeError):
            pass

    # ---- OK: heal in the background ---------------------------------------------------------------------------
    def accept(self):
        if self.running or self._all_left_out():
            return
        self.error.setVisible(False)
        self.set_running(True, "Healing: starting")
        self.healRequested.emit(self.settings())

    def set_running(self, on: bool, text: str = ""):
        self.running = on
        for wdg in (self.glue, self.hole, self.through, self.body_list):
            wdg.setEnabled(not on)
        self._ok_state()
        self.progress_text.setText(text)
        self.progress_text.setVisible(on)
        self.bar.setVisible(on)

    def set_progress(self, text: str):
        self.progress_text.setText(text)

    def set_error(self, text: str):
        """A failure: shown at the top of the panel and scrolled into view; the settings can be changed and OK
        clicked again."""
        from PySide6.QtWidgets import QScrollArea
        self.set_running(False)
        self.error.setText(errors.failed("Healing", text))
        self.error.setVisible(True)
        p = self.parentWidget()
        while p is not None and not isinstance(p, QScrollArea):
            p = p.parentWidget()
        if p is not None:
            p.verticalScrollBar().setValue(0)
            p.ensureWidgetVisible(self.error)

    def close_accepted(self):
        """The healed solid is in: close as OK."""
        self.running = False
        super().accept()
