"""The space round the cabinet: one Environment dialog for the rigid planes (floor, walls) instead of a Floor and a Wall
tool, and the helpers the Results space switch shares with it.

A space is a count of planes: full space (none), half space (a floor), quarter space (a floor and a wall), eighth
space (a floor and two walls, a corner). Each plane is a side of the cabinet (below, behind, left ...) and a gap
from the cabinet's outside to the plane (0: touching). The sides are named from the cabinet's front (the mouth's
direction) and the up axis. The planes are stored as the floor / wall elements the engine already models (image
sources); one plane per axis."""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QButtonGroup, QComboBox, QDialog, QDialogButtonBox, QGridLayout, QHBoxLayout, QLabel,
                               QSizePolicy, QToolButton, QVBoxLayout)

from ..engine.definition import Element
from . import theme
from .dialog_base import _note, _spin, commit_typed

SPACES = ("Full space", "Half space", "Quarter space", "Eighth space")
SPACE_ICONS = ("cube-outline", "floor-plan", "wall", "home-floor-0")
ROWS = ("Floor", "Wall 1", "Wall 2")
VERTICAL = ("Below", "Above")
HORIZONTAL = ("Behind", "In front", "Left", "Right")


def front_axis(window, up=None) -> tuple[int, float]:
    """(axis, sign) the cabinet's front faces: the mouth's outward normal, snapped to a horizontal axis; else the
    first driver's front; else -Y (Z up) or +Z (Y up)."""
    d, b = window.definition, window.build
    up = d.up() if up is None else up
    bb = window.doc.bbox
    ctr = (bb[:3] + bb[3:]) / 2
    cands = []
    if b is not None:
        roles = d.surface_roles()
        cands = [c for n, c in b.surfaces.items() if roles.get(n) == "mouth" and c.get("normal") is not None]
        if not cands:
            for dd in d.of_kind("driver"):
                c = b.surfaces.get(dd.name)
                if c is not None and c.get("normal") is not None:
                    cands.append(dict(c, normal=np.asarray(c["normal"], float) * dd.params.get("front_sign", 1)))
    for c in cands:
        n = np.asarray(c["normal"], float).copy()
        if "centre" in c and np.dot(np.asarray(c["centre"], float) - ctr, n) < 0:
            n = -n                                       # outward: away from the cabinet's centre
        n[up] = 0.0
        if np.linalg.norm(n) > 1e-6:
            k = int(np.argmax(np.abs(n)))
            return k, float(np.sign(n[k]))
    return (1, -1.0) if up == 2 else (2, 1.0) if up == 1 else (1, -1.0)


def sides(window, up=None) -> dict:
    """Side name -> (axis, sign), for the up axis given (default: the definition's)."""
    up = window.definition.up() if up is None else up
    fk, fs = front_axis(window, up)
    f = np.zeros(3)
    f[fk] = fs
    u = np.zeros(3)
    u[up] = 1.0
    r = np.cross(u, f)                                   # the viewer's right, facing the cabinet's front
    rk = int(np.argmax(np.abs(r)))
    return {"Below": (up, -1.0), "Above": (up, 1.0), "In front": (fk, fs), "Behind": (fk, -fs),
            "Right": (rk, float(np.sign(r[rk]))), "Left": (rk, -float(np.sign(r[rk])))}


def open_sides(window) -> set:
    """(axis, sign) of the cabinet's sides with a radiating opening to the outside (a mouth, a driver's front, a port
    end): never offered as the bottom (VM6: the floor was put on the drivers' side)."""
    b, bb = window.build, window.doc.bbox
    out = set()
    if b is None:
        return out
    size = bb[3:] - bb[:3]
    for c in b.surfaces.values():
        if "Exterior" not in (c.get("plus"), c.get("minus")) or c.get("normal") is None or c.get("centre") is None:
            continue
        n, cen = np.asarray(c["normal"], float), np.asarray(c["centre"], float)
        k = int(np.argmax(np.abs(n)))
        if abs(n[k]) < 0.9:
            continue
        for s, edge in ((-1.0, bb[k]), (1.0, bb[k + 3])):
            if abs(cen[k] - edge) <= 0.05 * size[k] + 1e-3:
                out.add((k, s))
    return out


def default_bottom(window) -> tuple[int, float]:
    """The bottom proposed: below the project's up axis, unless an opening faces that way (then another side
    without one, the front's axis last)."""
    up = window.definition.up()
    busy = open_sides(window)
    fk = front_axis(window, up)[0]
    order = [(up, -1.0)] + [(k, s) for k in (2, 1, 0) if k != up and k != fk for s in (-1.0, 1.0)] + \
            [(fk, -1.0), (fk, 1.0), (up, 1.0)]
    return next((x for x in order if x not in busy), (up, -1.0))


def plane_value(bbox, axis, sign, gap) -> float:
    """Position (m) of a plane on that side of the cabinet, gap (m) from its outside."""
    return float(bbox[axis + 3] + gap) if sign > 0 else float(bbox[axis] - gap)


def rows_of(window) -> list[tuple[str, float]]:
    """The current planes as (side, gap m): the bottom (floor) first, then the walls (the Environment rows)."""
    sd, bb = sides(window), window.doc.bbox
    out = []
    for e in sorted(window.definition.planes(), key=lambda e: e.kind != "floor"):
        k, v = int(e.params["axis"]), float(e.params["value"])
        sign = -1.0 if abs(v - bb[k]) <= abs(v - bb[k + 3]) else 1.0
        side = next((n for n, (a, s) in sd.items() if a == k and s == sign), None)
        if side is None:
            continue
        out.append((side, float(bb[k] - v) if sign < 0 else float(v - bb[k + 3])))
    return out


def default_rows(n: int, keep: list | None = None) -> list[tuple[str, float]]:
    """The rows of a space with n surfaces: the bottom, the back, a side; surfaces kept from `keep` (side and gap)
    where they fit."""
    keep = list(keep or [])
    out = []
    for i in range(n):
        want = ("Below", "Behind", "Left")[i]
        have = keep[i] if i < len(keep) else None
        out.append(have if have is not None else (want, 0.0))
    return out


ROLES = ("Bottom", "Back", "Side")                       # the room surfaces (floor and walls, one name: the user)


def planes(window, rows, up=None) -> list[Element]:
    """Floor / wall elements (the room surfaces) for the rows (side, gap m)."""
    sd, bb = sides(window, up), window.doc.bbox
    out = []
    for i, (side, gap) in enumerate(rows):
        k, sign = sd[side]
        kind = "floor" if side in VERTICAL else "wall"
        name = ROLES[i] if i < len(ROLES) else f"Room surface {i + 1}"
        c = float(bb[k + 3] if sign > 0 else bb[k])
        out.append(Element(kind, name, dict(axis=k, value=plane_value(bb, k, sign, gap), enabled=True,
                                            face=[k, c, sign], offset=float(gap), side=side)))
    return out


def space_text(rows) -> str:
    """"Quarter space: floor + wall behind"."""
    if not rows:
        return "Full space"
    parts = ["floor" if rows[0][0] == "Below" else rows[0][0].lower()]
    parts += [f"wall {s.lower()}" for s, _ in rows[1:]]
    return f"{SPACES[len(rows)]}: " + " + ".join(parts)


AX = "XYZ"


def _dirtext(k, s) -> str:
    return f"{'+' if s > 0 else '−'}{AX[k]}"


def _code(ks) -> int:
    """A side (axis, sign) as an int for a combo's data (a tuple is not found back by findData)."""
    return -1 if ks is None else int(ks[0]) * 2 + (1 if ks[1] > 0 else 0)


def _side(code) -> tuple[int, float] | None:
    return None if code is None or code < 0 else (int(code) // 2, 1.0 if code % 2 else -1.0)


class EnvironmentDialog(QDialog):
    """The space round the cabinet (a docked tool): full / half / quarter / eighth space, then the room surfaces the
    choice needs, Bottom, Back and Side, each a side of the cabinet (choose it, or Pick and click the cabinet's face
    in the view) with its gap. The bottom sets the up axis. The surfaces are previewed in the view while the tool is
    open."""

    def __init__(self, window):
        from PySide6.QtWidgets import QPushButton
        super().__init__(window)
        self.w = window
        self.setWindowTitle("Environment")
        v = QVBoxLayout(self)
        uh = QHBoxLayout()
        uh.addWidget(QLabel("Up axis"))
        self.up_box = QComboBox()                        # the model's up (it was in the view toolbar, audit D7)
        self.up_box.addItems(["X", "Y", "Z"])
        self.up_box.setToolTip("Model up axis for standard views and polar planes. A bottom surface sets it")
        self.up_box.activated.connect(self._up_chosen)
        uh.addWidget(self.up_box, 1)
        v.addLayout(uh)
        top = QGridLayout()                              # 2 x 2: fits the side pane
        self.group = QButtonGroup(self)
        self.group.setExclusive(True)
        self.space_btns = []
        for i, (text, ic) in enumerate(zip(SPACES, SPACE_ICONS)):
            b = QToolButton()
            b.setText(text)
            theme.set_icon(b, ic)
            b.setCheckable(True)
            b.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
            b.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
            b.setToolTip(("No room surfaces: the cabinet in free air", "Bottom: the floor",
                          "Bottom and back: a floor and a wall", "Bottom, back and side: a corner")[i])
            self.group.addButton(b, i)
            self.space_btns.append(b)
            top.addWidget(b, i // 2, i % 2)
        v.addLayout(top)
        self.grid = QGridLayout()
        self.rows = []
        self.picks = []
        pg = QButtonGroup(self)
        pg.setExclusive(False)
        for i, name in enumerate(ROLES):
            lab = QLabel(name)
            side = QComboBox()
            side.setToolTip("Cabinet side the surface is on. Or use Pick and click the face")
            pick = QPushButton("Pick")
            pick.setCheckable(True)
            pick.setToolTip("Click the cabinet's face in the view")
            pick.toggled.connect(lambda on, i=i: self._pick_row(i, on))
            gap = _spin(0.0, 0.0, 10000.0, 0, " mm gap", 10.0)
            gap.setToolTip("Gap to the surface. 0 mm: on the floor or against the wall")
            for c, wdg in enumerate((lab, side, pick, gap)):
                self.grid.addWidget(wdg, i, c)
            side.currentIndexChanged.connect(lambda _i, i=i: self._side_chosen(i))
            gap.valueChanged.connect(self._changed)
            self.rows.append((lab, side, gap))
            self.picks.append(pick)
        self.grid.setColumnStretch(1, 1)
        v.addLayout(self.grid)
        self.note = _note("")
        v.addWidget(self.note)
        v.addStretch(1)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        v.addWidget(bb)
        self.up = window.definition.up()
        cur = rows_of(window)
        self._bottom = sides(window)[cur[0][0]] if cur else default_bottom(window)
        pre = [] if cur else [s_ for s_ in (self._face_side(t) for t in list(window.view.selected)[:3]) if s_]
        if pre:                                          # faces selected first: they are the room's surfaces (the
            self._bottom = pre[0]                        # bottom, then back and side) - full space is the default,
        self._load(cur if cur else default_rows(max(1, len(pre))))   # opening the tool means another space is
        if not cur and not pre:                          # wanted: at least half space, the Bottom's Pick armed (VM
            self.note.setText("Click the cabinet's bottom face in the view, then OK.")   # 04.11: Environment, the
                                                         # bottom face, OK)
        for i, ks in enumerate(pre[1:], start=1):
            j = self.rows[i][1].findData(_code(ks))
            if j >= 0:
                self.rows[i][1].setCurrentIndex(j)
        self.group.idClicked.connect(self._space)
        window.view.facePicked.connect(self._face_picked)
        self.finished.connect(lambda _: (window.view.show_plane_preview([]), self._disconnect()))

    def _face_side(self, tag):
        """(axis, sign) of a flat face square to X, Y or Z (its side of the cabinet), else None."""
        f = self.w.doc.faces.get(tag) if self.w.doc is not None else None
        if f is None:
            return None
        n = np.asarray(f.normal, float)
        k = int(np.argmax(np.abs(n)))
        if abs(n[k]) < 0.99:
            return None
        bb = self.w.doc.bbox
        return k, (1.0 if float(np.asarray(f.centre)[k]) > (bb[k] + bb[k + 3]) / 2 else -1.0)

    def keyPressEvent(self, ev):
        if ev.key() == Qt.Key_Escape:
            self.escape()
            return
        super().keyPressEvent(ev)

    def escape(self):
        """Esc closes the tool (its Pick is armed when it opens: nothing else to clear first)."""
        self.reject()

    def accept(self):
        commit_typed(self)                               # a gap typed, not yet entered (B-078)
        super().accept()

    def _disconnect(self):
        try:
            self.w.view.facePicked.disconnect(self._face_picked)
        except (RuntimeError, TypeError):
            pass

    # ---- the rows ------------------------------------------------------------------------------
    def _fill_sides(self):
        """Bottom: any of the six sides (it sets the up axis); Back and Side: the four sides around the up axis."""
        sd = sides(self.w, self.up)
        for i, (_, combo, _) in enumerate(self.rows):
            want = combo.currentData()
            combo.blockSignals(True)
            combo.clear()
            if i == 0:
                for k in (2, 1, 0):
                    for s in (-1.0, 1.0):
                        combo.addItem(f"{_dirtext(k, s)} face", _code((k, s)))
            else:
                for name in HORIZONTAL:
                    k, s = sd[name]
                    combo.addItem(f"{name.lower()} · {_dirtext(k, s)}", _code((k, s)))
            j = combo.findData(want) if want is not None else -1
            combo.setCurrentIndex(max(j, 0))
            combo.blockSignals(False)

    def _load(self, rows):
        self._busy = True
        n = len(rows)
        self.space_btns[n].setChecked(True)
        if n:                                            # the bottom (kept between the spaces) sets the up axis
            self.up = self._bottom[0]
        self._fill_sides()
        sd = sides(self.w, self.up)
        horiz = [sd[h] for h in HORIZONTAL]
        used = {self.up}
        for i, (lab, combo, gap) in enumerate(self.rows):
            on = i < n
            for wdg in (lab, combo, gap, self.picks[i]):
                wdg.setVisible(on)
            if not on:
                continue
            if i == 0:
                want = self._bottom
            else:
                want = sd.get(rows[i][0])
                if want is None or want[0] in used:      # a wall round the up axis, one per axis
                    want = next(x for x in horiz if x[0] not in used)
                used.add(want[0])
            combo.setCurrentIndex(max(combo.findData(_code(want)), 0))
            gap.setValue(rows[i][1] * 1e3)
        self._busy = False
        self._changed()
        if n:                                            # a click on the cabinet's face takes it at once (as a
            self.picks[0].setChecked(True)               # SolidWorks selection box, active when the tool opens)

    def _up_chosen(self, k):
        if self.group.checkedId() > 0:                   # a bottom sets it
            return
        self.up = int(k)
        self._bottom = (self.up, -1.0)
        self._changed()

    def _space(self, n):
        self._load(default_rows(n, self.current()))

    def _side_chosen(self, i):
        if getattr(self, "_busy", False):
            return
        if i == 0:                                       # the bottom sets the up axis; the walls go round it
            self._bottom = _side(self.rows[0][1].currentData())
            if self._bottom and self._bottom[0] != self.up:
                self.up = self._bottom[0]
                self._busy = True
                self._fill_sides()
                self._busy = False
        self._changed()

    def _pick_row(self, i, on):
        if on:
            for j, b in enumerate(self.picks):
                if j != i and b.isChecked():
                    b.blockSignals(True)
                    b.setChecked(False)
                    b.blockSignals(False)
            self.note.setText(f"Click the cabinet's {ROLES[i].lower()} face in the view.")
        else:
            self._changed()

    def _face_picked(self, tag):
        i = next((j for j, b in enumerate(self.picks) if b.isChecked() and b.isVisible()), None)
        if i is None or self.w.doc is None:
            return
        f = self.w.doc.faces.get(tag)
        if f is None:
            return
        n = np.asarray(f.normal, float)
        k = int(np.argmax(np.abs(n)))
        if abs(n[k]) < 0.99:
            self.note.setText(f"<span style='color:{theme.WARN}'>Pick a flat face square to X, Y or Z.</span>")
            return
        bb = self.w.doc.bbox
        s = 1.0 if float(np.asarray(f.centre)[k]) > (bb[k] + bb[k + 3]) / 2 else -1.0
        combo = self.rows[i][1]
        j = combo.findData(_code((k, s)))
        if j < 0:
            self.note.setText(f"<span style='color:{theme.WARN}'>That face is the bottom's axis: pick a side face.</span>")
            return
        self.picks[i].setChecked(False)
        combo.setCurrentIndex(j)
        nxt = i + 1                                      # on to the next surface (SolidWorks: the next selection box)
        if nxt < len(self.picks) and self.picks[nxt].isVisible():
            self.picks[nxt].setChecked(True)

    def current(self) -> list[tuple[str, float]]:
        n = self.group.checkedId()
        sd = sides(self.w, self.up)
        out = []
        for i, (_, combo, g) in enumerate(self.rows[:max(n, 0)]):
            ks = _side(combo.currentData())
            if i == 0:
                name = "Below" if ks is None or ks[1] < 0 or ks[0] != self.up else "Above"
            else:
                name = next((nm for nm, v in sd.items() if v == ks), "Behind")
            out.append((name, g.value() * 1e-3))
        return out

    def _changed(self, *_):
        if getattr(self, "_busy", False):
            return
        rows = self.current()
        sign = -1 if self.group.checkedId() > 0 and rows and rows[0][0] == "Above" else 1   # the up points from
        for k in range(3):                                                                 # the floor into the
            self.up_box.setItemText(k, ("-" if sign < 0 and k == self.up else "") + "XYZ"[k])   # cabinet (B-305)
        self.up_box.setCurrentIndex(self.up)
        self.up_box.setEnabled(self.group.checkedId() <= 0)
        sd = sides(self.w, self.up)
        axes = [sd[s][0] for s, _ in rows]
        clash = len(set(axes)) < len(axes)
        self.note.setText(f"<span style='color:{theme.WARN}'>Two surfaces on one axis (a room) are not modelled: "
                          "choose another side.</span>" if clash else space_text(rows))
        self.ok_enabled = not clash
        bb = self.findChild(QDialogButtonBox) or getattr(self.w.tool_host, "buttons", None)
        if bb is not None:
            bb.button(QDialogButtonBox.Ok).setEnabled(not clash)
        self.w.view.show_plane_preview([(sd[s][0], plane_value(self.w.doc.bbox, *sd[s], g)) for s, g in rows])

    def planes(self) -> list[Element]:
        return planes(self.w, self.current(), self.up)
