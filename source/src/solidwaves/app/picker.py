"""The surface picker of the element dialogs (Detected / Geometry / Driver surfaces)."""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (QButtonGroup, QComboBox, QGridLayout, QGroupBox, QHBoxLayout, QLabel, QListWidget, QListWidgetItem,
                               QPushButton, QVBoxLayout, QWidget)

from ..engine.definition import _match_opening, section_plane
from . import theme
from .dialog_base import _dir, _note, _opening_of, _piece_containing, _spin, _toggle  # noqa: F401


# ---- surfaces -------------------------------------------------------------------------------
SELECTION_TAG = "driver list"                   # mark_used owner of an opening on a dialog's selection list


def tool_memory(window, tool: str) -> dict:
    """What a tool was last used with in this app run (09.11 P3): method ("opening", "geometry", "faces") and the
    Edges / Faces filters. Defaults: Boundary Detected; Driver, Port, Passive radiator Geometry."""
    mem = window.__dict__.setdefault("tool_memory", {})
    return mem.setdefault(tool, dict(method="opening" if tool == "boundary" else "geometry", edges=True, faces=True))


def remember_tool(window, tool: str, picker) -> None:
    """The picker's method and filters as the tool's memory (on closing the tool)."""
    m = next((k for k, rb in picker.buttons.items() if rb.isChecked()), None)
    if m is None:
        return
    tool_memory(window, tool).update(method=m, edges=picker.sel_edges.isChecked(), faces=picker.sel_faces.isChecked())


def free_openings(window, own=()) -> int:
    """Detected openings to the outside not yet taken by a surface (a boundary, port end or driver)."""
    b = window.build
    if b is None:
        return 0
    used = [sp["opening"] for n, sp, _ in window.definition.surfaces() if sp.get("method") == "opening"
            and n not in own]
    used += [fp for name, c in b.surfaces.items() if name not in own
             and (fp := _opening_of(b.openings, c)) is not None]
    return sum(1 for op in b.openings if not any(
        _match_opening([op], fp) for fp in used))


class SurfacePicker(QWidget):
    """How a surface in the air is made (the methods of `definition.build`); drives the view's pick modes. The same
    panel in every tool (boundary, port end, driver):
      Detected     an opening the model check found: click it in the view or in the list (Tab: the next one)
      Geometry     click an edge (its closed loop is the surface) or a flat face (a plane through it, moved by the
                   offset or the drag arrow; then click the piece of air on it). The edge / surface toggles choose
                   what a click can take; Tab steps through everything under the cursor, front to back
      Driver surfaces  (drivers) the front and rear faces of a diaphragm modelled as a solid"""
    changed = Signal()
    METHODS = (("opening", "Detected", "format-list-bulleted",
                "Detected (1): openings the model check found. Tab: the next one."),
               ("geometry", "Geometry", "vector-polyline",
                "Geometry (2): an edge takes its loop, a flat face a plane. Tab: next under the cursor."),
               ("faces", "Driver surfaces", "cube-outline",
                "Front and rear faces of a diaphragm modelled as a solid: cone, dust cap"))
    KEYS = {1: "opening", 2: "geometry"}

    def __init__(self, window, params: dict | None = None, own_name: str | None = None, prefer_circular=False,
                 allow_faces=False, default_method=None, title="Surface selection", own_names=None, curved=False):
        super().__init__()
        self.w, self.own, self.params = window, own_name, dict(params or {})
        self.own_names = set(own_names or ([own_name] if own_name else []))
        self.picked = {"front": [], "rear": []}          # solid faces: [{centre, area}] per side
        self.pieces, self.piece, self._syncing, self.active = [], None, False, False
        self.face_plane = None                            # (origin m, normal) of a picked face
        self.outward = False                              # True: a picked face's normal points into its air (R18)
        self.face_tag = None
        self.geo = None                                   # Geometry: "edge" (a loop) or "section" (a plane), as clicked
        self.curved = curved                              # curved faces count too (a port's tube wall)
        self.intercept = None                             # a dialog's hook for clicks: callback(kind, value) -> bool
        self.pieces_separate = False                      # Ctrl+clicked plane pieces: one surface each (drivers, B-024)
        self.rim_on_outer_face = False                    # B-368 (a port's end): a click on an outer face takes the
                                                          # rim of the free opening there, as a click on its edge
        self.listed_points = None                         # the dialog's listed pieces: callback() -> points (m); they
                                                          # stay lit with the chosen ones (B-124)
        self.before_pick = None                           # a dialog's selection list: callback(kind, value) -> bool,
                                                          # before the click replaces the pick (True: taken)
        self.owner_clear = None                           # a click on empty space: the dialog's whole selection
        self._auto_switch, self._user_section, self._own_plane = False, None, False
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(350)
        self._timer.timeout.connect(self._refresh_pieces_later)   # B-240: found off the window's thread
        from PySide6.QtWidgets import QToolButton
        v = QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        box = QGroupBox(title)
        bl = QVBoxLayout(box)
        row = QHBoxLayout()
        row.setSpacing(4)
        self.buttons, grp = {}, QButtonGroup(self)
        for key, text, icon, tip in self.METHODS:
            if key == "faces" and not allow_faces:
                continue
            rb = QToolButton()
            rb.setText(text)
            theme.set_icon(rb, icon)
            rb.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
            rb.setCheckable(True)
            rb.setStyleSheet(f"QToolButton{{padding:5px 10px;}} QToolButton:checked{{border:2px solid {theme.ACC};"
                             f"font-weight:bold;}}")
            rb.setToolTip(tip)
            row.addWidget(rb)
            grp.addButton(rb)
            rb.toggled.connect(self._method_changed)
            self.buttons[key] = rb
        grp.setExclusive(True)
        row.addStretch(1)
        self.sel_edges, self.sel_faces = QToolButton(), QToolButton()   # what a click can take (Geometry)
        for b, icon, tip, text in ((self.sel_edges, "vector-line",
                                    "Selection filter. A click on an edge takes its closed loop.", "Edges"),
                                   (self.sel_faces, "vector-square",
                                    "Selection filter. A click on a flat face gives a plane through it.", "Faces")):
            theme.set_icon(b, icon)
            b.setText(text)                              # labelled, not two bare icons (audit C12)
            b.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
            b.setCheckable(True)
            b.setChecked(True)                           # (a tool sets them from its memory: tool_memory)
            b.setToolTip(tip)
            b.setStyleSheet(f"QToolButton{{padding:5px;}} QToolButton:checked{{border:2px solid {theme.ACC};}}")
            b.toggled.connect(self._toggles)
            row.addWidget(b)
        bl.addLayout(row)
        self.methods = dict(self.buttons)                 # by method; "edge" and "section" are Geometry
        if "geometry" in self.buttons:
            self.methods.update(edge=self.buttons["geometry"], section=self.buttons["geometry"])
        self.prompt = _note()
        bl.addWidget(self.prompt)
        self.box = box
        v.addWidget(box)
        # openings
        self.op_list = QListWidget()
        self.op_list.setMaximumHeight(96)
        self.op_list.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.op_list.setWordWrap(True)
        used = self._used_openings()
        order = sorted(range(len(self._openings())), key=lambda i: not self._openings()[i].shape.startswith("circ")) \
            if prefer_circular else range(len(self._openings()))
        for i in order:
            op = self._openings()[i]
            who = next((n for n, fp in used if _match_opening([op], fp)), None)
            it = QListWidgetItem(self._op_text(op) + (f" · used by {who}" if who else ""))
            it.setData(Qt.UserRole, i)
            it.setData(Qt.UserRole + 1, who)             # the element that took it (or None)
            if who:
                it.setFlags(it.flags() & ~Qt.ItemIsEnabled & ~Qt.ItemIsSelectable)
            self.op_list.addItem(it)
        self.op_list.currentRowChanged.connect(lambda _: self.changed.emit())
        self.op_list.viewport().installEventFilter(self)
        self.op_list.itemPressed.connect(lambda _it: self.method() != "opening" and self.use("opening"))
        self.op_list.currentRowChanged.connect(lambda r: getattr(self, "_ready", False) and r >= 0   # a detected
                                               and self.method() != "opening" and self.use("opening"))   # one chosen
        self.op_lab = QLabel("Detected openings")
        v.addWidget(self.op_lab)
        v.addWidget(self.op_list)
        # the plane (Geometry, after a flat face is clicked; or an axis plane)
        self.sec = QWidget()
        g = QGridLayout(self.sec)
        g.setContentsMargins(0, 0, 0, 0)
        g.setColumnStretch(1, 1)
        self.src_axis, self.src_face = _toggle("Axis plane"), _toggle("Face plane")
        sg = QButtonGroup(self)
        sg.addButton(self.src_axis)
        sg.addButton(self.src_face)
        self.axis = QComboBox()
        self.axis.addItems(["X", "Y", "Z"])
        self.value = _spin(0.0)
        self.face_btn = QPushButton("Pick a face")             # kept for the tests and the keyboard; hidden
        self.face_btn.setVisible(False)
        self.face_lab = _note("")
        self.offset = _spin(0.0)                         # B-361: each field with its label outside the box, the
        self.offset.setToolTip("Along the face normal, positive out of the face. Or drag the arrow.")   # other
        self.value.setToolTip("Position of the plane along the axis")                                 # plane's off
        self.off_lab, self.pos_lab = QLabel("Offset"), QLabel("Position")
        self.off_lab.setBuddy(self.offset)
        self.pos_lab.setBuddy(self.value)
        self.flip_btn = QPushButton("Flip plane")
        self.flip_btn.setToolTip("Reverse the plane: the offset and the side shown swap")
        self.flip_btn.clicked.connect(self._flip)
        g.addWidget(self.src_face, 0, 0)
        g.addWidget(self.face_lab, 0, 1)
        g.addWidget(self.off_lab, 0, 2)
        g.addWidget(self.offset, 0, 3)
        g.addWidget(self.flip_btn, 0, 4)
        g.addWidget(self.src_axis, 1, 0)
        ax = QHBoxLayout()
        ax.addWidget(self.axis)
        ax.addStretch(1)
        g.addLayout(ax, 1, 1)
        g.addWidget(self.pos_lab, 1, 2)
        g.addWidget(self.value, 1, 3)
        self.piece_list = QListWidget()
        self.piece_list.setMaximumHeight(96)
        self.piece_list.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.piece_list.setToolTip("Ctrl+click: several pieces, such as a passage divided by braces")
        self.piece_lab = QLabel("Pieces of air on the plane")
        g.addWidget(self.piece_lab, 2, 0, 1, 5)
        g.addWidget(self.piece_list, 3, 0, 1, 5)
        self.split_btn = QPushButton("")
        self.split_btn.setVisible(False)
        self.split_btn.clicked.connect(self._add_split_pieces)
        g.addWidget(self.split_btn, 4, 0, 1, 5)
        self.chosen = []                                # the pieces making the surface (several: one plane, braces)
        v.addWidget(self.sec)
        # solid faces of a modelled diaphragm
        self.fc = QWidget()
        fg = QGridLayout(self.fc)
        fg.setContentsMargins(0, 0, 0, 0)
        self.side = "front"                             # the box that clicks in the view add faces to
        self.face_lists, self.face_boxes = {}, {}
        for col, side in enumerate(("front", "rear")):
            fbox = QGroupBox(f"{side.capitalize()} faces")
            fl = QVBoxLayout(fbox)
            fl.setContentsMargins(4, 4, 4, 4)
            lw = QListWidget()
            lw.setMaximumHeight(80)
            lw.setToolTip("Click the box, then faces in the view. Delete or double-click removes a row.")
            lw.itemDoubleClicked.connect(lambda it, side=side: self._remove_face(side, it))
            lw.itemSelectionChanged.connect(lambda side=side: self._face_row_chosen(side))
            for wd in (lw, lw.viewport(), fbox):
                wd.installEventFilter(self)
            fl.addWidget(lw)
            self.face_lists[side], self.face_boxes[side] = lw, fbox
            fg.addWidget(fbox, 0, col)
        clear = QPushButton("Clear faces")
        clear.clicked.connect(self._clear_faces)
        fg.addWidget(clear, 1, 0)
        v.addWidget(self.fc)
        self.set_side("front")
        for wdg in (self.axis, self.value, self.offset):
            (wdg.currentIndexChanged if wdg is self.axis else wdg.valueChanged).connect(self._controls_changed)
        self.src_axis.toggled.connect(self._axis_toggled)
        self.src_face.toggled.connect(self._plane_fields)
        self.face_btn.clicked.connect(self._ask_face)
        from PySide6.QtWidgets import QAbstractItemView
        self.piece_list.setSelectionMode(QAbstractItemView.ExtendedSelection)   # Ctrl+click: several pieces
        self.piece_list.itemSelectionChanged.connect(self._list_selection)
        window.view.sectionChanged.connect(self._view_moved)
        # initial state
        p = self.params
        if p.get("method") == "section":
            self.geo = "section"
            if "normal" in p:
                self.face_plane = (np.asarray(p["origin"], float), np.asarray(p["normal"], float))
                self.src_face.setChecked(True)
                self.offset.setValue(p.get("offset", 0.0) * 1e3)
                self.face_lab.setText(self._face_text())
            else:
                self.src_axis.setChecked(True)
                self.axis.setCurrentIndex(p.get("axis", 1))
                self.value.setValue(p.get("value", 0.0) * 1e3)
        else:                                             # default: the plane of a face (axis plane ready too)
            self.src_face.setChecked(True)
            up = window.definition.up()
            self.axis.setCurrentIndex(up)
            if window.doc is not None:
                b = window.doc.bbox
                self.value.setValue((b[up] + b[up + 3]) / 2 * 1e3)
            self.face_lab.setText(self._face_text())
        if p.get("method") == "edge":
            self.geo = "edge"
        if p.get("method") == "opening":
            for r in range(self.op_list.count()):
                if _match_opening([self._openings()[self.op_list.item(r).data(Qt.UserRole)]], p["opening"]):
                    self.op_list.setCurrentRow(r)
        if p.get("method") == "faces":
            for side in ("front", "rear"):
                for fp in p.get(side, []):
                    self._add_face(side, fp)
        m = {"edge": "geometry", "section": "geometry"}.get(p.get("method"), p.get("method"))
        if m is None:
            free = [r for r in range(self.op_list.count()) if self.op_list.item(r).flags() & Qt.ItemIsEnabled]
            m = {"edge": "geometry", "section": "geometry"}.get(default_method, default_method) or \
                ("opening" if free else "geometry")
            if m == "section":
                m = "geometry"
        if default_method == "section" and self.geo is None:
            self.geo = "section"
        self.buttons.get(m, self.buttons["geometry"]).setChecked(True)
        self._plane_fields()
        self._ready = True

    def _plane_fields(self, *_):
        """B-361: the fields of the plane not chosen greyed out, so the two offsets are not taken for each other."""
        face = self.src_face.isChecked()
        for wd in (self.off_lab, self.offset):
            wd.setEnabled(face)
        for wd in (self.axis, self.pos_lab, self.value):
            wd.setEnabled(not face)

    @staticmethod
    def _op_text(op):
        return f"{op.shape} {op.area * 1e4:.1f} cm², facing {_dir(op.normal)}"

    def use(self, kind):
        """Choose a method from code or a key: "opening", "faces", "geometry", or "edge" / "section" (Geometry, ready
        for that kind of surface)."""
        if kind in ("edge", "section"):
            self.geo = kind
            kind = "geometry"
        b = self.buttons.get(kind)
        if b is None:
            return
        if b.isChecked():
            self._method_changed()
        else:
            b.setChecked(True)

    def preselect(self, tag) -> bool:
        """A face selected in the view before the tool opened (as SolidWorks fills the first selection box): a flat
        face gives the plane through it (Geometry, then the piece of air); a curved face is a port's tube wall or a
        driver's modelled diaphragm (front faces)."""
        f = self.w.doc.faces.get(int(tag)) if self.w.doc is not None else None
        if f is None:
            return False
        if f.type == "Plane" and "opening" in self.buttons:   # the face of a detected opening (the mouth's
            for r in range(self.op_list.count()):                 # outer face): that opening, not a plane on it
                it = self.op_list.item(r)
                op = self._openings()[it.data(Qt.UserRole)]
                if (it.flags() & Qt.ItemIsEnabled and abs(abs(float(np.dot(op.normal, f.normal))) - 1) < 1e-3
                        and abs(float(np.dot(np.asarray(op.centre) - np.asarray(f.centre), f.normal))) < 1e-3
                        and np.all(np.asarray(op.centre) >= f.bbox[:3] - 1e-3)
                        and np.all(np.asarray(op.centre) <= f.bbox[3:] + 1e-3)):
                    self.use("opening")
                    self.op_list.setCurrentRow(r)
                    return True
        if f.type == "Plane" and "geometry" in self.buttons:
            self.use("section")
            self._auto("face", int(tag))
            return True
        if self.curved and "geometry" in self.buttons:
            self.use("geometry")
            self._auto("face", int(tag))
            return True
        if "faces" in self.buttons:
            self.use("faces")
            self.set_side("front")
            self._solid_face_picked(int(tag))
            return True
        return False

    def clear_selection(self) -> bool:
        """Esc: drop what is picked (opening, edge loop, plane and pieces, solid faces). False when nothing was
        picked (the tool then closes)."""
        m = self.method()
        had = False
        if m == "opening":
            had = self.op_list.currentRow() >= 0
            self.op_list.setCurrentRow(-1)
        elif m == "faces":
            had = any(self.picked.values())
            if had:
                self._clear_faces()
        else:
            had = "point" in self.params or bool(self.chosen) or self.face_plane is not None
            for k in ("point", "points"):
                self.params.pop(k, None)
            self.chosen, self.piece, self.pieces = [], None, []
            self.face_plane, self.face_tag = None, None
            self.face_lab.setText(self._face_text())
            self.piece_list.clear()
            self.split_btn.setVisible(False)
            if self.active:
                self.w.view.show_pieces([])
                self._view_section_back()
        if had and self.active:
            self._method_changed()
        self.changed.emit()
        return had

    def _view_section_back(self):
        """The user's own section in the view again (the picker's plane is gone)."""
        v = self.w.view
        if self._own_plane and self._user_section is not None:
            u = self._user_section
            self._syncing = True
            v.section.update({k: (list(x) if isinstance(x, list) else x) for k, x in u.items()})
            v.set_section(enabled=u["enabled"])
            self._syncing = False
        self._own_plane = False
        v.plane_arrow = False
        v._show_arrow()

    # ---- helpers ------------------------------------------------------------------------------
    def _openings(self):
        return self.w.build.openings if self.w.build else []

    def _used_openings(self):
        """(owner, fingerprint) of the openings other surfaces already take: chosen from the list, or the same
        surface made another way (an edge loop on its rim, a driver on its cut-out)."""
        out = [(n, sp["opening"]) for n, sp, _ in self.w.definition.surfaces()
               if sp.get("method") == "opening" and n not in self.own_names]
        b = self.w.build
        for name, c in (b.surfaces.items() if b is not None else []):
            if name in self.own_names or any(name == n for n, _ in out):
                continue
            fp = _opening_of(self._openings(), c)
            if fp is not None:
                owner = self.w.definition.owner(name) if hasattr(self.w.definition, "owner") else name
                out.append((owner or name, fp))
        return out

    def mark_used(self, name, fp):
        """An opening taken by a sibling picker of the same dialog (a port's other end)."""
        for r in range(self.op_list.count()):
            it = self.op_list.item(r)
            op = self._openings()[it.data(Qt.UserRole)]
            mine = fp is not None and _match_opening([op], fp)
            base = self._op_text(op)
            if mine:
                it.setText(f"{base} · used by {name}")
                it.setData(Qt.UserRole + 1, name)
                it.setFlags(it.flags() & ~Qt.ItemIsEnabled & ~Qt.ItemIsSelectable)
            elif it.data(Qt.UserRole + 1) == name:
                it.setText(base)
                it.setData(Qt.UserRole + 1, None)
                it.setFlags(it.flags() | Qt.ItemIsEnabled | Qt.ItemIsSelectable)

    def method(self):
        """"opening", "faces", or for Geometry the kind of surface made: "edge" (a loop) or "section" (a plane)."""
        m = next((k for k, rb in self.buttons.items() if rb.isChecked()), "geometry")
        return (self.geo or "edge") if m == "geometry" else m

    def _how_text(self):
        """How the current surface is made, in a word or two (lists of picks)."""
        m = self.method()
        if m == "opening":
            r = self.op_list.currentRow()
            return self.op_list.item(r).text().split(",")[0] if r >= 0 else "opening"
        return {"edge": "edge loop", "section": "section", "faces": "driver surfaces"}.get(m, m)

    def _face_text(self):
        if self.face_plane is None:
            return "Click a flat face in the view."
        o, n = self.face_plane
        return f"Through ({', '.join(f'{x * 1e3:.0f}' for x in o)}) mm, normal {_dir(n)}"

    def plane(self):
        """(point m, unit normal) of the section plane set in the controls, or None."""
        if self.src_face.isChecked():
            if self.face_plane is None:
                return None
            o, n = self.face_plane
            return section_plane(dict(origin=o, normal=n, offset=self.offset.value() * 1e-3))
        return section_plane(dict(axis=self.axis.currentIndex(), value=self.value.value() * 1e-3))

    # ---- activation: the dialog that owns the picker has the view's attention ---------------------
    def activate(self):
        v = self.w.view
        if self._user_section is None:                   # picking shows its own planes; the user's comes back after
            self._user_section = {k: (list(x) if isinstance(x, list) else x) for k, x in v.section.items()}
        if not self.active:
            v.methodKey.connect(self._key)
            v.tabPressed.connect(self._next_opening)
            v.userSectionChanged.connect(self._user_section_set)
            v.emptyClicked.connect(self._empty_click)
        self.active = True
        self._method_changed()

    def deactivate(self):
        v = self.w.view
        if self.active:
            for sig, slot in ((v.methodKey, self._key), (v.tabPressed, self._next_opening),
                              (v.userSectionChanged, self._user_section_set), (v.emptyClicked, self._empty_click)):
                try:
                    sig.disconnect(slot)
                except (RuntimeError, TypeError):
                    pass
        self.active = False
        self._timer.stop()
        v.set_pick_mode("face")
        v.geo_curved = False
        v.show_pieces([])
        v.show_preview(None)
        v.select_faces([])
        v.show_row_faces([])
        v.set_openings([])
        v.plane_arrow = False
        u, self._user_section = self._user_section, None
        if self._own_plane and u is not None:            # the picker's plane shown: the user's section as it was
            self._syncing = True                         # (else the view shows the user's section: kept, P5)
            v.section.update(u)
            v.set_section(enabled=u["enabled"])
            self._syncing = False
        self._own_plane = False
        v._show_arrow()

    def _empty_click(self):
        """A plain click on empty space: the selection is cleared (SolidWorks), the dialog's list too."""
        if self.active:
            (self.owner_clear or self.clear_selection)()

    def _user_section_set(self, how: str):
        """The user set or removed the section while the tool is open (section tool OK, section off; Cancel back to
        a section not the picker's): it is the view's section now, and stays when the tool closes (P5)."""
        if how == "cancel" and self._own_plane:          # back to the picker's plane: as before
            return
        self._user_section, self._own_plane = None, False

    def _key(self, n):
        m = self.KEYS.get(n)
        if m in self.buttons and not self.buttons[m].isHidden():
            self.use(m)

    def _flip(self):
        if self.face_plane is not None and self.src_face.isChecked():
            o, n = self.face_plane
            self.face_plane = (o, -n)
            self._syncing = True
            self.offset.setValue(-self.offset.value())
            self._syncing = False
            self.face_lab.setText(self._face_text())
            self._push_plane()
            self._timer.start()
        else:
            self.w.view.flip_section()

    def _auto(self, kind, value):
        """A click in the view (Geometry): a piece of air on the plane, an edge (its loop), or a flat face (a plane
        through it); a curved face only when the dialog asks for it (a port's tube wall)."""
        if self.intercept is not None:                   # the tool's own clicks (a port's rims toggle there)
            self._last_hit = None
            if self.intercept(kind, value):
                return
        if self.before_pick is not None and (kind != "piece" or self.pieces_separate) and self.before_pick(kind, value):
            return                                       # the dialog's selection list took the click
        hit = getattr(self.w.view, "last_pick", None)
        if kind in ("edge", "face") and hit is not None and hit == getattr(self, "_last_hit", None) \
                and self.intercept is None and self.surface() is not None:   # the same edge / face again:
            from PySide6.QtWidgets import QApplication   # Ctrl deselects; a plain click keeps it (SolidWorks)
            if QApplication.keyboardModifiers() & Qt.ControlModifier:
                self._last_hit = None
                self.clear_selection()
            return
        self._last_hit = hit
        if kind == "piece":
            self.geo = "section"
            self._sec_visible()
            self._choose(value)
        elif kind == "edge":
            self.geo = "edge"
            self._sec_visible()
            self.w.view.show_pieces([])
            self.prompt.setText("Edge loop taken. Click another edge to change it. Tab: the next one under the cursor.")
            self._edge_picked(value)
        elif kind == "face":
            f = self.w.doc.faces.get(value)
            if f is None or f.type != "Plane":
                return
            self.geo = "section"
            self.face_tag = value
            self._face_picked(value)

    def _opening_clicked(self, index):
        """Detected: an opening clicked in the view."""
        if self.before_pick is not None and self.before_pick("opening", index):
            return
        for r in range(self.op_list.count()):
            if self.op_list.item(r).data(Qt.UserRole) == index:
                self.op_list.setCurrentRow(r)
                return

    def _next_opening(self):
        """Tab in Detected: the next free opening of the list."""
        if not self.active or self.method() != "opening":
            return
        free = [r for r in range(self.op_list.count()) if self.op_list.item(r).flags() & Qt.ItemIsEnabled]
        if free:
            cur = self.op_list.currentRow()
            nxt = next((r for r in free if r > cur), free[0])
            self.op_list.setCurrentRow(nxt)

    def _view_openings(self):
        items = []
        for r in range(self.op_list.count()):
            it = self.op_list.item(r)
            op = self._openings()[it.data(Qt.UserRole)]
            who = it.data(Qt.UserRole + 1)
            if who and str(who).startswith(SELECTION_TAG):  # on this dialog's selection list: clickable
                who = None
            items.append(dict(index=it.data(Qt.UserRole), centre=op.centre, normal=op.normal, area=op.area,
                              size=op.size, used=who, label=self._op_text(op), outline=getattr(op, "outline", None),
                              covers=getattr(op, "covers", ())))
        self.w.view.set_openings(items)

    def _toggles(self, *_):
        v = self.w.view
        if not self.sel_edges.isChecked() and not self.sel_faces.isChecked():
            (self.sel_faces if self.sender() is self.sel_edges else self.sel_edges).setChecked(True)
            return                                       # one of the two stays on
        if self.active and self.method() not in ("opening", "faces"):
            v.geo_edges, v.geo_faces = self.sel_edges.isChecked(), self.sel_faces.isChecked()
            v._hover_key = None

    def _sec_visible(self):
        on = self.method() == "section"
        self.sec.setVisible(on)
        self.w.view.plane_arrow = on and self.active and self.src_face.isChecked() and self.face_plane is not None
        self.w.view._show_arrow()

    def _method_changed(self, *_):
        if not any(rb.isChecked() for rb in self.buttons.values()):
            return
        m = self.method()
        geo = m in ("edge", "section")
        self.op_list.setVisible(m == "opening")
        self.op_lab.setVisible(m == "opening")
        self.sec.setVisible(m == "section")
        self.fc.setVisible(m == "faces")
        self.sel_edges.setVisible(geo)
        self.sel_faces.setVisible(geo)
        if not self.active:
            return
        view = self.w.view
        view.show_pieces([])
        view.select_faces(self._face_tags() if m == "faces" else [])
        view.set_openings([])
        view.plane_arrow = False
        view.geo_curved = self.curved
        if m == "faces":
            view.set_pick_mode("solid_face", self._solid_face_picked)
            self._faces_prompt()
        elif m == "opening":
            self._view_openings()
            view.set_pick_mode("opening", self._opening_clicked)
            self.prompt.setText("Click a detected opening in the view or the list. Tab: the next one.")
        else:
            view.geo_edges, view.geo_faces = self.sel_edges.isChecked(), self.sel_faces.isChecked()
            view.set_pick_mode("auto", self._auto)
            # the view's own section stays a view: the picker's plane comes only from a clicked face (or an axis)
            if m == "section" and (self.face_plane is not None or self.src_axis.isChecked()):
                self._push_plane()
                self._refresh_pieces_later()             # B-175: a section surface opens at once (the large model: 7 s)
            else:
                self.prompt.setText("Click an edge for its loop, or a flat face for a plane through it. "
                                    "Tab: next under the cursor.")
            self._sec_visible()
        self.changed.emit()

    def eventFilter(self, obj, ev):
        from PySide6.QtCore import QEvent
        if obj is self.op_list.viewport() and ev.type() == QEvent.MouseButtonPress and self.before_pick is not None:
            it = self.op_list.itemAt(ev.position().toPoint())
            if it is not None and self.before_pick("opening", it.data(Qt.UserRole)):
                return True
            return False
        if ev.type() == QEvent.KeyPress and ev.key() in (Qt.Key_Delete, Qt.Key_Backspace):
            for side in ("front", "rear"):                # Delete on a selected row removes that face (B-171)
                if obj is self.face_lists[side] and self.face_lists[side].selectedItems():
                    self._remove_selected(side)
                    return True
        if ev.type() in (QEvent.MouseButtonPress, QEvent.FocusIn):
            for side in ("front", "rear"):
                if obj in (self.face_lists[side], self.face_lists[side].viewport(), self.face_boxes[side]):
                    self.set_side(side)
        return False

    def set_side(self, side):
        """Clicks in the view now add faces to this box (its frame is highlighted). The other box's row selection
        goes: one selection across both boxes, as SolidWorks' selection boxes (B-171)."""
        self.side = side
        for k, box in self.face_boxes.items():
            box.setStyleSheet(f"QGroupBox{{border:2px solid {theme.ACC};}}" if k == side else "")
            if k != side:
                self.face_lists[k].clearSelection()
        self._faces_prompt()

    def _face_row_chosen(self, side):
        """A row selected in one box: the other box's selection goes (B-171)."""
        if self.face_lists[side].selectedItems():
            for k, lw in self.face_lists.items():
                if k != side and lw.selectedItems():
                    lw.clearSelection()
        self._light_rows()

    def _light_rows(self):
        """B-175: the faces of the selected rows lit in the hover colour over the picked faces' colour, as SolidWorks
        lights the item chosen in a selection box."""
        tags = []
        for side, lw in self.face_lists.items():
            for it in lw.selectedItems():
                i = lw.row(it)
                if 0 <= i < len(self.picked[side]):
                    t = self._doc_tag(self.picked[side][i])
                    if t is not None:
                        tags.append(t)
        self.w.view.show_row_faces(tags if self.active else [])

    def _remove_selected(self, side):
        """The Delete key on the selected rows of a box: those faces go (B-171)."""
        lw = self.face_lists[side]
        rows = sorted((lw.row(it) for it in lw.selectedItems()), reverse=True)
        for i in rows:
            lw.takeItem(i)
            self.picked[side].pop(i)
        if rows:
            self.w.view.select_faces(self._face_tags())
            self._light_rows()
            self.changed.emit()

    def _faces_prompt(self):
        if self.method() == "faces":
            self.prompt.setText("Click a box, then click faces in the view. Click a chosen face again to remove it.")

    def _doc_tag(self, fp):
        """Tag of the displayed face matching a fingerprint, or None: of the faces of that area within 1 mm, the
        nearest (B-171: the two faces of a 0.2 mm disk are 0.2 mm apart with one area, and the first one found was
        lit, the rear face for a picked front face)."""
        best = None
        for t, f in self.w.doc.faces.items():
            if abs(f.area - fp["area"]) <= 1e-6 * fp["area"] + 1e-12:
                d = float(np.linalg.norm(np.asarray(f.centre) - np.asarray(fp["centre"])))
                if d < 1e-3 and (best is None or d < best[0]):
                    best = (d, t)
        return best[1] if best is not None else None

    def _face_tags(self):
        return [t for side in self.picked.values() for fp in side if (t := self._doc_tag(fp)) is not None]

    def _add_face(self, side, fp):
        self.picked[side].append(fp)
        it = QListWidgetItem(f"{fp['area'] * 1e4:.1f} cm², centre ({', '.join(f'{x * 1e3:.0f}' for x in fp['centre'])}) mm")
        self.face_lists[side].addItem(it)

    def _remove_face(self, side, it):
        i = self.face_lists[side].row(it)
        self.face_lists[side].takeItem(i)
        self.picked[side].pop(i)
        self.w.view.select_faces(self._face_tags())
        self._light_rows()
        self.changed.emit()

    def _clear_faces(self):
        for side in self.picked:
            self.picked[side] = []
            self.face_lists[side].clear()
        self.set_side("front")
        self.w.view.select_faces([])
        self.changed.emit()

    def _solid_face_picked(self, tag):
        f = self.w.doc.faces[tag]
        fp = dict(centre=[float(x) for x in f.centre], area=float(f.area))
        for side in self.picked:                         # a chosen face: clicking it again removes it
            for i, q in enumerate(self.picked[side]):
                if self._doc_tag(q) == tag:
                    self._remove_face(side, self.face_lists[side].item(i))
                    return
        self._add_face(self.side, fp)
        self.w.view.select_faces(self._face_tags())
        self.changed.emit()

    # ---- edge -------------------------------------------------------------------------------------
    def _edge_picked(self, point_m):
        self.params["point"] = [float(x) for x in point_m]
        self.changed.emit()

    # ---- section plane: one plane shared with the view ----------------------------------------------
    def _adopt_view_plane(self):
        """Read the picker's plane back from the view after the drag arrow moved it."""
        sec = self.w.view.section
        if not sec["enabled"]:
            return
        self._syncing = True
        if sec["axis"] == 3:
            self.face_plane = (np.asarray(sec["origin"]) * 1e-3, np.asarray(sec["normal"], float))
            self.src_face.setChecked(True)
            self.offset.setValue(sec["value"])
            self.face_lab.setText(self._face_text())
        else:
            self.src_axis.setChecked(True)
            self.axis.setCurrentIndex(sec["axis"])
            self.value.setValue(sec["value"])
        self._syncing = False

    def _push_plane(self):
        v = self.w.view
        if not self._own_plane:                          # the user's section as it is now: back when the plane goes
            self._user_section = {k: (list(x) if isinstance(x, list) else x) for k, x in v.section.items()}
        self._own_plane = True                           # the view now shows the picker's plane
        self._syncing = True
        if self.src_face.isChecked() and self.face_plane is not None:
            o, n = self.face_plane
            v.section["flip"] = False
            v.set_section(enabled=True, origin=o * 1e3, normal=n, value=self.offset.value())
        elif not self.src_face.isChecked():
            v.section["flip"] = False
            v.set_section(enabled=True, axis=self.axis.currentIndex(), value=self.value.value())
        self._syncing = False
        self._sec_visible()

    def _axis_toggled(self, on):
        if on and self.active:
            self.geo = "section"
        self._controls_changed()

    def _controls_changed(self, *_):
        if self._syncing or not self.active or self.method() != "section":
            return
        if self.src_face.isChecked() and self.face_plane is None:
            self._ask_face()
            return
        self._push_plane()
        self._timer.start()

    def _view_moved(self):
        """The drag arrow moved the picker's plane in the view (never the user's own section)."""
        if self._syncing or not self.active or self.method() != "section" or not self._own_plane:
            return
        self._adopt_view_plane()
        self._timer.start()

    def _ask_face(self):
        if not self.active:
            return
        self.src_face.setChecked(True)
        self.w.view.show_pieces([])
        self.w.view.set_pick_mode("auto", self._auto)
        self.prompt.setText("Click a flat face, such as the chamber floor at the throat. The plane goes through it.")

    def _face_picked(self, tag):
        f = self.w.doc.faces[tag]
        n = np.asarray(f.normal, float)
        if self.outward:                                 # the offset positive out of the face, whatever the CAD
            from .light_preview import in_solid          # face's orientation: away from the solid
            c = np.asarray(f.centre, float)
            if in_solid(self.w.doc, c + n * 1e-3) and not in_solid(self.w.doc, c - n * 1e-3):
                n = -n
        self.face_plane = (np.asarray(f.centre, float), n)
        self.geo = "section"
        self._syncing = True
        self.src_face.setChecked(True)
        self.offset.setValue(0.0)
        self._syncing = False
        self.face_lab.setText(self._face_text())
        self._push_plane()
        self._refresh_pieces()
        if not self.pieces and self.rim_on_outer_face and self._rim_of_face(tag):
            return
        if not self.pieces:                              # an outside face (the mouth's rim plane): a plane just
            for off in (-2, 2, -5, 5, -10, 10, -20, 20):  # inside the cabinet, as near as the air allows
                o, n = self.face_plane
                if self.w.section_pieces(*section_plane(dict(origin=o, normal=n, offset=off * 1e-3))):
                    self.offset.setValue(float(off))     # (the offset control moves the plane and refreshes)
                    self._push_plane()
                    self._refresh_pieces()
                    break

    def _rim_of_face(self, tag) -> bool:
        """B-368: an outer face clicked, its plane cutting no inside air: the rim of the free detected opening in that
        face nearest the click, as a click on the rim's edge takes it (the face's plane moved 2 mm inside before).
        False when the face has no free opening."""
        at = getattr(self.w.view, "last_pick_point", None)
        f = self.w.doc.faces[int(tag)]
        best = None
        for r in range(self.op_list.count()):
            it = self.op_list.item(r)
            op = self._openings()[it.data(Qt.UserRole)]
            if op.rim is None or not it.flags() & Qt.ItemIsEnabled:
                continue
            on_face = (abs(abs(float(np.dot(op.normal, f.normal))) - 1) < 1e-3     # (by its plane and place, as
                       and abs(float(np.dot(np.asarray(op.centre) - np.asarray(f.centre), f.normal))) < 1e-3   # preselect)
                       and np.all(np.asarray(op.centre) >= f.bbox[:3] - 1e-3)
                       and np.all(np.asarray(op.centre) <= f.bbox[3:] + 1e-3))
            if not on_face:
                continue
            ring = np.asarray(op.outline, float) if op.outline is not None else np.asarray([op.centre], float)
            d = float(np.min(np.linalg.norm(ring - np.asarray(at, float), axis=1))) if at is not None else 0.0
            if best is None or d < best[0]:
                best = (d, op)
        if best is None:
            return False
        self.face_plane, self.face_tag = None, None
        self.face_lab.setText(self._face_text())
        self.pieces, self.chosen, self.piece = [], [], None
        self.piece_list.clear()
        self.w.view.show_pieces([])
        self._view_section_back()
        self.geo = "edge"
        self._sec_visible()
        self.prompt.setText("Rim of the opening in this face taken. Click another edge or face to change it.")
        self._edge_picked(best[1].rim)
        return True

    def _refresh_pieces_later(self):
        """The plane moved (the offset, the drag arrow): its pieces when known, else found in a worker process while
        the view stays free (B-240). The pieces of the plane before are taken off the view meanwhile."""
        pl = self.plane()
        if pl is None or not self.active:
            return
        o, n = pl

        def arrived(po, pn):
            q = self.plane() if self.active else None
            if q is not None and np.allclose(q[0], po) and np.allclose(q[1], pn):
                self._refresh_pieces()
        if self.w.section_pieces_later(o, n, arrived):
            self._refresh_pieces()
        else:
            self.w.view.show_pieces([])
            self.prompt.setText("Finding the pieces of air on this plane.")

    def _refresh_pieces(self):
        pl = self.plane()
        if pl is None or not self.active:
            return
        o, n = pl
        self.pieces = self.w.section_pieces(o, n)
        keep = _piece_containing(self.pieces, self.params.get("point"), n)
        self.piece_list.blockSignals(True)
        self.piece_list.clear()
        for i, pc in enumerate(self.pieces):
            self.piece_list.addItem(f"Piece {i + 1}: {pc['area'] * 1e4:.1f} cm², centre "
                                    f"({', '.join(f'{x * 1e3:.0f}' for x in pc['centre'])}) mm")
        self.piece_list.blockSignals(False)
        if keep is None and len(self.pieces) == 1:
            keep = 0
        self.piece = keep
        self.chosen = [keep] if keep is not None else []
        for q in self.params.get("points") or []:            # a surface of several pieces: all of them
            j = _piece_containing(self.pieces, q, n)
            if j is not None and j not in self.chosen:
                self.chosen.append(j)
        self.w.view.show_pieces(self.pieces, self._lit())
        if self.pieces:                                  # a plane chosen: only its pieces light and take a click
            self.w.view.set_pick_mode("pieces", lambda i: self._auto("piece", i))   # until Esc (V10)
        else:
            self.w.view.set_pick_mode("auto", self._auto)   # no air on it: another face, a new plane
        self._select_rows()
        self._suggest_split()
        if not self.pieces:
            self.prompt.setText("This plane cuts no inside air. Move it or click another face.")
        else:
            self.prompt.setText(f"The plane cuts {len(self.pieces)} piece{'s' if len(self.pieces) != 1 else ''} of "
                                "air. Click one in the view or the list.")
        self.changed.emit()

    def _piece_row(self, row):
        self._choose(row if row >= 0 else None)

    def _listed(self) -> list[int]:
        """The pieces on this plane the dialog has listed (a driver each), not the current choice (B-124)."""
        if self.listed_points is None:
            return []
        out = []
        for q in self.listed_points() or []:
            j = self.piece_of(q)
            if j is not None and j not in out:
                out.append(j)
        return out

    def piece_of(self, q) -> int | None:
        """The piece of air on the current plane that holds point q (m), or None (no plane, another plane)."""
        pl = self.plane()
        if not self.pieces or pl is None or q is None:
            return None
        o, n = (np.asarray(x, float) for x in pl)
        q = np.asarray(q, float)
        if abs(float((q - o) @ n)) > 1e-3:
            return None
        return _piece_containing(self.pieces, q, n)

    def _lit(self) -> list[int]:
        """Every selected piece: the chosen ones and the listed ones, all in the selection colour (B-124)."""
        return list(self.chosen) + [j for j in self._listed() if j not in self.chosen]

    def _select_rows(self):
        lit = set(self._lit())
        self.piece_list.blockSignals(True)
        for r in range(self.piece_list.count()):
            self.piece_list.item(r).setSelected(r in lit)
        self.piece_list.blockSignals(False)

    def relight(self):
        """The dialog's list changed: the lit pieces follow it."""
        if self.active and self.pieces and self.method() == "section":
            self.w.view.choose_piece(self._lit())
            self._select_rows()

    def _list_selection(self):
        listed = set(self._listed())                     # listed pieces: rows of the dialog's list, not of the choice
        rows = sorted(r for r in (self.piece_list.row(it) for it in self.piece_list.selectedItems()) if r not in listed)
        if rows == sorted(self.chosen):
            return
        self.chosen = []
        for r in rows:
            self._choose(r, add=True)
        if not rows:
            self._choose(None)

    def _choose(self, i, add=None):
        """Choose a piece; with Ctrl held (or add=True) add it to (or take it from) the chosen pieces."""
        from PySide6.QtWidgets import QApplication
        if add is None:
            add = bool(QApplication.keyboardModifiers() & Qt.ControlModifier)
        if i is None:
            self.chosen = []
        elif add and self.chosen:
            self.chosen = [x for x in self.chosen if x != i] if i in self.chosen else self.chosen + [i]
        else:
            self.chosen = [i]
        self.piece = self.chosen[0] if self.chosen else None
        if self.piece is not None and 0 <= self.piece < len(self.pieces):
            self.params["point"] = [float(x) for x in self.pieces[self.piece]["point"]]
        self._select_rows()
        self.w.view.choose_piece(self._lit())
        self._suggest_split()
        self.changed.emit()

    def _split_neighbours(self) -> list[int]:
        """Pieces next to the chosen ones across a brace plate (sensed or defined, <= 25 mm gap): one passage that
        braces divide. A plate without openings that is not a brace (a divider between two paths) does not count."""
        if not self.chosen or self.plane() is None:
            return []
        _, n = self.plane()
        u = np.cross(n, [1, 0, 0] if abs(n[0]) < 0.9 else [0, 1, 0])
        u /= np.linalg.norm(u)
        w = np.cross(n, u)

        def box(pc):
            P = np.asarray(pc["mesh"]["points"], float)
            q = np.c_[P @ u, P @ w]
            return q.min(axis=0), q.max(axis=0)
        boxes = [box(pc) for pc in self.pieces]
        o = np.asarray(self.plane()[0], float)
        b = self.w.build
        plates = [(np.asarray(pl["centre"], float), np.asarray(pl["normal"], float), pl["thickness"], np.asarray(pl["bbox"], float))
                  for pl in list((b.check or {}).get("braces", []) if b else []) + list(b.braces.values() if b else [])]

        def brace_in_gap(la, ha, lo, hi):
            """A brace plate (sensed or defined) fills the gap between two pieces: not a divider between paths."""
            mid = np.where(lo > ha, (ha + lo) / 2, np.where(la > hi, (hi + la) / 2, (np.maximum(la, lo) + np.minimum(ha, hi)) / 2))
            X = o - (o @ u) * u - (o @ w) * w + mid[0] * u + mid[1] * w
            for c, nb, t, bb in plates:
                pad = t + 0.005                              # bbox of one face: the mid-plane lies t/2 behind it
                if abs(nb @ n) < 0.1 and abs((X - c) @ nb) <= t / 2 + 0.003 and np.all(X >= bb[:3] - pad) and np.all(X <= bb[3:] + pad):
                    return True
            return False
        out, frontier = [], list(self.chosen)
        while frontier:
            a = frontier.pop()
            for j, (lo, hi) in enumerate(boxes):
                if j in self.chosen or j in out:
                    continue
                la, ha = boxes[a]
                gap = np.maximum(lo - ha, la - hi)           # per in-plane axis: > 0 apart, < 0 overlapping
                if (gap[0] <= 0.025 and gap[1] < -0.005) or (gap[1] <= 0.025 and gap[0] < -0.005):
                    if max(gap) > 0.0005 and brace_in_gap(la, ha, lo, hi):    # separated by a brace plate
                        out.append(j)
                        frontier.append(j)
        return out

    def _suggest_split(self):
        nb = self._split_neighbours()
        self._split = nb
        self.split_btn.setVisible(bool(nb))
        if nb:
            self.split_btn.setText(f"+{len(nb)} piece{'s' if len(nb) != 1 else ''} split from it by braces: add them")

    def _add_split_pieces(self):
        for j in list(getattr(self, "_split", [])):
            if j not in self.chosen:
                self._choose(j, add=True)

    # ---- result -------------------------------------------------------------------------------------
    def surface(self) -> dict | None:
        """Surface parameters for the definition, or None while incomplete."""
        m = self.method()
        if m == "opening":
            r = self.op_list.currentRow()
            if r < 0 or not (self.op_list.item(r).flags() & Qt.ItemIsEnabled):
                return None
            return dict(method="opening", opening=self._openings()[self.op_list.item(r).data(Qt.UserRole)].fingerprint())
        if m == "edge":
            return dict(method="edge", point=self.params["point"]) if "point" in self.params else None
        if m == "faces":
            if not self.picked["front"] or not self.picked["rear"]:
                return None
            return dict(method="faces", front=list(self.picked["front"]), rear=list(self.picked["rear"]))
        if self.piece is None or self.piece >= len(self.pieces):
            return None
        pt = [float(x) for x in self.pieces[self.piece]["point"]]
        more = [[float(x) for x in self.pieces[i]["point"]] for i in self.chosen if i < len(self.pieces)]
        extra = dict(points=more) if len(more) > 1 else {}
        if self.src_face.isChecked():
            o, n = self.face_plane
            return dict(method="section", origin=[float(x) for x in o], normal=[float(x) for x in n],
                        offset=self.offset.value() * 1e-3, point=pt, **extra)
        return dict(method="section", axis=self.axis.currentIndex(), value=self.value.value() * 1e-3, point=pt, **extra)

