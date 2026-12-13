"""The four panes around the 3D view: element tree, workflow / selection / log, and results."""
from __future__ import annotations

import datetime as _dt

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtWidgets import (QFrame, QHBoxLayout, QHeaderView, QLabel, QPlainTextEdit, QTabWidget, QTableWidget,
                               QTableWidgetItem, QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget)

from . import theme

TYPE_ICON = {"Plane": "square-outline", "Cylinder": "cylinder", "Sphere": "circle-outline", "Torus": "circle-double",
             "Cone": "cone"}


class _Head(QWidget):
    """A pane's title bar: a double-click asks for the pane to fill the window (or to go back)."""
    doubleClicked = Signal()

    def mouseDoubleClickEvent(self, ev):
        self.doubleClicked.emit()
        ev.accept()


def pane(title: str, body: QWidget, icon: str) -> QFrame:
    box = QFrame()
    box.setObjectName("pane")
    v = QVBoxLayout(box)
    v.setContentsMargins(0, 0, 0, 0)
    v.setSpacing(0)
    head = _Head()
    head.setObjectName("paneHead")
    box.head = head
    head.setFixedHeight(30)
    h = QHBoxLayout(head)
    h.setContentsMargins(10, 0, 6, 0)
    ic = QLabel()
    ic.setPixmap(theme.icon(icon, theme.ACC).pixmap(15, 15))
    ic.setStyleSheet("background:transparent;")
    h.addWidget(ic)
    t = QLabel(title)
    t.setObjectName("paneTitle")
    t.setToolTip("Double-click: maximise or restore the pane")   # on the title only, not over the pane's controls
    box.title_label = t
    h.addWidget(t, 1)
    v.addWidget(head)
    inner = QWidget()
    il = QVBoxLayout(inner)
    il.setContentsMargins(6, 6, 6, 6)
    il.addWidget(body)
    v.addWidget(inner, 1)
    # a set minimum: the pane's size is the user's (splitter handles), not its content's (VM5: a long log or result
    # line widened the pane and moved the others); content wider than the pane is clipped or scrolls
    box.setMinimumSize(160, 90)
    return box


def count(n: int, one: str, many: str | None = None) -> str:
    """'1 driver', '2 drivers' (audit C14)."""
    return f"{n} {one if n == 1 else (many or one + 's')}"


DEFAULT_EAR = "Default ear"                               # the listening point used when no ear is defined
ELEMENT_ICON = {"boundary": "vector-square", "driver": "speaker", "passive_radiator": "speaker-off", "port": "pipe", "brace": "view-grid-outline", "floor": "floor-plan",
                "wall": "wall", "ear": "ear-hearing"}
STATUS_ICON = {  # level -> (icon, colour); "incomplete" = the definition is not finished yet, not an error
    "ok": ("check-circle", "OK"), "note": ("information-outline", "NOTE"), "incomplete": ("progress-clock", "PENDING"),
    "warning": ("alert", "WARN"), "error": ("close-circle", "ERR")}


def brace_plate(br: dict) -> str:
    """A defined brace's plate as the Brace tool and the tree give it: '9 mm, 0.26 L, 41 % open, 2 openings'. Without
    openings a kept plate says so. An ignored one says nothing here: its note does (B-380, B-383)."""
    txt = f"{br['thickness'] * 1e3:.0f} mm, {br['volume'] * 1e3:.2f} L"
    n = int(br.get("holes") or 0)
    if n:
        return f"{txt}, {br['open_ratio'] * 100:.0f} % open, {count(n, 'opening')}"
    return txt + (", no openings" if br.get("mode", "keep") == "keep" else "")


BAFFLE_TIP = "Round cut-outs of 100 mm or more: likely the driver baffle, not a brace"
_KIND_WORD = {"chamber": "chamber", "line": "1D line"}
ROLE = Qt.UserRole + 1          # ("element", name) | ("region", key, name) | ("detected", plate dict) | ("geometry", path)
#                                 (key: engine.definition.region_key, the surfaces; [] for a sliver)
                                # | ("slivers", [names])


class ElementTree(QTreeWidget):
    """Project / geometry / element hierarchy. Faces carry their tag; elements and regions carry ROLE data."""
    faceSelected = Signal(int)
    editRequested = Signal(str)                 # element name
    deleteRequested = Signal(str)
    renameRegionRequested = Signal(list, str)   # caps, current name
    regionModelRequested = Signal(list, object) # caps, "chamber" | "line" | None (automatic)
    allModelsRequested = Signal(object)         # Air domains > Model: every inside space "tier2" | None (automatic)
    pruneModelsRequested = Signal()             # Air domains: stored models matching no space removed
    placeStuffingRequested = Signal()           # Air domains: stuffing matching no space asked again (B-259)
    regionLossesRequested = Signal(list, str)   # caps, region name
    splitRequested = Signal(str)                # region name: Check paths
    isolateRequested = Signal(str)              # region name: show only the faces around it
    braceRequested = Signal(dict, str)          # a detected plate, mode: define it as a brace
    environmentRequested = Signal()             # the Environment folder or a plane in it: the Environment dialog
    bracesRequested = Signal(list, str)         # several detected plates (multi-select), one undo step
    capSelected = Signal(str)
    regionSelected = Signal(str)                # an air space selected: shown in the view
    regionsSelected = Signal(list)              # several air spaces (the slivers folder): all shown in the view
    elementsSelected = Signal(list)             # several elements (Ctrl / Shift+click): all shown in the view
    deleteManyRequested = Signal(list)          # several elements deleted in one step
    flipRequested = Signal(list)                # drivers: swap front and rear
    healingSelected = Signal(str, int)          # a row of the Healing node: (group, index; -1 the whole group); ""
                                                # when the selection leaves the node
    healingRequested = Signal()                 # Healing settings...: the dialog again, healed again on OK
    healAssemblyRequested = Signal()            # Heal assembly... on the geometry file: check, then the dialog
    facetsRequested = Signal()                  # Simplify faceted surfaces... on the geometry file

    def __init__(self):
        super().__init__()
        self.setColumnCount(3)
        self.setHeaderLabels(["Element", "Definition", ""])
        self.setIndentation(16)
        self.setIconSize(QSize(16, 16))
        self.setAlternatingRowColors(True)
        h = self.header()
        h.setStretchLastSection(False)
        h.setSectionResizeMode(0, QHeaderView.Interactive)
        h.setSectionResizeMode(1, QHeaderView.Stretch)
        h.setSectionResizeMode(2, QHeaderView.Fixed)
        self.setColumnWidth(0, 230)
        self.setColumnWidth(2, 30)          # status is an icon; the wording is in its tooltip (audit A6: narrow)
        self.face_items: dict[int, QTreeWidgetItem] = {}
        self.setSelectionMode(QTreeWidget.ExtendedSelection)   # Ctrl+click adds, Shift+click a range (CAD trees)
        self.itemSelectionChanged.connect(self._sel)
        self.itemDoubleClicked.connect(self._double)
        self.setContextMenuPolicy(Qt.CustomContextMenu)
        self.customContextMenuRequested.connect(self._menu)
        self.populate(None, None)

    def _node(self, parent, a, b="", status=None, icon="file-outline", color=theme.TXT2):
        it = QTreeWidgetItem(parent, [a, b, ""])
        if b:                                            # a definition cut at the column edge: whole in the tooltip
            it.setToolTip(1, b)
        it.setIcon(0, theme.icon(icon, color))
        if status == "ok":
            it.setIcon(2, theme.icon("check-circle", theme.OK))
            it.setToolTip(2, "valid")
        elif status == "pending":
            it.setIcon(2, theme.icon("clock-outline", theme.PENDING))
            it.setToolTip(2, "defined in a later phase")
            for c in range(3):
                it.setForeground(c, Qt.gray)
        return it

    checks: dict = {}                            # subject -> [(level, text)] from the Tier 1 setup checks
    healing = None                               # the window's healing record (window_healing) or None
    facets_offer = False                         # faceted panels found and not simplified (window_facets)
    quality = None                               # the Model quality row: engine.quality.grade (window_facets)
    parts = 1                                    # bodies in the model's STEP (an assembly: several)
    paths = None                                 # engine.paths.Paths for the definition as it is (or None)
    colours: dict = {}                           # air space -> (r, g, b): its swatch and its path in the view
    colour_menu = None                           # (menu, air space): adds 'Colour: Acoustic line N' (the window's)
    tier2_fallback: dict = {}                    # air space -> (Tier 1 kind, reason): set to Tier 2, run as Tier 1
    tier2_ranges: dict = {}                      # air space -> (lo, hi, text, lossy): solved by the FEM in the last run
    tier2_whole = False                          # the last run was a whole-interior run (Analysis > Tier 2)
    choices: dict = {}                           # air space -> the user's model ("chamber", "line", "tier2") or None
    t2_refusal: dict = {}                        # air space -> why Tier 2 is not possible there (the submenu greys it)
    unmatched: list = []                         # stored region models whose surfaces bound no space

    def populate(self, doc, project_name: str | None, build=None, definition=None, kinds=None, keep_selection=False):
        """The tree rebuilt. keep_selection (a rebuild of the same model, no tool open): the rows selected before that
        still exist are selected again and the window redraws their highlight; a row gone (deleted, undone) takes
        its highlight with it (VM round 8 V4: a deleted port's ends kept glowing)."""
        self.kinds = kinds or {}                 # the kind each space is modelled as (after a run: the solved one)
        self.choices = {r["name"]: definition.model_of(r) for r in build.regions if not r["exterior"]} \
            if build is not None and definition is not None else {}       # (by region_key: a sliver has none)
        self.parts = int(getattr(doc, "parts", 1) or 1) if doc is not None else 1
        self.driver_names = {e.name for e in definition.driver_like()} if definition is not None else set()
        self.blockSignals(True)
        state, scroll = self._expansion(), self.verticalScrollBar().value()
        chosen = [self._key(it) for it in self.selectedItems()]
        self.clear()
        self.face_items = {}
        self._sliver_node = None
        root = self._node(self, project_name or "Untitled project", "project folder" if project_name else "not saved",
                          icon="folder-home-outline", color=theme.ACC)
        geo = self._node(root, "Geometry", icon="folder-outline", color="#c8a24a")
        if doc is not None:
            n_s = len(doc.solids)
            f = self._node(geo, doc.path.name, f"{n_s} solid{'s' if n_s != 1 else ''}, {doc.n_faces} faces, mm", "ok",
                           icon="file-cad", color=theme.ACC)
            f.setData(0, ROLE, ("geometry", str(doc.path)))
            for i, s in enumerate(doc.solids):
                self._node(f, f"Body {i + 1}", f"{s['volume'] * 1e3:.2f} L solid", icon="cube-outline")
            faces = self._node(f, "Faces", f"{doc.n_faces}", icon="vector-square")
            groups: dict[str, list] = {}
            for face in sorted(doc.faces.values(), key=lambda x: x.tag):
                groups.setdefault(face.type, []).append(face)
            for typ, items in sorted(groups.items()):
                g = self._node(faces, typ, f"{len(items)} faces", icon=TYPE_ICON.get(typ, "shape-outline"))
                for face in items:
                    it = self._node(g, f"Face {face.tag}", f"{face.area * 1e4:.1f} cm²",
                                    icon=TYPE_ICON.get(typ, "shape-outline"))
                    it.setData(0, Qt.UserRole, face.tag)
                    self.face_items[face.tag] = it
            if doc.thicknesses:
                self._node(f, "Panels", ", ".join(f"{t * 1e3:g}" for t in doc.thicknesses[:4]) + " mm", icon="layers-outline")
            ex = doc.extrusion
            self._node(f, "2.5D check", (f"passes along {'XYZ'[ex.get('axis', 2)]}: " if ex["ok"] else "not extruded: ")
                       + f"{ex['n_faces']} internal walls",
                       "ok" if ex["ok"] else None, icon="axis-z-arrow")
            q = self.quality
            if q:                                        # block K: the grade, one sentence of advice, the counts
                qi = self._node(f, "Model quality", q["text"], icon="check-decagram-outline")
                qi.setData(0, ROLE, ("quality",))
                self._flag(qi, {"good": "ok", "fair": "note", "poor": "warning"}[q["grade"]],
                           "" if q["grade"] == "good" else q["text"])
                qi.setToolTip(1, q["tip"])
            if self.healing:
                self._healing_nodes(geo, self.healing)
        if build is None or definition is None:
            for name in ("Air domains", "Elements", "Environment", "Observers"):
                self._node(root, name, "after import", "pending" if doc is None else None, icon="folder-outline")
        else:
            self._definition_nodes(root, build, definition)
        same = doc is not None and (doc is getattr(self, "_doc", None) or getattr(self, "_doc_path", None) == doc.path)
        if state and same:
            self._restore(state)                         # the user's own expansion stays (a rebuild, a save)
        else:
            self.expandToDepth(2)                        # a new model: the top levels open, the faces closed
            for it in self.face_items.values():
                it.parent().setExpanded(False)
            if self._sliver_node is not None:            # and the slivers
                self._sliver_node.setExpanded(False)
        self._doc, self._doc_path = doc, (doc.path if doc is not None else None)   # (a first save moves the path)
        if chosen and keep_selection and same:
            self._select_keys(chosen)
        self.verticalScrollBar().setValue(scroll)
        self.blockSignals(False)
        if chosen and keep_selection:
            self._sel(replay=True)                       # the highlight from the new build, or cleared

    def _healing_nodes(self, geo, h):
        """Geometry > Healing: the joints glued, holes filled, bodies left out and what stayed open, one row each
        below; a row selected is marked in the 3D view, right-click reopens the settings."""
        from .healing_dialog import body_name, hole_text, joint_text, volume_text
        rep = h.get("report", {})
        glued, filled, bodies = rep.get("glued", []), rep.get("holes_filled", []), h.get("bodies", [])
        opened = [joint_text(j) for j in rep.get("open", [])] + [hole_text(x) for x in rep.get("holes_open", [])]
        s = h.get("settings", {})
        root = self._node(geo, "Healing", f"{len(glued)} glued, {len(filled)} filled, {len(bodies)} left out", "ok",
                          icon="auto-fix", color=theme.ACC)
        holes = "through-holes too" if s.get("fill_through") else "inner through-holes open"
        root.setToolTip(0, f"Glue joints ≤ {float(s.get('glue_max', 1.0)):g} mm, fill holes ≤ "
                           f"Ø{float(s.get('hole_max', 15.0)):g} mm, {holes}. Right-click to edit")
        root.setData(0, ROLE, ("healing", "all", -1))
        groups = [("glued", "Glued joints", [joint_text(j) for j in glued], "link-variant"),
                  ("filled", "Filled holes", [hole_text(x) for x in filled], "circle-slice-8"),
                  ("left_out", "Left out", [f"{body_name(b['body'])} · {volume_text(b['volume'])}" for b in bodies],
                   "eye-off-outline")]
        if opened:
            groups.append(("open", "Left open", opened, "alert-circle-outline"))
        for key, label, rows, icon in groups:
            g = self._node(root, label, str(len(rows)), icon=icon,
                           color=theme.WARN if key == "open" else theme.TXT2)
            g.setData(0, ROLE, ("healing", key, -1))
            for i, text in enumerate(rows):
                it = self._node(g, text, "", icon=icon, color=theme.WARN if key == "open" else theme.TXT2)
                it.setToolTip(0, text)
                it.setData(0, ROLE, ("healing", key, i))
        return root

    @staticmethod
    def _key(it) -> tuple:
        k = []
        while it is not None:
            k.append(it.text(0))
            it = it.parent()
        return tuple(reversed(k[:-1]))                   # without the project row (renamed on save)

    def _select_keys(self, keys: list):
        """The rows with these item paths selected again (signals blocked by the caller)."""
        want = set(keys)
        stack = [self.topLevelItem(i) for i in range(self.topLevelItemCount())]
        while stack:
            it = stack.pop()
            if self._key(it) in want:
                it.setSelected(True)
            stack.extend(it.child(i) for i in range(it.childCount()))

    def _expansion(self) -> dict:
        """{item path: expanded} of every item with children."""
        out = {}
        stack = [self.topLevelItem(i) for i in range(self.topLevelItemCount())]
        while stack:
            it = stack.pop()
            if it.childCount():
                out[self._key(it)] = it.isExpanded()
                stack.extend(it.child(i) for i in range(it.childCount()))
        return out

    def _restore(self, state: dict):
        """Items expanded as the user left them; an item that is new stays closed (no auto-expand)."""
        stack = [self.topLevelItem(i) for i in range(self.topLevelItemCount())]
        for it in stack:
            it.setExpanded(True)
        while stack:
            it = stack.pop()
            for i in range(it.childCount()):
                c = it.child(i)
                if c.childCount():
                    k = self._key(c)                     # a new folder opens, anything new deeper stays shut
                    c.setExpanded(state.get(k, len(k) <= 1))
                    stack.append(c)

    def selected_elements(self) -> list[str]:
        out = []
        for it in self.selectedItems():
            r = it.data(0, ROLE)
            name = r[1] if r and r[0] == "element" else r[2] if r and r[0] == "subsurface" else None
            if name is not None and name not in out:    # a sub-surface (B-119): its element
                out.append(name)
        return out

    def keyPressEvent(self, ev):
        """Delete (or Backspace): delete the selected elements (one undo step)."""
        if ev.key() in (Qt.Key_Delete, Qt.Key_Backspace):
            names = self.selected_elements()
            if len(names) > 1:
                self.deleteManyRequested.emit(names)
                ev.accept()
                return
            it = self.currentItem()
            r = it.data(0, ROLE) if it is not None else None
            if r and r[0] in ("element", "subsurface"):   # a sub-surface (B-119): its element
                self.deleteRequested.emit(r[1] if r[0] == "element" else r[2])
                ev.accept()
                return
        super().keyPressEvent(ev)

    def _flag(self, it, level, text):
        level = {"warn": "warning", "err": "error"}.get(level, level)
        icon, colour = STATUS_ICON[level]
        it.setIcon(2, theme.icon(icon, getattr(theme, colour)))
        label = {"ok": "", "note": "Note", "incomplete": "Not finished yet", "warning": "Warning", "error": "Error"}[level]
        from ..engine.definition import lead
        tip = (lead(label, text) if text else label) if label else (text or "valid")
        it.setToolTip(2, tip)
        if level != "ok":
            it.setToolTip(1, tip)

    def _definition_nodes(self, root, b, d):
        slivers = [r["name"] for r in b.regions if not r["exterior"] and r["volume"] < 1e-5]
        enclosed = sum(1 for r in b.regions if not r["exterior"]) - len(slivers)
        air = self._node(root, "Air domains", f"{enclosed} enclosed" + (f", {count(len(slivers), 'sliver')}" if slivers
                                                                         else ""), icon="folder-outline", color="#c8a24a")
        air.setData(0, ROLE, ("airdomains",))
        if self.checks.get("Air domains"):              # a stored model or stuffing that matches no space (B-255)
            self._flag(air, *self._worst(self.checks["Air domains"]))
        sl_node = None                                  # the slivers in a folder of their own, closed (the user, COMPOUND5:
        for r in b.regions:                              # they took a screen of rows)
            if r["exterior"]:
                it = self._node(air, "Exterior", "outside air", icon="earth")
            else:
                from ..engine.definition import caps_text, list_names, names_text, terminal_caps
                from ..engine.tier1 import GROUP
                term = terminal_caps(b, r)                   # less the drivers whose rear is sealed in the driver
                walls = [c for c in r["caps"] if c not in term]
                caps = caps_text(term, d) if term else (f"behind {names_text(walls)} · Rear: Sealed back, not coupled" if walls
                                                        else "sealed")
                sliver = r["volume"] < 1e-5
                vol = f"{r['volume'] * 1e6:.2f} cm³, touching faces" if sliver else f"{r['volume'] * 1e3:.2f} L"
                used = self.kinds.get(r["name"])         # Tier 1 (or Tier 2: engine.tier2); after a run the kind
                kind = "" if sliver else {"line": "1D line", "chamber": "chamber", "tier2": "Tier 2 (FEM)"}.get(used, "")
                fb = None if sliver else self.tier2_fallback.get(r["name"])
                t2 = not sliver and self.choices.get(r["name"]) == "tier2"
                if fb is not None:                       # set to Tier 2, solved as Tier 1: what ran, with a warning
                    kind = f"Tier 2 (FEM) → Tier 1 {fb[0]}"
                elif t2:                                 # the user's Tier 2; after a run the FEM range used (a Tier
                    rg = self.tier2_ranges.get(r["name"])    # 2 space assembled as its Tier 1 line is still FEM)
                    kind = (f"Tier 2 FEM, {'lossy' if rg[3] else 'lossless'} {rg[2]}" if rg else "Tier 2 (FEM)")
                lo = d.losses_of(r)
                loss = ", ".join(([f"QB {lo['QB']:g}"] if lo.get("QB") else []) +
                                 ([f"stuffed {lo['stuffing']['density']:g} kg/m³"] if lo.get("stuffing") else []))
                sp_ = self.paths.spaces.get(r["name"]) if self.paths is not None else None
                if sp_ is not None and sp_.kind not in ("chamber", "tier2"):       # the path's length (Tier 1's after a run)
                    kind += f", {'Tier 1 path' if sp_.exact else 'Est. Tier 1 path'} {sp_.length:.2f} m"
                    if sp_.area_range:
                        kind += f", {sp_.area_range[0] * 1e4:.0f}-{sp_.area_range[1] * 1e4:.0f} cm²"
                rg = None if sliver or t2 or fb is not None else self.tier2_ranges.get(r["name"])
                if rg is not None:                       # solved by the FEM of a whole-interior run (B-068): said
                    ch = {"chamber": "Chamber", "line": "1D line", "tier2": "Tier 2 (FEM)"}.get(   # first; the
                        self.choices.get(r["name"]), "Automatic")    # Model menu's choice (unchanged by the run)
                    kind = f"Tier 2 FEM of all air spaces, {'lossy' if rg[3] else 'lossless'} {rg[2]} · Model: {ch}"
                if sliver and sl_node is None:           # leaves slivers out: no model kind on their rows
                    sl_node = self._sliver_folder(air, slivers)
                it = self._node(sl_node if sliver else air, r["name"], f"{vol} · {caps}" + (f" · {kind}" if kind else "")
                                + (f" · {loss}" if loss else ""), icon="weather-windy")
                if r["name"] in self.colours:
                    from .dialogs import swatch
                    it.setIcon(0, swatch(self.colours[r["name"]]))
                if sp_ is not None:
                    lead = f"{sp_.kind.capitalize()}, {sp_.reason.rstrip('.')}."   # the kind joined by a comma: a
                    if sp_.mirror:                                              # reason with a colon stays one colon
                        lead += f" {sp_.mirror[:1].upper()}{sp_.mirror[1:]}."
                    it.setToolTip(0, lead)
                    for key, (_, x) in sorted(sp_.taps.items(), key=lambda t: t[1][1]):
                        st = getattr(sp_, "stubs", {}).get(key)
                        self._node(it, key, f"tapped at {x:.2f} m from "
                                   + (list_names(sp_.a.split(GROUP)) if sp_.a else "the closed end")
                                   + (f", {st:.2f} m off the line" if st else ""), icon="speaker")
                    if sp_.closed_end is not None:           # the user 3.12: the rule's reason in the tooltip
                        nd = self._node(it, "Closed end", "", icon="square-outline")
                        nd.setToolTip(0, "Found by the flow. No boundary needed.")
                    if sp_.mirror:                       # two spaces, mirror images of each other (VM 04.11:
                        nd = self._node(it, "Mirror image", sp_.mirror, icon="flip-horizontal")   # Mirror or
                        nd.setToolTip(0, "Mirror image of another air space. Its path is measured once and copied")
                    mp = getattr(sp_, "mirror_plane", None)
                    if mp:
                        nd = self._node(it, "Symmetric", f"about {'xyz'[mp[0]]} = {mp[1] * 1e3:.0f} mm",
                                        icon="flip-horizontal")
                        nd.setToolTip(0, "Symmetric about a plane through itself. The path is measured on one half.")
                    for f in sp_.forks:
                        if not f.error:                  # mirror pair / divided duct: summed in one profile
                            nd = self._node(it, f.nature.capitalize(), f"{f.paths} passages over {f.share:.0%}",
                                            icon="call-split")
                            nd.setToolTip(0, "Summed in one area profile.")
                            continue
                        if getattr(sp_, "tier2", False):   # set to Tier 2: the FEM solves them; no cut offered
                            fk = self._node(it, f"Fork: {f.kind}", f"{f.paths} parallel paths over {f.share:.0%}. "
                                            "Tier 2 solves them in its range", icon="call-split", color=theme.WARN)
                            self._flag(fk, "warning", "the flow splits here: one area profile outside the Tier 2 range")
                            continue
                        fk = self._node(it, f"Fork: {f.kind}", f"{f.paths} parallel paths over {f.share:.0%}. "
                                        f"Check paths offers {count(len(f.cuts), 'cut')}", icon="call-split",
                                        color=theme.ERR)
                        self._flag(fk, "error", "the flow splits here")
                    for pk in getattr(sp_, "pockets", []) or []:
                        pn = self._node(it, f"{pk['kind'].capitalize()} {pk['volume'] * 1e3:.1f} L", pk["text"],
                                        icon="tray-arrow-down")
                        if pk.get("detail"):             # the driver sides the text counts, named
                            pn.setToolTip(1, f"{pk['text']}\n{pk['detail']}")
                checks = list(self.checks.get(r["name"]) or [])
                asked = self.choices.get(r["name"])
                if not sliver and {asked, used} == {"chamber", "line"} and not any(   # B-121: the row shows the
                        "runs as a" in t or "modelled as a" in t for _, t in checks):   # kind used, the choice in
                    #                                                              the tooltip with a warning
                    checks.append(("warning", f"set to {_KIND_WORD[asked]}, runs as a {_KIND_WORD[used]}."))
                fb_err = checks and self._worst(checks)[0] in ("error", "err")
                if sliver:
                    self._flag(it, "warn", "sliver between touching faces")
                elif fb is not None and not fb_err:
                    self._flag(it, "warn", f"Tier 2 not applied, run as Tier 1 {fb[0]}. Reason: {fb[1]}")
                elif checks:
                    lv, txt = self._worst(checks)
                    self._flag(it, lv, txt)
                else:
                    self._flag(it, "ok", "bounded by " + list_names(r["caps"]) if r["caps"] else "sealed cavity")
                if len(caps) < len(list_names(r["caps"])):        # the full list where the text is short
                    it.setToolTip(1, "Bounded by " + list_names(r["caps"]))
                from ..engine.definition import region_key       # a sliver: [] takes no model, name or stuffing
                it.setData(0, ROLE, ("region", region_key(r) or [], r["name"]))
        if self.paths is not None and self.paths.routes:   # driver side -> opening, with the comparisons
            exact = any(sp_.exact for sp_ in self.paths.spaces.values())
            rt = self._node(air, "Routes", f"{len(self.paths.routes)} from the driver sides to the openings"
                            + ("" if exact else ", approximate lengths"), icon="map-marker-path")
            from ..engine.paths import route_groups, route_text
            for gr in route_groups(self.paths, d):       # identical drivers grouped (each in the tooltip)
                head, _, rest = route_text(gr, exact).partition(": ")
                n_ = self._node(rt, head, rest, icon="arrow-right")
                if len(gr["rows"]) > 1:
                    n_.setToolTip(1, "\n".join(f"{x['side']}: {x['length']:.2f} m" for x in gr["rows"]))
            for t in self.paths.notes:
                n_ = self._node(rt, "Difference", t, icon="information-outline")
                n_.setToolTip(1, t)
        bnd = self._node(root, "Boundaries", f"{len(d.of_kind('boundary'))}", icon="folder-outline", color="#c8a24a")
        npr = len(d.of_kind("passive_radiator"))
        drv = self._node(root, "Drivers", f"{len(d.of_kind('driver'))}" + (f" + {npr} passive radiator{'s' if npr > 1 else ''}"
                                                                           if npr else ""), icon="folder-outline", color="#c8a24a")
        if self.checks.get("Drivers"):
            self._flag(drv, *self._worst(self.checks["Drivers"]))
        det = (b.check or {}).get("braces", [])
        enc = self._node(root, "Enclosure", f"{count(len(d.of_kind('port')), 'port')}, "
                                            f"{count(len(d.of_kind('brace')), 'brace')}"
                         + (f", {count(len(det), 'plate')} detected" if det else ""), icon="folder-outline", color="#c8a24a")
        sides = [e.params.get("side") for e in d.planes()]
        env_txt = d.environment()
        if sides and all(sides):
            env_txt += ": " + " + ".join("floor" if x == "Below" else f"wall {x.lower()}" if x not in ("Above",)
                                         else "ceiling" for x in sides)
        env = self._node(root, "Environment", env_txt, icon="folder-outline", color="#c8a24a")
        env.setData(0, ROLE, ("environment",))
        nears = len(d.of_kind("ear"))
        obs = self._node(root, "Observers", count(nears, "ear") if nears else "default listening point",
                         icon="folder-outline", color="#c8a24a")
        parent = {"boundary": bnd, "driver": drv, "passive_radiator": drv, "port": enc, "brace": enc, "floor": env, "wall": env, "ear": obs}
        try:                                             # Joins as a branch: which air joins which (V8)
            from ..engine.tier1 import pocket_sides
            branches = pocket_sides(b, d)
        except Exception:                                # noqa: BLE001 - the row's text only
            branches = {}
        for e in d.elements:
            it = self._node(parent[e.kind], e.name, self._describe(e, b, branches.get(e.name)), icon=ELEMENT_ICON[e.kind],
                            color=theme.ACC)
            it.setData(0, ROLE, ("element", e.name))
            self._sub_nodes(it, e, b)
            lv, txt = b.status(e.name)
            if self.checks.get(e.name):                  # the most severe state; at the same level both texts
                lc, tc = self._worst(self.checks[e.name])    # (B-128: the Sd check hid the library update's warning)
                order = ["error", "warning", "incomplete", "note", "ok"]
                if order.index(lc) < order.index(lv):
                    lv, txt = lc, tc
                elif lc == lv and tc and tc not in txt:
                    txt = f"{txt}\n{tc}" if txt else tc
            self._flag(it, lv, txt)
        for i, pl in enumerate(det, 1):                  # sensed plates no brace covers yet: shown, not acted on
            it = self._node(enc, f"Detected plate {i}", f"{pl['thickness'] * 1e3:.0f} mm, {pl['area'] * 1e4:.0f} cm², "
                            f"{pl['open_area'] / pl['area'] * 100:.0f} % open, at ({', '.join(f'{x * 1e3:.0f}' for x in pl['centre'])}) mm"
                            + (", driver baffle?" if pl.get("baffle") else ""),
                            icon=ELEMENT_ICON["brace"], color=theme.TXT2)
            for c in range(2):
                it.setForeground(c, Qt.gray)
            it.setToolTip(0, BAFFLE_TIP if pl.get("baffle") else "Sensed brace, not defined: right-click to define it")
            it.setData(0, ROLE, ("detected", pl))
        if not d.of_kind("ear") and d.of_kind("driver"):
            obs.setText(1, "default listening point")
            it = self._node(obs, DEFAULT_EAR, getattr(self, "default_ear", "") or "default",
                            icon=ELEMENT_ICON["ear"], color=theme.TXT2)
            for c_ in (0, 1):
                it.setToolTip(c_, "Default listening point until an Ear is added")

    def _sub_nodes(self, it, e, b):
        """The sub-surfaces the build made of a boundary cut into pieces between different pairs of spaces (B-119),
        under its row: "Interface 1b: interface, 103.2 cm² · Air 3 | Air 5". Edit and Delete act on the element."""
        from ..engine.definition import sub_surfaces
        for sn in sub_surfaces(b, e.name):
            c = b.surfaces[sn]
            si = self._node(it, sn, f"{c.get('role', '')}, {c['area'] * 1e4:.1f} cm² · {c['plus']} | "
                            f"{c['minus']}", icon=ELEMENT_ICON.get(e.kind, "vector-square"), color=theme.ACC)
            si.setData(0, ROLE, ("subsurface", sn, e.name))
            si.setToolTip(0, f"Piece of {e.name} between another pair of spaces. It follows {e.name}")

    SLIVERS = "Model contains slivers"

    def _sliver_folder(self, air, names):
        """Air domains > Model contains slivers: the sliver spaces inside, the warning and their count on the row;
        selected, all of them are shown in the view."""
        g = self._node(air, self.SLIVERS, f"{count(len(names), 'sliver')} between touching faces",
                       icon="folder-alert-outline", color=theme.WARN)
        self._flag(g, "warn", f"{count(len(names), 'sliver')} between touching faces")
        g.setToolTip(0, "Air pieces under 10 cm³ between touching faces. Tier 1 leaves them out")
        g.setData(0, ROLE, ("slivers", list(names)))
        self._sliver_node = g
        return g

    @staticmethod
    def _worst(items):
        order = ["error", "warning", "incomplete", "note", "ok"]
        items = sorted(items, key=lambda t: order.index(t[0]))
        return items[0][0], "\n".join(t for lv, t in items if lv == items[0][0])

    @staticmethod
    def _how(sp):
        m = sp.get("method")
        if m == "section" and "normal" in sp:
            return f"section on a face plane, offset {sp.get('offset', 0) * 1e3:+.0f} mm"
        if m == "section":
            return f"section {'xyz'[sp.get('axis', 0)]} = {sp.get('value', 0) * 1e3:.0f} mm"
        if m == "faces" and "faces" in sp:
            return f"end wall, {count(len(sp['faces']), 'face')}"
        if m == "faces":
            return f"driver surfaces, {len(sp.get('front', []))} front, {len(sp.get('rear', []))} rear"
        return {"opening": "opening", "edge": "edge loop"}.get(m, "")

    @staticmethod
    def _describe(e, b, branch=None):
        """The tree row's text of an element; branch: (branch air, trunk air) of an interface that joins as a branch."""
        p = e.params
        if e.kind == "boundary":
            c = b.surfaces.get(e.name)
            how = ElementTree._how(p)
            if c is None:
                return f"{p.get('role', '')}, {how}"
            joins = f" \u00b7 branch {branch[0]} -> {branch[1]}" if branch else ""
            return f"{p.get('role', '')}, {c['area'] * 1e4:.1f} cm\u00b2, {how} \u00b7 {c['plus']} | {c['minus']}{joins}"
        if e.kind == "driver":
            from ..engine.definition import sealed_rear
            dr, c = b.drivers.get(e.name, {}), b.surfaces.get(e.name)
            where = (f"{ElementTree._how(p.get('surface', {}))} {c['area'] * 1e4:.0f} cm\u00b2" if c else
                     ElementTree._how(p.get("surface", {})))
            if dr.get("sealed_rear") or (not dr and sealed_rear(e)):   # the front alone: the rear is no terminal
                return f"{p.get('driver', {}).get('name', '')} on {where} \u00b7 front {dr.get('front', '?')} · Rear: Sealed back"
            return (f"{p.get('driver', {}).get('name', '')} on {where} \u00b7 front {dr.get('front', '?')}, "
                    f"rear {dr.get('rear', '?')}")
        if e.kind == "passive_radiator":
            dr, pr = b.drivers.get(e.name, {}), p.get("pr", {})
            m = float(p.get("added_mass") or 0.0)
            try:
                from ..engine.passive import pr_from_entry
                fp = f" · fp {pr_from_entry(pr).fp(m):.1f} Hz"
            except (KeyError, ValueError, ZeroDivisionError):
                fp = ""
            return (f"{pr.get('name', '')}, +{m * 1e3:.0f} g{fp} · front {dr.get('front', '?')}, "
                    f"rear {dr.get('rear', '?')}")
        if e.kind == "port":
            pi = b.ports.get(e.name, {})
            if "area_a" not in pi:
                return f"end A: {ElementTree._how(p.get('a', {}))} · end B: {ElementTree._how(p.get('b', {}))}"
            joins = f"{pi['joins'][0]} \u2194 {pi['joins'][1]}, " if pi.get("joins") else ""
            air = f" \u00b7 {pi['region']} {pi['volume'] * 1e3:.2f} L" if pi.get("region") else ""
            return (f"{joins}{pi['area_a'] * 1e4:.1f} / {pi['area_b'] * 1e4:.1f} cm\u00b2, "
                    f"ends {pi['distance'] * 1e3:.0f} mm apart{air}")
        if e.kind == "brace":
            br = b.braces.get(e.name)
            mode = {"keep": "kept as a wall", "ignore": "ignored, air", "loss": "ignored, counted as a loss"}.get(p.get("mode", "keep"), "")
            if not br:
                return mode
            return f"{mode} · {brace_plate(br)}" + (f" · in {br['region']}" if br.get("region") else "")
        if e.kind in ("floor", "wall"):
            if p.get("side"):
                gap = p.get("offset", 0.0) * 1e3
                return f"{p['side']}, " + ("touching" if gap < 0.5 else f"{gap:.0f} mm gap")
            return f"{'xyz'[p['axis']]} = {p['value'] * 1e3:.0f} mm, rigid"
        if e.kind == "ear":
            return "(" + ", ".join(f"{x * 1e3:.0f}" for x in p["point"]) + ") mm"
        return ""

    def _double(self, it, col):
        r = it.data(0, ROLE)
        if r and r[0] == "environment":
            self.environmentRequested.emit()
        elif r and r[0] == "healing" and r[1] == "all":
            self.healingRequested.emit()
        elif r and r[0] == "element":
            self.editRequested.emit(r[1])
        elif r and r[0] == "subsurface":                 # (B-119) its element's dialog
            self.editRequested.emit(r[2])
        elif r and r[0] == "region" and r[1]:            # (a sliver: no name of its own)
            self.renameRegionRequested.emit(list(r[1]), r[2])

    def _menu(self, pos):
        from PySide6.QtWidgets import QMenu
        it = self.itemAt(pos)
        r = it.data(0, ROLE) if it else None
        if not r:
            return
        m = QMenu(self)
        iso = getattr(self, "isolated", None)            # a space isolated in the view: end it from any item
        if iso:
            m.addAction(f"Exit Isolate: {iso}", lambda: self.isolateRequested.emit(""))
            m.addSeparator()
        many = self.selected_elements() if r[0] == "element" else []
        if r[0] == "element" and len(many) > 1 and r[1] in many:
            drivers = [n for n in many if n in getattr(self, "driver_names", set())]
            if drivers:
                m.addAction(f"Flip front of {len(drivers)} drivers", lambda: self.flipRequested.emit(drivers))
            m.addAction(f"Delete {len(many)} elements", lambda: self.deleteManyRequested.emit(many))
        elif r[0] == "environment":
            m.addAction("Edit environment...", lambda: self.environmentRequested.emit())
        elif r[0] == "healing":
            m.addAction("Healing settings...", lambda: self.healingRequested.emit())
        elif r[0] in ("geometry", "quality"):
            if self.parts > 1 and not self.healing:      # an assembly not healed: Cancel at import, a Replace / Watch
                m.addAction("Heal assembly...", lambda: self.healAssemblyRequested.emit())
            if self.parts <= 1 and self.facets_offer:    # faceted panels found, not simplified (window_facets)
                m.addAction("Simplify faceted surfaces...", lambda: self.facetsRequested.emit())
        elif r[0] == "element":
            m.addAction("Edit...", lambda: self.editRequested.emit(r[1]))
            if r[1] in getattr(self, "driver_names", set()):
                m.addAction("Flip front", lambda: self.flipRequested.emit([r[1]]))
            m.addAction("Delete", lambda: self.deleteRequested.emit(r[1]))
        elif r[0] == "subsurface":                       # a piece of an element (B-119): the element's commands
            m.addAction(f"Edit {r[2]}...", lambda: self.editRequested.emit(r[2]))
            m.addAction(f"Delete {r[2]}", lambda: self.deleteRequested.emit(r[2]))
        elif r[0] == "slivers":                          # the folder: nothing of a single space to offer
            pass
        elif r[0] == "airdomains":                       # every inside space at once (one undo step)
            sub = m.addMenu("Model")
            a = sub.addAction("All inside spaces: Tier 2 (FEM)", lambda: self.allModelsRequested.emit("tier2"))
            a.setToolTip("3D FEM for every inside space. The Log names the spaces the FEM cannot take")
            a = sub.addAction("All inside spaces: Automatic", lambda: self.allModelsRequested.emit(None))
            a.setToolTip("chamber / line by the default rule for every inside space")
            sub.setToolTipsVisible(True)
            if any(e.get("losses") for e in self.unmatched):
                m.addAction("Place unused stuffing...", lambda: self.placeStuffingRequested.emit())
            if self.unmatched:
                n = len(self.unmatched)
                m.addAction(f"Remove {n} unused setting{'s' if n != 1 else ''}", lambda: self.pruneModelsRequested.emit())
        elif r[0] == "detected":
            pls = [x.data(0, ROLE)[1] for x in self.selectedItems() if (x.data(0, ROLE) or ("",))[0] == "detected"]
            if len(pls) > 1 and it.isSelected():         # several detected plates selected: all in one step
                for mode in ("ignore", "keep", "loss"):
                    m.addAction(f"Define {len(pls)} as braces: {mode}",
                                lambda mode=mode: self.bracesRequested.emit(pls, mode))
            else:
                for mode in ("ignore", "keep", "loss"):
                    m.addAction(f"Define as brace: {mode}", lambda mode=mode: self.braceRequested.emit(r[1], mode))
        elif r[0] == "region" and not r[1]:              # a sliver: shown, never modelled (B-121, the user: "the
            m.addAction("Isolate", lambda: self.isolateRequested.emit(r[2]))      # slivers should be ignored")
        else:
            m.addAction("Isolate", lambda: self.isolateRequested.emit(r[2]))
            m.addAction("Rename...", lambda: self.renameRegionRequested.emit(list(r[1]), r[2]))
            sub = m.addMenu("Model")
            for label, model in (("Automatic", None), ("Chamber", "chamber"), ("1D line", "line"),
                                 ("Tier 2 (FEM)", "tier2")):
                if model == "tier2":
                    sub.addSeparator()
                a = sub.addAction(label, lambda model=model: self.regionModelRequested.emit(list(r[1]), model))
                a.setCheckable(True)
                a.setChecked(self.choices.get(r[2]) == model)    # the user's choice (Automatic: none), never the
                #                                                  solved kind: the row says what ran
                if model == "tier2" and r[2] in self.t2_refusal:   # the FEM would refuse it: greyed, the reason
                    a.setEnabled(False)
                    a.setToolTip(f"Not possible: {self.t2_refusal[r[2]].split(';')[0]}")
                elif model == "tier2":
                    a.setToolTip("3D FEM of this space, coupled to the Tier 1 model. Set it up in Simulation settings")
            sub.setToolTipsVisible(True)
            m.addAction("Edit stuffing...", lambda: self.regionLossesRequested.emit(list(r[1]), r[2]))
            m.addAction("Check paths...", lambda: self.splitRequested.emit(r[2]))
            if self.colour_menu is not None and r[2] in self.colours:   # its swatch: the line's colour in place
                m.addSeparator()
                self.colour_menu(m, r[2])
        if m.isEmpty():                                  # nothing to offer on this row
            return
        m.exec(self.viewport().mapToGlobal(pos))

    def _sel(self, replay=False):
        """The selection to the window. replay: the same selection after a rebuild, its highlight redrawn; a face row
        is left as it is (selecting the selected face again would deselect it)."""
        its = self.selectedItems()
        tag = its[0].data(0, Qt.UserRole) if its else None
        if tag is not None and not replay:
            self.faceSelected.emit(int(tag))
        r = its[0].data(0, ROLE) if its else None
        if r and r[0] == "healing":
            self._heal_shown = True
            self.healingSelected.emit(r[1], int(r[2]))
        elif getattr(self, "_heal_shown", False):        # the marks of a Healing row go with its selection
            self._heal_shown = False
            self.healingSelected.emit("", -1)
        many = self.selected_elements()
        if len(many) > 1:
            self.elementsSelected.emit(many)
        elif r and r[0] == "element":
            self.capSelected.emit(r[1])
        elif r and r[0] == "subsurface":                 # its own pieces shown (B-119)
            self.capSelected.emit(r[1])
        elif r and r[0] == "region":
            self.regionSelected.emit(r[2])
        elif r and r[0] == "slivers":
            self.regionsSelected.emit(list(r[1]))
        else:
            self.regionSelected.emit("")

    def show_face(self, tag: int):
        self.blockSignals(True)
        self.clearSelection()
        it = self.face_items.get(tag)
        if it is not None:                       # select without opening the list: the tree must not jump;
            it.setSelected(True)                 # the face shows selected when the user opens "Faces"
            if it.parent().isExpanded():
                self.scrollToItem(it)
        self.blockSignals(False)


class WorkflowPane(QTabWidget):
    STAGES = [("Import model", 1), ("Model check / air spaces", 2), ("Define elements", 2), ("Frequency targets", 4),
              ("Mesh", 4), ("Check mesh", 4), ("Tier 0  closed form", 3), ("Tier 1  1D network", 3),
              ("Tier 1  lines", 3), ("Tier 1  network", 3),          # B-235: the Tier 1 steps
              ("Tier 2  FEM", 3), ("Tier 2  mesh", 3), ("Tier 2  solve", 3)]   # (B-193, B-279: the Tier 2 steps,
    #                                                                                 listed from the start)
    T1_LINES, T1_NETWORK = 8, 9                  # the rows of the Tier 1 steps
    PHASE = 3                                    # stages of later phases say when they arrive

    def __init__(self):
        super().__init__()
        self.stages = QTableWidget(len(self.STAGES), 2)
        self.stages.setHorizontalHeaderLabels(["Stage", "Result"])
        self.stages.verticalHeader().setVisible(False)
        self.stages.horizontalHeader().setStretchLastSection(True)
        self.stages.setColumnWidth(0, 210)
        self.stages.setEditTriggers(QTableWidget.NoEditTriggers)
        k = 0
        for i, (name, phase) in enumerate(self.STAGES):
            later = phase > self.PHASE                   # stages of later phases: not shown until they arrive (A5)
            k += 0 if later else 1
            it = QTableWidgetItem(f"{k}  {name}")
            it.setIcon(theme.icon("clock-outline", theme.PENDING))
            self.stages.setItem(i, 0, it)
            self.stages.setItem(i, 1, QTableWidgetItem(f"available in Phase {phase}" if later else "waiting"))
            self.stages.setRowHidden(i, later)
        self.addTab(self.stages, "Workflow")
        self.selection = QTableWidget(0, 2)
        self.selection.setHorizontalHeaderLabels(["Property", "Value"])
        self.selection.verticalHeader().setVisible(False)
        self.selection.horizontalHeader().setStretchLastSection(True)
        self.selection.setColumnWidth(0, 150)
        self.selection.setEditTriggers(QTableWidget.NoEditTriggers)
        self.addTab(self.selection, "Selection")
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.addTab(self.log, "Log")
        self.paths_box = QWidget()                     # Check paths: its panel; the view shows the paths on this tab
        self._paths_layout = QVBoxLayout(self.paths_box)
        self._paths_layout.setContentsMargins(0, 0, 0, 0)
        self.paths_panel = self._paths_hint()
        self._paths_layout.addWidget(self.paths_panel)
        self.paths_tab = self.addTab(self.paths_box, "Paths")
        from .analysis_tab import AnalysisList             # the saved analyses (the window's AnalysisController)
        self.analyses = AnalysisList()
        self.analysis_tab = self.addTab(self.analyses, "Analysis")

    @staticmethod
    def _paths_hint():
        lab = QLabel("Check paths shows the air paths here and in the view.")
        lab.setWordWrap(True)
        lab.setAlignment(Qt.AlignLeft | Qt.AlignTop)      # at the top, not half-way down an empty pane (audit 16.3)
        lab.setStyleSheet(f"color:{theme.TXT2};")
        return lab

    def reset_paths(self):
        """A new model: no paths."""
        self.set_paths_panel(self._paths_hint())

    def set_paths_panel(self, widget):
        """Put the Check paths panel in the Paths tab (the previous one goes)."""
        from PySide6.QtWidgets import QFrame, QScrollArea
        self._paths_layout.removeWidget(self.paths_panel)
        self.paths_panel.deleteLater()
        sc = QScrollArea()                               # a short pane scrolls; its parts never overlap
        sc.setWidgetResizable(True)
        sc.setFrameShape(QFrame.NoFrame)
        sc.setWidget(widget)
        self.paths_panel = sc
        self._paths_layout.addWidget(sc)

    def set_stage(self, row: int, ok: bool | None, text: str, detail: str = ""):
        """ok None: back to waiting. detail: the warnings themselves, in the row's tooltip."""
        icon = (("clock-outline", theme.PENDING) if ok is None else
                ("check-circle", theme.OK) if ok else ("alert-circle", theme.WARN))
        self.stages.item(row, 0).setIcon(theme.icon(*icon))
        self.stages.item(row, 1).setText(text)
        for c in (0, 1):
            self.stages.item(row, c).setToolTip(detail or text)

    def show_face(self, face):
        rows = [] if face is None else [
            ("Face", f"{face.tag}"), ("Surface type", face.type), ("Area", f"{face.area * 1e4:.2f} cm²"),
            ("Centre", "(" + ", ".join(f"{c * 1e3:.1f}" for c in face.centre) + ") mm"),
            ("Normal", "(" + ", ".join(f"{c:+.3f}" for c in face.normal) + ")"),
            ("Extent", " × ".join(f"{(face.bbox[i + 3] - face.bbox[i]) * 1e3:.1f}" for i in range(3)) + " mm")]
        self.selection.setRowCount(len(rows))
        for i, (a, b) in enumerate(rows):
            self.selection.setItem(i, 0, QTableWidgetItem(a))
            self.selection.setItem(i, 1, QTableWidgetItem(b))
        # the tab stays where the user has it (a face click no longer jumps to Selection)

    def message(self, text: str):
        self.log.appendPlainText(f"{_dt.datetime.now():%H:%M:%S}  {text}")
