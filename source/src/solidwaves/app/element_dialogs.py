"""The element dialogs: boundary, port, driver, brace, floor, wall, ear."""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (QButtonGroup, QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFormLayout,
                               QGridLayout, QGroupBox, QHBoxLayout, QLabel, QLineEdit, QListWidget, QListWidgetItem,
                               QMessageBox, QProgressBar, QPushButton, QSpinBox, QVBoxLayout, QWidget)

from . import errors
from ..engine.definition import BOUNDARY_ROLES, PORT_ENDS, SAME_GEOMETRY_ROLES, Element, interface_groups, port_end, \
    relabel_build
from ..engine.driver import COILS, Driver, driver_from_entry
from . import theme
from .compare import measured_data
from .dialog_base import AXES, _ToolKeys, _describe_surface, _dir, _note, _opening_of, _room, _spin, _still_open, _toggle, commit_typed  # noqa: F401
from .picker import SELECTION_TAG, SurfacePicker, free_openings, remember_tool, tool_memory  # noqa: F401
from ..engine.definition import _match_opening

ROLE_TIPS = {  # the Boundary tool's roles: the note under Role and each item's tooltip (the texts live in the app,
    #            not in engine.definition.ROLE_HELP, so a wording change does not touch the engine)
    "mouth": "Open end of a horn or line. It radiates to the outside.",
    "throat": "Where a chamber meets a horn or line. The line starts here.",
    "interface": "Cut between two air spaces. The parts keep the kind of the space it cuts.",
    "termination": "Closed end of a line. Pick its end wall. Drivers along the line are tapped.",
    "cap": "Closes an opening or pocket like a cabinet wall. Its two sides are not joined.",
}


def status_html(txt: str, colour: str = "") -> str:
    """An element's status text (BuildResult.status: one message per line) in a tool's result label: each line a
    sentence of its own, capitalised, on its own line (B-301: joined with '; ' they read as one long sentence)."""
    lines = [ln[:1].upper() + ln[1:] for ln in str(txt or "").splitlines() if ln.strip()]
    body = "<br>".join(lines)
    return f"<span style='color:{colour}'>{body}</span>" if colour and body else body


# ---- boundaries -----------------------------------------------------------------------------
def _between(c) -> str:
    """The two air spaces a boundary separates, Exterior first: a boundary has no side of its own (R18; the engine
    takes the Exterior side, volumes and point sets, not the plane's sign)."""
    a, b = sorted((str(c.get("plus")), str(c.get("minus"))), key=lambda n: (n != "Exterior", n))
    return f"Between <b>{a}</b> and <b>{b}</b>"


def _and(names) -> str:
    """Air 5, Air 6 and Air 7."""
    names = list(names)
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


DEAD_END_TIP = "A dead end joins its trunk as a T, ticked or not."   # the rule behind the note (tier1.auto_t)
BOTH_OPEN_TIP = "Both sides reach an opening. There is no closed side to join."
BRANCH_TIP = "The closed side joins the other side's path as a T-junction"


def _many_branch_text(many, ticked: bool) -> str:
    """The branch note of several interfaces made in one Create (B-169), one line per trunk: "Dead ends: Air 5,
    Air 6, Air 7 and Air 8 join Air 2 as a T.", "Branch: Air 5 joins Air 2". The rule that a dead end joins ticked or
    not is the note's tooltip (DEAD_END_TIP, the user 3.12). `many`: [(interface, tier1.branch_choice, tier1.auto_t
    applies)]."""
    groups = {}
    for _name, ch, auto in many:
        if ch is None or ch[0] is None or ch[2] == "both open":
            continue
        if ticked:
            kind = "branch"
        elif ch[2] == "closed" and auto:
            kind = "dead"
        else:
            continue
        groups.setdefault((kind, ch[1]), []).append(ch[0])
    lines = []
    for (kind, trunk), ends in groups.items():
        one = len(ends) == 1
        if kind == "dead":
            lines.append(f"Dead end{'' if one else 's'}: {_and(ends)} join{'s' if one else ''} {trunk} as a T.")
        else:
            lines.append(f"Branch{'' if one else 'es'}: {_and(ends)} join{'s' if one else ''} {trunk}")
    return "<br>".join(lines)


class BoundaryDialog(_ToolKeys, QDialog):
    """Create or edit a boundary: a surface in the air with a role (mouth, throat, port end, ...)."""
    committed = Signal(object, object)           # (old name or None, Element)
    DEFAULT_ROLE = {"opening": "mouth", "edge": "mouth", "section": "interface"}
    _pending = None                              # the pick whose trial build runs in a worker
    _shown = None                                # (surface key, name, role, build) of the one surface shown (B-123)
    _final = None                                # what Create makes: [the element], or one interface per pair of
    ROLES = tuple(r for r in BOUNDARY_ROLES if r != "termination")   # spaces (B-120). Closed ends: found by Tier 1

    def __init__(self, window, element: Element | None = None):
        super().__init__(window)
        self.w, self.old = window, (element.name if element else None)
        self.setWindowTitle("Edit boundary" if element else "New boundary")
        self.setModal(False)
        p = dict(element.params) if element else {}
        last = getattr(window, "last_boundary", None) or {}
        mem = tool_memory(window, "boundary")
        remembered = False                               # the role is the last one used: kept on a pick (12.11 U3)
        if not element:                                  # a new one: the role used last in this app run, any role
            free = free_openings(window)                 # (B-047, 13.11); mouth before the first one is made
            role0, remembered = (last["role"], True) if last.get("role") in self.ROLES else ("mouth", False)
            p = {"role": role0}
            if mem["method"] == "opening" and free:      # the method as the tool was left (Detected first): Detected
                p["_method"] = "opening"                 # while a free opening to the outside remains, else Geometry,
            elif mem["method"] != "opening" and last.get("method") in ("edge", "section"):
                p["_method"] = last["method"]            # the last boundary's edge / face, or by the role
            else:
                p["_method"] = "section" if role0 in ("interface", "throat", "cap") else "edge"
        v = QVBoxLayout(self)
        f = QFormLayout()
        self.name = QLineEdit(element.name if element else self._role_name(window, p["role"]))
        # until the user types a name, it follows the role (also an existing boundary still named after its role)
        self._name_set = element is not None and not self._is_role_name(element.name)
        self._auto_name = self.name.text()
        self.name.textEdited.connect(lambda _t: setattr(self, "_name_set", True))
        f.addRow("Name", self.name)
        self.role = QComboBox()
        self.role.addItems(self.ROLES)
        for i, r in enumerate(self.ROLES):
            self.role.setItemData(i, ROLE_TIPS[r], Qt.ToolTipRole)
        self._role_set = remembered or (element is not None and bool(p.get("role")))   # set: a pick never changes it
        self.role.setCurrentText(p.get("role", "mouth"))
        self.role.activated.connect(self._role_chosen)
        f.addRow("Role", self.role)
        self.role_help = _note()
        self.role.currentTextChanged.connect(lambda r: self.role_help.setText(ROLE_TIPS.get(r, "")))
        self.role_help.setText(ROLE_TIPS.get(self.role.currentText(), ""))
        f.addRow("", self.role_help)
        self.branch = QCheckBox("Joins as a branch")
        self.branch.setToolTip(BRANCH_TIP)
        self.branch.setChecked(bool(p.get("pocket")))
        self.branch.toggled.connect(lambda _: self._preview())
        # the branch is the side closed apart from this interface (tier1.branch_choice, V8); the side is chosen only
        # when both sides are closed: items named by air once built, stored as branch_side (smaller / larger volume)
        self.branch_side = QComboBox()
        self.branch_side.addItem("The smaller side joins", "smaller")
        self.branch_side.addItem("The larger side joins", "larger")
        self.branch_side.setCurrentIndex(1 if p.get("branch_side") == "larger" else 0)
        self.branch_side.setToolTip("Both sides are closed: the side that joins the other as a branch")
        self.branch_side.currentIndexChanged.connect(lambda _: self._preview())
        bh = QHBoxLayout()
        bh.addWidget(self.branch)
        bh.addWidget(self.branch_side, 1)
        f.addRow("", bh)
        self.branch_lab = _note("")                      # which air joins which, from the trial build
        self.branch_lab.setWordWrap(False)               # one short line (a wrapped label kept a two-line row)
        f.addRow("", self.branch_lab)
        self._sides = None                               # tier1.branch_choice of the trial build: (branch, trunk, how)
        self._auto = False                               # tier1.auto_t applies: joins as a T unticked too
        self._many = None                                # one interface per pair of spaces: [(name, choice, auto)]
        self.role.currentTextChanged.connect(lambda _: self._show_branch())
        self.branch.toggled.connect(lambda _: self._show_branch())
        self._show_branch()
        v.addLayout(f)
        self.picker = SurfacePicker(window, {k: x for k, x in p.items() if k not in ("role", "space", "_method", "pocket")},
                                    own_name=self.old,
                                    default_method=p.get("_method") or ("section" if p.get("role") in ("interface", "throat")
                                                                        else None))
        self.picker.flip_btn.setVisible(False)           # no side of its own (R18): the Section tool keeps its Flip
        self.picker.outward = True                       # the offset runs out of the picked face (into its air)
        v.addWidget(self.picker)
        self.result = QLabel("")
        self.result.setWordWrap(True)
        v.addWidget(self.result)
        self.busy_bar = _BusyBar(self.result, window)
        v.addWidget(self.busy_bar)
        v.addStretch(1)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.ok = bb.button(QDialogButtonBox.Ok)
        self.ok.setText("Save" if element else "Create")
        bb.accepted.connect(self._commit)
        bb.rejected.connect(self.reject)
        v.addWidget(bb)
        self.setMinimumWidth(480)
        self.picker.changed.connect(self._preview)
        self.finished.connect(lambda _: remember_tool(self.w, "boundary", self.picker))
        self.finished.connect(lambda _: self.picker.deactivate())
        self.finished.connect(lambda _: self.w.view.show_spaces([]))
        self.finished.connect(lambda _: self.w.trial_cancel())
        _filters(self.picker, mem)
        self.picker.activate()

    def _show_branch(self):
        """The branch row of an interface: the tick (disabled, with the reason, when no side is closed), the side
        combo (both sides closed only) and the result line."""
        iface = self.role.currentText() == "interface"
        ch = self._sides if iface else None
        how = ch[2] if ch else None
        on = self.branch.isChecked()
        self.branch.setVisible(iface)
        self.branch.setEnabled(how != "both open")
        self.branch_side.setVisible(iface and on and how == "both closed")
        txt, tip = "", ""                                # the user 3.12: the result shown, the rule in the tooltip
        self.branch.setToolTip(BOTH_OPEN_TIP if how == "both open" else BRANCH_TIP)
        if how == "both open":                           # the tick greyed, its tooltip says why
            pass
        elif on and how == "closed":
            txt = f"Branch: {ch[0]} joins {ch[1]}"
        elif how == "closed" and self._auto:             # tier1.auto_t: the dead end joins whatever the tick says
            txt, tip = f"Dead end: {ch[0]} joins {ch[1]} as a T.", DEAD_END_TIP
        elif on and how == "both closed":
            txt = "Both sides are closed: choose the side that joins"
        elif iface and self._many:                       # several interfaces in one Create: a line per trunk (B-169)
            self.branch.setEnabled(any(c is not None and c[2] != "both open" for _, c, _ in self._many))
            txt = _many_branch_text(self._many, on)
            tip = DEAD_END_TIP if "Dead end" in txt else ""
        self.branch_lab.setText(txt)
        self.branch_lab.setToolTip(tip)
        self.branch_lab.setVisible(bool(txt))

    def _many_choices(self, els, cs, r) -> list:
        """[(interface, tier1.branch_choice, tier1.auto_t applies)] of the interfaces one Create makes (B-169: the
        note for every piece, not for one picked piece only)."""
        out = []
        if self.role.currentText() != "interface":
            return out
        from ..engine.tier1 import AUTO_T, auto_t, branch_choice
        try:
            td = self.w.trial_definition(els, replace=self.old)
        except Exception:                                # noqa: BLE001 - the read-out is advisory
            return out
        for x, c in zip(els, cs):
            ch, auto = None, False
            if c is not None and c.get("separates", True):
                try:
                    ch = branch_choice(r, td, x.name, self.branch_side.currentData())
                    auto = bool(AUTO_T) and auto_t(r, td, x) is not None
                except Exception:                        # noqa: BLE001 - the read-out is advisory
                    ch, auto = None, False
            out.append((x.name, ch, auto))
        return out

    def _branch_preview(self, e, r, c):
        """Which side joins as a branch (the trial build `r`): the result line, the side combo named by air, the two
        air spaces tinted in their path colours. A tick with both sides open is taken off (it has no effect)."""
        self._sides = None
        self._auto = False
        self._many = None
        if e.params.get("role") == "interface" and c.get("separates", True):
            from ..engine.tier1 import AUTO_T, auto_t, branch_choice
            try:
                td = self.w.trial_definition(e, replace=self.old)
                self._sides = branch_choice(r, td, e.name, self.branch_side.currentData())
                self._auto = bool(AUTO_T) and auto_t(r, td, e) is not None
            except Exception:                            # noqa: BLE001 - the read-out is advisory
                self._sides, self._auto = None, False
        ch = self._sides
        if ch and ch[2] == "both open" and self.branch.isChecked():
            self.branch.blockSignals(True)
            self.branch.setChecked(False)
            self.branch.blockSignals(False)
        if ch and ch[2] == "both closed":                # the combo's items by air: smaller side first
            vol = {x["name"]: x["volume"] for x in r.regions if not x["exterior"]}
            s, g = sorted((ch[0], ch[1]), key=lambda n: vol.get(n, 0.0))
            self.branch_side.setItemText(0, f"{s} joins {g}")
            self.branch_side.setItemText(1, f"{g} joins {s}")
        self._show_branch()
        items = []
        if ch and ch[0] is not None and (self.branch.isChecked() or self._auto):
            pal = [tuple(int(x[j:j + 2], 16) / 255 for j in (1, 3, 5)) for x in theme.PATHS]
            try:
                own = self.w.path_colours()
            except Exception:                            # noqa: BLE001 - the palette's first two
                own = {}
            cb, ct = own.get(ch[0]), own.get(ch[1])
            if cb is None or ct is None or cb == ct:
                cb, ct = pal[1 % len(pal)], pal[0]
            for name, col in ((ch[0], cb), (ch[1], ct)):
                reg = r.region(name)
                if reg is not None and reg.get("mesh") is not None:
                    items.append((reg["mesh"], col))
        self.w.view.show_spaces(items)

    @staticmethod
    def _has_mouth(window) -> bool:
        return any(e.params.get("role") == "mouth" for e in window.definition.of_kind("boundary"))

    @staticmethod
    def _role_name(window, role) -> str:
        """Mouth, Throat (one of each is usual), Interface 1, 2 ... (numbered from the first)."""
        return window.definition.unique_name(role.capitalize() + (" 1" if role in ("interface", "cap") else ""))

    @classmethod
    def _is_role_name(cls, name) -> bool:
        import re
        return bool(re.fullmatch(r"(Mouth|Throat|Interface|Boundary|Opening|Port|Cap|Termination)( \d+)?", name or ""))

    def _follow_role(self):
        if not self._name_set and self.name.text() == self._auto_name:
            role = self.role.currentText()
            if self.old is not None and self.old.lower().startswith(role):
                self._auto_name = self.old                # back to its own role: its own name
            else:
                self._auto_name = self._role_name(self.w, role)
            self.name.setText(self._auto_name)

    def _role_chosen(self, _):
        self._role_set = True
        self._follow_role()                              # the name follows the role until it is typed
        self._preview()

    def candidate(self) -> Element | None:
        sp = self.picker.surface()
        if sp is None:
            return None
        if not self._role_set:
            role = self.DEFAULT_ROLE.get(sp["method"], "interface")
            if role == "mouth" and sp["method"] != "opening" and self._has_mouth(self.w) and self.old is None:
                role = "interface"                       # the mouth is there: further boundaries are interfaces
            if role != self.role.currentText():
                self.role.setCurrentText(role)
        self._follow_role()
        params = dict(sp, role=self.role.currentText())
        if params["role"] == "interface" and self.branch.isChecked():
            params["pocket"] = True                      # tier1.pocket_sides: a closed line joining on the way
            if self.branch_side.currentData() == "larger" and (self._sides or ("", "", ""))[2] == "both closed":
                params["branch_side"] = "larger"         # the side counts only when both sides are closed
        return Element("boundary", self.name.text().strip() or "Boundary", params)

    @staticmethod
    def _surface_key(e) -> str:
        """What the build of a boundary depends on: its surface, not its name, role or branch tick."""
        import json
        return json.dumps({k: v for k, v in e.params.items() if k not in ("role", "pocket", "branch_side")},
                          sort_keys=True, default=str)

    def _relabelled(self, e):
        """The shown build for the same surface under another role or name (mouth, throat, interface), or None.
        B-123: a role change kept the surface but ran the whole trial build again, and the surface flickered."""
        if self._shown is None:
            return None
        key, name, role, r = self._shown
        new = e.params.get("role")
        if key != self._surface_key(e) or role not in SAME_GEOMETRY_ROLES or new not in SAME_GEOMETRY_ROLES:
            return None
        d = self.w.definition
        if name != e.name and any(n in x["caps"] for x in d.region_names + d.region_models for n in (name, e.name)):
            return None                                  # a space named by this surface: built again
        r2 = relabel_build(r, name, e.name, new)
        self.w._cache_put(self.w.trial_definition(e, self.old).build_json(), r2)   # Create builds nothing again
        return r2

    def _preview(self):
        e = self.candidate()
        self.ok.setEnabled(False)
        self._final = [e] if e is not None else None
        self.ok.setText("Save" if self.old else "Create")
        if e is None:
            self._pending = None                         # a build still running for the cleared pick: not shown
            self._shown = None
            self.w.trial_cancel()
            self.result.setText("")
            self.result.setToolTip("")
            self.w.view.show_preview(None)
            self._sides = self._many = None
            self._show_branch()
            self.w.view.show_spaces([])
            return
        r = self._relabelled(e)
        if r is not None:                                # the same surface: only what depends on the role
            self._pending = None
            self._show_built(e, r)
            return
        self._shown = None
        pts = e.params.get("points") or []
        if e.params.get("role") == "interface" and e.params.get("method") == "section" and len(pts) > 1:
            split = self._split(e, [[i] for i in range(len(pts))])   # each piece alone: its two sides (B-120)
            self._pending = [x.to_dict() for x in split]
            r = self.w.trial_build_async(split, self.old,
                                         lambda r, err, e=e, split=split: self._split_later(e, split, r, err))
            if r is None:
                self._light(e)
                return
            self._split_built(e, split, r)
            return
        self._pending = e.to_dict() if hasattr(e, "to_dict") else e
        r = self.w.trial_build_async(e, self.old, lambda r, err, e=e: self._built_later(e, r, err))
        if r is None:                                    # a large model: built in a worker (P18b)
            self._light(e)
            return
        self._show_built(e, r)

    def _light(self, e):
        """While the trial build runs: the edge loop drawn and its sides from the current build, at once."""
        from .light_preview import light_cap
        c = light_cap(self.w, e.params["point"]) if e.params.get("method") == "edge" else None
        self._sides = self._many = None
        self._show_branch()
        self.w.view.show_spaces([])
        if c is None:
            self.w.view.show_preview(None)
            self.result.setText(f"<span style='color:{theme.TXT2}'>Building the surface...</span>")
            return
        joins = _between(c) if c["separates"] else _still_open(c)
        self.result.setText(f"{_describe_surface(c)}<br>{joins}<br><span style='color:{theme.TXT2}'>"
                            f"Building the surface...</span>")
        self.w.view.show_preview(c["mesh"])
        self.ok.setEnabled(True)                         # Create waits for the build (main_window.trial_wait)

    def _built_later(self, e, r, err):
        """The worker's trial build is in: shown when it is still for the current pick."""
        try:
            if not self.isVisible() or self._pending != (e.to_dict() if hasattr(e, "to_dict") else e):
                return
        except RuntimeError:                             # the tool closed meanwhile
            return
        if r is None:
            self.ok.setEnabled(False)
            self.result.setText(f"<span style='color:{theme.ERR}'>{errors.failed('Build', err)}</span>")
            self.w.view.show_preview(None)
            return
        self._show_built(e, r)

    # ---- an interface over pieces between different spaces: one interface per pair of spaces (B-120) ----
    def _names(self, first: str, n: int) -> list[str]:
        """n element names from `first` on, numbered as the tool names new ones: Interface 4, Interface 5, ..."""
        taken = {x.name for x in self.w.definition.elements if x.name != self.old}
        out, nm = [first], first
        while len(out) < n:
            stem, _, num = nm.rpartition(" ")
            nm = f"{stem} {int(num) + 1}" if num.isdigit() and stem else f"{nm} 2"
            if nm not in taken and nm not in out:
                out.append(nm)
        return out

    def _split(self, e, groups) -> list:
        """The interface `e` of several pieces as one element per group of pieces (indices into its points)."""
        pts = e.params["points"]
        base = {k: v for k, v in e.params.items() if k not in ("point", "points")}
        return [Element("boundary", nm, dict(base, point=pts[g[0]],
                                             **({"points": [pts[i] for i in g]} if len(g) > 1 else {})))
                for nm, g in zip(self._names(e.name, len(groups)), groups)]

    def _split_later(self, e, split, r, err):
        try:
            if not self.isVisible() or self._pending != [x.to_dict() for x in split]:
                return
        except RuntimeError:                             # the tool closed meanwhile
            return
        if r is None:
            self.ok.setEnabled(False)
            self.result.setText(f"<span style='color:{theme.ERR}'>{errors.failed('Build', err)}</span>")
            self.w.view.show_preview(None)
            return
        self._split_built(e, split, r)

    def _split_built(self, e, split, r):
        """Each piece's two sides from the build with every piece on its own: pieces between the same two spaces stay
        one interface (a passage cut into pieces by braces), the others become one interface per pair of spaces."""
        groups = interface_groups(r, [x.name for x in split])
        if groups is None or len(groups) == 1:           # one pair of spaces: the interface as picked
            self._final = [e]
            self._pending = e.to_dict()
            r1 = self.w.trial_build_async(e, self.old, lambda r, err, e=e: self._built_later(e, r, err))
            if r1 is None:
                self._light(e)
                return
            self._show_built(e, r1)
            return
        els = split if len(groups) == len(split) else self._split(e, groups)
        self._final = els
        if els is not split:                             # pieces of one pair kept together: built as they are made
            self._pending = [x.to_dict() for x in els]
            r = self.w.trial_build_async(els, self.old,
                                         lambda r, err, els=els, g=groups: self._many_later(els, g, r, err))
            if r is None:
                self.result.setText(f"<span style='color:{theme.TXT2}'>Building the surface...</span>")
                return
        self._show_many(els, groups, r)

    def _many_later(self, els, groups, r, err):
        try:
            if not self.isVisible() or self._pending != [x.to_dict() for x in els]:
                return
        except RuntimeError:
            return
        if r is None:
            self.ok.setEnabled(False)
            self.result.setText(f"<span style='color:{theme.ERR}'>{errors.failed('Build', err)}</span>")
            self.w.view.show_preview(None)
            return
        self._show_many(els, groups, r)

    def _show_many(self, els, groups, r):
        """The interfaces Create makes, one line each, and their surfaces in the preview."""
        cs = [r.surfaces.get(x.name) for x in els]
        bad = next((x.name for x, c in zip(els, cs) if c is None), None)
        if bad is not None:
            self.ok.setEnabled(False)
            self.result.setText(f"<span style='color:{theme.ERR}'>{bad}: "
                                f"{r.errors.get(bad, 'no surface could be made')}</span>")
            self.w.view.show_preview(None)
            self._sides = self._many = None
            self._show_branch()
            return
        common = set.intersection(*({c["plus"], c["minus"]} for c in cs))   # pockets off one space
        why = "One per pocket." if common and all(len(g) == 1 for g in groups) else "One per pair of air spaces."
        rows = [f"{x.name}: {c['area'] * 1e4:.1f} cm², b{_between(c)[1:]}" for x, c in zip(els, cs)]
        self.result.setText("<br>".join(rows))           # the count is on Create, the rule in the tooltip
        self.result.setToolTip(f"{len(els)} interfaces. {why}")
        self.w.view.show_preview(_merge_meshes([c["mesh"] for c in cs if c.get("mesh") is not None]))
        self._sides = None
        self._many = self._many_choices(els, cs, r)
        self._show_branch()
        self.w.view.show_spaces([])
        if self.old is None:
            self.ok.setText(f"Create {len(els)} interfaces")
        self.ok.setEnabled(True)

    def _show_built(self, e, r):
        c = r.surfaces.get(e.name)
        if c is None:
            self.ok.setEnabled(False)
            self.result.setText(f"<span style='color:{theme.ERR}'>{r.errors.get(e.name, 'no surface could be made')}</span>")
            self.w.view.show_preview(None)
            self._sides = self._many = None
            self._show_branch()
            self.w.view.show_spaces([])
            return
        cut = self._motor_cut(e, r, c)                   # a section piece cut by a motor proxy (B-073)
        joins = _between(c) if c.get("separates", True) else (cut[1] if cut and cut[1] else _still_open(c))
        warn = f"<br><span style='color:{theme.WARN}'>{cut[0]}</span>" if cut else ""
        self.result.setText(f"{_describe_surface(c)}{warn}<br>{joins}")
        self.result.setToolTip("")
        self.w.view.show_preview(c.get("mesh"))
        self._branch_preview(e, r, c)
        self._shown = (self._surface_key(e), e.name, e.params.get("role"), r)
        self.ok.setEnabled(True)

    def _motor_cut(self, e, r, c):
        """A section surface built smaller than the piece the list offered because a motor proxy crosses the plane
        (the list is cut from the bare geometry, the build cuts the proxies from the air first; B-073): (warning,
        why it does not separate the spaces or ""), or None."""
        if e.params.get("method") != "section":
            return None
        pk = self.picker
        idx = sorted(set(getattr(pk, "chosen", []) or []) | ({pk.piece} if getattr(pk, "piece", None) is not None
                                                             else set()))
        listed = sum(float(pk.pieces[i].get("area") or 0.0) for i in idx if i < len(pk.pieces))
        built = float(c.get("area") or 0.0)
        if listed <= 0 or built >= 0.95 * listed:
            return None
        o, n = np.asarray(c["centre"], float), np.asarray(c["normal"], float)
        n = n / max(np.linalg.norm(n), 1e-12)
        pts = [np.asarray(pk.pieces[i]["mesh"]["points"], float) for i in idx
               if i < len(pk.pieces) and (pk.pieces[i].get("mesh") or {}).get("points") is not None]
        box = (np.min([p.min(axis=0) for p in pts], axis=0), np.max([p.max(axis=0) for p in pts], axis=0)) \
            if pts else None                             # the chosen pieces' extent (m)
        names = []
        for name, dd in (r.drivers or {}).items():
            mo = (dd or {}).get("motor")
            if not mo:
                continue
            a, s0, L = np.asarray(mo["axis"], float), np.asarray(mo["start"], float), float(mo["length"])
            d0 = float((s0 - o) @ n)
            d1 = d0 + float(a @ n) * L
            rad = float(mo["radius"]) * float(np.sqrt(max(1.0 - float(a @ n) ** 2, 0.0)))
            if not min(d0, d1) - rad < 0 < max(d0, d1) + rad:   # the proxy's cylinder does not cross the plane
                continue
            if box is not None:                          # ... crosses it within the chosen pieces (B-073: not
                an = float(a @ n)                        # anywhere on the infinite plane)
                t = float(np.clip(-d0 / an, 0.0, L)) if abs(an) > 1e-9 else 0.5 * L
                P = s0 + a * t                           # the axis where it meets the plane (its middle if parallel)
                m = float(mo["radius"]) + (0.5 * L if abs(an) < 0.1 else 0.0)
                if np.any(P < box[0] - m) or np.any(P > box[1] + m):
                    continue
            names.append(name)
        if not names:
            return None
        who = ", ".join(names)
        warn = (f"The motor proxy of {who} crosses this plane. Built {built * 1e4:.1f} cm² of the listed "
                f"{listed * 1e4:.1f} cm².")
        why = "" if c.get("separates", True) else (
            f"Move the plane clear of the motor, or change the motor proxy in the Driver tool of {who}. Reason: the "
            f"air passes round the proxy in <b>{c['plus']}</b>, so the plane does not separate the spaces.")
        return warn, why

    def _commit(self):
        commit_typed(self)                               # a value typed, not yet entered (B-078)
        st = self.w.trial_wait()                         # Create during the trial build: on the full build
        while st is not None and not _closed_during(self, st) and self.w.trial_busy():
            st = self.w.trial_wait()                     # the second build: the interfaces as made (B-120)
        if st is not None and (_closed_during(self, st) or not self.ok.isEnabled()):
            return                                       # (it can still say no surface; Cancel meanwhile: nothing)
        e = self.candidate()
        if e is None:
            return
        if e.name != self.old and self.w.definition.get(e.name):
            QMessageBox.warning(self, "Name in use", f"An element named '{e.name}' already exists.")
            return
        self.w.last_boundary = dict(role=e.params.get("role"), method=self.picker.method())
        els = self._final or [e]
        if len(els) > 1 and els[0].name == e.name:       # one interface per pair of spaces (B-120): one undo step
            from .commands import AddElements, EditElements
            keep = {k: e.params[k] for k in ("role", "pocket", "branch_side") if k in e.params}
            els = [Element(x.kind, x.name, dict(x.params, **keep)) for x in els]
            self.w.undo.push(AddElements(self.w, els, f"Add {len(els)} interfaces") if self.old is None
                             else EditElements(self.w, self.old, els))
            self.accept()
            return
        self.committed.emit(self.old, e)
        self.accept()


# ---- ports ----------------------------------------------------------------------------------
END_COLOURS = {"a": (0.25, 0.85, 0.35), "b": (1.0, 0.55, 0.1)}   # a port's End A green, End B orange


class PortDialog(_ToolKeys, QDialog):
    """Create or edit a port: its two ends, A and B. Each end opens to the outside or into a chamber, so a port
    vents a box or joins two chambers (bandpass). The air between the ends is the port; Tier 1 models it as a
    1D line with the area profile along its path and an end correction where it opens into a chamber.

    Picking: the standard surface panel for the current end (Detected / Geometry). Once an end is set the dialog
    moves on to the other one. In Geometry a click on the tube wall takes both end loops, and a click on an end
    already chosen removes it. Ctrl+click on another tube wall queues one more port, Ctrl+click on a queued (or
    this port's) wall takes it off; a plain click replaces it all; Esc / empty space clears. A rim that is not a closed loop (a slot port whose inner end is formed by the
    cabinet wall) becomes a section across the port at that edge."""
    committed = Signal(object, object)           # (old name or None, Element)
    committed_many = Signal(list)                # several ports at once (Ctrl+click on tube walls, doc 3 D6)

    def __init__(self, window, element: Element | None = None):
        super().__init__(window)
        self.w, self.old = window, (element.name if element else None)
        self.setWindowTitle("Edit port" if element else "New port")
        self.setModal(False)
        p = dict(element.params) if element else {}
        v = QVBoxLayout(self)
        f = QFormLayout()
        self.name = QLineEdit(element.name if element else window.definition.unique_name("Port 1"))
        f.addRow("Name", self.name)
        v.addLayout(f)
        self.ends = {k: p.get(k) for k in PORT_ENDS}
        self.queued = []                                 # further ports: tube walls Ctrl+clicked (one port each)
        self.rim_edge = {k: None for k in PORT_ENDS}  # view edge index of a clicked rim
        ends = QHBoxLayout()
        self.end_btn, grp = {}, QButtonGroup(self)
        for key, text in (("a", "End A"), ("b", "End B")):
            rb = _toggle(text)
            rb.setToolTip("Geometry: a click on the tube wall takes both ends. Ctrl+click more walls for more ports.")
            grp.addButton(rb)
            self.end_btn[key] = rb
            ends.addWidget(rb)
        v.addLayout(ends)
        own = [port_end(self.old, k) for k in ("a", "b")] if self.old else []
        mem = tool_memory(window, "port")                # Geometry first, then as the user left it (09.11 P3)
        m0 = "opening" if mem["method"] == "opening" else "edge"
        self.pickers = {
            "a": SurfacePicker(window, p.get("a"), own_names=own, default_method=m0, title="End A", curved=True),
            "b": SurfacePicker(window, p.get("b"), own_names=own, default_method=m0, title="End B", curved=True)}
        for pk in self.pickers.values():
            _filters(pk, mem)
            pk.rim_on_outer_face = True                  # B-368: a face click at the end as the rim's edge click
        for k, pk in self.pickers.items():
            v.addWidget(pk)
            pk.changed.connect(lambda k=k: self._picker_changed(k))
            pk.setVisible(k == "a")
            pk.intercept = lambda kind, value, k=k: self._intercept(k, kind, value)
            pk.owner_clear = self.clear_selection        # empty space: both ends and the queued ports (nextbits 1)
        self.tube_face = None                            # the tube wall whose loops are the ends, if clicked
        # B-280 (VM uplink 9, image 20): the build's bar right under the ends, the end texts with Port loss Q on
        # their right, and no empty lines between them: all of it in view without scrolling on a small display
        self.result = QLabel("")
        self.result.setWordWrap(True)
        self.busy_bar = _BusyBar(self.result, window)    # B-225: "Building the port..." with its bar
        v.addWidget(self.busy_bar)
        lg = QHBoxLayout()
        self.qp_on = QCheckBox("Port loss Q")
        self.qp_on.setChecked(bool(p.get("QP")))
        self.qp = _spin(float(p.get("QP") or 30.0), 1, 1000, 0, "", 5)
        self.qp.setEnabled(self.qp_on.isChecked())       # the value counts only with its box (audit C12)
        self.qp_on.toggled.connect(self.qp.setEnabled)
        for wd in (self.qp_on, self.qp):
            wd.setToolTip("T/S QP for flow, flare and edge losses. Wall losses are always included.")
        lg.addWidget(self.result, 1, Qt.AlignTop)
        lg.addWidget(self.qp_on, 0, Qt.AlignTop)
        lg.addWidget(self.qp, 0, Qt.AlignTop)
        v.addLayout(lg)
        self.rim_lab = _shown_with_text(_note(""))
        v.addWidget(self.rim_lab)
        self.queue_lab = _shown_with_text(_note(""))
        v.addWidget(self.queue_lab)
        v.addStretch(1)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.ok = bb.button(QDialogButtonBox.Ok)
        self.ok.setText("Save" if element else "Create")
        bb.accepted.connect(self._commit)
        bb.rejected.connect(self.reject)
        v.addWidget(bb)
        self.end = "a"
        self.end_btn["a"].setChecked(True)
        for k, rb in self.end_btn.items():
            rb.toggled.connect(lambda on, k=k: on and self.pick_end(k))
        self.finished.connect(self._closed)
        self.pickers["a"].activate()
        self._preview()

    def clear_selection(self) -> bool:
        if not any(self.ends.values()) and self.pickers[self.end].surface() is None and not self.queued:
            return False
        self.queued, self.tube_face = [], None
        self._queue_text()
        for k in PORT_ENDS:
            self.ends[k], self.rim_edge[k] = None, None
            self.pickers[k].mark_used(f"end {'B' if k == 'a' else 'A'}", None)
        self._rim_note("")
        for pk in self.pickers.values():
            pk.clear_selection()
        self.pick_end("a")
        self._preview()
        return True

    def preselect(self, tag) -> bool:
        return self.pickers[self.end].preselect(tag)

    def _closed(self, *_):
        self._pending = None
        self.w.trial_cancel()                            # a build still running for this port (B-145)
        remember_tool(self.w, "port", self.pickers[self.end])
        self.pickers[self.end].deactivate()
        self.w.view.set_pick_mode("face")
        self.w.view.show_labels([])
        self.w.view.show_marks([])

    def _same_rim(self, k, i, point):
        if self.rim_edge[k] is not None:
            return self.rim_edge[k] == i
        sp = self.ends.get(k) or {}
        if sp.get("method") != "edge":
            return False
        P = self.w.view.edge_polys[i] * 1e-3
        return float(np.min(np.linalg.norm(P - np.asarray(sp["point"]), axis=1))) < 1e-3

    def _intercept(self, k, kind, value):
        """Clicks the port handles itself: the tube wall (both end loops), an edge of an end already chosen
        (removes that end). True when the click is taken."""
        view = self.w.view
        if kind == "face" and self.w.doc.faces[value].type != "Plane":
            pair = self._tube_rims(value)
            if pair is None:
                self._rim_note("No two end loops on this curved face. Click the rims instead.")
                return True
            from PySide6.QtWidgets import QApplication
            ctrl = bool(QApplication.keyboardModifiers() & Qt.ControlModifier)
            if ctrl and self.old is None:                # the selection: this port plus the queued ones (nextbits 1)
                q = next((j for j, q in enumerate(self.queued) if q["face"] == value), None)
                if q is not None:                        # Ctrl on a queued tube wall: off
                    self.queued.pop(q)
                    self._rim_note("Tube wall removed.")
                    self._queue_text()
                    self._preview()
                    return True
                if value == self.tube_face:              # Ctrl on this port's tube wall: off, the next queued one
                    nxt = self.queued.pop(0) if self.queued else None   # becomes this port
                    self._queue_text()
                    if nxt is None:
                        self.clear_selection()
                    else:
                        self._take_tube(nxt["face"], self._tube_rims(nxt["face"]) or [])
                    self._rim_note("Tube wall removed.")
                    return True
                if all(self.ends.get(kk) for kk in PORT_ENDS):
                    ends = {kk: dict(method="edge", point=[float(x) for x in pt]) for kk, (i, pt) in zip(PORT_ENDS, pair)}
                    self.queued.append(dict(face=value, ends=ends))
                    self._queue_text()
                    self._preview()                      # the further ports drawn too (VM 02.11.26)
                    return True
            if not ctrl and self.queued:                 # a plain click replaces the whole selection
                self.queued = []
                self._queue_text()
            self._take_tube(value, pair)
            return True
        if kind == "edge":
            c = getattr(view, "_auto_choice", None)
            i = c[1] if c is not None and c[0] == "edge" else None
            if i is not None:
                for kk in PORT_ENDS:
                    if self.ends.get(kk) and self._same_rim(kk, i, value):
                        self.ends[kk], self.rim_edge[kk] = None, None
                        self.tube_face = None
                        self._rim_note(f"End {kk.upper()} removed.")
                        self.pick_end(kk)
                        self._preview()
                        return True
                self.rim_edge[k] = i
                from PySide6.QtWidgets import QApplication
                if self.queued and not QApplication.keyboardModifiers() & Qt.ControlModifier:
                    self.queued = []                     # a plain click on a new rim replaces the queued ports
                    self._queue_text()
                self.tube_face = None
        return False

    def _take_tube(self, face, pair):
        """Both end loops of a tube wall as this port's ends."""
        for kk, (i, pt) in zip(PORT_ENDS, pair):
            self.ends[kk], self.rim_edge[kk] = dict(method="edge", point=[float(x) for x in pt]), i
        self.tube_face = face if len(pair) == 2 else None
        self._rim_note("Tube wall: both end loops taken.")
        self._preview()

    def _queue_text(self):
        n = len(self.queued)
        self.queue_lab.setText(f"Further ports: {n}. Ctrl+click a tube wall to add another." if n else "")
        self.ok.setText(f"Create {n + 1} ports" if n else ("Save" if self.old else "Create"))

    def _show_next_end(self):
        """Once an end is set, the other (empty) end is the one shown and picked."""
        nxt = next((k for k in PORT_ENDS if not self.ends.get(k)), None)
        if nxt is None or nxt == self.end or not self.isVisible():   # deferred call after the dialog closed
            return
        self.pick_end(nxt)

    def _tube_rims(self, tag):
        """The two end loops of a tube wall face: its curved edges farthest apart (edge index, a point on it, m)."""
        view = self.w.view
        fe = self.w.doc.display.get("face_edges", {}).get(int(tag), [])
        idx = [view.edge_tags.index(t) for t in fe if t in view.edge_tags]
        curved = [i for i in idx if len(view.edge_polys[i]) > 2]
        if len(curved) < 2:
            return None
        ctr = {i: view.edge_polys[i].mean(axis=0) for i in curved}
        i, j = max(((i, j) for n, i in enumerate(curved) for j in curved[n + 1:]),
                   key=lambda t: np.linalg.norm(ctr[t[0]] - ctr[t[1]]))
        P, Q = view.edge_polys[i], view.edge_polys[j]
        return [(i, P[len(P) // 2] * 1e-3), (j, Q[len(Q) // 2] * 1e-3)]

    def _picker_changed(self, k):
        if not self.pickers[k].active:                   # a picker's default (its first opening) is not a choice
            return
        sp = self.pickers[k].surface()
        if sp is not None:
            first = not self.ends.get(k)
            if sp.get("method") != "edge":
                self.rim_edge[k] = None
            self.ends[k] = sp
            if first:                                    # an end is set: on to the other one
                QTimer.singleShot(0, self._show_next_end)
        self._preview()

    def _rim_note(self, text: str, tip: str = ""):
        """The note under the ends: what was taken. A rule's reason goes in its tooltip (the user, 3.12)."""
        self.rim_lab.setText(text)
        self.rim_lab.setToolTip(tip)

    def pick_end(self, end, adopt=False):
        """Show and arm the picker of one end (its method as it was, or the one used for the other end)."""
        if self.pickers[end].active and self.end == end:
            return
        prev = self.pickers[self.end]
        prev.deactivate()
        self.end = end
        for k, pk in self.pickers.items():
            pk.setVisible(k == end)
        self.end_btn[end].blockSignals(True)
        self.end_btn[end].setChecked(True)
        self.end_btn[end].blockSignals(False)
        other = "b" if end == "a" else "a"
        pk = self.pickers[end]
        if not self.ends.get(end) and prev is not pk:    # a new end: the way the other one was picked
            pk.use("geometry" if prev.method() in ("edge", "section") else prev.method())
        osp = self._end(other)
        pk.mark_used(f"end {other.upper()}", osp.get("opening") if osp else None)
        pk.activate()
        if adopt:
            self._picker_changed(end)
        self._preview()

    def _end(self, k):
        """An end's surface: what was picked for it (a picker's untouched default is not a choice)."""
        return self.ends[k]

    def candidate(self) -> Element | None:
        ends = {k: self._end(k) for k in PORT_ENDS}
        if not any(ends.values()):
            return None
        extra = _extras(QP=self.qp.value() if self.qp_on.isChecked() else None)
        return Element("port", self.name.text().strip() or "Port", {**{k: sp for k, sp in ends.items() if sp}, **extra})

    def _preview(self):
        """B-145 (VM 20.11): the model is built once both ends are set, in a worker for a large model. One end alone
        is drawn from the geometry, without a build."""
        e = self.candidate()
        self.ok.setEnabled(False)
        if e is None:
            self._pending = None
            self.w.trial_cancel()
            self.result.setText("")                      # the selection box says what to pick (audit B2)
            self.w.view.show_preview(None)
            self.w.view.show_marks([])
            self.w.view.show_labels([])
            return
        if not all(k in e.params for k in PORT_ENDS):    # one end: its rim drawn, nothing built
            self._pending = None
            self.w.trial_cancel()
            if self._open_rim_light(e):                  # an open rim: its section at once
                e = self.candidate()
            self._show_light(e)
            return
        self._pending = e.to_dict()
        r = self.w.trial_build_async(e, self.old, lambda r, err, e=e: self._built_later(e, r, err))
        if r is None:                                    # a large model: built in a worker (P18b)
            self._show_light(e, building=True)
            return
        self._show_built(e, r)

    def _built_later(self, e, r, err):
        """The worker's trial build is in: shown when it is still for the current ends."""
        try:
            if not self.isVisible() or self._pending != e.to_dict():
                return
        except RuntimeError:                             # the tool closed meanwhile
            return
        if r is None:
            self.result.setText(f"<span style='color:{theme.ERR}'>{errors.failed('Build', err)}</span>")
            return
        self._show_built(e, r)

    def _light_end(self, k, sp) -> dict | None:
        """An end without the build: area, centre and mesh from the geometry (its edge loop, its listed opening or
        its piece of air on the plane), or None."""
        m = sp.get("method")
        if m == "edge":
            from .light_preview import light_cap
            return light_cap(self.w, sp["point"])
        if m == "opening":
            op = sp.get("opening") or {}
            return dict(area=op.get("area"), centre=op.get("centre"), mesh=None) if op.get("centre") else None
        pk = self.pickers[k]
        if m == "section" and pk.piece is not None and pk.piece < len(pk.pieces):
            pc = pk.pieces[pk.piece]
            pts = np.asarray(pc["mesh"]["points"], float)
            return dict(area=pc.get("area"), centre=pts.mean(axis=0), mesh=pc["mesh"])
        return None

    def _show_light(self, e, building=False):
        """The ends chosen so far, drawn and labelled from the geometry while nothing is built (B-145)."""
        lines, meshes, labels = [], [], []
        for k in PORT_ENDS:
            sp = e.params.get(k)
            if not sp:
                lines.append(f"End {k.upper()}: <i>not chosen yet</i>")
                continue
            c = self._light_end(k, sp)
            if c is None or not c.get("area"):
                lines.append(f"End {k.upper()}: chosen")
                continue
            lines.append(f"End {k.upper()}: {c['area'] * 1e4:.1f} cm²")
            col = END_COLOURS[k]
            labels.append((k.upper(), np.asarray(c["centre"], float) * 1e3, col))
            if c.get("mesh"):
                meshes.append((c["mesh"], col))
        if building:
            lines.append(f"<span style='color:{theme.TXT2}'>Building the port...</span>")
        self.result.setText("<br>".join(lines))
        self.w.view.show_preview(None)
        self.w.view.show_marks(meshes, opacity=self.w.view.MARK_OPACITY)
        self.w.view.show_labels(labels, scale=0.06)

    def _show_built(self, e, r):
        """Both ends set and the model built: the spaces the ends join, their areas, the port air."""
        if self._open_rim_fallback(e, r):                # an end changed to a section: built again
            self._preview()
            return
        lines, meshes, labels = [], [], []
        info = r.ports.get(e.name, {})
        joins = info.get("joins")
        for i, k in enumerate(("a", "b")):
            nm = port_end(e.name, k)
            c = r.surfaces.get(nm)
            if k not in e.params:
                lines.append(f"End {k.upper()}: <i>not chosen yet</i>")
            elif c is None:
                lines.append(f"End {k.upper()}: <span style='color:{theme.ERR}'>"
                             f"{r.errors.get(nm, 'no surface could be made')}</span>")
            else:
                to = f", opens into <b>{joins[i]}</b>" if joins else ""
                lines.append(f"End {k.upper()}: {c['area'] * 1e4:.1f} cm²{to}")
                col = END_COLOURS[k]
                labels.append((k.upper(), np.asarray(c["centre"]) * 1e3, col))
                if c.get("mesh"):
                    meshes.append((c["mesh"], col))
                other = self.pickers["b" if k == "a" else "a"]       # the other end's list: this one is taken
                fp = _opening_of(other._openings(), c)
                other.mark_used(f"end {k.upper()}", fp)
        if info.get("region"):
            lines.append(f"Port air: <b>{info['region']}</b>, {info['volume'] * 1e3:.2f} L")
            lines.append(f"Straight distance between the ends: {info['distance'] * 1e3:.0f} mm")
        lev, txt = r.status(e.name)
        if lev in ("warning", "error", "incomplete") and txt:
            col = theme.ERR if lev == "error" else theme.WARN
            lines.append(status_html(txt, col))
        self.result.setText("<br>".join(lines))
        d = self.w.doc.display if self.w.doc is not None else None
        for j, q in enumerate(getattr(self, "queued", []), start=2):   # Ctrl+clicked tube walls: each drawn
            if d is None:                                               # and numbered, as the first
                break
            m = np.isin(d["face"], [q["face"]])
            tri = d["triangles"][m]
            if not len(tri):
                continue
            meshes.append((dict(points=d["points"], triangles=tri), (0.95, 0.75, 0.25)))
            labels.append((str(j), d["points"][np.unique(tri)].mean(axis=0) * 1e3, (0.95, 0.75, 0.25)))
        self.w.view.show_preview(None)
        self.w.view.show_marks(meshes, opacity=self.w.view.MARK_OPACITY)   # see-through: edges behind (R20)
        self.w.view.show_labels(labels, scale=0.06)
        self.ok.setEnabled(all(k in e.params for k in ("a", "b")) and not
                           any(port_end(e.name, k) in r.errors for k in ("a", "b")))

    def _open_rim_fallback(self, e, r) -> bool:
        """An end clicked on a rim that is not a closed loop (a slot port whose inner end is formed by the cabinet
        wall): a section at that edge instead - of the axis planes that contain the edge, the smallest piece of air
        that touches it (the port's end, e.g. the 74 cm2 inner end of an L-shaped slot). True when an end changed."""
        changed = False
        for k in PORT_ENDS:
            sp = e.params.get(k) or {}
            err = r.errors.get(port_end(e.name, k), "")
            if sp.get("method") != "edge" or "loop" not in err:
                continue
            changed = self._rim_to_section(k, sp) or changed
        return changed

    def _open_rim_light(self, e) -> bool:
        """B-145: an open rim found from the geometry, before any build: an edge end whose loop the geometry does not
        close (light_preview.edge_loop) becomes the section at that edge at once, as _open_rim_fallback does after a
        build. True when an end changed."""
        from .light_preview import edge_loop
        doc = getattr(self.w, "doc", None)
        if doc is None:
            return False
        changed = False
        for k in PORT_ENDS:
            sp = e.params.get(k) or {}
            if sp.get("method") != "edge":
                continue
            try:
                closed = edge_loop(doc, np.asarray(sp["point"], float)) is not None
            except Exception:                            # noqa: BLE001 - not known: the build decides later
                continue
            if not closed:
                changed = self._rim_to_section(k, sp) or changed
        return changed

    def _rim_to_section(self, k, sp) -> bool:
        """End k, clicked on a rim that is not a closed loop: the section at that edge (the smallest piece of air on an
        axis plane containing the edge that touches it). True when it changed."""
        view = self.w.view
        i = self.rim_edge[k]
        if i is None:
            pt = np.asarray(sp["point"], float) * 1e3
            i = min(range(len(view.edge_polys)), key=lambda j: float(np.min(np.linalg.norm(view.edge_polys[j] - pt, axis=1))))
        P = np.asarray(view.edge_polys[i], float) * 1e-3          # the edge, m
        mid = P[len(P) // 2]
        best = None
        for ax in range(3):
            if np.ptp(P[:, ax]) > 5e-4:                          # the edge does not lie in this axis plane
                continue
            nrm = np.eye(3)[ax]
            for pc in self.w.section_pieces(mid, nrm):
                q = np.asarray(pc["mesh"]["points"], float)
                if float(np.min(np.linalg.norm(q - mid, axis=1))) < 0.002 and (best is None or pc["area"] < best[1]["area"]):
                    best = (ax, pc)
        if best is None:
            return False
        ax, pc = best
        self.ends[k] = dict(method="section", axis=ax, value=float(mid[ax]), point=[float(x) for x in pc["point"]])
        self.rim_edge[k] = None
        self._rim_note(f"End {k.upper()}: section at {'xyz'[ax]} = {mid[ax] * 1e3:.0f} mm, {pc['area'] * 1e4:.1f} cm².",
                       "The rim runs into the cabinet wall. The section across the port is used instead.")
        return True

    def _commit(self):
        commit_typed(self)                               # a value typed, not yet entered (B-078)
        e = self.candidate()
        if e is None or not all(k in e.params for k in ("a", "b")):
            return
        if e.name != self.old and self.w.definition.get(e.name):
            QMessageBox.warning(self, "Name in use", f"An element named '{e.name}' already exists.")
            return
        if self.queued:                                  # Ctrl+clicked tube walls: one port each, one undo step
            els, taken = [e], {x.name for x in self.w.definition.elements} | {e.name}
            for q in self.queued:
                nm = self.w.definition.unique_name("Port 1")
                k = 1
                while nm in taken:
                    k += 1
                    nm = f"Port {k}"
                taken.add(nm)
                els.append(Element("port", nm, dict(q["ends"], **({"QP": e.params["QP"]} if "QP" in e.params else {}))))
            self.committed_many.emit(els)
            self.accept()
            return
        self.committed.emit(self.old, e)
        self.accept()


def _closed_during(dlg, state) -> bool:
    """After a wait for the trial build (main_window.trial_wait): True when the tool must commit nothing, because
    the build was stopped or the tool was closed (Cancel, Esc, the window) meanwhile."""
    if state == "cancelled":
        return True
    try:
        return not dlg.isVisible()
    except RuntimeError:                                 # deleted with the closed tool
        return True


BUILDING = ("Building the surface", "Building the port")   # the tools' texts while a trial build runs


def _shown_with_text(label: QLabel) -> QLabel:
    """A note label shown only while it has text, so an empty one takes no line (B-280)."""
    set_text = label.setText

    def follow(text, set_text=set_text):
        set_text(text)
        label.setVisible(bool(str(text).strip()))
    label.setText = follow
    label.setVisible(False)
    return label


class _BusyBar(QProgressBar):
    """A thin bar under a status label, shown while the label says "Building the surface..." (VM 12.11 U2). B-126
    (VM 18.11): it fills left to right as the status bar's bar does, by the time the surface builds took before in
    this app run (else the model's last build), never going back, and full when the build is in."""
    STEP_MS = 50                                         # one step of the fill every 50 ms
    RANGE = 1000
    _seconds: list = []                                  # how long the surface builds took in this app run (s)

    def __init__(self, label: QLabel, window=None):
        super().__init__()
        self.w = window
        self.setRange(0, self.RANGE)
        self.setValue(0)
        self.setTextVisible(False)
        self.setFixedHeight(6)
        self._t0 = None
        self._timer = QTimer(self)
        self._timer.setInterval(self.STEP_MS)
        self._timer.timeout.connect(self._step)
        self._done = QTimer(self)                        # full for a moment when the build is in, then hidden
        self._done.setSingleShot(True)
        self._done.setInterval(150)
        self._done.timeout.connect(self.hide)
        self.hide()
        set_text = label.setText

        def follow(text, set_text=set_text):
            set_text(text)
            self._building(any(x in str(text) for x in BUILDING))   # B-225: the Port tool's too
        label.setText = follow

    def expected(self) -> float:
        """The expected build time (s): the last surface build in this app run, else the model's last build."""
        if self._seconds:
            return max(float(self._seconds[-1]), 0.2)
        return max(float(getattr(self.w, "_last_build_s", 0.0) or 0.0), 1.0)

    def _building(self, on: bool):
        if on and self._t0 is None:
            self._done.stop()
            self._t0 = __import__("time").perf_counter()
            self._T = self.expected()
            self.setValue(0)
            self.show()
            self._timer.start()
            QTimer.singleShot(0, self._into_view)
        elif not on and self._t0 is not None:
            _BusyBar._seconds.append(__import__("time").perf_counter() - self._t0)
            self._t0 = None
            self._timer.stop()
            self.setValue(self.RANGE)
            self._done.start()

    def _into_view(self):
        """B-280: the tool pane scrolls so the bar and the text under it are in view, on a small display too."""
        from PySide6.QtWidgets import QScrollArea
        p = self.parentWidget()
        while p is not None and not isinstance(p, QScrollArea):
            p = p.parentWidget()
        if p is not None and self.isVisible():
            p.ensureWidgetVisible(self, 0, 60)

    def hideEvent(self, ev):
        self._timer.stop()
        super().hideEvent(ev)

    def _step(self):
        """90 % at the expected time, then slower towards full: the bar never goes back and fills at the end."""
        import math
        if self._t0 is None:
            return
        t = (__import__("time").perf_counter() - self._t0) / self._T
        f = 0.9 * t if t <= 1.0 else 0.9 + 0.09 * (1.0 - math.exp(-(t - 1.0)))
        self.setValue(max(self.value(), int(f * self.RANGE)))


def _extras(**kw) -> dict:
    """Optional element parameters: only those that are set."""
    return {k: v for k, v in kw.items() if v is not None}


def _merge_meshes(meshes):
    if not meshes:
        return None
    pts, tri, off = [], [], 0
    for m in meshes:
        pts.append(m["points"])
        tri.append(m["triangles"] + off)
        off += len(m["points"])
    return dict(points=np.vstack(pts), triangles=np.vstack(tri))


# ---- drivers --------------------------------------------------------------------------------
MODIFIED = " (modified)"
TS_FIELDS = [("Re", "Re", "Ω", 1.0, 2), ("Le", "Le", "mH", 1e-3, 3), ("Bl", "Bl", "T·m", 1.0, 2),
             ("Mms", "Mms", "g", 1e-3, 2), ("Sd", "Sd", "cm²", 1e-4, 1), ("Fs", "Fs", "Hz", 1.0, 2),
             ("Qms", "Qms", "", 1.0, 2), ("Xmax", "Xmax", "mm", 1e-3, 2)]


MOTOR_TIP = "Solid cylinder behind the diaphragm for magnet and basket. Off if the model has its motor."
SELECTED = (1.0, 1.0, 1.0)                       # every selected surface in the tool's view: white (nextbits 1)
MOTOR_SEALED_TIP = "Rear: Sealed back. No motor proxy: the rear is closed in the driver"
SEALED_SIDE_TIP = "Sealed back is a driver parameter: set it in the Driver library entry"


def _reversed_only(prev, c) -> bool:
    """True when surface c is surface prev with its normal reversed (the plane flipped, nothing else changed)."""
    if not prev or not c or prev.get("normal") is None or c.get("normal") is None:
        return False
    n0, n1 = np.asarray(prev["normal"], float), np.asarray(c["normal"], float)
    p0, p1 = np.asarray(prev.get("centre", np.nan), float), np.asarray(c.get("centre", np.nan), float)
    size = max(np.sqrt(max(float(prev.get("area") or 0.0), 0.0)), 1e-3)
    return (float(np.dot(n0, n1)) < -0.99 and p0.shape == p1.shape == (3,)
            and float(np.linalg.norm(p0 - p1)) < 0.02 * size
            and abs(float(c.get("area") or 0.0) - float(prev.get("area") or 0.0)) < 0.02 * size * size)


class DriverDialog(_ToolKeys, QDialog):
    """Create or edit a driver: Thiele/Small parameters, its radiating surface, front side, motor proxy. A new driver
    starts from the last one made (model, motor, drive, the side its front faced). The list is the selection
    (SolidWorks): a click replaces it, Ctrl+click adds a surface or removes a listed one, Esc or a click on empty
    space clears it; Create makes one driver per surface with the same parameters."""
    NEAREST_FRONT = True                         # B-229: inside air on both sides: engine.driver_front's order
    committed = Signal(object, object)           # (old name or None, Element)
    committed_many = Signal(list)                # several new drivers (one undo step)
    KIND, LAST_KEY, PLURAL = "driver", "last_driver", "drivers"   # the PR tool shares the surface side (subclass)
    PICK_KEY = "last_driver_pick"                # the entry last used in this app run: the tool or the library (B-126)
    NONE_TEXT = "Please select driver"

    def __init__(self, window, element: Element | None = None):
        super().__init__(window)
        self.w, self.old = window, (element.name if element else None)
        self.setWindowTitle("Edit driver" if element else "New driver")
        self.setModal(False)
        p = dict(element.params) if element else {}
        self._has_driver = element is not None           # B-126: no driver until one is chosen (first opening)
        from ..engine.driver_check import complete_entry   # Bl, Mms derived from Qes, Vas where the entry lacks them
        self.lib = {n: complete_entry(e)[0] for n, e in window.driver_library().items()}
        outer = QVBoxLayout(self)
        cols = QVBoxLayout()                             # one column: the tool docks in the side pane (audit A1)
        outer.addLayout(cols, 1)
        v = QVBoxLayout()
        right = QVBoxLayout()
        cols.addLayout(v)
        cols.addLayout(right, 1)
        f = QFormLayout()
        self.name = QLineEdit(element.name if element else window.definition.unique_name("Driver 1"))
        name_row = QHBoxLayout()                         # the library beside the name: one row less (VM 02.11.26)
        name_row.addWidget(self.name, 1)
        f.addRow("Name", name_row)
        self._lib_name = None                            # the chosen library entry (Driver Library… > Use)
        lib_btn = QPushButton("Driver Library…" if self.KIND == "driver" else "PR Library…")
        lib_btn.setToolTip("Choose, edit or import " + ("drivers" if self.KIND == "driver" else "passive radiators")
                           + ": every parameter is set in the library")
        lib_btn.clicked.connect(self.browse)
        self.lib_btn, self._left = lib_btn, v
        name_row.addWidget(lib_btn)
        self.card = QLabel("")                           # the chosen entry, read only: name and the key figures
        self.card.setWordWrap(True)
        self.card.setTextFormat(Qt.RichText)
        self.card.setObjectName("entryCard")
        f.addRow(self.card)
        self._extra = {}                                 # the entry's voice-coil loss and measurements (library)
        self.use_frd = QCheckBox("Use FRD && ZMA data")    # && : a single & is a mnemonic (drawn "FRD _ZMA")
        self.use_frd.setChecked(True)
        self.use_frd.setToolTip("FRD: measured response above its transition. ZMA: fitted L2, R2. Off: T/S values only")
        self.use_frd.setVisible(False)
        f.addRow(self.use_frd)
        self.wiring = QComboBox()                        # a dual voice coil driver: the wiring is this design's
        self.wiring.addItem("Series", "series")
        self.wiring.addItem("Parallel", "parallel")
        self.wiring.setToolTip("Series: 2 Re, 4 Le, 2 Bl. Parallel: Re/2, Le, Bl")
        self.wiring.currentIndexChanged.connect(lambda _i: self._wiring_chosen())
        f.addRow("Coil wiring", self.wiring)
        f.setRowVisible(self.wiring, False)              # shown for a dual voice coil driver only (B-143, _set_driver)
        self._form = f
        v.addLayout(f)
        self._vals = {key: 0.0 for key, *_ in TS_FIELDS}   # the chosen entry's T/S, SI: set in the library only
        self._coils = "single"                           # (the user, 2026-11-01; no fields in this tool)
        self._slot = v.count()                           # where a subclass adds its own groups
        mount = QWidget()                                # no frame round the picker's own box (one frame less)
        mf = QVBoxLayout(mount)
        mf.setContentsMargins(0, 0, 0, 0)
        mem = tool_memory(window, self.KIND)             # Geometry first, then as the user left it (09.11 P3)
        self.picker = SurfacePicker(window, p.get("surface"), own_name=self.old, prefer_circular=True, allow_faces=True,
                                    default_method={"opening": "opening", "faces": "faces"}.get(mem["method"], "edge"))
        _filters(self.picker, mem)
        mf.addWidget(self.picker)
        ff = QFormLayout()
        self._front_items, self._front_idx = [], 0       # the two sides, the front first: the user sees the side
        #                                                  line and a Flip button (R4), no list
        self.front_lab = QLabel("")
        self.front_flip = QPushButton("Flip driver")
        self.front_flip.setToolTip("Swap front and rear: the one selected row, else every listed driver")
        self.front_flip.clicked.connect(self._flip_front)
        # Sealed rear (H3) is a driver parameter, set in the library entry (the user, 2026-11-07): the side line
        # shows it read only ("Rear: Sealed back"); the element's copy of the entry carries it
        self._sealed_val = self.KIND == "driver" and bool((p.get("driver") or {}).get("sealed_rear"))
        self._sealed_ready = False                       # the sides and the motor proxy follow it once set up
        fh = QHBoxLayout()
        fh.addWidget(self.front_lab, 1)
        fh.addWidget(self.front_flip)
        self._front_row = fh
        ff.addRow(fh)                                    # one line: "Front: Exterior +Z · Rear: Air 2" and Flip
        self._ff = ff
        self.area = _note()
        ff.addRow(self.area)
        self.busy_bar = _BusyBar(self.area, window)
        ff.addRow(self.busy_bar)
        self._E = float(p.get("E", 2.83))                # the element's drive: a record's Eg, else 2.83 V (the level
        #                                                  is set in Results, audit D5)
        mf.addLayout(ff)
        right.addWidget(mount)
        self.multi = []                                  # listed surfaces: one driver each
        self.multi_box = QGroupBox("Drivers to create, one per surface")
        mg = QGridLayout(self.multi_box)
        self.multi_list = QListWidget()
        self.multi_list.setMaximumHeight(64)             # three rows; it scrolls past them
        self.multi_list.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.multi_list.setSelectionMode(QListWidget.ExtendedSelection)     # Ctrl / Shift+click: several rows
        self.multi_list.setToolTip("Click: replace. Ctrl+click: add or remove. Esc: clear. Rows: Flip selected")
        self.multi_list.itemSelectionChanged.connect(self._row_selected)
        mg.addWidget(self.multi_list, 0, 0, 1, 3)
        rem = QPushButton("Remove")                      # (no Add button: Ctrl+click adds, as SolidWorks; the user,
        rem.setToolTip("Remove the selected row, else the last")   # 2026-11-09)
        rem.clicked.connect(self._remove_surface)
        self.flip_btn = QPushButton("Flip selected")     # the selected rows (the Flip above: every driver)
        self.flip_btn.setToolTip("Turn the selected drivers 180°: front and rear swap")
        self.flip_btn.setEnabled(False)
        self.flip_btn.clicked.connect(lambda: self._flip())
        mg.addWidget(rem, 1, 0)
        mg.addWidget(self.flip_btn, 1, 1)
        self.multi_note = _note("Ctrl+click: add / remove")
        mg.addWidget(self.multi_note, 1, 2)
        self._single = element is not None               # B-218: Edit has the list too, with its one surface: Remove
        if self._single:                                 # clears it, a click picks the new one (no Ctrl+click adding)
            self.multi_box.setTitle("Surface")
            self.multi_list.setToolTip("Remove clears the surface. Click another one to use it")
            rem.setToolTip("Clears the surface. Then click another one")
            self.flip_btn.setVisible(False)
            self.multi_note.setVisible(False)
        right.addWidget(self.multi_box)
        right.addStretch(1)
        mo = p.get("motor", {})                          # the motor proxy: from the library entry's mounting, else
        self._motor_on = bool(mo.get("enabled", True))   # the estimate from Sd (B6, B-107)
        self._motor_mm = [mo.get("diameter", 0.14) * 1e3, mo.get("length", 0.07) * 1e3, mo.get("offset", 0.05) * 1e3]
        self._motor_touched = element is not None
        self._dish_cm3 = float(p.get("dish_volume") or 0.0) * 1e6   # the cone volume: the entry's, else the estimate
        self._dish_typed = p.get("dish_volume") is not None         # from Sd (B-033)
        self._dish_side = p.get("dish_side", "front")
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.ok = bb.button(QDialogButtonBox.Ok)
        self.ok.setText("Save" if element else "Create")
        bb.accepted.connect(self._ok)
        bb.rejected.connect(self.reject)
        outer.addWidget(bb)
        v.addStretch(1)
        self._front_sign = p.get("front_sign")
        self._built = None
        if p.get("driver"):
            # the driver's own name stays: a modified library driver selects its library entry; a driver that
            # is not in the library (e.g. imported for this project only) is listed under its own name
            nm = p["driver"]["name"]
            base = nm[:-len(MODIFIED)] if nm.endswith(MODIFIED) else nm
            drv = p["driver"]
            if base == nm and base in self.lib and self.KIND == "driver":   # always the library's current values,
                from ..engine.driver import element_driver, fitted_coil_kept, same_driver   # a fit kept (B-333)
                drv = element_driver(self.lib[base], p["driver"])
                if fitted_coil_kept(p["driver"], drv):
                    drv = p["driver"]
                elif not same_driver(p["driver"], drv) and hasattr(window, "work"):
                    window.work.message(f"{element.name}: library values of {base} differ from the element's. "
                                        "The tool shows the library's. OK applies them.")
                self._sealed_val = bool(drv.get("sealed_rear"))
            if base not in self.lib:
                self.lib[base] = dict(p["driver"], name=base)
            self._lib_name = base
            self._set_driver(drv)
            from ..engine.measured import use_frd_default
            self.use_frd.setChecked(bool(p.get("use_frd", use_frd_default(drv))))
        self._sides = None                               # (front, rear) space names the last driver faced
        last = getattr(window, self.LAST_KEY, None)
        if element is None and last and self.KIND == "driver":   # a new driver: as the last one made
            self._has_driver = True
            drv = last["driver"]
            if last.get("lib") and last["lib"] in self.lib:
                self._lib_name = last["lib"]
                self._from_lib(last["lib"])
                if last["lib"] in self.lib:                  # the library's current values, the last wiring
                    from ..engine.driver import element_driver
                    drv = element_driver(self.lib[last["lib"]], last["driver"])
            self._sealed_val = bool((drv or {}).get("sealed_rear"))   # the entry it was made with
            self._set_driver(drv)
            mo = last["motor"]
            self._motor_on = bool(mo["enabled"])
            self._motor_mm = [mo["diameter"] * 1e3, mo["length"] * 1e3, mo["offset"] * 1e3]
            self._motor_touched = True
            self._E = float(last["E"])
            self._dish_typed = last.get("dish_volume") is not None
            self._dish_cm3 = (last.get("dish_volume") or 0.0) * 1e6
            self._dish_side = last.get("dish_side") or "front"
            self._sides = last.get("sides")
            self._front_vec = last.get("front_vec")
        pick = getattr(window, self.PICK_KEY, None)      # chosen since in the tool or the library: that one
        if element is None and self.KIND == "driver" and pick in self.lib and self._lib_name != pick:
            self._lib_name = pick
            self._from_lib(pick)
        self._front_vec_before = getattr(self, "_front_vec", None)     # the drivers made before this dialog
        self.picker.before_pick = self._before_pick      # the list is the selection (SolidWorks, nextbits 1)
        self.picker.pieces_separate = True               # each Ctrl+clicked piece of air: a driver of its own (B-024)
        self.picker.listed_points = lambda: [m["surface"]["point"] for m in self.multi    # listed pieces stay lit
                                             if m["surface"].get("method") == "section"]  # (B-124)
        self.picker.owner_clear = self.clear_selection
        self.picker.changed.connect(self._surface_changed)
        self.finished.connect(lambda _: (remember_tool(self.w, self.KIND, self.picker), self.picker.deactivate(),
                                         self.w.view.show_marks([]),
                                         self.w.view.show_driver_glyphs([]), self.w.view.hide_motors(()),
                                         self.w.trial_cancel()))
        if self.old is not None:
            self.w.view.hide_motors([self.old])          # its preview shows the proxy as edited
        self._sealed_ready = True
        fired = []                                       # one trial build on opening (R7): activate usually emits

        def probe():
            fired.append(1)
        self.picker.changed.connect(probe)
        self.picker.activate()                           # nothing taken until a click (B-126, the user 18.11)
        self.picker.changed.disconnect(probe)
        if not fired:
            self._surface_changed()
        self._card()

    def browse(self):
        """The library window over this tool; Use fills the tool."""
        from .library_dialog import LibraryDialog
        dlg = LibraryDialog(self.w, self.KIND, self._lib_name)
        dlg.chosen.connect(self.use_entry)               # a save reaches the tool through the window
        self.library_dialog = dlg
        dlg.open()
        return dlg

    def use_entry(self, name, entry):
        """An entry chosen in the library window: listed in the drop-down and filled in."""
        setattr(self.w, self.PICK_KEY, name)             # the next new one starts with it (B-126)
        self.lib[name] = entry
        self._lib_name = name
        self._from_lib(name)

    def _lib_saved(self, name, entry):
        """An entry saved or imported in the library (main_window.library_entries_saved): the tool's library cache
        takes it, and its fields show the new values at once when it is the chosen entry; values changed by hand in
        the tool (" (modified)") are kept, with a Log line."""
        if (entry.get("type") == "passive_radiator") != (self.KIND == "passive_radiator"):
            return
        shown = self._lib_name == name
        mod = shown and self.entry().get("name", "").endswith(MODIFIED)
        if self.KIND == "driver":
            from ..engine.driver_check import complete_entry
            entry = complete_entry(entry)[0]
        self.lib[name] = dict(entry, name=name)
        if mod:
            if hasattr(self.w, "work"):
                self.w.work.message(f"{self.windowTitle()}: {name} saved in the library. The tool keeps its "
                                    "modified values.")
        elif shown:
            self._from_lib(name)

    def _from_lib(self, name):
        e = self.lib.get(name)
        if not e:
            return
        first, self._has_driver = not self._has_driver, True
        if e.get("Eg") and not e.get("motor") and self.KIND == "driver":   # a Hornresp record: no motor proxy, as
            self._motor_touched, self._motor_on = True, False              # Hornresp has none (B6, B13)
        self._set_driver(e)
        mo = e.get("motor")
        if not mo and not self._motor_touched and e.get("Sd"):   # no mounting data: sized from the cone (B6)
            from ..engine.driver_import import motor_estimate
            mo = motor_estimate(float(e["Sd"]))
        if mo:
            self._motor_mm = [mo["diameter"] * 1e3, mo["length"] * 1e3, mo["offset"] * 1e3]
            if "enabled" in mo:
                self._motor_on = bool(mo["enabled"])
        if e.get("Eg") and self.KIND == "driver":        # a Hornresp record: its drive voltage
            self._E = float(e["Eg"])
        if e.get("dish_volume") is not None:             # the cone's dish is the driver's (library)
            self._dish_typed = True
            self._dish_cm3 = float(e["dish_volume"]) * 1e6
        else:                                            # none in the entry: the estimate from Sd (B-033)
            self._dish_typed = False
        self._dish_side = e.get("dish_side") or "front"  # the entry's side, as for the volume
        if self.KIND == "driver":
            from ..engine.driver import sealed_default   # the entry's setting, else its type (tweeter, compression)
            was, self._sealed_val = self._sealed(), sealed_default(e)
            if was != self._sealed() and getattr(self, "_sealed_ready", False):
                self._sealed_changed()
        self._card()
        if getattr(self, "_sealed_ready", False) and self.picker.surface() is not None:
            self._motor_front()                          # B-229: the motor proxy known now
        if first and self._motor_on and getattr(self, "_sealed_ready", False) and self.picker.surface() is not None:
            self._surface_changed()                      # the surface picked first: built again with the motor proxy
        elif getattr(self, "_sealed_ready", False):      # B-217: the motor proxy of the chosen entry at once (it
            self._area_text()                            # kept the last entry's until a new pick, or until Save
            self._front_text()                           # in Edit driver)
            self._preview()

    def _set_driver(self, d):
        from ..engine.driver_check import complete_entry
        d = complete_entry(d, estimate=False)[0] if d else d   # Bl, Mms from Qes, Vas when the copy lacks them
        self._extra = {k: d[k] for k in ("L2", "R2", "frd", "zma", "given", "fit", "ts_source") if d.get(k)}
        if hasattr(self, "use_frd"):
            from ..engine.measured import use_frd_default
            fr, zm = measured_data(self._extra)          # the data the tick switches (a ZMA without its own L2)
            self.use_frd.setVisible(bool(fr or zm))      # only when the entry has the data (VM 04.11)
            self.use_frd.setText("Use FRD && ZMA data" if fr and zm else "Use FRD data" if fr else "Use ZMA data")
            if (fr or zm) and self.old is None:          # a new driver: the entry's default (a traced curve: off)
                self.use_frd.setChecked(use_frd_default(d))
        for key in self._vals:
            self._vals[key] = float(d.get(key) or 0.0)
        coils = d.get("coils", "single")
        dual = coils in ("dual", "series", "parallel")   # a library entry says "dual"; the design picks the wiring
        if dual:
            want = coils if coils != "dual" else (self.wiring.currentData() or "series")
            self.wiring.blockSignals(True)
            self.wiring.setCurrentIndex(max(self.wiring.findData(want), 0))
            self.wiring.blockSignals(False)
            coils = want
        self._form.setRowVisible(self.wiring, dual)
        self._coils = coils if coils in COILS else "single"
        self._derive()

    def _wiring_chosen(self):
        if self.wiring.currentData() in COILS and self.wiring.currentData() != self._coils:
            self._coils = self.wiring.currentData()
            self._derive()

    def _card(self):
        """The chosen entry, read only: its name and the figures a designer checks (parameters are edited in the
        library)."""
        if not self._no_driver_card():
            return
        name = self._lib_name or "Custom values"
        try:
            d = driver_from_entry(self.entry())
            figs = (f"Fs {d.Fs:.1f} Hz · Qts {d.Qts:.2f} · Vas {d.Vas() * 1e3:.1f} L · Sd {d.Sd * 1e4:.0f} cm²"
                    + (f" · Xmax {d.Xmax * 1e3:.1f} mm" if d.Xmax else ""))
        except (ZeroDivisionError, ValueError, FloatingPointError, TypeError, KeyError):
            figs = ""
        mot_est = self._motor_on and not self._sealed() and self._motor_is_estimate()
        md, ml, mo = self._motor_mm
        mot = ("Rear: Sealed back · no motor proxy" if self._sealed() else
               f"Motor proxy Ø{md:.0f} x {ml:.0f} mm, {mo:.0f} mm behind" if self._motor_on else "No motor proxy")
        if mot_est:                                      # estimated values in italics, no word per value (B-107)
            mot = f"<i>{mot}</i>"
        self._dish_show()
        dish_est = bool(round(self._dish_cm3)) and not self._dish_typed
        dish = ""
        if round(self._dish_cm3):
            vol = f"{self._dish_cm3:.0f} cm³"
            dish = f" · Cone volume {'<i>' + vol + '</i>' if dish_est else vol} on the {self._dish_side}"
        use = self._dish_use() if dish else ""          # B-192: always used, never "not used"
        tips = ([use] if use else []) + (["Italic: estimated from Sd."] if mot_est or dish_est else [])
        self.card.setToolTip("\n".join(tips))
        ex = getattr(self, "_extra", {})
        loss = "Voice-coil loss L2 {:.2f} mH, R2 {:.1f} Ω".format(ex["L2"] * 1e3, ex["R2"]) if ex.get("L2") and ex.get("R2") else ""
        extra = f"<br><span style='color:{theme.TXT2}'>{loss}</span>" if loss else ""   # (the FRD / ZMA: the tickbox)
        from ..engine.driver_check import entry_problems, summary
        probs = entry_problems(self.entry())
        if probs:                                        # imported with gaps or errors: a run refuses it
            extra += (f"<br><span style='color:{theme.ERR}'>Not usable in a simulation until corrected in the Driver "
                      f"library. {summary(probs)}.</span>")
        self.card.setText(f"<b>{name}</b><br>{figs}<br><span style='color:{theme.TXT2}'>{mot}{dish}</span>{extra}")

    def _no_driver_card(self) -> bool:
        """False, with "Please select driver" in italics on the card, while no driver is chosen (B-126)."""
        self._ok_state()
        if getattr(self, "_has_driver", True):
            return True
        self.card.setText(f"<i>{self.NONE_TEXT}</i>")
        self.card.setToolTip("")
        return False

    def _ok_state(self):
        """Create needs a driver and a surface (B-126)."""
        ok = getattr(self, "ok", None)
        if ok is None or not hasattr(self, "multi"):
            return
        drv = getattr(self, "_has_driver", True)
        on = bool(drv) and self.selected_count() > 0
        ok.setEnabled(on)
        ok.setToolTip("" if on else "Choose the driver in the library." if not drv else "Click the radiating surface.")

    def _motor_is_estimate(self) -> bool:
        """The motor proxy is the estimate from Sd: the library had no mounting depth (B-107)."""
        from ..engine.driver_import import motor_estimate
        try:
            m = motor_estimate(self.driver().Sd)
        except (ZeroDivisionError, ValueError, FloatingPointError, TypeError, KeyError, AttributeError):
            return False
        return all(abs(v - x * 1e3) <= 0.51 for v, x in zip(self._motor_mm, (m["diameter"], m["length"], m["offset"])))

    def _dish_use(self) -> str:
        """Where the cone volume goes, for the card's tooltip (B-192, the user 25.11: it is always used; tier1.
        Tier1Model.network). Front facing out: taken from the enclosure. Front facing in: added to the chamber in
        front, and taken from the space behind when that is inside air (B-229). "" before a surface is picked."""
        side = self._dish_side
        other = "rear" if side == "front" else "front"
        c = getattr(self, "_built", None)
        if not c and self.old is not None and self.picker.surface() is not None:
            # an opened driver before the tool's own build is in: the window's build of this element
            c = (getattr(getattr(self.w, "build", None), "surfaces", None) or {}).get(self.old)
        if not c or not c.get("plus"):
            return ""
        sg = (getattr(self, "_front_sign", None) or 1) if c.get("method") != "faces" else 1
        sg = sg if side == "front" else -sg              # the dish side: the + or − side of the surface
        if c.get("plus") == c.get("minus"):
            # B-144 (VM 20.11): both sides are one space while the chamber is still open to the outside, through a
            # port not yet defined or another driver's cut-out. The side that leaves the cabinet in a straight line
            # faces the Exterior once the design is closed.
            o = self._outward(c)
            out = o is not None and o == sg
            here = there = c.get("plus")
            both_in = o is None and self._walled(c)     # a tapped horn's cut-out: inside air on both sides
        else:
            here, there = (c["plus"], c["minus"]) if sg > 0 else (c["minus"], c["plus"])
            out = here == "Exterior"
            both_in = "Exterior" not in (here, there)
        sealed = self._sealed() and other == "rear"
        one = here == there                              # (the chamber still open: one space both sides)
        behind = there if there != "Exterior" and not one else "the air behind it"
        front = here if here != "Exterior" and not one else "the air in front of it"
        if out:
            return (f"The {side} faces out. The cone volume is taken from {behind}." if not sealed else
                    f"The {side} faces out. The cone volume is in the sealed back.")
        if both_in and not sealed:                       # B-229: both sides inside, taken from the other side
            if one:
                return f"The {side} faces in. The cone volume is moved from the {other} side to the {side} side."
            return f"The {side} faces in. The cone volume is added to {front} and taken from {behind}."
        return f"The {side} faces in. The cone volume is added to {front}."

    def _outward(self, c):
        """outward_sign of a surface, kept per surface (the card is drawn often)."""
        if c.get("centre") is None or c.get("normal") is None or self.w.doc is None:
            return None
        key = (id(self.w.doc),) + tuple(np.round(np.asarray(c["centre"], float), 6)) + \
            tuple(np.round(np.asarray(c["normal"], float), 6))
        memo = self.__dict__.setdefault("_outward_memo", {})
        if key not in memo:
            from .light_preview import outward_sign
            memo[key] = outward_sign(self.w.doc, c["centre"], c["normal"])
        return memo[key]

    def _dish_show(self):
        """The cone volume: the entry's, else the estimate from Sd (none for a modelled diaphragm: its faces have it)."""
        if not hasattr(self, "_dish_cm3") or self._dish_typed:
            return
        faces = getattr(self, "picker", None) is not None and self.picker.method() == "faces"
        from ..engine.driver_import import dish_estimate
        try:
            self._dish_cm3 = 0.0 if faces else round(dish_estimate(self.driver().Sd) * 1e6)
        except (ZeroDivisionError, ValueError, FloatingPointError, TypeError, KeyError, AttributeError):
            self._dish_cm3 = 0.0

    def _modified(self) -> bool:
        """The values differ from the chosen library entry."""
        e = self.lib.get(self._lib_name) if self._lib_name else None
        if e is None:
            return False
        if e.get("coils", "single") != self._coils:
            return True
        for k in ("L2", "R2"):                           # a fitted coil that differs from the entry's (B-333)
            x, y = float(getattr(self, "_extra", {}).get(k) or 0.0), float(e.get(k) or 0.0)
            if abs(x - y) > 1e-6 * max(abs(x), abs(y)):
                return True
        # to the precision the library shows: a project saved with rounded values is not "modified"
        return any(abs(self._vals[k] - float(e.get(k) or 0.0)) > 0.5 * 10 ** -dec * sc for k, _, _, sc, dec in TS_FIELDS)

    def driver(self) -> Driver:
        """The driver as entered (Re, Le, Bl of one coil for a dual-coil driver), named after its library entry,
        with " (modified)" when its values were changed."""
        vals = dict(self._vals)
        if self._lib_name:
            name = self._lib_name + (MODIFIED if self._modified() else "")
        else:
            name = self.name.text().strip()
        return Driver(name, vals["Re"], vals["Le"], vals["Bl"], vals["Mms"], vals["Sd"], vals["Fs"], vals["Qms"],
                      vals["Xmax"] or None)

    def entry(self) -> dict:
        e = dict(self.driver().to_dict(), coils=self._coils)
        e.update({k: v for k, v in getattr(self, "_extra", {}).items()})   # L2 / R2, FRD, ZMA from the library
        if self._sealed():                               # a driver parameter: the entry's Sealed rear
            e["sealed_rear"] = True
        return {k: v for k, v in e.items() if not (k in ("L2", "R2") and v is None)}

    def _derive(self):
        """The card and the surface's area text follow the chosen entry."""
        if hasattr(self, "card") and hasattr(self, "_dish_cm3"):
            self._card()
        self._area_text()

    def element(self, surface=None, front_sign=None, name=None) -> Element | None:
        sp = surface or self.picker.surface()
        if sp is None:
            return None
        return Element("driver", name or self.name.text().strip() or "Driver", dict(
            surface=sp, driver=self.entry(), front_sign=front_sign or self._front_sign or 1, E=self._E,
            motor=dict(enabled=self._motor_on and self._has_driver, diameter=self._motor_mm[0] * 1e-3,
                       length=self._motor_mm[1] * 1e-3, offset=self._motor_mm[2] * 1e-3),
            **_extras(dish_volume=self._dish_cm3 * 1e-6 if self._dish_typed else None,
                      dish_side=self._dish_side if self._dish_side != "front" else None,
                      use_frd=(self.use_frd.isChecked() if any(measured_data(self._extra)) else None))))

    def _surface_changed(self):
        """Trial build with the chosen surface: name the two sides, preview the surface."""
        self._show_list()
        faces = self.picker.method() == "faces"
        if faces and not self._motor_touched and self._motor_on:
            self._motor_on = False                       # a modelled diaphragm usually comes with its motor
        if hasattr(self, "card"):                        # the card shows the motor proxy and the cone volume as
            self._card()                                 # they follow the pick (faces: none of either)
        e = self.element()
        self._front_set([])
        self._ff.setRowVisible(self._front_row, not faces)   # solid faces: the front faces are the front
        prev, self._built = self._built, None
        if prev is not None and prev.get("light"):       # a light preview is no surface to compare with (R7): the
            prev = getattr(self, "_prev_built", None)    # last built one stays the reference for Flip plane
        self._prev_built = prev                          # the surface before this pick: Flip plane compares with it
        if e is None:
            self._pending = None                         # a build still running for the cleared pick: not shown
            self.w.trial_cancel()
            self._front_set(["the front faces"] if faces else ["+ side of the surface", "− side of the surface"])
            self.area.setText("Click the front faces, then the rear faces of the modelled diaphragm." if faces else
                              "Choose the radiating surface: usually the driver's cut-out.")
            self.w.view.show_preview(None)
            return
        from PySide6.QtWidgets import QApplication
        self._pending = e.to_dict()
        self._ctrl_add = bool(QApplication.keyboardModifiers() & Qt.ControlModifier)
        r = self.w.trial_build_async(e, self.old, lambda r, err, e=e: self._built_later(e, r, err))
        if r is None:                                    # a large model: built in a worker (P18b)
            self._light(e)
            return
        self._show_built(e, r, prev=prev)

    def _light(self, e):
        """While the trial build runs: the edge loop drawn, its area and sides from the current build, at once."""
        from .light_preview import light_cap
        sp = e.params.get("surface") or {}
        c = light_cap(self.w, sp["point"]) if sp.get("method") == "edge" else None
        wait = f"<span style='color:{theme.TXT2}'>Building the surface...</span>"
        if c is None:
            self._front_set(["+ side of the surface", "− side of the surface"])
            self.area.setText(wait)
            self.w.view.show_preview(None)
            return
        self._built = c
        before = self._front_sign
        if self._front_sign is None:
            self._front_sign = self._default_front(c)
        self._light_front = (before, self._front_sign, np.asarray(c["normal"], float))
        self._fill_front(c, self._front_sign)
        self._area_text()
        self.area.setText(self.area.text() + "<br>" + wait)
        self.w.view.show_preview(c["mesh"])
        self._preview()

    def _built_later(self, e, r, err):
        """The worker's trial build is in: shown when it is still for the current pick."""
        try:
            if not self.isVisible() or self._pending != e.to_dict():
                return
        except RuntimeError:                             # the tool closed meanwhile
            return
        lf, self._light_front = getattr(self, "_light_front", None), None
        if lf is not None:                               # the front chosen on the light preview, kept in the world
            before, sign, n = lf
            if self._front_sign == sign:
                self._front_sign = before                # untouched: as a build at once would choose it
            else:
                c = r.surfaces.get(e.name) if r is not None else None
                if c is not None:                        # flipped meanwhile: the same world side
                    self._front_sign = 1 if float(np.dot(c["normal"], self._front_sign * n)) > 0 else -1
        self._front_set([])
        self._built = None
        if r is None:
            self.area.setText(f"<span style='color:{theme.ERR}'>{errors.failed('Build', err)}</span>")
            self._front_set(["+ side of the surface", "− side of the surface"])
            self.w.view.show_preview(None)
            return
        self._show_built(e, r, ctrl=self._ctrl_add, prev=getattr(self, "_prev_built", None))

    def _show_built(self, e, r, ctrl=None, prev=None):
        faces = self.picker.method() == "faces"
        c = r.surfaces.get(e.name)
        if c is None:
            self.area.setText(f"<span style='color:{theme.ERR}'>{r.errors.get(e.name, 'no surface could be made')}</span>")
            self._front_set(["+ side of the surface", "− side of the surface"])
            self.w.view.show_preview(None)
            return
        self._built = c
        if faces:
            self._front_set([f"front faces: {c['plus']}"])
            self._front_sign = 1
            self._area_text()
            lev, txt = r.status(e.name)
            if lev in ("warning", "error") and txt:
                self.area.setText(self.area.text() + "<br>"
                                  + status_html(txt, theme.ERR if lev == "error" else theme.WARN))
            self.w.view.show_preview(None)               # the chosen faces are highlighted in the view
            return
        k = self._listed(c) if self._multi_on() else None
        if k is not None:                                # Ctrl+click on a listed surface: off the selection
            self._remove_row(k)
            self._built = None
            self.picker.clear_selection()
            return
        if self._front_sign is None:
            self._front_sign = self._default_front(c)
        elif not (prev or {}).get("light") and _reversed_only(prev, c):   # Flip plane (VM 08.11 P19): the same
            self._front_sign = -self._front_sign         # surface reversed; the driver keeps its world front
        self.multi_list.blockSignals(True)
        self.multi_list.clearSelection()                 # a new pick: Front side is about it again
        self.multi_list.blockSignals(False)
        self._fill_front(c, self._front_sign)
        self._area_text()
        self.w.view.show_preview(c.get("mesh"))
        self._preview()

    def _default_front(self, c) -> int:
        """The front side of a new surface: the space the last driver's front faced, else away from the space its
        rear faced (drivers sharing a chamber); while both sides are still one space (the other cut-outs open), the
        direction the last front faced (parallel or mirrored baffles), else the side that leaves the cabinet in a
        straight line (B-108: the light preview and the build agree whatever sign their normals have); else the side
        that reaches the outside. B-229 (the user, 2.12): a driver with inside air on both sides, between two spaces or
        in one, as in a tapped horn: engine.driver_front's order first. The motor proxy must fit behind the rear,
        then the nearest wall or mirror plane. A side facing the Exterior is decided by the rules here."""
        from .light_preview import outward_sign
        vec = getattr(self, "_front_vec", None)
        near = self._nearest(c) if self._inside_both(c) else None
        if near is not None:
            return near
        if c["plus"] == c["minus"]:
            if vec is not None and abs(float(np.dot(c["normal"], vec))) > 0.2:
                return 1 if float(np.dot(c["normal"], vec)) > 0 else -1
            return outward_sign(self.w.doc, c["centre"], c["normal"]) or 1
        if self._sides:
            front, rear = self._sides
            for sign, here, there in ((1, c["plus"], c["minus"]), (-1, c["minus"], c["plus"])):
                if here == front:
                    return sign
            for sign, here, there in ((1, c["plus"], c["minus"]), (-1, c["minus"], c["plus"])):
                if there == rear:
                    return sign
        return -1 if (c["minus"] == "Exterior" and c["plus"] != "Exterior") else 1

    def _nearest(self, c) -> int | None:
        """B-229: the default front by engine.driver_front (light_preview.default_front) with this tool's motor
        proxy. The evidence is kept for the front label's tooltip. None when the order gives no answer."""
        from .light_preview import default_front
        if not self.NEAREST_FRONT or c.get("centre") is None or c.get("normal") is None or self.w.doc is None:
            return None
        mo = self._motor()
        motor = dict(diameter=mo[0] * 1e-3, length=mo[1] * 1e-3, offset=mo[2] * 1e-3) if mo else None
        key = (id(self.w.doc),) + tuple(np.round(np.asarray(c["centre"], float), 6)) + \
            tuple(np.round(np.asarray(c["normal"], float), 6)) + (round(float(c.get("area") or 0.0), 9), mo)
        memo = self.__dict__.setdefault("_front_memo", {})
        if key not in memo:
            memo[key] = default_front(self.w.doc, c["centre"], c["normal"], c.get("area"), motor)
        ev = memo[key]
        self._near_dist = (tuple(np.round(np.asarray(c["centre"], float), 4)), ev) if ev["sign"] is not None else None
        return ev["sign"]

    def _motor_front(self):
        """B-229: a new driver's default front again once its motor proxy is known, when the driver is chosen after
        the surface. A side the user chose stays, and so does a stored front."""
        c = getattr(self, "_built", None)
        if self.old is not None or getattr(self, "_front_user", False) or not c or c.get("method") == "faces" or \
                not self._inside_both(c):
            return
        near = self._nearest(c)
        if near is not None and near != self._front_sign:
            self._front_sign = near
            self._fill_front(c, near)

    def _inside_both(self, c) -> bool:
        """Inside air on both sides of the surface: two inside spaces, or one space on both sides where no straight
        line from either side leaves the cabinet. That one space may still be the Exterior, a tapped horn before its
        mouth is defined."""
        from .light_preview import outward_sign
        if c.get("plus") == c.get("minus"):
            return outward_sign(self.w.doc, c["centre"], c["normal"]) is None and self._walled(c)
        return "Exterior" not in (c.get("plus"), c.get("minus"))

    def _walled(self, c) -> bool:
        """A wall of the model in front of both sides of the surface: not a plate in free air."""
        from .light_preview import nearest_front
        if c.get("centre") is None or c.get("normal") is None or self.w.doc is None:
            return False
        _, dp, dm = nearest_front(self.w.doc, c["centre"], c["normal"])
        return bool(np.isfinite(dp) and np.isfinite(dm))

    def _near_tip(self, c) -> str:
        """The front label's tooltip after engine.driver_front chose the front of this surface (B-229): the step
        that decided and its distances."""
        nd = getattr(self, "_near_dist", None)
        if not nd or c is None or c.get("centre") is None or \
                nd[0] != tuple(np.round(np.asarray(c["centre"], float), 4)):
            return ""
        ev = nd[1]
        sg = getattr(self, "_front_sign", None) or 1
        if sg != ev["sign"]:
            return "Flipped from the default front."
        f, r = ("plus", "minus") if sg > 0 else ("minus", "plus")
        mm = lambda x: f"{x * 1e3:.0f} mm" if np.isfinite(x) else "no wall"   # noqa: E731
        if ev["step"] == "motor":                        # the motor proxy placed behind the other side
            fit = ev[f"fit_{r}"]
            if fit[1] == "outside":
                return "Default front: the motor proxy reaches outside the model on the other side."
            what = "the mirror plane" if fit[1] == "mirror plane" else "a wall"
            return f"Default front: the motor proxy meets {what} at {mm(fit[2])} on the other side."
        if ev[f"what_{f}"] == "mirror plane":
            behind = f", {mm(ev[f'd_{r}'])}" if np.isfinite(ev[f"d_{r}"]) else ""
            return f"Default front: the mirror plane at {mm(ev[f'd_{f}'])} is nearer than the wall behind{behind}."
        if ev[f"what_{r}"] == "mirror plane":
            return (f"Default front: the nearest wall at {mm(ev[f'd_{f}'])}. The mirror plane behind is "
                    f"{mm(ev[f'd_{r}'])} away.")
        rule = "Default front: the nearest wall from the surface's centre."
        if c.get("plus") == c.get("minus"):             # the side names give the distances (B-300)
            return rule
        return f"{rule} In front {mm(ev[f'd_{f}'])}, behind {mm(ev[f'd_{r}'])}."

    # ---- the selection list (nextbits 1): click replaces, Ctrl+click adds / removes, Esc / empty space clears ----
    def _ctrl(self) -> bool:
        from PySide6.QtWidgets import QApplication
        return bool(QApplication.keyboardModifiers() & Qt.ControlModifier)

    def _listed(self, c) -> int | None:
        """The listed row on the same surface as c (centre within 3 mm, area within 5 %), or None."""
        if not c or not c.get("area"):
            return None
        for i, m in enumerate(self.multi):
            q = m["c"]
            if float(np.linalg.norm(np.asarray(q["centre"], float) - np.asarray(c["centre"], float))) < 0.003 and \
                    abs(q["area"] - c["area"]) <= 0.05 * max(q["area"], c["area"]):
                return i
        return None

    def _before_pick(self, kind, value) -> bool:
        """A click in the view or the Detected list, before it replaces the current pick. Plain: the list is
        cleared (the click is the new selection). Ctrl: the current pick goes onto the list and the click adds;
        Ctrl on a listed opening or on the current pick removes it. True when the click is taken here."""
        if not self._multi_on() or self.picker.method() == "faces":
            return False
        ctrl = self._ctrl()
        pk = self.picker
        if kind == "opening":
            op = pk._openings()[value] if 0 <= value < len(pk._openings()) else None
            row = self._listed(dict(centre=op.centre, area=op.area)) if op is not None else None
            cur = pk.surface()
            same = (cur is not None and cur.get("method") == "opening" and op is not None
                    and _match_opening([op], cur["opening"]))
        elif kind == "piece":                            # a piece of air on the section plane (B-024)
            pts = pk.pieces[value]["point"] if 0 <= value < len(pk.pieces) else None
            row = next((k for k, m in enumerate(self.multi) if m["surface"].get("method") == "section" and
                        pts is not None and np.allclose(m["surface"]["point"], pts, atol=1e-6)), None)
            cur = pk.surface()
            same = cur is not None and cur.get("method") == "section" and pk.piece == value
        else:
            row = None
            same = (pk.surface() is not None and getattr(self.w.view, "last_pick", None) is not None
                    and self.w.view.last_pick == getattr(pk, "_last_hit", None))
        if not ctrl:                                     # one rule: a plain click on the current pick keeps it,
            if self.multi:                               # alone (the list cleared); Ctrl+click removes it
                self._clear_list()
            return same
        if row is not None:                              # Ctrl on a listed opening: off the list
            self._remove_row(row)
            return True
        if same:                                         # Ctrl on the current pick: off (a piece: the plane stays)
            pk._choose(None, add=False) if kind == "piece" else pk.clear_selection()
            return True
        if pk.surface() is not None and self._built is not None:
            self._add_surface(keep_plane=kind == "piece")   # the current pick stays selected: onto the list
        return False

    def clear_selection(self) -> bool:
        """Esc or a click on empty space: the whole selection (the list and the current pick)."""
        had = bool(self.multi)
        if had:
            self._clear_list()
        return self.picker.clear_selection() or had

    def _clear_list(self):
        n = len(self.multi)
        self.multi = []
        self.multi_list.clear()
        self._remark(n)
        self._show_list()

    def _remove_row(self, r):
        n = len(self.multi)
        self.multi.pop(r)
        self.multi_list.takeItem(r)
        for i in range(len(self.multi)):                 # renumber
            self.multi_list.item(i).setText(self._row_text(i))
        self._remark(n)
        self._show_list()

    def _remark(self, n_before):
        """The Detected list's "used by" marks of the listed surfaces, after the list changed."""
        for i in range(1, n_before + 2):
            self.picker.mark_used(f"{SELECTION_TAG} {i}", None)
        for i, m in enumerate(self.multi):
            fp = _opening_of(self.picker._openings(), m["c"])
            if fp is not None:
                self.picker.mark_used(f"{SELECTION_TAG} {i + 1}", fp)
        if self.picker.active and self.picker.method() == "opening":
            self.picker._view_openings()

    def _add_surface(self, keep_plane=False):
        """The chosen surface onto the list (one driver each); the picker is cleared for the next one (a piece of air:
        the plane and its pieces stay, only the choice is cleared, so the next piece is clicked on the same plane)."""
        st = self.w.trial_wait()                         # added while the trial build runs: on the full build
        if st is not None and _closed_during(self, st):
            return
        sp, c = self.picker.surface(), self._built
        if sp is None or c is None or any(m["surface"] == sp for m in self.multi):
            return
        sign = self._front_sign or 1
        front, rear = (c["plus"], c["minus"]) if sign > 0 else (c["minus"], c["plus"])
        self.multi.append(dict(surface=sp, front_sign=sign, mesh=c.get("mesh"), sides=(front, rear),
                               chosen=getattr(self, "_front_user", False), how=self.picker._how_text(),
                               c={k: c[k] for k in ("area", "centre", "normal", "plus", "minus")}))
        self._front_vec = self._add_vec(getattr(self, "_front_vec", None), sign * np.asarray(c["normal"], float))
        self._front_user = False
        self._pending_row(False)
        self.multi_list.addItem(self._row_text(len(self.multi) - 1))
        self._sides = (front, rear)
        fp = _opening_of(self.picker._openings(), c)
        if fp is not None:
            self.picker.mark_used(f"{SELECTION_TAG} {len(self.multi)}", fp)
        prompt = self.picker.prompt.text()
        if keep_plane:
            self.picker._choose(None, add=False)
        else:
            self.picker.clear_selection()
        self.picker.prompt.setText(prompt)
        self._front_sign = None
        self._show_list()

    def _multi_on(self) -> bool:
        """Several surfaces, one driver each (New driver); Edit keeps its one surface (B-218)."""
        return self.multi_box.isVisible() and not getattr(self, "_single", False)

    def _remove_surface(self):
        r = self.multi_list.currentRow()
        if r < 0:
            r = len(self.multi) - 1
        if r < 0:                                        # no listed row: the surface being picked (Edit's one)
            if self.picker.surface() is not None:
                self.picker.clear_selection()
            return
        if r >= len(self.multi):                         # the row of the surface being picked
            self.picker.clear_selection()
            return
        self._remove_row(r)

    def _pending_row(self, show=True):
        """The surface being picked as the list's last row (VM5: one driver shows in the list too; part of the
        selection, nextbits 1); not selectable, so the rows stay the listed drivers."""
        for i in reversed(range(self.multi_list.count())):
            if self.multi_list.item(i).data(Qt.UserRole) == "pending":
                self.multi_list.takeItem(i)
        sp, c = self.picker.surface(), self._built
        if not show or sp is None or c is None or not c.get("area") or c.get("method") == "faces" \
                or any(m["surface"] == sp for m in self.multi):
            return
        sign = self._front_sign or 1
        side = (c["plus"] if sign > 0 else c["minus"]) if c["plus"] != c["minus"] else \
            f"{_dir(sign * np.asarray(c['normal'], float))}, {self._side_name(c, sign, room=False)}"
        it = QListWidgetItem(f"{len(self.multi) + 1}: {_with_size(self.picker._how_text(), c)}, front {side}")
        it.setData(Qt.UserRole, "pending")
        it.setFlags(Qt.ItemIsEnabled)
        self.multi_list.addItem(it)

    def _show_list(self):
        self._pending_row()
        QTimer.singleShot(0, lambda: self.isVisible() and self._pending_row())   # after the trial build
        sel = set(self._rows())
        n = self.selected_count()
        self.flip_btn.setEnabled(bool(sel) and n > 1)
        lit = {i for i, m in enumerate(self.multi) if m["surface"].get("method") == "section"   # lit as pieces
               and self.picker.method() == "section" and self.picker.piece_of(m["surface"]["point"]) is not None}
        self.w.view.show_marks([(m["mesh"], SELECTED if i not in sel else theme.PREHIGHLIGHT)   # one selection
                                for i, m in enumerate(self.multi) if m.get("mesh")             # colour (nextbits 1)
                                and (i in sel or i not in lit)], opacity=self.w.view.ROLE_OPACITY["driver"])
        self.ok.setText(f"Create {n} {self.PLURAL}" if n > 1 else ("Save" if self.old else "Create"))
        self.picker.relight()                            # every selected piece of air in the selection colour (B-124)
        self._preview()

    def _rows(self) -> list[int]:
        return sorted(self.multi_list.row(it) for it in self.multi_list.selectedItems())

    def selected_count(self) -> int:
        """Surfaces selected: the listed ones and the current pick, each once."""
        cur = self.picker.surface() is not None and self._listed(getattr(self, "_built", None)) is None
        return len(self.multi) + (1 if cur else 0)

    def _row_text(self, i) -> str:
        m = self.multi[i]
        c = m["c"]
        where = (m["sides"][0] if c["plus"] != c["minus"]
                 else f"{_dir(m['front_sign'] * np.asarray(c['normal'], float))}, "
                      f"{self._side_name(c, m['front_sign'], room=False)}")
        return f"{i + 1}: {_with_size(m['how'], c)}, front {where}"   # the size once, in the surface's text (B1)

    def _set_row_sign(self, i, sign):
        m = self.multi[i]
        c = m["c"]
        m["front_sign"], m["chosen"] = sign, True        # kept as set when the drivers are made (_orient)
        m["sides"] = (c["plus"], c["minus"]) if sign > 0 else (c["minus"], c["plus"])
        self.multi_list.item(i).setText(self._row_text(i))

    def _side_name(self, c, sign, room=True) -> str:
        """A side by the space it faces. While both sides are still one space (an opening not yet defined), by what is
        in front of it (B-300): the outside when nothing of the model is, else the cabinet's inside or the air space,
        with the room to the wall in front (room)."""
        if c["plus"] != c["minus"]:
            return c["plus"] if sign > 0 else c["minus"]
        space = c["plus"]
        r = _room(self.w.doc, c["centre"], sign * np.asarray(c["normal"], float))
        if not np.isfinite(r):                           # nothing of the model in front: the outside
            return space
        regs = {x["name"]: x for x in (getattr(getattr(self.w, "build", None), "regions", None) or [])}
        inside = "inside the cabinet" if regs.get(space, {}).get("exterior", space == "Exterior") else space
        return f"{inside}, {r * 1e3:.0f} mm to the wall" if room else inside

    def _fill_front(self, c, sign):
        d = _dir(c["normal"])
        opp = ("-" if d[0] == "+" else "+") + d[1]
        self._front_set([f"{d}: {self._side_name(c, 1)}", f"{opp}: {self._side_name(c, -1)}"],
                        0 if (sign or 1) > 0 else 1)

    def _row_selected(self):
        """One row selected: Front side shows and sets that driver; else the surface being picked."""
        rows = self._rows()
        if len(rows) == 1:
            m = self.multi[rows[0]]
            self._fill_front(m["c"], m["front_sign"])
            self.area.setText(f"Driver {rows[0] + 1} on the list" + self._motor_fit(m["c"], m["front_sign"]))
            self._front_text()
        elif self._built and self.picker.method() != "faces":
            self._fill_front(self._built, self._front_sign)
            self._area_text()
        elif self.picker.surface() is None and self.picker.method() != "faces":
            self._front_set(["+ side of the surface", "− side of the surface"])
            self.area.setText("Choose the radiating surface: usually the driver's cut-out.")
        self._show_list()

    def _duplicate_of(self, c) -> str:
        """Another element already on this surface (same centre within 3 mm, same area within 5 %)."""
        b = getattr(self.w, "build", None)
        if b is None or c is None or not c.get("area"):
            return ""
        for n, s_ in b.surfaces.items():
            if n == self.old or not s_.get("area") or n.startswith("__"):
                continue
            if float(np.linalg.norm(np.asarray(s_["centre"], float) - np.asarray(c["centre"], float))) < 0.003 and \
                    abs(s_["area"] - c["area"]) <= 0.05 * max(s_["area"], c["area"]):
                return n
        return ""

    def _front_set(self, items, idx=0):
        """The two sides (front first), the one facing front by idx: the side line follows."""
        self._front_items = list(items)
        self._front_idx = idx if 0 <= idx < len(self._front_items) else 0
        self._front_text()

    def front_text(self) -> str:
        """The side facing front as the side line names it, e.g. "+Z: Exterior"."""
        return self._front_items[self._front_idx] if self._front_items else ""

    def _front_text(self, *_):
        """The sides in one line (VM 04.11): "Front: Exterior +Z · Rear: Air 2". While no boundary separates them yet,
        the directions only, "Front -X · Rear +X" (B-330, the user 3.12: the rules decide, the line shows the result).
        What is in front of each side and why that front: the tooltip (_front_tip)."""
        txt = self.front_text()
        d, _, name = txt.partition(": ")
        rows = self._rows() if hasattr(self, "multi_list") and hasattr(self, "multi") else []
        c = self.multi[rows[0]]["c"] if len(rows) == 1 else getattr(self, "_built", None)
        if c is None or not name or c.get("method") == "faces":
            self.front_lab.setText(txt)
        elif self._sealed():                             # the rear is no terminal: the front alone
            self.front_lab.setText(f"Front: <b>{name}</b> {d} · Rear: Sealed back")
        elif c["plus"] == c["minus"]:                   # one space yet: the directions, the rest in the tooltip
            rear = self._front_items[1 - self._front_idx].partition(": ")[0] if len(self._front_items) == 2 else ""
            self.front_lab.setText(f"Front <b>{d}</b>" + (f" · Rear {rear}" if rear else ""))
        else:
            rear = self._front_items[1 - self._front_idx].partition(": ")[2] if len(self._front_items) == 2 else ""
            self.front_lab.setText(f"Front: <b>{name}</b> {d} · Rear: <b>{rear}</b>")
        self.front_lab.setToolTip(self._front_tip(c))
        self.front_flip.setEnabled(len(self._front_items) > 1)
        if hasattr(self, "_dish_side") and hasattr(self, "card"):   # the card: is the dish used (B-079)
            self._card()

    def _flip_front(self):
        """The Flip button: the other side faces front; with drivers listed, every driver (one row selected: that
        row, as Front side shows it)."""
        if self.multi and len(self._rows()) != 1:
            self._flip(every=True)
            return
        if len(self._front_items) < 2:
            return
        i = 1 - self._front_idx
        self._front_idx = i
        self._front_text()
        self._front_chosen(i)

    def _front_chosen(self, i):
        rows = self._rows()
        if len(rows) == 1:
            self._set_row_sign(rows[0], 1 if i == 0 else -1)
            self._row_selected()
            return
        self._front_sign = 1 if i == 0 else -1
        self._front_user = True
        self._area_text()
        self._preview()

    def _flip(self, every=False):
        """Front and rear swapped: the selected rows (Flip selected), or every row and the surface being picked
        (Flip, every=True)."""
        rows = [] if every else self._rows()
        if not every and not rows:
            return
        for r in rows or range(len(self.multi)):
            self._set_row_sign(r, -self.multi[r]["front_sign"])
        if not rows and self._built and self.picker.surface() is not None and self.picker.method() != "faces":
            self._front_sign = -(self._front_sign or 1)
            self._front_user = True
        self._row_selected()

    def _motor(self):
        return (tuple(self._motor_mm)
                if self._motor_on and self.picker.method() != "faces" and not self._sealed()
                and getattr(self, "_has_driver", True) else None)   # no proxy before a driver is chosen (B-126)

    def _sealed(self) -> bool:
        """The chosen entry's Sealed rear (a driver parameter, set in the library; a passive radiator has none)."""
        return self.KIND == "driver" and bool(getattr(self, "_sealed_val", False))

    def _sealed_changed(self, _on=False):
        """Another entry with another Sealed rear: the sides, the motor proxy (none while sealed) and the card
        follow."""
        self._area_text()
        self._front_text()
        self._preview()
        self._card()

    def _motor_fit(self, c, sign) -> str:
        """A warning when the motor proxy does not fit behind the surface (the wall is nearer than its far end)."""
        mo = self._motor()
        if not mo or self.w.doc is None:
            return ""
        need = (mo[1] + mo[2]) * 1e-3
        r = _room(self.w.doc, c["centre"], -(sign or 1) * np.asarray(c["normal"], float))
        if r >= need:
            return ""
        return (f"<br><span style='color:{theme.WARN}'>Check the front side, or shorten the proxy. Reason: the motor "
                f"proxy reaches {need * 1e3:.0f} mm behind the surface, the wall is {r * 1e3:.0f} mm away.</span>")

    def _preview(self):
        """Front arrows and motor proxies of the listed drivers and the one being picked."""
        if self.w.doc is None:
            return
        sel = set(self._rows())
        mo = self._motor()
        def item(c, sign, colour):
            n = (sign or 1) * np.asarray(c["normal"], float)
            return dict(centre=c["centre"], front=n, size=float(np.sqrt(c["area"])), motor=mo, colour=colour)
        items = [item(m["c"], m["front_sign"], theme.PREHIGHLIGHT if i in sel else SELECTED)
                 for i, m in enumerate(self.multi)]
        c = self._built
        if c and c.get("method") != "faces" and self.picker.surface() is not None and c.get("area"):
            items.append(item(c, self._front_sign, SELECTED))
        self.w.view.show_driver_glyphs(items)
        self._ok_state()

    def _area_text(self):
        c = self._built
        if not c or not c["area"]:
            return
        sd = self._vals["Sd"]
        if c.get("method") == "faces":
            nf, nr = len(self.picker.picked["front"]), len(self.picker.picked["rear"])
            self.area.setText("<br>".join([
                f"Front: {nf} face{'s' if nf != 1 else ''}, {c['area'] * 1e4:.1f} cm², facing <b>{c['plus']}</b>",
                f"Rear: {nr} face{'s' if nr != 1 else ''}, {c['rear_area'] * 1e4:.1f} cm², facing <b>{c['minus']}</b>",
                f"Distance between front and rear: {c['gap'] * 1e3:.0f} mm",
                f"Radiating area: Sd = {sd * 1e4:.0f} cm², used for "
                + ("the front · Rear: Sealed back" if self._sealed() else "both sides")]))
            return
        lab = "Sp" if self.KIND == "passive_radiator" else "Sd"   # a radiator's area is Sp (audit C11)
        share = (f"{lab} = {sd * 1e4:.0f} cm², {sd / c['area'] * 100:.0f} % of the surface" if sd <= c["area"] else
                 f"<span style='color:{theme.WARN}'>Check the driver or the surface. {lab} = {sd * 1e4:.0f} cm² is "
                 f"larger than the surface, {c['area'] * 1e4:.0f} cm².</span>")
        dup = self._duplicate_of(c)
        if dup:
            share += f"<br><span style='color:{theme.WARN}'>On the same surface as {dup}. One of them is a duplicate.</span>"
        self.area.setText(share + self._motor_fit(c, self._front_sign))
        self._front_text()
        self.front_lab.setToolTip(self._front_tip(c))

    def _front_tip(self, c) -> str:
        """The front label's tooltip: the sealed back, one air space yet, the nearest-wall rule's distances."""
        if c is None:
            return ""
        if self._sealed():
            return SEALED_SIDE_TIP
        if c.get("plus") != c.get("minus") or len(self._front_items) != 2:
            return self._near_tip(c)
        front = self._front_items[self._front_idx].partition(": ")[2]    # one space yet: what is in front of each
        rear = self._front_items[1 - self._front_idx].partition(": ")[2]  # side, why that front, the one space (B-330)
        return "\n".join(t for t in (f"Front: {front}. Rear: {rear}.", self._near_tip(c),
                                       "Front and rear share one air space until a boundary or another driver "
                                       "separates them.") if t)

    def _orient(self, els, chosen):
        """Front sides of drivers made together, from one build with all of them (only then do they separate the
        spaces): a front the user chose stays; otherwise the front is away from a sealed space (bounded by these
        drivers only), else towards the space the first driver's front faces."""
        d = self.w.definition.copy()
        for e in els:
            d.add(e)
        self._built_all = None
        try:
            r = self.w._build_definition(d)
        except Exception:                                # noqa: BLE001 - keep the signs as listed
            return els
        names = {e.name for e in els}
        regs = {x["name"]: x for x in r.regions}
        sealed = {n for n, x in regs.items() if not x["exterior"] and x["caps"] and set(x["caps"]) <= names}
        self._built_all = r.surfaces
        ref, vec = None, getattr(self, "_front_vec_before", None)
        for e, keep in zip(els, chosen):
            c = r.surfaces.get(e.name)
            if c is None:
                continue
            sign = e.params["front_sign"]
            n = np.asarray(c["normal"], float)
            if not keep:
                if c["minus"] in sealed and c["plus"] not in sealed:
                    sign = 1
                elif c["plus"] in sealed and c["minus"] not in sealed:
                    sign = -1
                elif self._inside_both(c) and self._nearest(c) is not None:   # B-229: the nearest wall
                    sign = self._nearest(c)
                elif ref is not None and c["plus"] != c["minus"] and ref in (c["plus"], c["minus"]):
                    sign = 1 if c["plus"] == ref else -1
                elif vec is not None and abs(float(n @ vec)) > 0.2:     # one space still: the first one's direction
                    sign = 1 if float(n @ vec) > 0 else -1
            e.params["front_sign"] = sign
            if ref is None:
                ref = c["plus"] if sign > 0 else c["minus"]
            vec = self._add_vec(vec, sign * n)
        self._front_vec = vec
        return els

    @staticmethod
    def _add_vec(vec, n):
        """The sum of the unit front directions (parallel and mirrored baffles agree on it)."""
        return np.asarray(n, float) if vec is None else np.asarray(vec, float) + np.asarray(n, float)

    def _remember(self, e, sides):
        lib = self._lib_name
        setattr(self.w, self.PICK_KEY, lib)
        p = e.params
        vec = getattr(self, "_front_vec", None)          # every front so far: the reference direction
        self.w.last_driver = dict(lib=lib, driver=p["driver"], motor=p["motor"], E=p["E"],
                                  dish_volume=p.get("dish_volume"), dish_side=p.get("dish_side"), sides=sides,
                                  front_vec=vec)

    def _ok(self):
        commit_typed(self)                               # a value typed, not yet entered (B-078)
        if not self._has_driver:                         # Create is greyed until a driver is chosen (B-126)
            return
        st = self.w.trial_wait()                         # Create while the trial build runs: on the full build
        if st is not None and (_closed_during(self, st) or st == "failed"):
            return                                       # Cancel meanwhile: nothing; a failed build: its error shown
        entries = list(self.multi)
        cur = self.picker.surface()
        if self.multi and cur is not None and not any(m["surface"] == cur for m in self.multi) and self._built:
            sign = self._front_sign or 1
            c = self._built
            entries.append(dict(surface=cur, front_sign=sign, chosen=getattr(self, "_front_user", False),
                                sides=(c["plus"], c["minus"]) if sign > 0 else (c["minus"], c["plus"])))
        if len(entries) > 1:                             # one driver per listed surface
            names, taken = [], {x.name for x in self.w.definition.elements}
            nm = self.name.text().strip() or "Driver 1"
            for _ in entries:
                while nm in taken or nm in names:
                    stem, _, num = nm.rpartition(" ")
                    nm = f"{stem} {int(num) + 1}" if num.isdigit() and stem else f"{nm} 2"
                names.append(nm)
            els = self._orient([self.element(m["surface"], m["front_sign"], n) for m, n in zip(entries, names)],
                               [m.get("chosen", False) for m in entries])
            last = self._built_all.get(els[-1].name) if self._built_all else None
            sg = els[-1].params["front_sign"]
            self._remember(els[-1], ((last["plus"], last["minus"]) if sg > 0 else (last["minus"], last["plus"]))
                           if last else entries[-1]["sides"])
            self.committed_many.emit(els)
            self.accept()
            return
        if entries and cur is None:                      # one listed surface, nothing picked after it
            e = self.element(entries[0]["surface"], entries[0]["front_sign"])
            self._remember(e, entries[0]["sides"])
            self.committed.emit(self.old, e)
            self.accept()
            return
        e = self.element()
        if e is None:
            QMessageBox.warning(self, "Radiating surface", "Choose the surface the driver radiates from. It is "
                                "usually the cut-out in the baffle.")
            return
        if e.name != self.old and self.w.definition.get(e.name):
            QMessageBox.warning(self, "Name in use", f"An element named '{e.name}' already exists.")
            return
        c = self._built
        if c is not None and c.get("method") != "faces":
            sign = self._front_sign or 1
            if self.old is None:
                self._front_vec = self._add_vec(getattr(self, "_front_vec", None), sign * np.asarray(c["normal"], float))
            self._remember(e, (c["plus"], c["minus"]) if sign > 0 else (c["minus"], c["plus"]))
        else:
            self._remember(e, None)
        self.committed.emit(self.old, e)
        self.accept()


class PassiveRadiatorDialog(DriverDialog):
    """A passive radiator: a driver without a motor. Its surface, front side, Flip and several surfaces at once are the
    driver tool's; on the left its parameters (library or typed), the tuning mass (disks or grams) and a target fb that
    sets the mass for the box it sits on (closed form; Tier 1 then has the driver and the losses)."""
    NEAREST_FRONT = False
    KIND, LAST_KEY, PLURAL = "passive_radiator", "last_pr", "passive radiators"
    PICK_KEY = "last_pr_pick"
    NONE_TEXT = "Please select passive radiator"
    FIELDS = (("Sp", "Sp", "cm²", 1e-4, 1), ("Mmp", "Mmp", "g", 1e-3, 1), ("Cmp", "Cmp", "mm/N", 1e-3, 3),
              ("Rmp", "Rmp", "kg/s", 1.0, 2), ("Xmech", "Xmech", "mm", 1e-3, 1), ("disk_mass", "Disk mass", "g", 1e-3, 1))

    def __init__(self, window, element: Element | None = None):
        from ..engine.passive import load_pr_entries
        super().__init__(window, element)
        self.setWindowTitle("Edit passive radiator" if element else "New passive radiator")
        self._form.setRowVisible(self.wiring, False)
        self._motor_on = False
        if not self._single:
            self.multi_box.setTitle("Passive radiators to create, one per surface")
        self.front_flip.setText("Flip radiator")
        self.front_flip.setToolTip("Swap front and rear: the one selected row, else every listed radiator")
        p = dict(element.params) if element else {}
        if element is None:
            self.name.setText(window.definition.unique_name("PR 1"))
        self.lib = load_pr_entries(window.user_library_file())
        self._lib_name = None
        self._pr_vals = {key: 0.0 for key, *_ in self.FIELDS}   # the chosen entry's values, SI: set in the library only
        self._pr_scale = {key: sc for key, _, _, sc, _ in self.FIELDS}   # SI per shown unit
        self.pr_derived = _note("")                      # the tuned figures, under the tuning mass
        tune = QGroupBox("Tuning mass")
        t = QGridLayout(tune)
        self.disks = QSpinBox()
        self.disks.setRange(0, 50)
        self.added = _spin(0.0, 0.0, 1e5, 0, " g", 5)
        t.addWidget(QLabel("Disks"), 0, 0)
        t.addWidget(self.disks, 0, 1)
        t.addWidget(QLabel("Added mass"), 0, 2)
        t.addWidget(self.added, 0, 3)
        self.target = _spin(30.0, 5.0, 500.0, 1, " Hz", 0.5)
        setb = QPushButton("Set mass")
        setb.setToolTip("Added mass for this tuning, from the box volume and the number of radiators")
        setb.clicked.connect(self.set_target)
        t.addWidget(QLabel("Target fb"), 1, 0)
        t.addWidget(self.target, 1, 1)
        t.addWidget(setb, 1, 2, 1, 2)
        self.tune_note = _note("")
        t.addWidget(self.pr_derived, 2, 0, 1, 4)
        t.addWidget(self.tune_note, 3, 0, 1, 4)
        self.disks.valueChanged.connect(self._disks_changed)
        self.added.valueChanged.connect(self._pr_changed)
        self._left.insertWidget(self._slot, tune)
        self._pr_ready = True
        last = getattr(window, self.LAST_KEY, None) if element is None else None
        pick = getattr(window, self.PICK_KEY, None) if element is None else None   # B-126: no default radiator,
        entry = p.get("pr") or (dict(self.lib[pick], name=pick) if pick in self.lib else None) or \
            (last or {}).get("pr") or {}                 # the last one used in this app run
        self._has_driver = bool(entry)
        if entry and entry.get("name") in self.lib:      # always the library's current values
            entry = dict(entry, **{k: v for k, v in self.lib[entry["name"]].items() if k != "name"})
        lib = (pick if pick in self.lib else (last or {}).get("lib")) if element is None else None
        nm = (entry or {}).get("name", "")
        self._lib_name = lib if lib and lib in self.lib else nm if nm in self.lib else None
        if entry:
            self._set_pr(entry)
        self.added.setValue(float(p.get("added_mass", (last or {}).get("added_mass", 0.0)) or 0.0) * 1e3)
        if last:
            self._sides, self._front_vec = last.get("sides"), last.get("front_vec")
        self._surface_changed()

    # the library and the fields
    def _from_lib(self, name):
        if not getattr(self, "_pr_ready", False):
            return super()._from_lib(name)
        e = self.lib.get(name)
        if e:
            self._has_driver = True
            self._set_pr(e)

    def _set_pr(self, e):
        for key in self._pr_vals:
            self._pr_vals[key] = float(e.get(key) or 0.0)
        self.disks.setMaximum(max(int(e.get("disks") or 0), 0) or 50)
        self._vals["Sd"] = float(e.get("Sp") or 0.0)     # the surface side's checks use Sd
        self._pr_changed()

    def _derive(self):
        if not getattr(self, "_pr_ready", False):
            return super()._derive()
        self._area_text()

    def _disk_g(self) -> float:
        return self._pr_vals["disk_mass"] / self._pr_scale["disk_mass"]

    def _disks_changed(self, n):
        dm = self._disk_g()
        if dm > 0:
            self.added.setValue(n * dm)

    def entry(self) -> dict:
        if not getattr(self, "_pr_ready", False):
            return super().entry()
        e = dict(self._pr_vals)
        name = self._lib_name or (self.name.text().strip() or "PR")
        lib = self.lib.get(name)
        if lib and any(abs(e[k] - float(lib.get(k) or 0.0)) > 1e-9 + 1e-6 * abs(e[k]) for k in e):
            name += MODIFIED
        return dict(e, name=name, type="passive_radiator", Xmech=e["Xmech"] or None,
                    disks=int(lib.get("disks") or 0) if lib else 0)

    def pr(self):
        from ..engine.passive import pr_from_entry
        return pr_from_entry(self.entry())

    def _pr_changed(self, *_):
        if not getattr(self, "_pr_ready", False):
            return
        try:
            pr, m = self.pr(), self.added.value() * 1e-3
            self.pr_derived.setText(f"With {m * 1e3:.0f} g: <b>Fp {pr.fp(m):.1f} Hz</b> · Qmp {pr.Qmp(m):.2f}" if m > 0
                                    else "No added mass: the bare radiator's Fp")
        except (ZeroDivisionError, ValueError, KeyError, FloatingPointError):
            self.pr_derived.setText("")
        self._vals["Sd"] = self._pr_vals["Sp"]
        self._card()

    def _card(self):
        if not getattr(self, "_pr_ready", False):
            return super()._card()
        if not self._no_driver_card():
            return
        name = self._lib_name or "Custom values"
        try:
            pr = self.pr()
            dm, nd = self._disk_g(), int((self.lib.get(self._lib_name) or {}).get("disks") or 0)
            figs = (f"Fp {pr.fp():.1f} Hz · Sp {pr.Sp * 1e4:.0f} cm² · Mmp {pr.Mmp * 1e3:.0f} g · Vap {pr.Vap() * 1e3:.1f} L"
                    + (f" · Xmech {pr.Xmech * 1e3:.1f} mm" if pr.Xmech else "")
                    + (f"<br><span style='color:{theme.TXT2}'>{nd} tuning disks of {dm:.0f} g</span>" if nd and dm else ""))
        except (ZeroDivisionError, ValueError, KeyError, FloatingPointError, TypeError):
            figs = ""
        self.card.setText(f"<b>{name}</b><br>{figs}")

    def _box(self):
        """(volume m^3, name, number of PRs on it) of the space behind the radiator being picked (its rear, or the
        inside side), from a trial build with it and the others listed."""
        cur = self.picker.surface()
        surfs = [m["surface"] for m in self.multi] + ([cur] if cur is not None and not any(
            m["surface"] == cur for m in self.multi) else [])
        if not surfs:
            return None
        d = self.w.definition.copy()                     # all the radiators being made: they close the box together
        if self.old and d.get(self.old):
            d.remove(self.old)
        names = [f"__pr{i}" for i in range(len(surfs))]
        for nm, sf in zip(names, surfs):
            d.add(self.element(sf, 1, nm))
        try:
            r = self.w._build_definition(d)
        except Exception:                                # noqa: BLE001 - no box found
            return None
        regs = {x["name"]: x for x in r.regions}
        bd = r.drivers.get(names[0])
        if not bd:
            return None
        box = next((x for x in (bd["rear"], bd["front"]) if x in regs and not regs[x]["exterior"]), None)
        if box is None:
            return None
        n = len(surfs) + sum(1 for x in d.of_kind("passive_radiator")
                             if x.name not in names and box in (r.drivers.get(x.name) or {}).values())
        return regs[box]["volume"], box, n

    def set_target(self):
        """Set mass: the added mass per radiator for the target fb (closed form)."""
        from ..engine.passive import added_mass_for
        b = self._box()
        if b is None:
            self.tune_note.setText(f"<span style='color:{theme.WARN}'>Pick the radiator's surface first: the box "
                                   "behind it sets the mass.</span>")
            return
        V, box, n = b
        m = added_mass_for(self.pr(), self.target.value(), V, n)
        if m < 0:
            self.tune_note.setText(f"<span style='color:{theme.WARN}'>{self.target.value():.1f} Hz is above what "
                                   f"{n} bare radiator{'s' if n > 1 else ''} give on {box}: no added mass.</span>")
            m = 0.0
        else:
            self.tune_note.setText(f"{n} radiator{'s' if n > 1 else ''} on {box}, {V * 1e3:.1f} L: {m * 1e3:.0f} g each")
        self.added.blockSignals(True)
        self.added.setValue(m * 1e3)
        self.added.blockSignals(False)
        dm = self._disk_g()
        if dm > 0:
            self.disks.blockSignals(True)
            self.disks.setValue(int(round(m * 1e3 / dm)))
            self.disks.blockSignals(False)
        self._pr_changed()

    def element(self, surface=None, front_sign=None, name=None) -> Element | None:
        if not getattr(self, "_pr_ready", False):
            return super().element(surface, front_sign, name)
        sp = surface or self.picker.surface()
        if sp is None:
            return None
        return Element("passive_radiator", name or self.name.text().strip() or "PR", dict(
            surface=sp, pr=self.entry(), added_mass=self.added.value() * 1e-3,
            front_sign=front_sign or self._front_sign or 1, motor=dict(enabled=False)))

    def _default_front(self, c) -> int:
        """A radiator's front is the outside when one side is (the box behind it)."""
        if "Exterior" in (c.get("plus"), c.get("minus")) and c.get("plus") != c.get("minus"):
            return 1 if c["plus"] == "Exterior" else -1
        return super()._default_front(c)

    def _orient(self, els, chosen):
        els = super()._orient(els, chosen)
        for e, keep in zip(els, chosen):
            c = (self._built_all or {}).get(e.name)
            if c is not None and not keep and "Exterior" in (c["plus"], c["minus"]) and c["plus"] != c["minus"]:
                e.params["front_sign"] = 1 if c["plus"] == "Exterior" else -1
        return els

    def _remember(self, e, sides):
        lib = self._lib_name
        setattr(self.w, self.PICK_KEY, lib)
        self.w.last_pr = dict(lib=lib, pr=e.params["pr"], added_mass=e.params.get("added_mass"), sides=sides,
                              front_vec=getattr(self, "_front_vec", None))



# ---- environment and observers ------------------------------------------------------------
BRACE_MODES = (("keep", "Keep",
                 "Solid plate. Most accurate. A line with plates inside is measured in 3D, which is slower."),
                ("ignore", "Ignore",
                 "Filled with air before meshing. Quicker. The plate adds no mass or volume."),
                ("loss", "Ignore, counted as a loss",
                 "Filled with air. Across the flow Tier 1 adds the plate's mass. Along it, less line volume."))


class BraceDialog(_ToolKeys, QDialog):
    """A brace: a plate of panel material in the air, keep, ignore or count as a loss. Picked as in the other tools:
    Detected (the plates the model check senses, drawn greyed through the cabinet; click one in the view or the
    list, Tab: the next) or Geometry (click any face of the plate). The chosen plate and the air it sits in are
    shown through the cabinet."""
    committed = Signal(object, object)           # (old name or None, Element)

    def __init__(self, window, element: Element | None = None):
        super().__init__(window)
        from PySide6.QtWidgets import QToolButton
        self.w, self.old = window, (element.name if element else None)
        self.setWindowTitle("Edit brace" if element else "New brace")
        p = dict(element.params) if element else {}
        self.face = p.get("face")
        self.more = []                                   # further plates (Ctrl+click in Geometry)
        f = QFormLayout(self)
        self.name = QLineEdit(element.name if element else window.definition.unique_name("Brace 1"))
        f.addRow("Name", self.name)
        box = QGroupBox("Plate selection")
        bl = QVBoxLayout(box)
        row = QHBoxLayout()
        self.buttons, grp = {}, QButtonGroup(self)
        for key, text, icon, tip in (("detected", "Detected", "format-list-bulleted",
                                      "Detected (1): plates with openings found by the model check. Tab: the next one."),
                                     ("geometry", "Geometry", "vector-polyline", "Geometry (2): click any face of the plate")):
            b = QToolButton()
            b.setText(text)
            theme.set_icon(b, icon)
            b.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
            b.setCheckable(True)
            b.setStyleSheet(f"QToolButton{{padding:5px 10px;}} QToolButton:checked{{border:2px solid {theme.ACC};"
                            f"font-weight:bold;}}")
            b.setToolTip(tip)
            grp.addButton(b)
            row.addWidget(b)
            self.buttons[key] = b
        grp.setExclusive(True)
        row.addStretch(1)
        bl.addLayout(row)
        self.prompt = _note("")
        bl.addWidget(self.prompt)
        self.det = QListWidget()
        self.det.setMaximumHeight(110)
        self.det.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.det.setToolTip("Sensed plates with openings, not yet defined as braces")
        self.plates = []                                 # [(detected plate, its face tags in the view)]
        for i, pl in enumerate((window.build.check or {}).get("braces", []) if window.build else []):
            it = QListWidgetItem(f"Detected plate {i + 1}: {pl['thickness'] * 1e3:.0f} mm, {pl['area'] * 1e4:.0f} cm², "
                                 f"{pl['open_area'] / pl['area'] * 100:.0f} % open"
                                 + (", driver baffle?" if pl.get("baffle") else ""))
            if pl.get("baffle"):                         # P16: round cut-outs >= 100 mm before any driver exists
                from .panes import BAFFLE_TIP
                it.setToolTip(BAFFLE_TIP)
            it.setData(Qt.UserRole, dict(centre=pl["face_centre"], area=pl["face_area"]))
            self.det.addItem(it)
            self.plates.append((pl, window.plate_faces(pl["centre"], pl["normal"], pl["thickness"], pl["bbox"])))
        self.det.currentItemChanged.connect(lambda it, _=None: it is not None and self._set_face(it.data(Qt.UserRole)))
        if element is None:                              # Ctrl / Shift+click: several plates, one brace each
            self.det.setSelectionMode(QListWidget.ExtendedSelection)
            self.det.itemSelectionChanged.connect(self._det_multi)
        bl.addWidget(self.det)
        f.addRow(box)
        self.face_lab = _note("")
        f.addRow("Plate face", self.face_lab)
        self.mode = QComboBox()
        for key, label, tip in BRACE_MODES:
            self.mode.addItem(label, key)
            self.mode.setItemData(self.mode.count() - 1, tip, Qt.ToolTipRole)
        self.mode.setCurrentIndex(next((i for i, (k, _, _) in enumerate(BRACE_MODES) if k == p.get("mode", "ignore")), 1))
        self.mode_note = _note("")
        self.mode.currentIndexChanged.connect(lambda _: self.mode_note.setText(BRACE_MODES[self.mode.currentIndex()][2]))
        f.addRow("Mode", self.mode)
        f.addRow("", self.mode_note)
        self.info = _note("")
        f.addRow("", self.info)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.ok = bb.button(QDialogButtonBox.Ok)
        self.ok.setText("Save" if element else "Create")
        bb.accepted.connect(self._commit)
        bb.rejected.connect(self.reject)
        f.addRow(bb)
        self.setMinimumWidth(460)
        self.mode_note.setText(BRACE_MODES[self.mode.currentIndex()][2])
        for k, b in self.buttons.items():
            b.toggled.connect(lambda on, k=k: on and self._method(k))
        window.view.methodKey.connect(self._key)
        window.view.tabPressed.connect(self._next_plate)
        window.view.emptyClicked.connect(self._empty_click)
        self.finished.connect(self._closed)
        self.buttons["detected" if self.plates and not element else "geometry"].setChecked(True)
        self._set_face(self.face)

    def _key(self, n):
        if self.isVisible():
            self.buttons[{1: "detected", 2: "geometry"}.get(n, "geometry")].setChecked(True)

    def _closed(self, *_):
        v = self.w.view
        for sig, slot in ((v.methodKey, self._key), (v.tabPressed, self._next_plate), (v.emptyClicked, self._empty_click)):
            try:
                sig.disconnect(slot)
            except (RuntimeError, TypeError):
                pass
        v.face_filter, v.face_info = None, None
        v.set_candidates([])
        v.show_air([])
        v.set_pick_mode("face")

    def _used_tags(self):
        """Faces of the plates already defined as braces (drawn dark)."""
        b = self.w.build
        return [t for n, br in (b.braces.items() if b else []) if n != self.old
                for t in self.w.plate_faces(br["centre"], br["normal"], br["thickness"], br["bbox"])]

    def _method(self, key):
        v = self.w.view
        self.det.setVisible(key == "detected")
        if key == "detected":
            free = [t for _, tags in self.plates for t in tags]
            v.face_filter = set(free) | set(self._used_tags())
            v.face_info = self._plate_info
            v.set_candidates(free, self._used_tags())
            v.set_pick_mode("solid_face", self._det_clicked)
            v.select_faces([])
            self.prompt.setText("Click a detected plate in the view or the list. Tab: the next one."
                                if self.plates else "No plates with openings sensed: use Geometry.")
        else:
            v.face_filter, v.face_info = self._inner_faces(), None   # hover / click through the cabinet's outer
            v.set_candidates([], self._used_tags())                  # skin: only an inside flat face lights (V2)
            v.set_pick_mode("solid_face", self._picked)
            self.prompt.setText("Click a face of the plate, either side. Alt+click hides a face in the way.")

    def _inner_faces(self) -> set:
        """Faces of plates inside the cabinet: flat faces not on its outer bounding planes (where a brace never is),
        and a plate's edge faces within its thickness, a rounded end (B-351)."""
        doc = self.w.doc
        if doc is None:
            return set()
        lo, hi = doc.bbox[:3], doc.bbox[3:]
        out = set()
        for t, f in doc.faces.items():
            if f.type != "Plane":
                if self.w.plate_of_edge(t) is not None:
                    out.add(int(t))
                continue
            k = int(np.argmax(np.abs(f.normal)))
            if abs(abs(f.normal[k]) - 1) < 1e-3 and min(abs(f.centre[k] - lo[k]), abs(f.centre[k] - hi[k])) < 1e-3:
                continue                                 # the outer skin
            out.add(int(t))
        return out

    def _plate_of(self, tag):
        return next((i for i, (_, tags) in enumerate(self.plates) if tag in tags), None)

    def _plate_info(self, tag):
        i = self._plate_of(tag)
        return (f"Detected plate {i + 1}: click to take it" if i is not None else "Plate defined already as a brace")

    def _det_clicked(self, tag):
        i = self._plate_of(tag)
        if i is None:
            return
        from PySide6.QtWidgets import QApplication
        if self.old is None and self.face and QApplication.keyboardModifiers() & Qt.ControlModifier:
            self.det.item(i).setSelected(not self.det.item(i).isSelected())   # Ctrl+click in the view: add / drop
            return
        self.det.setCurrentRow(i)

    def _det_multi(self):
        """Several detected plates selected in the list (or Ctrl+clicked in the view): one brace each on OK."""
        rows = sorted(self.det.row(it) for it in self.det.selectedItems())
        cur = self.det.currentRow()
        if len(rows) <= 1:
            if self.more:
                self.more = []
                self.ok.setText("Save" if self.old else "Create")
                if 0 <= cur < len(self.plates):
                    self._set_face(self.det.item(cur).data(Qt.UserRole))
            return
        if cur not in rows:
            cur = rows[0]
            self.det.blockSignals(True)
            self.det.setCurrentRow(cur, __import__("PySide6.QtCore", fromlist=["QItemSelectionModel"]).QItemSelectionModel.NoUpdate)
            self.det.blockSignals(False)
            self._set_face(self.det.item(cur).data(Qt.UserRole))
        self.more = [self.det.item(r).data(Qt.UserRole) for r in rows if r != cur]
        self.w.view.show_air([], sorted({t for r in rows for t in self.plates[r][1]}))
        self.face_lab.setText(f"{len(rows)} plates: one brace each on OK")
        self.info.setText("")
        self.ok.setText(f"Create {len(rows)} braces")
        self.ok.setEnabled(True)

    def _empty_click(self):
        if self.isVisible():                             # a click on empty space: the selection cleared (SolidWorks)
            self.clear_selection()

    def _next_plate(self):
        if self.isVisible() and self.buttons["detected"].isChecked() and self.plates:
            self.det.setCurrentRow((self.det.currentRow() + 1) % len(self.plates))

    def _picked(self, tag):
        if self.w.doc.faces[tag].type != "Plane":       # a rounded end: the plate's big face (B-351)
            tag = self.w.plate_of_edge(tag) or tag
        fc = self.w.doc.faces[tag]
        fp = dict(centre=[float(x) for x in fc.centre], area=float(fc.area))
        from PySide6.QtWidgets import QApplication
        if self.old is None and self.face and QApplication.keyboardModifiers() & Qt.ControlModifier:
            # Ctrl+click: another plate as well (VM5: several braces in Geometry); one brace per plate on OK
            same = [q for q in [self.face] + self.more
                    if np.linalg.norm(np.subtract(fp["centre"], q["centre"])) <= 1e-4
                    or tag in self._faces_near(q)]
            if same:                                     # Ctrl+click on a chosen plate: off (nextbits 1)
                rest = [q for q in [self.face] + self.more if all(q is not x for x in same)]
                if not rest:
                    self.clear_selection()
                    return
                self.more = rest[1:]
                self._set_face(rest[0])
            else:
                self.more.append(fp)
            n = 1 + len(self.more)
            if self.more:
                self.w.view.show_air([], sorted({t for q in [self.face] + self.more for t in self._faces_near(q)}))
            self.face_lab.setText(f"{n} plates: one brace each on OK" if n > 1 else self.face_lab.text())
            self.ok.setText(f"Create {n} braces" if n > 1 else ("Save" if self.old else "Create"))
            return
        self.more = []
        self.ok.setText("Save" if self.old else "Create")
        self._set_face(fp)

    def _faces_near(self, fp):
        """The faces of the plate through a picked face (its two sides), for the highlight."""
        tag = next((t for t, f in self.w.doc.faces.items()
                    if np.linalg.norm(np.asarray(f.centre) - np.asarray(fp["centre"])) < 1e-6), None)
        if tag is None:
            return []
        i = self._plate_of(tag)
        return {tag} | (set(self.plates[i][1]) if i is not None else set())

    def clear_selection(self) -> bool:
        self.more = []
        self.ok.setText("Save" if self.old else "Create")
        if not self.face:
            return False
        self.det.blockSignals(True)
        self.det.clearSelection()
        self.det.setCurrentRow(-1)
        self.det.blockSignals(False)
        self.info.setText("")
        self._set_face(None)
        return True

    def preselect(self, tag) -> bool:
        self.buttons["geometry"].setChecked(True)
        self._picked(int(tag))
        return True

    def _set_face(self, fp):
        self.face = fp
        self.w.view.show_air([])
        if not fp:
            self.face_lab.setText("none yet")             # the hint is the selection box's (audit B2)
            self.ok.setEnabled(False)
            return
        self.face_lab.setText(f"{fp['area'] * 1e4:.1f} cm², centre ({', '.join(f'{x * 1e3:.0f}' for x in fp['centre'])}) mm")
        i = self.det.currentRow() if self.det.isVisible() else -1
        if 0 <= i < len(self.plates):                    # a detected plate: its values are known from the model
            pl = self.plates[i][0]                       # check, so no trial build per click (VM5: a long delay);
            self.w.view.show_air([], self.plates[i][1])  # the build on OK checks it
            op = pl.get("open_area", 0.0) / pl["area"] * 100 if pl.get("area") else 0.0
            vol = pl.get("volume", pl["thickness"] * pl.get("face_area", pl["area"]))   # the user, 7.12: the volume
            txt = f"Plate {pl['thickness'] * 1e3:.0f} mm, {vol * 1e3:.2f} L, {op:.0f} % open"   # (image33)
            if pl.get("baffle"):                         # P16: a brace here would fill the driver cut-outs with air
                txt += (f"<br><span style='color:{theme.WARN}'>Likely the driver baffle, round cut-outs of 100 mm or "
                        f"more. Define the drivers first</span>")
            self.info.setText(txt)
            self.ok.setEnabled(True)
            return
        e = self.candidate()
        try:
            b = self.w.trial_build(e, self.old)
        except Exception as ex:                          # noqa: BLE001 - shown in the dialog
            self.info.setText(f"Error: {ex}")
            self.ok.setEnabled(False)
            return
        lv, txt = b.status(e.name)
        br = b.braces.get(e.name)
        if br is None:
            self.info.setText(status_html(txt, theme.ERR))
            self.ok.setEnabled(False)
            return
        from .panes import brace_plate                   # B-380: openings said once. Without any, an ignored plate's
        self.info.setText(f"Plate {brace_plate(br)}, "   # note says so ("No openings in this plate. ...")
                          f"in {br.get('region') or '?'}" + (f"<br>{status_html(txt)}" if txt else ""))
        # the plate alone (VM5: the air it sits in, tinted too, turned half the large model blue); the space is named above
        self.w.view.show_air([], self.w.plate_faces(br["centre"], br["normal"], br["thickness"], br["bbox"]))
        self.ok.setEnabled(lv != "error")

    def candidate(self) -> Element | None:
        if not self.face:
            return None
        return Element("brace", self.name.text().strip() or "Brace", dict(face=dict(self.face), mode=self.mode.currentData()))

    def _commit(self):
        commit_typed(self)                               # a value typed, not yet entered (B-078)
        e = self.candidate()
        if e is None:
            return
        if getattr(self, "more", None):                  # several plates (Ctrl+click): one brace each, one step
            from .commands import AddElements
            els, taken = [e], {x.name for x in self.w.definition.elements} | {e.name}
            for fp in self.more:
                nm = self.w.definition.unique_name("Brace 1")
                while nm in taken:
                    stem, _, num = nm.rpartition(" ")
                    nm = f"{stem} {int(num) + 1}" if num.isdigit() else nm + " 2"
                taken.add(nm)
                els.append(Element("brace", nm, dict(face=dict(fp), mode=self.mode.currentData())))
            self.w.undo.push(AddElements(self.w, els))
            self.accept()
            return
        if e.name != self.old and self.w.definition.get(e.name):
            QMessageBox.warning(self, "Name in use", f"An element named '{e.name}' already exists.")
            return
        self.committed.emit(self.old, e)
        self.accept()


class FloorDialog(_ToolKeys, QDialog):
    """A rigid plane: the floor (sets the up axis; half space) or a wall (with the floor: quarter / eighth space).
    Placed by clicking an outside face of the cabinet (its plane, plus an offset), or by axis and position."""
    committed = Signal(object, object)           # (old name or None, Element)
    KIND = "floor"

    def __init__(self, window, element: Element | None = None):
        super().__init__(window)
        self.w, self.old = window, (element.name if element else None)
        kind = self.KIND
        self.setWindowTitle(kind.capitalize())
        p = dict(element.params) if element else {}
        d = window.definition
        up = d.up()
        if kind == "floor":
            axis = p.get("axis", up)
        else:                                        # a wall: the first axis without a plane, not the up axis
            used = {int(e.params["axis"]) for e in d.planes()}
            axis = p.get("axis", next((k for k in (2, 0, 1) if k != up and k not in used), 0 if up != 0 else 2))
        f = QFormLayout(self)
        self.name = QLineEdit(element.name if element else d.unique_name(kind.capitalize()))
        f.addRow("Name", self.name)
        self.face_lab = _note("Click an outside face of the cabinet in the view: the plane goes through it.")
        f.addRow("Face", self.face_lab)
        self.axis = QComboBox()
        self.axis.addItems(["X", "Y", "Z"])
        self.axis.setCurrentIndex(axis)
        f.addRow("Plane normal", self.axis)
        self.value = _spin(p.get("value", self._default(axis)) * 1e3)
        f.addRow("Position", self.value)
        self.offset = _spin(p.get("offset", 0.0) * 1e3)
        self.offset.setToolTip("Gap between the clicked face and the plane: cabinet on feet, distance from a wall")
        f.addRow("Offset from the face", self.offset)
        f.addRow("", _note("A rigid plane, modelled by image sources. Floor: half space. Floor and a wall: quarter "
                           "space. Floor and two walls: eighth space." +
                           (" The floor's normal is the up axis." if kind == "floor" else "")))
        self.face_plane = tuple(p["face"]) if p.get("face") else None   # (axis, coordinate m, outward sign)
        if self.face_plane is not None:
            k, c, _ = self.face_plane
            self.face_lab.setText(f"Face at {'xyz'[int(k)]} = {c * 1e3:.1f} mm, plane moved by the offset")
        self.axis.activated.connect(self._axis_typed)
        self.offset.valueChanged.connect(lambda _: self._place())
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.ok = bb.button(QDialogButtonBox.Ok)
        self.ok.setText("Save" if element else "Create")
        bb.accepted.connect(self._commit)
        bb.rejected.connect(self.reject)
        f.addRow(bb)
        self.finished.connect(self._closed)
        window.view.emptyClicked.connect(self._empty_click)

    def showEvent(self, ev):                         # clicks in the view pick the face while the dialog is open
        self.w.view.set_pick_mode("solid_face", self._picked)
        super().showEvent(ev)

    def _closed(self, *_):
        try:
            self.w.view.emptyClicked.disconnect(self._empty_click)
        except (RuntimeError, TypeError):
            pass
        self.w.view.set_pick_mode("face")

    def _empty_click(self):
        if self.isVisible():                         # a click on empty space: the selection cleared (SolidWorks)
            self.clear_selection()

    def _default(self, axis):
        """Under the model (floor) or behind it (wall: its low side on that axis)."""
        return float(self.w.doc.bbox[axis]) if self.w.doc is not None else 0.0

    def _axis_typed(self, k):
        self.face_plane = None
        self.value.setValue(self._default(k) * 1e3)

    def _picked(self, tag):
        fc = self.w.doc.faces[tag]
        n = np.asarray(fc.normal, float)
        k = int(np.argmax(np.abs(n)))
        bb = self.w.doc.bbox
        c = float(fc.centre[k])
        outside = min(abs(c - bb[k]), abs(c - bb[k + 3])) < 1e-3
        if abs(n[k]) < 0.999 or not outside:
            self.face_lab.setText("Click a flat outside face of the cabinet, square to an axis.")
            return
        sign = -1.0 if abs(c - bb[k]) < abs(c - bb[k + 3]) else 1.0     # the plane lies outside the cabinet
        self.face_plane = (k, c, sign)
        self.axis.setCurrentIndex(k)
        self._place()
        self.face_lab.setText(f"Face {tag}: {'xyz'[k]} = {c * 1e3:.1f} mm, {fc.area * 1e4:.0f} cm²")

    def clear_selection(self) -> bool:
        if self.face_plane is None:
            return False
        self.face_plane = None
        self.face_lab.setText("Click an outside face of the cabinet in the view: the plane goes through it.")
        return True

    def preselect(self, tag) -> bool:
        self._picked(int(tag))
        return self.face_plane is not None

    def _place(self):
        if self.face_plane is not None:
            k, c, sign = self.face_plane
            self.value.setValue((c + sign * self.offset.value() * 1e-3) * 1e3)

    def element(self) -> Element:
        extra = {}
        if self.face_plane is not None and int(self.face_plane[0]) == self.axis.currentIndex():
            k, c, sg = self.face_plane                   # kept, so an edit moves the plane from the same face
            extra = dict(face=[int(k), float(c), float(sg)], offset=self.offset.value() * 1e-3)
        return Element(self.KIND, self.name.text().strip() or self.KIND.capitalize(),
                       dict(axis=self.axis.currentIndex(), value=self.value.value() * 1e-3, enabled=True, **extra))

    def _commit(self):
        commit_typed(self)                               # a value typed, not yet entered (B-078)
        e = self.element()
        if e.name != self.old and self.w.definition.get(e.name):
            QMessageBox.warning(self, "Name in use", f"An element named '{e.name}' already exists.")
            return
        self.committed.emit(self.old, e)
        self.accept()


class WallDialog(FloorDialog):
    KIND = "wall"


class EarDialog(QDialog):
    def __init__(self, window, element: Element | None = None):
        super().__init__(window)
        self.w, self.old = window, (element.name if element else None)
        self.setWindowTitle("Ear")
        p = dict(element.params) if element else {}
        pt = np.asarray(p.get("point", [1.0, 0.0, 0.0])) * 1e3
        f = QFormLayout(self)
        self.name = QLineEdit(element.name if element else window.definition.unique_name("Ear 1"))
        f.addRow("Name", self.name)
        self.xyz = [_spin(pt[i]) for i in range(3)]
        for i, s in enumerate(self.xyz):
            f.addRow(AXES[i], s)
        h = QHBoxLayout()
        self.dist = _spin(1000.0, 1, 1e6, 0)
        b = QPushButton("In front of the source")
        b.setToolTip("On the driver axis. For a horn-loaded driver, in front of the mouth or port.")
        b.clicked.connect(self._on_axis)
        h.addWidget(b)
        h.addWidget(QLabel("at"))
        h.addWidget(self.dist)
        f.addRow("Place", h)
        self.hint = _note("")
        f.addRow("", self.hint)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        f.addRow(bb)
        if not element:
            self._on_axis()

    def accept(self):
        commit_typed(self)                               # a value typed, not yet entered (B-078)
        super().accept()

    def _on_axis(self):
        p, where = self.w.listening_point(self.dist.value() * 1e-3)
        if p is None:
            self.hint.setText("Define a driver first to place the ear on its axis.")
            return
        for s, x in zip(self.xyz, p):
            s.setValue(x * 1e3)
        self.hint.setText(where)

    def element(self) -> Element:
        return Element("ear", self.name.text().strip() or "Ear", dict(point=[s.value() * 1e-3 for s in self.xyz]))


def _filters(picker, mem):
    """The Edges / Faces selection filters as the tool was last used (09.11 P3)."""
    picker.sel_faces.setChecked(bool(mem.get("faces", True)))
    picker.sel_edges.setChecked(bool(mem.get("edges", True)))
    if not picker.sel_faces.isChecked() and not picker.sel_edges.isChecked():
        picker.sel_edges.setChecked(True)


def _with_size(how: str, c) -> str:
    """'edge loop Ø250 mm' / 'section 364 x 100 mm': a surface's text with its size (an opening's text has it)."""
    if c is None or "Ø" in how or " x " in how or not c.get("area"):
        return how
    sh = c.get("shape") or {}
    lo, sh_ = float(sh.get("long") or 0.0), float(sh.get("short") or 0.0)
    if lo > 0 and sh_ > 0 and lo / sh_ > 1.15:
        return f"{how} {lo * 1e3:.0f} x {sh_ * 1e3:.0f} mm"
    return f"{how} Ø{2 * np.sqrt(float(c['area']) / np.pi) * 1e3:.0f} mm"
