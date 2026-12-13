"""The Check paths panel (the Paths tab)."""
from __future__ import annotations

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (QCheckBox, QDialogButtonBox, QHBoxLayout, QToolButton, QVBoxLayout, QWidget)

from . import theme
from .dialog_base import _note  # noqa: F401

# ---- Check paths ------------------------------------------------------------------------------
def swatch(rgb, size=14):
    """A small square icon in a space's path colour (the tree and the Check paths panel)."""
    from PySide6.QtGui import QColor, QIcon, QPixmap
    pm = QPixmap(size, size)
    pm.fill(QColor.fromRgbF(*rgb))
    return QIcon(pm)


def _cut_text(c: dict) -> str:
    if c.get("axis") is not None:
        return f"plane {'xyz'[c['axis']]} = {c['value'] * 1e3:.0f} mm" + (f", {len(c['points'])} pieces" if len(c["points"]) > 4 else "")
    return "plane through (" + ", ".join(f"{x * 1e3:.0f}" for x in c["origin"]) + ") mm"


def _fit(w):
    """A tree or a text at its full height, without a scroll bar of its own (the Paths tab scrolls)."""
    from PySide6.QtWidgets import QTextBrowser, QTreeWidget
    w.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
    if isinstance(w, QTreeWidget):
        n, it = 0, w.topLevelItem(0)
        while it is not None:
            n += 1
            it = w.itemBelow(it)
        row = w.sizeHintForRow(0) if n else 20
        w.setFixedHeight(w.header().height() + max(n, 1) * max(row, 18) + 6)
    elif isinstance(w, QTextBrowser):
        doc = w.document()
        doc.setTextWidth(max(w.viewport().width(), 420))
        w.setFixedHeight(int(doc.size().height()) + 8)


PROPOSAL_LABELS = {"fork": "fork cut", "mirror": "mirror split", "pocket": "pocket as a path",
                   "branch": "branch as a path", "plane": "symmetry change", "driver split": "driver front / rear"}


def _n(n: int, one: str) -> str:
    return f"{n} {one}{'' if n == 1 else 's'}"


SECTION_TIP = "Sections: 5-95 % by length, without a closed end's taper."   # B-051 (paths.section_range)


def _space_text(s) -> str:
    if s.kind == "chamber":
        return f"{s.volume * 1e3:.1f} L"
    what = f"{s.length:.2f} m"                          # an estimate: the column head says so (Est. Tier 1 path)
    if s.area_range:
        what += f", {s.area_range[0] * 1e4:.0f}-{s.area_range[1] * 1e4:.0f} cm²"
    return what + f", {s.volume * 1e3:.1f} L"


def _by_plane(paths) -> dict:
    """{"z = 300 mm": [spaces symmetric about it]}."""
    out = {}
    for s_ in paths.spaces.values():
        mp = getattr(s_, "mirror_plane", None)
        if mp:
            out.setdefault(f"{'xyz'[mp[0]]} = {mp[1] * 1e3:.0f} mm", []).append(s_.name)
    return out


def tap_groups(s, tol: float = 0.015) -> list:
    """The taps of a line in order along it, sides of identical position grouped: [([keys], [x m])]. Driver sides of
    one kind (front / rear) within tol of each other share a row; other taps keep their own."""
    out = []
    for key, (_, x) in sorted(s.taps.items(), key=lambda t: t[1][1]):
        part = key.rsplit(" ", 1)[-1] if key.rsplit(" ", 1)[-1] in ("front", "rear") else None
        last = out[-1] if out else None
        if part and last is not None and last[2] == part and x - last[1][0] <= tol:
            last[0].append(key)
            last[1].append(x)
        else:
            out.append(([key], [x], part))
    return [(k, x) for k, x, _ in out]


def tap_label(keys) -> str:
    """'Drivers 3, 7, 9 front' / 'Driver 1 front' (engine.paths.sides_label)."""
    from ..engine.paths import sides_label
    return sides_label(keys)


def _routes_view_class():
    from PySide6.QtCore import QEvent
    from PySide6.QtWidgets import QTextBrowser, QToolTip

    class _RoutesView(QTextBrowser):
        """The routes as text; a grouped row's tooltip lists each driver's route."""
        def __init__(self, tips):
            super().__init__()
            self.tips = dict(tips)

        def tip_at(self, pos) -> str:
            return self.tips.get(self.cursorForPosition(pos).block().text(), "")

        def event(self, e):
            if e.type() == QEvent.ToolTip:
                t = self.tip_at(self.viewport().mapFromGlobal(e.globalPos()))
                if t:
                    QToolTip.showText(e.globalPos(), t, self)
                else:
                    QToolTip.hideText()
                return True
            return super().event(e)
    return _RoutesView


def RoutesView(tips):                                    # noqa: N802 - a widget class made on first use
    return _routes_view_class()(tips)


class PathsDialog(QWidget):
    """Check paths (the Paths tab of the Analysis pane; the Mesh method, no choice: the user, 20.11 and 27.11): each
    air space as
    Tier 1 models it, its path (length, taps, mirror image, nature), its pockets, and the interfaces Check paths
    proposes (fork cuts, mirror-pair splits, pockets and branches as paths of their own: tick and add); the routes
    from the driver sides to the openings. The paths show in the view while this tab is open; Advanced > Tier 1 lines adds the side
    pieces and the pockets."""

    def __init__(self, window, paths):
        from PySide6.QtWidgets import QHeaderView, QTreeWidget, QTreeWidgetItem
        super().__init__()
        self.w, self.paths = window, paths
        v = QVBoxLayout(self)
        v.setContentsMargins(2, 2, 2, 2)
        top = QHBoxLayout()
        self.advanced = QCheckBox("Advanced")            # Tier 1 lines and Mirror halves under Advanced (R3)
        self.advanced.setToolTip("Tier 1 lines and mirror halves")
        top.addWidget(self.advanced)
        adv = QWidget()
        al = QHBoxLayout(adv)
        al.setContentsMargins(0, 0, 0, 0)
        self.details = QCheckBox("Tier 1 lines")         # under Advanced (VM 04.11): the plain view draws each
        self.details.setToolTip("The lines Tier 1 measures, thin under the smooth lines, with side pieces and labels")
        self.details.setChecked(bool(getattr(window, "paths_details", False)))
        self.details.toggled.connect(self._details)
        al.addWidget(self.details)
        net0 = getattr(paths, "network", None) or {}     # one line per air space, as Tier 1 (P17); on: both halves
        self.halves = QCheckBox("Mirror halves")         # of a passage split on a mirror plane
        self.halves.setToolTip("Draws both halves of a passage split on a mirror plane. Off: one line per air space.")
        self.halves.setChecked(bool(getattr(window, "paths_mirror_halves", False)))
        self.halves.setEnabled(bool(net0.get("halves")) or self.halves.isChecked())
        self.halves.toggled.connect(self._halves)
        al.addWidget(self.halves)
        top.addWidget(adv)
        adv_on = bool(getattr(window, "paths_advanced", False))
        self.advanced.setChecked(adv_on)
        adv.setVisible(adv_on)
        self.advanced.toggled.connect(lambda on: (adv.setVisible(on), setattr(window, "paths_advanced", on),
                                                  None if on else self.details.setChecked(False)))
        if not adv_on and self.details.isChecked():      # (Tier 1 lines live under Advanced)
            self.details.setChecked(False)
        top.addStretch(1)
        v.addLayout(top)
        forks, every = paths.forks, paths.all_forks
        exact = any(s.exact for s in paths.spaces.values())
        summed = [f for f in every if not f.error]
        in_t2 = [f for s in paths.spaces.values() if s.tier2 for f in s.forks if f.error]   # a warning there
        nk = {k: sum(1 for s in paths.spaces.values() if s.kind == k) for k in ("line", "chamber", "port")}
        n_sp = len(paths.spaces)
        head = (f"<b>{n_sp} air space{'s' if n_sp != 1 else ''}</b>: "   # one line; how it was measured in the tooltip
                + ", ".join(f"{n_} {k}{'s' if n_ != 1 else ''}" for k, n_ in nk.items() if n_)
                + (f" · <span style='color:{theme.ERR}'>{_n(len(forks), 'fork')} with parallel paths of different "
                   "length</span>" if forks else "")
                + (f" · <span style='color:{theme.WARN}'>{_n(len(in_t2), 'fork')} in Tier 2 spaces</span>"
                   if in_t2 else "")
                + (f" · {_n(len(summed), 'split')} summed in one area profile" if summed else "")
                + "".join(f" · {', '.join(ns)} symmetric about {pl}" for pl, ns in _by_plane(paths).items()))
        if not n_sp:                                     # never an empty table without the reason
            head = (f"<span style='color:{theme.ERR}'><b>No enclosed air space.</b> "
                    f"{getattr(paths, 'reason', '') or 'The inside air reaches the outside.'}</span>")
        how = ("Lengths from the last run." if exact else "Lengths from a quick solve.") \
            + (f"\n{paths.braces}" if getattr(paths, "braces", "") else "")   # the method and its time: the Log
        hl = _note(head)
        hl.setToolTip(how)
        v.addWidget(hl)
        self.warnings = []                               # the plan and the drawn paths disagree (VM 08.11, P20)
        for c in getattr(paths, "checks", None) or []:
            if c.level != "warning":
                continue
            wl = _note(f"<span style='color:{theme.WARN}'><b>Warning.</b> {c.text}</span>")
            from ..engine.paths import MISMATCH
            wl.setToolTip(("Tier 1 plan against the drawn path lines" if c.text.startswith(MISMATCH) else
                           f"{c.subject}")
                          + (f"\n{c.detail}" if getattr(c, "detail", "") else ""))   # the drivers it counts, named
            v.addWidget(wl)
            self.warnings.append(wl)
        net = getattr(paths, "network", None)
        if net and net.get("lines"):                     # the lines drawn in the view, with the legend
            from .viewer import net_pieces, network_colours
            hexc = ["#%02x%02x%02x" % tuple(int(round(255 * c)) for c in col) for col in network_colours(net["lines"])]
            cols = window.path_colours()
            pcs = net_pieces(paths, getattr(window, "build", None)) or [[] for _ in net["lines"]]
            from ..engine.path_pieces import line_colours
            try:
                lcs = line_colours(net)
            except Exception:                            # noqa: BLE001 - the line colours of the network
                lcs = None
            rows = []
            for i, ln in enumerate(net["lines"]):
                segs = (lcs or {}).get("segments", {}).get(i) or []
                seq = []
                for _a, _b, c in segs:                   # the line's colour, and the main line's after it merges
                    if not seq or seq[-1] != c:
                        seq.append(c)
                mark = "┅" if (lcs or {}).get("dashed", {}).get(i) else "━"
                dash = " ".join(f"<span style='color:{theme.PATHS[c % len(theme.PATHS)]}'><b>{mark}{mark}</b></span>"
                                for c in seq) or f"<span style='color:{hexc[i]}'><b>━━</b></span>"
                rows.append(f"{dash} <b>Line {i + 1}</b>: {_route_text(window, net, i)}, {ln['length']:.2f} m"
                            + (": " + " → ".join(pc["space"] for pc in _merged(pcs[i])) if pcs[i] else ""))
            legend = ("<span style='color:#8a8f99'>■</span> closed end · <b>○</b> join · "
                      "<span style='color:#db2626'>●</span> driver tap · <span style='color:#ffc71a'>●</span> mouth")
            nh = int(net.get("halves") or 0)
            if nh and not getattr(window, "paths_mirror_halves", False):
                legend += f" · {nh} mirror {'halves' if nh != 1 else 'half'} not drawn. Advanced > Mirror halves shows them."
            self.network_note = _note("<br>".join(rows) + "<br>" + legend)
            self.network_note.setToolTip("Middle line of the air from each closed end or driver to the mouth or join")
            v.addWidget(self.network_note)
        self.stale = _note(f"<span style='color:{theme.WARN}'><b>Out of date.</b> The definition changed since this "
                           "check. Check again.</span>")
        self.stale.setVisible(False)
        v.addWidget(self.stale)
        self.tree = QTreeWidget()
        self.tree.setColumnCount(3)
        self.tree.setHeaderLabels(["Air space", "Model", "Tier 1 path" if exact else "Est. Tier 1 path"])   # the
        self.tree.headerItem().setToolTip(2, "Length of the air's middle line between the line ends, with end "
                                          "corrections")              # length Tier 1 uses (audit B7)
        hd = self.tree.header()                         # columns the user can drag; the last fills the rest
        hd.setStretchLastSection(True)
        for k in range(3):
            hd.setSectionResizeMode(k, QHeaderView.Interactive)
        self.tree.setTextElideMode(Qt.ElideRight)
        self.tree.setContextMenuPolicy(Qt.CustomContextMenu)   # right-click a space: its swatch's colour in place
        self.tree.customContextMenuRequested.connect(self._menu)
        self.cut_items = []
        cols = window.path_colours()
        for s in paths.spaces.values():
            it = QTreeWidgetItem(self.tree, [s.name, f"{s.kind}: {s.reason}", _space_text(s)])
            it.setIcon(0, swatch(cols.get(s.name, (0.7, 0.7, 0.7))))
            it.setToolTip(1, f"{s.kind}: {s.reason}")
            it.setToolTip(2, _space_text(s) + (f". {SECTION_TIP}" if s.area_range and s.kind != "chamber" else ""))
            from ..engine.definition import list_names
            from ..engine.tier1 import GROUP
            for keys, xs in tap_groups(s):              # identical sides at one place: one row (VM 09.11, 9 drivers)
                st = getattr(s, "stubs", {}).get(keys[0]) if len(keys) == 1 else None
                lo_, hi_ = f"{min(xs):.2f}", f"{max(xs):.2f}"
                where = lo_ if lo_ == hi_ else f"{lo_}-{hi_}"
                ti = QTreeWidgetItem(it, [tap_label(keys), "tapped on the path", f"{where} m from "
                                          + (list_names(s.a.split(GROUP)) if s.a else "the closed end")
                                          + (f", {st:.2f} m off the line" if st else "")])
                if len(keys) > 1:
                    ti.setToolTip(0, "\n".join(f"{k}: {x:.3f} m" for k, x in zip(keys, xs)))
            if s.closed_end is not None:
                ce = QTreeWidgetItem(it, ["closed end", "", "0.00 m"])   # the user 3.12: the result only, the
                ce.setToolTip(0, "Found by the flow. No termination needed.")   # reason in the tooltip
            if s.mirror:
                QTreeWidgetItem(it, ["mirror", s.mirror, ""])
            mp = getattr(s, "mirror_plane", None)
            if mp:
                QTreeWidgetItem(it, ["symmetry", f"mirror plane {'xyz'[mp[0]]} = {mp[1] * 1e3:.0f} mm inside the space",
                                     f"overlap {mp[2]:.0%}" if len(mp) > 2 else ""])
            for f in s.forks:
                txt = (f"{f.paths} parallel paths over {f.share:.0%} of the line" if f.error else
                       f"{f.nature}: {f.paths} passages over {f.share:.0%}, summed")
                if f.error and s.tier2:                  # set to Tier 2: the FEM solves them (a warning, no cut)
                    txt += ". Tier 2 solves them in its range. Outside it, one area profile."
                fi = QTreeWidgetItem(it, [f"fork: {f.kind}" if f.error else f.nature, txt,
                                          (", ".join(f"{x:.2f}" for x in f.lengths) + " m") if f.lengths else
                                          f"at ({', '.join(f'{x * 1e3:.0f}' for x in f.point)}) mm"])
                fi.setToolTip(1, txt)
                if f.error:
                    from PySide6.QtGui import QColor
                    fi.setForeground(0, QColor(theme.WARN) if s.tier2 else Qt.red)
            for pk in getattr(s, "pockets", []) or []:
                if pk.get("cut") is not None:            # listed with its proposed interface below
                    continue
                pi = QTreeWidgetItem(it, [pk["kind"], pk["text"], f"{pk['volume'] * 1e3:.1f} L, {pk['f_quarter']:.0f} Hz"])
                pi.setToolTip(1, pk["text"] + (f"\n{pk['detail']}" if pk.get("detail") else ""))   # counted: named
            for k, pr in enumerate(s.proposals):
                c = pr["cut"]
                ci = QTreeWidgetItem(it, [PROPOSAL_LABELS.get(pr["kind"], pr["kind"]),
                                          pr.get("text", ""), "interface " + _cut_text(c)])
                ci.setToolTip(1, pr.get("text", "") + (f"\n{pr['detail']}" if pr.get("detail") else ""))
                ci.setFlags(ci.flags() | Qt.ItemIsUserCheckable)
                ci.setCheckState(0, Qt.Checked if pr.get("ticked") else Qt.Unchecked)
                ci.setData(0, Qt.UserRole, c)
                ci.setData(1, Qt.UserRole, (s.name, k))
                if pr["kind"] == "fork":
                    ci.setForeground(0, Qt.red)
                self.cut_items.append(ci)
        for k in range(self.tree.topLevelItemCount()):   # collapsed (VM 04.11); open where something needs a
            it = self.tree.topLevelItem(k)               # look: a fork that is a setup error, a proposed cut
            name = it.text(0)
            sp_ = paths.spaces.get(name)
            it.setExpanded(bool(sp_ is not None and (sp_.proposals or (not sp_.tier2 and any(f.error for f in sp_.forks)))))
        self.tree.resizeColumnToContents(0)
        self.tree.setColumnWidth(1, 220)                 # long reasons: elided, whole in the tooltip; drag to widen
        from PySide6.QtWidgets import QTextBrowser
        # one scroll bar (VM5): the tree and the routes at their full height, one under the other; the Paths tab's
        # scroll area scrolls them together
        _fit(self.tree)
        self.tree.itemExpanded.connect(lambda _: _fit(self.tree))
        self.tree.itemCollapsed.connect(lambda _: _fit(self.tree))
        split = QVBoxLayout()
        split.setSpacing(4)
        split.addWidget(self.tree)
        self.split = split
        v.addLayout(split)
        if paths.routes:
            from ..engine.paths import route_groups, route_text
            rows, tips = [], {}
            for gr in route_groups(paths, window.definition):   # identical drivers grouped; each in the tooltip
                t = route_text(gr, exact)
                rows.append(t)
                if len(gr["rows"]) > 1:
                    tips[t] = "\n".join(f"{x['side']}: {x['length']:.2f} m" for x in gr["rows"])
            rows += paths.notes
            rt = RoutesView(tips)                        # scrolls inside the tab: never stretches the panes
            rt.setHtml(f"<div><b>{'Routes' if exact else 'Est. routes'}</b> · chambers count as 0 m</div>"
                       + "".join(f"<div>{t}</div>" for t in rows))
            rt.setFrameShape(QTextBrowser.NoFrame)
            _fit(rt)
            self.routes = rt
            split.addWidget(rt)
        bb = QDialogButtonBox()
        self.add_btn = bb.addButton("", QDialogButtonBox.ActionRole)
        self.add_btn.setVisible(bool(self.cut_items))
        self.add_btn.clicked.connect(self._add)
        self.again = bb.addButton("Check again", QDialogButtonBox.ActionRole)
        self.again.clicked.connect(lambda: window.check_paths())
        self.tree.itemChanged.connect(self._ticks)
        self.tree.currentItemChanged.connect(self._current)
        self.tree.itemClicked.connect(self._current)   # a click on the current row shows it again
        self._ticks()
        v.addWidget(bb)
        v.addStretch(1)                                  # rows at the top; the free space below (audit 12.4)

    def ticked(self) -> list:
        return [it.data(0, Qt.UserRole) for it in self.cut_items if it.checkState(0) == Qt.Checked]

    def _ticks(self, *_):
        """Tick state: into the proposals (the view draws ticked ones red, the others grey) and the button."""
        n = len(self.ticked())                           # nothing ticked: disabled, no "(0)" (VM 11.11, R19)
        self.add_btn.setText(f"Add {_n(n, 'ticked interface')}" if n else "Add ticked interfaces")
        self.add_btn.setEnabled(bool(n))
        self.add_btn.setToolTip("Adds them as boundaries in one undo step. Check paths then runs again." if n
                                else "Tick an interface in the list to add it")
        for it in self.cut_items:
            name, k = it.data(1, Qt.UserRole)
            self.paths.spaces[name].proposals[k]["ticked"] = it.checkState(0) == Qt.Checked
        if self.isVisible():
            self.w.redraw_paths()

    def _current(self, it, *_):
        """A proposal selected: it shows in yellow in the view (preview of the interface)."""
        key = it.data(1, Qt.UserRole) if it is not None else None
        if key != getattr(self.w, "paths_highlight", None):
            self.w.paths_highlight = key
            self.w.redraw_paths()

    def _details(self, on):
        self.w.paths_details = bool(on)
        self.w.redraw_paths()

    def _halves(self, on):
        QTimer.singleShot(0, lambda: self.w.set_mirror_halves(on))   # the panel is built again: after this click

    def _menu(self, pos):
        """Right-click an air space's row: 'Colour: Acoustic line N' (the slot its swatch shows)."""
        from PySide6.QtWidgets import QMenu
        from . import colour_menu
        it = self.tree.itemAt(pos)
        if it is None or it.parent() is not None:
            return
        m = QMenu(self.tree)
        if colour_menu.add_space_entry(m, self.w, it.text(0)) is None:
            return
        self.menu = m
        m.popup(self.tree.viewport().mapToGlobal(pos))

    def set_stale(self, stale: bool):
        self.stale.setVisible(bool(stale))

    def _add(self):
        self.w.apply_cuts(self.ticked())


def _merged(pcs):
    """Consecutive pieces of one space as one."""
    out = []
    for pc in pcs:
        if out and out[-1]["space"] == pc["space"]:
            continue
        out.append(pc)
    return out


def _route_text(window, net, i):
    """'Driver 1 rear → Mouth 2' / 'closed end → joins line 1': a network line named by its ends."""
    import numpy as np
    ln = net["lines"][i]
    P = np.asarray(ln["points"], float)
    start = ln.get("start_label") or "closed end"      # a line clipped at a chamber: the surface it starts at
    if ln.get("arm_of") is not None:                     # the mirror image of a line from the mirror plane (B-349)
        start = f"mirror arm of line {int(ln['arm_of']) + 1}"
    if ln.get("start_kind") == "driver" and net.get("taps"):
        d = [float(np.linalg.norm(np.asarray(t["point"], float) - P[0])) for t in net["taps"]]
        start = tap_label([t["label"] for t, x in zip(net["taps"], d) if x <= min(d) + 1e-6])   # every side tapped
                                                         # there (B-045: Drivers 4, 5, 6 rear, not Driver 4 rear)
    if ln.get("end_label"):
        end = ln["end_label"]
    elif ln.get("join") is not None:
        others = [(k, float(np.min(np.linalg.norm(np.asarray(o["points"], float) - np.asarray(ln["join"], float),
                                                  axis=1)))) for k, o in enumerate(net["lines"]) if k != i]
        end = f"joins line {min(others, key=lambda t: t[1])[0] + 1}" if others else "join"
    else:
        b = getattr(window, "build", None)
        ms = [(n, s_) for n, s_ in (b.surfaces.items() if b is not None else []) if s_.get("role") == "mouth"]
        end = min(ms, key=lambda t: float(np.linalg.norm(np.asarray(t[1]["centre"], float) - P[-1])))[0] if ms \
            else "mouth"
    return f"{start} → {end}"
